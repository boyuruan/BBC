// Large-k (top-10000) IVF-RaBitQ on GPU -- STRICT collector comparison.
//
// Both systems share an IDENTICAL pipeline: scan (RaBitQ est+lower bound) ->
// bound-prune rerank set {lo <= tau} -> exact L2 -> the SAME reranked superset.
// They differ ONLY in how the top-K=10000 is selected from that superset:
//   [w/o BBC] standard GPU top-k = full sort of exact distances (cub segmented
//             radix sort), take the K smallest.
//   [w  BBC ] bucket collector = histogram the exact distances, threshold bucket
//             for K, gather -- O(n), no sort.
// Same rerank set => same recall (modulo bucket bin granularity). The measured
// latency difference is purely the collector = BBC's actual contribution.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>
#include <algorithm>
#include <unordered_set>
#include <cuda_runtime.h>
#include <cub/cub.cuh>

#define CK(x) do{ cudaError_t e=(x); if(e!=cudaSuccess){ \
  fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); exit(1);} }while(0)

static const int   HBINS = 4096;
static const int   THREADS = 256;
static const int   MAXC = 400000;   // cap candidates/query
static const int   SUP  = 90000;    // cap rerank-superset/query
static const float INF = 1e30f;

int N, d, nq, nlist, nprobe, K;

// ---- scan + bound-prune rerank -> superset(exact,id), padded with INF ----
__global__ void scanRerank(const float* queries, const float* cent, const float* P,
                           const uint32_t* code, const float* sqr_x, const float* f_ip,
                           const float* e_base, const int* offsets, const int* list_ids,
                           const int* probes, const float* base_raw,
                           float* g_est, float* g_lo, int* g_id,
                           float* sup_ex, int* sup_id, int* sup_cnt,
                           int d, int nprobe, int M4) {
  int qi = blockIdx.x, tid = threadIdx.x;
  const float* q = queries + (size_t)qi * d;
  __shared__ float qr[128], Qt[128];
  __shared__ int sh_cnt; __shared__ float sh_min, sh_max, sumQt;
  __shared__ int histo[HBINS]; __shared__ float red[THREADS];
  if (tid == 0) sh_cnt = 0;
  __syncthreads();

  float lmin = INF, lmax = -INF;
  for (int p = 0; p < nprobe; ++p) {
    int c = probes[qi * nprobe + p]; if (c < 0) continue;
    const float* cv = cent + (size_t)c * d;
    for (int j = tid; j < d; j += blockDim.x) qr[j] = q[j] - cv[j];
    __syncthreads();
    for (int i = tid; i < d; i += blockDim.x) { float s = 0.f; for (int k = 0; k < d; ++k) s += qr[k] * P[(size_t)k * d + i]; Qt[i] = s; }
    __syncthreads();
    if (tid == 0) { float s = 0; for (int i = 0; i < d; ++i) s += Qt[i]; sumQt = s; }
    float sqr_y = 0; for (int j = 0; j < d; ++j) sqr_y += qr[j] * qr[j];
    __syncthreads();
    int b = offsets[c], e = offsets[c + 1];
    for (int m = b + tid; m < e; m += blockDim.x) {
      int id = list_ids[m]; const uint32_t* cw = code + (size_t)id * 4;
      float partial = 0.f;
      #pragma unroll
      for (int w = 0; w < 4; ++w) { uint32_t bits = cw[w]; int base = w * 32;
        while (bits) { int j = __ffs(bits) - 1; partial += Qt[base + j]; bits &= bits - 1; } }
      float ip = 2.f * partial - sumQt;
      float est = sqr_y + sqr_x[id] - 2.f * f_ip[id] * ip;
      float lo = est - e_base[id] * sqrtf(sqr_y);
      int pos = atomicAdd(&sh_cnt, 1);
      if (pos < MAXC) { g_est[(size_t)qi*MAXC+pos]=est; g_lo[(size_t)qi*MAXC+pos]=lo; g_id[(size_t)qi*MAXC+pos]=id;
        lmin=fminf(lmin,est); lmax=fmaxf(lmax,est); }
    }
    __syncthreads();
  }
  red[tid]=lmin; __syncthreads();
  for(int s=blockDim.x/2;s>0;s>>=1){ if(tid<s) red[tid]=fminf(red[tid],red[tid+s]); __syncthreads(); }
  if(tid==0) sh_min=red[0]; __syncthreads();
  red[tid]=lmax; __syncthreads();
  for(int s=blockDim.x/2;s>0;s>>=1){ if(tid<s) red[tid]=fmaxf(red[tid],red[tid+s]); __syncthreads(); }
  if(tid==0) sh_max=red[0]; __syncthreads();
  int cnt = min(sh_cnt, MAXC);
  float emin=sh_min, emax=sh_max+1e-4f, binw=(emax-emin)/HBINS;

  for(int i=tid;i<HBINS;i+=blockDim.x) histo[i]=0; __syncthreads();
  for(int i=tid;i<cnt;i+=blockDim.x){ int bin=(int)((g_est[(size_t)qi*MAXC+i]-emin)/binw); bin=max(0,min(HBINS-1,bin)); atomicAdd(&histo[bin],1); }
  __syncthreads();
  __shared__ float tau; __shared__ int rcnt;
  if(tid==0){ int acc=0,bb=HBINS-1; for(int i=0;i<HBINS;++i){ acc+=histo[i]; if(acc>=M4){bb=i;break;} } tau=emin+(bb+1)*binw; rcnt=0; }
  __syncthreads();

  // bound-prune rerank: lo <= tau
  for(int i=tid;i<cnt;i+=blockDim.x){
    if(g_lo[(size_t)qi*MAXC+i] > tau) continue;
    int id=g_id[(size_t)qi*MAXC+i]; const float* v=base_raw+(size_t)id*d;
    float ex=0.f; for(int k=0;k<d;++k){ float df=q[k]-v[k]; ex+=df*df; }
    int pos=atomicAdd(&rcnt,1);
    if(pos<SUP){ sup_ex[(size_t)qi*SUP+pos]=ex; sup_id[(size_t)qi*SUP+pos]=id; }
  }
  __syncthreads();
  int sc=min(rcnt,SUP);
  if(tid==0) sup_cnt[qi]=sc;
  for(int i=sc+tid;i<SUP;i+=blockDim.x){ sup_ex[(size_t)qi*SUP+i]=INF; sup_id[(size_t)qi*SUP+i]=-1; }  // pad
}

// ---- [w BBC] bucket collector: histogram exact, threshold K, output ids ----
__global__ void bucketTopK(const float* sup_ex, const int* sup_id, const int* sup_cnt,
                           int* out_id, int K) {
  int qi=blockIdx.x, tid=threadIdx.x;
  int sc=sup_cnt[qi];
  __shared__ int histo[HBINS]; __shared__ float emin,emax,binw; __shared__ float red[THREADS];
  float lmn=INF,lmx=-INF;
  for(int i=tid;i<sc;i+=blockDim.x){ float e=sup_ex[(size_t)qi*SUP+i]; lmn=fminf(lmn,e); lmx=fmaxf(lmx,e); }
  red[tid]=lmn; __syncthreads(); for(int s=blockDim.x/2;s>0;s>>=1){ if(tid<s) red[tid]=fminf(red[tid],red[tid+s]); __syncthreads(); } if(tid==0) emin=red[0]; __syncthreads();
  red[tid]=lmx; __syncthreads(); for(int s=blockDim.x/2;s>0;s>>=1){ if(tid<s) red[tid]=fmaxf(red[tid],red[tid+s]); __syncthreads(); } if(tid==0){ emax=red[0]+1e-4f; binw=(emax-emin)/HBINS; } __syncthreads();
  for(int i=tid;i<HBINS;i+=blockDim.x) histo[i]=0; __syncthreads();
  for(int i=tid;i<sc;i+=blockDim.x){ int bin=(int)((sup_ex[(size_t)qi*SUP+i]-emin)/binw); bin=max(0,min(HBINS-1,bin)); atomicAdd(&histo[bin],1); }
  __syncthreads();
  __shared__ float tau_ex; __shared__ int outc;
  if(tid==0){ int acc=0,be=HBINS-1; for(int i=0;i<HBINS;++i){ acc+=histo[i]; if(acc>=K){be=i;break;} } tau_ex=emin+(be+1)*binw; outc=0; }
  __syncthreads();
  for(int i=tid;i<sc;i+=blockDim.x){ if(sup_ex[(size_t)qi*SUP+i]<=tau_ex){ int pos=atomicAdd(&outc,1); if(pos<K) out_id[(size_t)qi*K+pos]=sup_id[(size_t)qi*SUP+i]; } }
}

// compact per-query superset (drop INF padding) into contiguous arrays for sort
__global__ void compact(const float* sup_ex, const int* sup_id, const int* sup_cnt,
                        const int* seg_off, float* ck, int* cv) {
  int qi=blockIdx.x, tid=threadIdx.x; int sc=sup_cnt[qi]; int base=seg_off[qi];
  for(int i=tid;i<sc;i+=blockDim.x){ ck[base+i]=sup_ex[(size_t)qi*SUP+i]; cv[base+i]=sup_id[(size_t)qi*SUP+i]; }
}
__global__ void extractTopK(const int* sorted_id, const int* seg_off, int* out_id, int K) {
  int qi=blockIdx.x, tid=threadIdx.x; int base=seg_off[qi]; int sc=seg_off[qi+1]-base;
  for(int j=tid;j<K;j+=blockDim.x){ out_id[(size_t)qi*K+j] = (j<sc)? sorted_id[base+j] : -1; }
}

template<class T> std::vector<T> load(const std::string&p,size_t n){ FILE*f=fopen(p.c_str(),"rb"); if(!f){fprintf(stderr,"open %s\n",p.c_str());exit(1);} std::vector<T> v(n); if(fread(v.data(),sizeof(T),n,f)!=n){fprintf(stderr,"short %s\n",p.c_str());exit(1);} fclose(f); return v; }

int main(int argc,char**argv){
  std::string dir="/work/index_lk";
  int M4 = argc>1?atoi(argv[1]):20000;          // bound threshold (est-top-M) -> recall ~0.9
  FILE*mf=fopen((dir+"/meta.txt").c_str(),"r"); char k[64]; long val;
  while(fscanf(mf,"%63s %ld",k,&val)==2){ std::string s=k; if(s=="N")N=val;else if(s=="d")d=val;else if(s=="nq")nq=val;else if(s=="nlist")nlist=val;else if(s=="nprobe")nprobe=val;else if(s=="K")K=val; } fclose(mf);
  printf("[lk-strict] N=%d nq=%d nlist=%d nprobe=%d K=%d M4=%d\n",N,nq,nlist,nprobe,K,M4);

  auto h_cent=load<float>(dir+"/centroids.f32",(size_t)nlist*d); auto h_P=load<float>(dir+"/P.f32",(size_t)d*d);
  auto h_code=load<uint32_t>(dir+"/code.u32",(size_t)N*4); auto h_sx=load<float>(dir+"/sqr_x.f32",N);
  auto h_fip=load<float>(dir+"/f_ip.f32",N); auto h_eb=load<float>(dir+"/e_base.f32",N);
  auto h_off=load<int>(dir+"/list_offsets.i32",nlist+1); auto h_lid=load<int>(dir+"/list_ids.i32",N);
  auto h_q=load<float>(dir+"/queries.f32",(size_t)nq*d); auto h_pr=load<int>(dir+"/probes.i32",(size_t)nq*nprobe);
  auto h_raw=load<float>(dir+"/base_raw.f32",(size_t)N*d); auto h_gt=load<int>(dir+"/gt.i32",(size_t)nq*K);

  float *d_cent,*d_P,*d_sx,*d_fip,*d_eb,*d_q,*d_raw,*g_est,*g_lo,*sup_ex,*ck,*ck2; uint32_t*d_code;
  int *d_off,*d_lid,*d_pr,*g_id,*sup_id,*sup_cnt,*out_id,*seg_off,*cv,*cv2;
  auto MF=[&](float**p,const std::vector<float>&h){CK(cudaMalloc(p,h.size()*4));CK(cudaMemcpy(*p,h.data(),h.size()*4,cudaMemcpyHostToDevice));};
  auto MI=[&](int**p,const std::vector<int>&h){CK(cudaMalloc(p,h.size()*4));CK(cudaMemcpy(*p,h.data(),h.size()*4,cudaMemcpyHostToDevice));};
  MF(&d_cent,h_cent);MF(&d_P,h_P);MF(&d_sx,h_sx);MF(&d_fip,h_fip);MF(&d_eb,h_eb);MF(&d_q,h_q);MF(&d_raw,h_raw);
  MI(&d_off,h_off);MI(&d_lid,h_lid);MI(&d_pr,h_pr);
  CK(cudaMalloc(&d_code,h_code.size()*4));CK(cudaMemcpy(d_code,h_code.data(),h_code.size()*4,cudaMemcpyHostToDevice));
  CK(cudaMalloc(&g_est,(size_t)nq*MAXC*4));CK(cudaMalloc(&g_lo,(size_t)nq*MAXC*4));CK(cudaMalloc(&g_id,(size_t)nq*MAXC*4));
  CK(cudaMalloc(&sup_ex,(size_t)nq*SUP*4));CK(cudaMalloc(&sup_id,(size_t)nq*SUP*4));CK(cudaMalloc(&sup_cnt,(size_t)nq*4));
  CK(cudaMalloc(&out_id,(size_t)nq*K*4));
  CK(cudaMalloc(&seg_off,(size_t)(nq+1)*4));
  CK(cudaMalloc(&ck,(size_t)nq*SUP*4));CK(cudaMalloc(&cv,(size_t)nq*SUP*4));CK(cudaMalloc(&ck2,(size_t)nq*SUP*4));CK(cudaMalloc(&cv2,(size_t)nq*SUP*4));

  cudaEvent_t e0,e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  auto tic=[&](){CK(cudaEventRecord(e0));}; auto toc=[&](){ float ms; CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); CK(cudaEventElapsedTime(&ms,e0,e1)); return ms; };

  auto scan=[&](){ scanRerank<<<nq,THREADS>>>(d_q,d_cent,d_P,d_code,d_sx,d_fip,d_eb,d_off,d_lid,d_pr,d_raw,g_est,g_lo,g_id,sup_ex,sup_id,sup_cnt,d,nprobe,M4); };
  auto med=[&](float*t){ std::sort(t,t+3); return t[1]; };

  // ---- common: scan + bound-prune rerank ----
  scan(); CK(cudaDeviceSynchronize());
  float ts[3]; for(int r=0;r<3;++r){ tic(); scan(); ts[r]=toc(); } float t_scan=med(ts);
  std::vector<int> h_cnt(nq); CK(cudaMemcpy(h_cnt.data(),sup_cnt,nq*4,cudaMemcpyDeviceToHost));
  double avg_rr=0; for(int x:h_cnt) avg_rr+=x; avg_rr/=nq;

  // ---- collector A [w BBC] bucket ----
  auto bbc=[&](){ bucketTopK<<<nq,THREADS>>>(sup_ex,sup_id,sup_cnt,out_id,K); };
  bbc(); CK(cudaDeviceSynchronize());
  float tb[3]; for(int r=0;r<3;++r){ tic(); bbc(); tb[r]=toc(); } float t_bbc=med(tb);
  std::vector<int> out_bbc((size_t)nq*K); CK(cudaMemcpy(out_bbc.data(),out_id,out_bbc.size()*4,cudaMemcpyDeviceToHost));

  // ---- collector B [w/o BBC] sort: compact -> cub segmented radix sort -> top-K ----
  // build segment offsets (exclusive prefix sum of counts)
  void* tmp=nullptr; size_t tb_bytes=0;
  cub::DeviceScan::ExclusiveSum(tmp,tb_bytes,sup_cnt,seg_off,nq); CK(cudaMalloc(&tmp,tb_bytes));
  cub::DeviceScan::ExclusiveSum(tmp,tb_bytes,sup_cnt,seg_off,nq);
  int total; CK(cudaMemcpy(&total,seg_off+ (nq-1),4,cudaMemcpyDeviceToHost)); total += h_cnt[nq-1];
  CK(cudaMemcpy(seg_off+nq,&total,4,cudaMemcpyHostToDevice));
  cub::DoubleBuffer<float> dk(ck,ck2); cub::DoubleBuffer<int> dv(cv,cv2);
  void* st=nullptr; size_t st_bytes=0;
  cub::DeviceSegmentedRadixSort::SortPairs(st,st_bytes,dk,dv,total,nq,seg_off,seg_off+1); CK(cudaMalloc(&st,st_bytes));
  auto sortk=[&](){ compact<<<nq,THREADS>>>(sup_ex,sup_id,sup_cnt,seg_off,ck,cv);
    cub::DoubleBuffer<float> a(ck,ck2); cub::DoubleBuffer<int> b(cv,cv2);
    cub::DeviceSegmentedRadixSort::SortPairs(st,st_bytes,a,b,total,nq,seg_off,seg_off+1);
    extractTopK<<<nq,THREADS>>>(b.Current(),seg_off,out_id,K); };
  sortk(); CK(cudaDeviceSynchronize());
  float tso[3]; for(int r=0;r<3;++r){ tic(); sortk(); tso[r]=toc(); } float t_sort=med(tso);
  std::vector<int> out_sort((size_t)nq*K); CK(cudaMemcpy(out_sort.data(),out_id,out_sort.size()*4,cudaMemcpyDeviceToHost));

  auto recall=[&](std::vector<int>&out){ long hit=0; for(int qi=0;qi<nq;++qi){ std::unordered_set<int> g(h_gt.begin()+(size_t)qi*K,h_gt.begin()+(size_t)qi*K+K); for(int j=0;j<K;++j){int id=out[(size_t)qi*K+j]; if(id>=0&&g.count(id))++hit;} } return (double)hit/((double)nq*K); };
  double r_bbc=recall(out_bbc), r_sort=recall(out_sort);

  double common_ms=t_scan;
  printf("\ncommon (scan + bound-prune rerank): %.3f ms total, %.0f reranks/query (%.1f%% of 285262)\n", common_ms, avg_rr, 100.0*avg_rr/285262);
  auto report=[&](const char*name,float t_coll,double rec){ double tot=common_ms+t_coll;
    printf("\n[%s]  collector=%.3f ms\n",name,t_coll);
    printf("  recall@%d      : %.4f\n",K,rec);
    printf("  latency/query  : %.4f ms   (common %.4f + collector %.4f)\n", tot/nq, common_ms/nq, t_coll/nq);
    printf("  QPS (batched)  : %.1f query/s   [total %.1f ms]\n", nq/(tot/1e3), tot); };
  report("system 3: IVF-RaBitQ w/o BBC (sort collector)", t_sort, r_sort);
  report("system 4: IVF-RaBitQ w  BBC (bucket collector)", t_bbc, r_bbc);
  printf("\ncollector speedup (sort -> bucket): %.2fx;  end-to-end: %.2fx\n", t_sort/t_bbc, (common_ms+t_sort)/(common_ms+t_bbc));

  // ---- host wall clock: full BBC pipeline after H2D (scan + bucket collector + D2H results) ----
  CK(cudaDeviceSynchronize());
  auto w0=std::chrono::steady_clock::now();
  tic(); scan();  float e_scan=toc();
  tic(); bbc();   float e_bbcw=toc();
  tic(); CK(cudaMemcpy(out_bbc.data(),out_id,out_bbc.size()*4,cudaMemcpyDeviceToHost)); float e_d2h=toc();
  auto w1=std::chrono::steady_clock::now();
  double wall_ms=std::chrono::duration<double,std::milli>(w1-w0).count();
  printf("\n[wall] BBC full pipeline: %.3f ms wall  (event ms: scan %.3f + bucket %.3f + D2H-out %.3f = %.3f)\n",
         wall_ms, e_scan, e_bbcw, e_d2h, e_scan+e_bbcw+e_d2h);
  return 0;
}
