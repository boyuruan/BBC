// Large-k (top-10000) IVF-RaBitQ on GPU -- ASYNC variant.
//
// Same front-end as the sync prototype (probe scan + RaBitQ 1-bit est +
// est-histogram tau (M4) + bound-prune lo<=tau), but base_raw is NOT in VRAM:
// it lives in pinned host RAM and survivor raw vectors are fetched over PCIe
// on demand:
//   - queries are processed in blocks of QB=64; scan(block i+1) runs on a
//     dedicated scan stream while gather/rerank of block i runs on 4 transfer
//     streams (overlap).
//   - survivors per query are split into chunks of CHUNK=2048 vectors (1 MiB).
//     For each chunk the host gathers the vectors from pinned base_raw into a
//     pinned staging buffer (OpenMP parallel memcpy), then issues one
//     cudaMemcpyAsync H2D followed immediately by an exact-L2 rerank kernel on
//     the same stream. Staging + device chunk buffers are double-buffered per
//     stream; an event per (stream,buffer) guards staging reuse.
//   - exact distances/ids land in the same superset layout as sync, and the
//     final top-K=10000 uses the IDENTICAL bucketTopK collector.
// Reports recall@K vs gt, per-stage event times, end-to-end host wall time,
// total H2D bytes and effective H2D bandwidth.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <chrono>
#include <string>
#include <vector>
#include <algorithm>
#include <unordered_set>
#include <omp.h>
#include <cuda_runtime.h>

#define CK(x) do{ cudaError_t e=(x); if(e!=cudaSuccess){ \
  fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); exit(1);} }while(0)

static const int   HBINS = 4096;
static const int   THREADS = 256;
static const int   MAXC = 400000;   // cap candidates/query (same as sync)
static const int   SUP  = 90000;    // cap rerank-superset/query (same as sync)
static const float INF = 1e30f;
static const int   QB = 64;         // queries per pipeline block
static const int   NS = 4;          // H2D transfer streams
#ifndef CHUNK_VEC
#define CHUNK_VEC 8192        // vectors per H2D chunk (4 MiB at d=128)
#endif
static const int   CHUNK = CHUNK_VEC;

int N, d, nq, nlist, nprobe, K;

// ---- scan + bound-prune; survivors -> ids only (no exact rerank, no base_raw) ----
__global__ void scanPrune(int q0, const float* queries, const float* cent, const float* P,
                          const uint32_t* code, const float* sqr_x, const float* f_ip,
                          const float* e_base, const int* offsets, const int* list_ids,
                          const int* probes,
                          float* g_est, float* g_lo, int* g_id,
                          int* blk_sup_id, int* blk_sup_cnt,
                          int d, int nprobe, int M4) {
  int lqi = blockIdx.x, qi = q0 + lqi, tid = threadIdx.x;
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
      if (pos < MAXC) { g_est[(size_t)lqi*MAXC+pos]=est; g_lo[(size_t)lqi*MAXC+pos]=lo; g_id[(size_t)lqi*MAXC+pos]=id;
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
  for(int i=tid;i<cnt;i+=blockDim.x){ int bin=(int)((g_est[(size_t)lqi*MAXC+i]-emin)/binw); bin=max(0,min(HBINS-1,bin)); atomicAdd(&histo[bin],1); }
  __syncthreads();
  __shared__ float tau; __shared__ int rcnt;
  if(tid==0){ int acc=0,bb=HBINS-1; for(int i=0;i<HBINS;++i){ acc+=histo[i]; if(acc>=M4){bb=i;break;} } tau=emin+(bb+1)*binw; rcnt=0; }
  __syncthreads();

  // bound-prune: lo <= tau -> emit survivor id only (exact rerank happens later)
  for(int i=tid;i<cnt;i+=blockDim.x){
    if(g_lo[(size_t)lqi*MAXC+i] > tau) continue;
    int pos=atomicAdd(&rcnt,1);
    if(pos<SUP) blk_sup_id[(size_t)lqi*SUP+pos]=g_id[(size_t)lqi*MAXC+i];
  }
  __syncthreads();
  if(tid==0) blk_sup_cnt[lqi]=min(rcnt,SUP);
}

// ---- exact L2 for one streamed chunk; thread-per-vector, same accumulation
//      order as the sync prototype's serial loop -> identical distances ----
__global__ void rerankChunk(const float* buf, const int* ids, int n, const float* q,
                            float* sup_ex, int* sup_id, int d) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= n) return;
  const float* v = buf + (size_t)j * d;
  float ex = 0.f; for (int k = 0; k < d; ++k) { float df = q[k] - v[k]; ex += df * df; }
  sup_ex[j] = ex; sup_id[j] = ids[j];
}

// ---- [w BBC] bucket collector: identical to the sync prototype ----
__global__ void bucketTopK(const float* sup_ex, const int* sup_id, const int* sup_cnt,
                           int* out_id, int K, int SUP_) {
  int qi=blockIdx.x, tid=threadIdx.x;
  int sc=sup_cnt[qi];
  __shared__ int histo[HBINS]; __shared__ float emin,emax,binw; __shared__ float red[THREADS];
  float lmn=INF,lmx=-INF;
  for(int i=tid;i<sc;i+=blockDim.x){ float e=sup_ex[(size_t)qi*SUP_+i]; lmn=fminf(lmn,e); lmx=fmaxf(lmx,e); }
  red[tid]=lmn; __syncthreads(); for(int s=blockDim.x/2;s>0;s>>=1){ if(tid<s) red[tid]=fminf(red[tid],red[tid+s]); __syncthreads(); } if(tid==0) emin=red[0]; __syncthreads();
  red[tid]=lmx; __syncthreads(); for(int s=blockDim.x/2;s>0;s>>=1){ if(tid<s) red[tid]=fmaxf(red[tid],red[tid+s]); __syncthreads(); } if(tid==0){ emax=red[0]+1e-4f; binw=(emax-emin)/HBINS; } __syncthreads();
  for(int i=tid;i<HBINS;i+=blockDim.x) histo[i]=0; __syncthreads();
  for(int i=tid;i<sc;i+=blockDim.x){ int bin=(int)((sup_ex[(size_t)qi*SUP_+i]-emin)/binw); bin=max(0,min(HBINS-1,bin)); atomicAdd(&histo[bin],1); }
  __syncthreads();
  __shared__ float tau_ex; __shared__ int outc;
  if(tid==0){ int acc=0,be=HBINS-1; for(int i=0;i<HBINS;++i){ acc+=histo[i]; if(acc>=K){be=i;break;} } tau_ex=emin+(be+1)*binw; outc=0; }
  __syncthreads();
  for(int i=tid;i<sc;i+=blockDim.x){ if(sup_ex[(size_t)qi*SUP_+i]<=tau_ex){ int pos=atomicAdd(&outc,1); if(pos<K) out_id[(size_t)qi*K+pos]=sup_id[(size_t)qi*SUP_+i]; } }
}

template<class T> std::vector<T> load(const std::string&p,size_t n){ FILE*f=fopen(p.c_str(),"rb"); if(!f){fprintf(stderr,"open %s\n",p.c_str());exit(1);} std::vector<T> v(n); if(fread(v.data(),sizeof(T),n,f)!=n){fprintf(stderr,"short %s\n",p.c_str());exit(1);} fclose(f); return v; }

// fixed-width vector copy: compile-time bound -> inlined SIMD, much faster than
// per-vector libc memcpy calls with a runtime size inside the gather loop
static inline void copy_vec128(float* dst, const float* src){
  #pragma GCC ivdep
  for(int k=0;k<128;++k) dst[k]=src[k];
}

int main(int argc,char**argv){
  std::string dir="/work/index_lk";
  int M4 = argc>1?atoi(argv[1]):20000;          // bound threshold (est-top-M), same as sync
  FILE*mf=fopen((dir+"/meta.txt").c_str(),"r"); char k[64]; long val;
  while(fscanf(mf,"%63s %ld",k,&val)==2){ std::string s=k; if(s=="N")N=val;else if(s=="d")d=val;else if(s=="nq")nq=val;else if(s=="nlist")nlist=val;else if(s=="nprobe")nprobe=val;else if(s=="K")K=val; } fclose(mf);
  printf("[lk-async] N=%d nq=%d nlist=%d nprobe=%d K=%d M4=%d QB=%d NS=%d CHUNK=%d\n",N,nq,nlist,nprobe,K,M4,QB,NS,CHUNK);
  omp_set_num_threads(std::min(8, omp_get_max_threads()));   // gather workers; 8 saturates DRAM

  auto h_cent=load<float>(dir+"/centroids.f32",(size_t)nlist*d); auto h_P=load<float>(dir+"/P.f32",(size_t)d*d);
  auto h_code=load<uint32_t>(dir+"/code.u32",(size_t)N*4); auto h_sx=load<float>(dir+"/sqr_x.f32",N);
  auto h_fip=load<float>(dir+"/f_ip.f32",N); auto h_eb=load<float>(dir+"/e_base.f32",N);
  auto h_off=load<int>(dir+"/list_offsets.i32",nlist+1); auto h_lid=load<int>(dir+"/list_ids.i32",N);
  auto h_q=load<float>(dir+"/queries.f32",(size_t)nq*d); auto h_pr=load<int>(dir+"/probes.i32",(size_t)nq*nprobe);
  auto h_gt=load<int>(dir+"/gt.i32",(size_t)nq*K);

  // base_raw: pinned host memory, never uploaded wholesale
  float* h_raw=nullptr;
  CK(cudaHostAlloc((void**)&h_raw,(size_t)N*d*4,cudaHostAllocDefault));
  { FILE*f=fopen((dir+"/base_raw.f32").c_str(),"rb"); if(!f){fprintf(stderr,"open base_raw\n");return 1;}
    if(fread(h_raw,4,(size_t)N*d,f)!=(size_t)N*d){fprintf(stderr,"short base_raw\n");return 1;} fclose(f); }

  float *d_cent,*d_P,*d_sx,*d_fip,*d_eb,*d_q,*sup_ex; uint32_t*d_code;
  int *d_off,*d_lid,*d_pr,*sup_id,*sup_cnt,*out_id;
  auto MF=[&](float**p,const std::vector<float>&h){CK(cudaMalloc(p,h.size()*4));CK(cudaMemcpy(*p,h.data(),h.size()*4,cudaMemcpyHostToDevice));};
  auto MI=[&](int**p,const std::vector<int>&h){CK(cudaMalloc(p,h.size()*4));CK(cudaMemcpy(*p,h.data(),h.size()*4,cudaMemcpyHostToDevice));};
  MF(&d_cent,h_cent);MF(&d_P,h_P);MF(&d_sx,h_sx);MF(&d_fip,h_fip);MF(&d_eb,h_eb);MF(&d_q,h_q);
  MI(&d_off,h_off);MI(&d_lid,h_lid);MI(&d_pr,h_pr);
  CK(cudaMalloc(&d_code,h_code.size()*4));CK(cudaMemcpy(d_code,h_code.data(),h_code.size()*4,cudaMemcpyHostToDevice));
  CK(cudaMalloc(&sup_ex,(size_t)nq*SUP*4));CK(cudaMalloc(&sup_id,(size_t)nq*SUP*4));
  CK(cudaMalloc(&sup_cnt,(size_t)nq*4));CK(cudaMalloc(&out_id,(size_t)nq*K*4));

  // double-buffered per-block scan slots (two blocks in flight at most)
  float *g_est[2],*g_lo[2]; int *g_id[2],*blk_sup_id[2],*blk_sup_cnt[2];
  for(int s=0;s<2;++s){
    CK(cudaMalloc(&g_est[s],(size_t)QB*MAXC*4));CK(cudaMalloc(&g_lo[s],(size_t)QB*MAXC*4));CK(cudaMalloc(&g_id[s],(size_t)QB*MAXC*4));
    CK(cudaMalloc(&blk_sup_id[s],(size_t)QB*SUP*4));CK(cudaMalloc(&blk_sup_cnt[s],(size_t)QB*4));
  }
  // per-(stream,buffer) device chunk buffers: vectors followed by ids
  float* d_chunk[NS][2];
  for(int s=0;s<NS;++s) for(int b=0;b<2;++b) CK(cudaMalloc(&d_chunk[s][b],(size_t)CHUNK*(d+1)*4));

  // pinned staging + per-block survivor id buffers
  float* h_stg[NS][2];
  for(int s=0;s<NS;++s) for(int b=0;b<2;++b) CK(cudaHostAlloc((void**)&h_stg[s][b],(size_t)CHUNK*(d+1)*4,cudaHostAllocDefault));
  int* h_ids=nullptr; CK(cudaHostAlloc((void**)&h_ids,(size_t)QB*SUP*4,cudaHostAllocDefault));
  int* h_cnt=nullptr; CK(cudaHostAlloc((void**)&h_cnt,(size_t)QB*4,cudaHostAllocDefault));

  cudaStream_t scanS,d2hS,xfer[NS];
  CK(cudaStreamCreate(&scanS)); CK(cudaStreamCreate(&d2hS));
  for(int s=0;s<NS;++s) CK(cudaStreamCreate(&xfer[s]));

  const int nblk=(nq+QB-1)/QB;
  std::vector<cudaEvent_t> evSB(nblk),evS(nblk);
  for(int b=0;b<nblk;++b){ CK(cudaEventCreate(&evSB[b])); CK(cudaEventCreate(&evS[b])); }
  cudaEvent_t evXferStart[NS],evXferEnd[NS],evStage[NS][2];
  bool started[NS]={}, used[NS][2]={};
  for(int s=0;s<NS;++s){ CK(cudaEventCreate(&evXferStart[s])); CK(cudaEventCreate(&evXferEnd[s]));
    for(int b=0;b<2;++b) CK(cudaEventCreate(&evStage[s][b])); }

  auto launch_scan=[&](int blk){
    int slot=blk&1, q0=blk*QB, qb=std::min(QB,nq-q0);
    CK(cudaEventRecord(evSB[blk],scanS));
    scanPrune<<<qb,THREADS,0,scanS>>>(q0,d_q,d_cent,d_P,d_code,d_sx,d_fip,d_eb,d_off,d_lid,d_pr,
        g_est[slot],g_lo[slot],g_id[slot],blk_sup_id[slot],blk_sup_cnt[slot],d,nprobe,M4);
    CK(cudaEventRecord(evS[blk],scanS));
  };

  std::vector<int> h_all_cnt(nq,0);
  double t_d2h_ms=0; long gc=0; long long h2d_bytes=0;
  double t_wait_ms=0, t_fill_ms=0, t_api_ms=0;   // instrumentation: where host time goes

  auto wall0=std::chrono::steady_clock::now();
  launch_scan(0);
  for(int blk=0;blk<nblk;++blk){
    int slot=blk&1, q0=blk*QB, qb=std::min(QB,nq-q0);
    if(blk+1<nblk) launch_scan(blk+1);          // overlaps with gather/rerank below
    CK(cudaEventSynchronize(evS[blk]));
    auto t0=std::chrono::steady_clock::now();
    CK(cudaMemcpyAsync(h_cnt,blk_sup_cnt[slot],(size_t)qb*4,cudaMemcpyDeviceToHost,d2hS));
    CK(cudaMemcpyAsync(h_ids,blk_sup_id[slot],(size_t)qb*SUP*4,cudaMemcpyDeviceToHost,d2hS));
    CK(cudaStreamSynchronize(d2hS));
    t_d2h_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count();
    for(int l=0;l<qb;++l) h_all_cnt[q0+l]=h_cnt[l];

    for(int l=0;l<qb;++l){
      int qi=q0+l, cnt=h_cnt[l];
      for(int base=0;base<cnt;base+=CHUNK){
        int n=std::min(CHUNK,cnt-base);
        int s=(int)(gc%NS), b=(int)((gc/NS)%2); ++gc;
        auto w0=std::chrono::steady_clock::now();
        if(used[s][b]) CK(cudaEventSynchronize(evStage[s][b]));   // staging reuse guard
        auto w1=std::chrono::steady_clock::now();
        float* stg=h_stg[s][b];
        const int* ids=h_ids+(size_t)l*SUP+base;
        #pragma omp parallel for schedule(static)
        for(int j=0;j<n;++j){
          if(d==128) copy_vec128(stg+(size_t)j*d, h_raw+(size_t)ids[j]*d);
          else memcpy(stg+(size_t)j*d, h_raw+(size_t)ids[j]*d, (size_t)d*4);
        }
        memcpy(stg+(size_t)n*d, ids, (size_t)n*4);                // ids tail right after vectors
        auto w2=std::chrono::steady_clock::now();
        if(!started[s]){ CK(cudaEventRecord(evXferStart[s],xfer[s])); started[s]=true; }
        size_t bytes=(size_t)n*(d+1)*4;
        CK(cudaMemcpyAsync(d_chunk[s][b],stg,bytes,cudaMemcpyHostToDevice,xfer[s]));
        h2d_bytes+=(long long)bytes;
        CK(cudaEventRecord(evStage[s][b],xfer[s])); used[s][b]=true;
        int blocks=(n+THREADS-1)/THREADS;
        rerankChunk<<<blocks,THREADS,0,xfer[s]>>>(d_chunk[s][b],(const int*)(d_chunk[s][b]+(size_t)n*d),n,
                                                  d_q+(size_t)qi*d,sup_ex+(size_t)qi*SUP+base,sup_id+(size_t)qi*SUP+base,d);
        auto w3=std::chrono::steady_clock::now();
        t_wait_ms+=std::chrono::duration<double,std::milli>(w1-w0).count();
        t_fill_ms+=std::chrono::duration<double,std::milli>(w2-w1).count();
        t_api_ms +=std::chrono::duration<double,std::milli>(w3-w2).count();
      }
    }
  }
  for(int s=0;s<NS;++s) CK(cudaEventRecord(evXferEnd[s],xfer[s]));
  CK(cudaMemcpyAsync(sup_cnt,h_all_cnt.data(),(size_t)nq*4,cudaMemcpyHostToDevice,d2hS));
  CK(cudaDeviceSynchronize());
  auto wall1=std::chrono::steady_clock::now();

  // ---- collector: identical bucketTopK ----
  cudaEvent_t e0,e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  CK(cudaEventRecord(e0));
  bucketTopK<<<nq,THREADS>>>(sup_ex,sup_id,sup_cnt,out_id,K,SUP);
  CK(cudaEventRecord(e1));
  std::vector<int> out((size_t)nq*K);
  CK(cudaMemcpy(out.data(),out_id,out.size()*4,cudaMemcpyDeviceToHost));
  auto wall2=std::chrono::steady_clock::now();
  float t_coll; CK(cudaEventSynchronize(e1)); CK(cudaEventElapsedTime(&t_coll,e0,e1));

  long hit=0;
  for(int qi=0;qi<nq;++qi){ std::unordered_set<int> g(h_gt.begin()+(size_t)qi*K,h_gt.begin()+(size_t)qi*K+K);
    for(int j=0;j<K;++j){int id=out[(size_t)qi*K+j]; if(id>=0&&g.count(id))++hit;} }
  double rec=(double)hit/((double)nq*K);

  double scan_ms=0; for(int b=0;b<nblk;++b){ float ms; CK(cudaEventElapsedTime(&ms,evSB[b],evS[b])); scan_ms+=ms; }
  double span_ms=0; for(int s=0;s<NS;++s){ if(!started[s])continue; float ms; CK(cudaEventElapsedTime(&ms,evXferStart[s],evXferEnd[s])); span_ms=std::max(span_ms,(double)ms); }
  double avg_rr=0; for(int x:h_all_cnt) avg_rr+=x; avg_rr/=nq;
  double wall_gather=std::chrono::duration<double,std::milli>(wall1-wall0).count();
  double wall_total =std::chrono::duration<double,std::milli>(wall2-wall0).count();
  double bw=h2d_bytes/(span_ms/1e3)/1e9;

  printf("\nsurvivors/query: %.0f (cap %d), chunks total: %ld\n",avg_rr,SUP,gc);
  printf("recall@%d      : %.4f\n",K,rec);
  printf("stage scan     : %.3f ms (sum of %d per-block events)\n",scan_ms,nblk);
  printf("stage D2H ids  : %.3f ms (host-measured, overlapped)\n",t_d2h_ms);
  printf("host chunk loop: wait %.1f ms, fill %.1f ms, api %.1f ms\n",t_wait_ms,t_fill_ms,t_api_ms);
  printf("stage H2D+rerank span: %.3f ms (max over %d streams)\n",span_ms,NS);
  printf("H2D bytes      : %.2f GB -> effective bandwidth %.2f GB/s\n",h2d_bytes/1e9,bw);
  printf("stage collector: %.3f ms (event)\n",t_coll);
  printf("wall scan+gather+rerank: %.3f ms\n",wall_gather);
  printf("wall total (incl. collector + D2H out): %.3f ms\n",wall_total);
  printf("latency/query  : %.4f ms   QPS (batched): %.1f query/s\n",wall_total/nq,nq/(wall_total/1e3));
  return 0;
}
