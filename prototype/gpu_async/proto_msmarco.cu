// MS MARCO 10M out-of-core GPU prototype: IVF-RaBitQ large-K (top-100K / top-1M).
//
// Index/codes resident in VRAM; raw vectors (41GB) stay ON DISK and are fetched
// per survivor chunk. Two IO modes in one binary, sharing the SAME scan /
// bound-prune / rerank / bucketTopK code and the same rerank set:
//   --sync  : blocking pread(O_DIRECT) per chunk -> H2D -> rerank -> next chunk,
//             strictly serial (no QD, no overlap). GPU-sync-style baseline.
//   default : async pipeline: libaio (O_DIRECT, --qd window) reads survivor
//             vectors into a pool of pinned staging slots; a full slot is
//             streamed H2D on 4 transfer streams with an exact-L2 rerank kernel
//             right behind it; scan(block i+1) overlaps gather(block i).
//
// Vector = 1024 floats = 4096B -> O_DIRECT alignment is trivial (offset id*4096,
// len 4096, 4096-aligned staging via posix_memalign + cudaHostRegister).
//
// Usage: proto_msmarco <idx_dir> <raw_path> <K> <M4> <nq> [--sync] [--buffered] [--qd N]
//   K = 100000 | 1000000 (gt file auto-selected); nq <= 1677 (first nq queries).

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <cerrno>
#include <chrono>
#include <string>
#include <vector>
#include <algorithm>
#include <unordered_set>
#include <fcntl.h>
#include <unistd.h>
#include <sys/syscall.h>
#include <sys/stat.h>
#include <linux/aio_abi.h>
#include <cuda_runtime.h>

#define CK(x) do{ cudaError_t e=(x); if(e!=cudaSuccess){ \
  fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); exit(1);} }while(0)

static const int   HBINS = 4096;
static const int   THREADS = 256;
static const int   WORDS = 32;        // 1024-bit RaBitQ code
static const float INF = 1e30f;
static const int   QB = 4;            // queries per pipeline block
static const int   SPLITS = 32;       // probe-splits per query in scanEst
static const int   MAXC = 12000000;   // cap candidates/query (~6.1M expected)
static const int   SUP = 4000000;     // cap rerank-superset/query (2-3M expected)
static const int   NS = 4;            // H2D transfer streams
static const int   NBUF = 8;          // staging slots (pinned + device)
static const int   CHUNK = 1024;      // vectors per chunk (4 MiB at d=1024)

int N, d, nq_total, nlist, nprobe;

// ---------------- kernels ----------------

__device__ __forceinline__ unsigned fflip(float f){ unsigned x=__float_as_uint(f); return (x&0x80000000u)? ~x : (x|0x80000000u); }
__device__ __forceinline__ float funflip(unsigned x){ unsigned b=(x&0x80000000u)? (x^0x80000000u) : ~x; return __uint_as_float(b); }

// per-(query,probe-split) candidate counts -> deterministic layout bases
__global__ void partTotals(int q0, const int* offsets, const int* probes,
                           int* g_totals, int nprobe) {
  int lqi = blockIdx.x / SPLITS, part = blockIdx.x % SPLITS;
  int qi = q0 + lqi, tid = threadIdx.x;
  __shared__ int sh;
  if (tid == 0) sh = 0;
  __syncthreads();
  int PPB = (nprobe + SPLITS - 1) / SPLITS;
  int p0 = part * PPB, p1 = min(nprobe, p0 + PPB);
  for (int p = p0 + tid; p < p1; p += blockDim.x) {
    int c = probes[qi * nprobe + p]; if (c < 0) continue;
    atomicAdd(&sh, offsets[c + 1] - offsets[c]);
  }
  __syncthreads();
  if (tid == 0) g_totals[lqi * SPLITS + part] = sh;
}

// probe-split scan: grid = QB*SPLITS blocks. Candidate positions are
// DETERMINISTIC: fixed base per split (prefix over partTotals) + list offset,
// so both IO modes rerank bit-identical supersets.
__global__ void scanEst(int q0, const float* queries, const float* cent, const float* P,
                        const uint32_t* code, const float* sqr_x, const float* f_ip,
                        const float* e_base, const int* offsets, const int* list_ids,
                        const int* probes, const int* g_totals,
                        float* g_est, float* g_lo, int* g_id,
                        int* g_cnt, unsigned* g_fmin, unsigned* g_fmax,
                        int d, int nprobe) {
  int lqi = blockIdx.x / SPLITS, part = blockIdx.x % SPLITS;
  int qi = q0 + lqi, tid = threadIdx.x;
  const float* q = queries + (size_t)qi * d;
  __shared__ float qr[1024], Qt[1024];
  __shared__ float sumQt;
  __shared__ float red[THREADS];
  int PPB = (nprobe + SPLITS - 1) / SPLITS;
  int p0 = part * PPB, p1 = min(nprobe, p0 + PPB);
  int base0 = 0, grand = 0;
  for (int w = 0; w < SPLITS; ++w) { int t = g_totals[lqi * SPLITS + w]; if (w < part) base0 += t; grand += t; }
  if (part == 0 && tid == 0) g_cnt[lqi] = grand;

  float lmin = INF, lmax = -INF;
  int list_off = 0;
  for (int p = p0; p < p1; ++p) {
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
      int id = list_ids[m]; const uint32_t* cw = code + (size_t)id * WORDS;
      float partial = 0.f;
      #pragma unroll 4
      for (int w = 0; w < WORDS; ++w) { uint32_t bits = cw[w]; int base = w * 32;
        while (bits) { int j = __ffs(bits) - 1; partial += Qt[base + j]; bits &= bits - 1; } }
      float ip = 2.f * partial - sumQt;
      float est = sqr_y + sqr_x[id] - 2.f * f_ip[id] * ip;
      float lo = est - e_base[id] * sqrtf(sqr_y);
      int pos = base0 + list_off + (m - b);
      if (pos < MAXC) { g_est[(size_t)lqi*MAXC+pos]=est; g_lo[(size_t)lqi*MAXC+pos]=lo; g_id[(size_t)lqi*MAXC+pos]=id;
        lmin=fminf(lmin,est); lmax=fmaxf(lmax,est); }
    }
    list_off += e - b;
    __syncthreads();
  }
  red[tid]=lmin; __syncthreads();
  for(int s=blockDim.x/2;s>0;s>>=1){ if(tid<s) red[tid]=fminf(red[tid],red[tid+s]); __syncthreads(); }
  if(tid==0) atomicMin(&g_fmin[lqi], fflip(red[0]));
  red[tid]=lmax; __syncthreads();
  for(int s=blockDim.x/2;s>0;s>>=1){ if(tid<s) red[tid]=fmaxf(red[tid],red[tid+s]); __syncthreads(); }
  if(tid==0) atomicMax(&g_fmax[lqi], fflip(red[0]));
}

// per-query: histogram est -> tau (est-top-M4) -> bound-prune lo<=tau.
// Deterministic stream compaction (ballot + prefix by candidate index) so the
// superset order is reproducible run-to-run and across IO modes.
__global__ void tauPrune(const float* g_est, const float* g_lo, const int* g_id,
                         const int* g_cnt, const unsigned* g_fmin, const unsigned* g_fmax,
                         int* blk_sup_id, int* blk_sup_cnt, int* blk_sup_raw, int M4) {
  int lqi = blockIdx.x, tid = threadIdx.x;
  int cnt = min(g_cnt[lqi], MAXC);
  float emin = funflip(g_fmin[lqi]), emax = funflip(g_fmax[lqi]) + 1e-4f;
  float binw = (emax - emin) / HBINS;
  __shared__ int histo[HBINS]; __shared__ float tau;
  __shared__ int tile_base, warp_tot[THREADS / 32];
  for (int i = tid; i < HBINS; i += blockDim.x) histo[i] = 0;
  __syncthreads();
  for (int i = tid; i < cnt; i += blockDim.x) { int bin=(int)((g_est[(size_t)lqi*MAXC+i]-emin)/binw); bin=max(0,min(HBINS-1,bin)); atomicAdd(&histo[bin],1); }
  __syncthreads();
  if (tid == 0) { int acc=0,bb=HBINS-1; for(int i=0;i<HBINS;++i){ acc+=histo[i]; if(acc>=M4){bb=i;break;} } tau=emin+(bb+1)*binw; tile_base=0; }
  __syncthreads();
  for (int t0 = 0; t0 < cnt; t0 += blockDim.x) {
    int i = t0 + tid;
    bool surv = (i < cnt) && (g_lo[(size_t)lqi*MAXC+i] <= tau);
    unsigned mask = __ballot_sync(0xffffffffu, surv);
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) warp_tot[wid] = __popc(mask);
    __syncthreads();
    int warp_off = 0, tile_tot = 0;
    for (int w = 0; w < THREADS / 32; ++w) { if (w < wid) warp_off += warp_tot[w]; tile_tot += warp_tot[w]; }
    if (surv) {
      int pos = tile_base + warp_off + __popc(mask & ((1u << lane) - 1));
      if (pos < SUP) blk_sup_id[(size_t)lqi*SUP+pos] = g_id[(size_t)lqi*MAXC+i];
    }
    __syncthreads();
    if (tid == 0) tile_base += tile_tot;
    __syncthreads();
  }
  if (tid == 0) { blk_sup_cnt[lqi] = min(tile_base, SUP); blk_sup_raw[lqi] = tile_base; }
}

// exact L2 for one chunk; thread-per-vector serial loop (deterministic order)
__global__ void rerankChunk(const float* buf, const int* ids, int n, const float* q,
                            float* sup_ex, int* sup_id, int d) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= n) return;
  const float* v = buf + (size_t)j * d;
  float ex = 0.f; for (int k = 0; k < d; ++k) { float df = q[k] - v[k]; ex += df * df; }
  sup_ex[j] = ex; sup_id[j] = ids[j];
}

// BBC bucket collector (same as 1M prototypes)
__global__ void bucketTopK(const float* sup_ex, const int* sup_id, const int* sup_cnt,
                           int* out_id, int K, int SUP_) {
  int qi=blockIdx.x, tid=threadIdx.x;
  int sc=sup_cnt[qi];
  __shared__ int histo[HBINS]; __shared__ float emin,emax,binw; __shared__ float red[THREADS];
  __shared__ int tile_base, warp_tot[THREADS / 32];
  float lmn=INF,lmx=-INF;
  for(int i=tid;i<sc;i+=blockDim.x){ float e=sup_ex[(size_t)qi*SUP_+i]; lmn=fminf(lmn,e); lmx=fmaxf(lmx,e); }
  red[tid]=lmn; __syncthreads(); for(int s=blockDim.x/2;s>0;s>>=1){ if(tid<s) red[tid]=fminf(red[tid],red[tid+s]); __syncthreads(); } if(tid==0) emin=red[0]; __syncthreads();
  red[tid]=lmx; __syncthreads(); for(int s=blockDim.x/2;s>0;s>>=1){ if(tid<s) red[tid]=fmaxf(red[tid],red[tid+s]); __syncthreads(); } if(tid==0){ emax=red[0]+1e-4f; binw=(emax-emin)/HBINS; } __syncthreads();
  for(int i=tid;i<HBINS;i+=blockDim.x) histo[i]=0; __syncthreads();
  for(int i=tid;i<sc;i+=blockDim.x){ int bin=(int)((sup_ex[(size_t)qi*SUP_+i]-emin)/binw); bin=max(0,min(HBINS-1,bin)); atomicAdd(&histo[bin],1); }
  __syncthreads();
  __shared__ float tau_ex;
  if(tid==0){ int acc=0,be=HBINS-1; for(int i=0;i<HBINS;++i){ acc+=histo[i]; if(acc>=K){be=i;break;} } tau_ex=emin+(be+1)*binw; tile_base=0; }
  __syncthreads();
  // deterministic compaction (index order, cap K) -> reproducible top-K set
  for(int t0=0;t0<sc;t0+=blockDim.x){
    int i=t0+tid;
    bool sel=(i<sc)&&(sup_ex[(size_t)qi*SUP_+i]<=tau_ex);
    unsigned mask=__ballot_sync(0xffffffffu,sel);
    int lane=tid&31, wid=tid>>5;
    if(lane==0) warp_tot[wid]=__popc(mask);
    __syncthreads();
    int warp_off=0, tile_tot=0;
    for(int w=0;w<THREADS/32;++w){ if(w<wid) warp_off+=warp_tot[w]; tile_tot+=warp_tot[w]; }
    if(sel){ int pos=tile_base+warp_off+__popc(mask&((1u<<lane)-1)); if(pos<K) out_id[(size_t)qi*K+pos]=sup_id[(size_t)qi*SUP_+i]; }
    __syncthreads();
    if(tid==0) tile_base+=tile_tot;
    __syncthreads();
  }
}

// ---------------- minimal libaio via raw syscalls (no libaio-dev needed) ----------------
static aio_context_t aio_ctx = 0;
static int io_setup_wrap(unsigned nr, aio_context_t* ctx){ return (int)syscall(SYS_io_setup, nr, ctx); }
static int io_submit_wrap(aio_context_t ctx, long nr, struct iocb** cbs){ return (int)syscall(SYS_io_submit, ctx, nr, cbs); }
static int io_getevents_wrap(aio_context_t ctx, long min_nr, long max_nr, struct io_event* evs, struct timespec* ts){
  int r; do { r = (int)syscall(SYS_io_getevents, ctx, min_nr, max_nr, evs, ts); } while (r < 0 && errno == EINTR); return r; }

template<class T> std::vector<T> load(const std::string&p,size_t n){ FILE*f=fopen(p.c_str(),"rb"); if(!f){fprintf(stderr,"open %s\n",p.c_str());exit(1);} std::vector<T> v(n); if(fread(v.data(),sizeof(T),n,f)!=n){fprintf(stderr,"short %s\n",p.c_str());exit(1);} fclose(f); return v; }

struct Chunk { int lqi, base, n; };

struct Slot {
  float* stg;            // pinned, 4096-aligned: CHUNK*4096B vectors + ids tail
  float* dbuf;           // device chunk buffer
  iocb* cbs; iocb** cbp; // CHUNK iocbs
  cudaEvent_t evH2D;
  int state;             // 0=free 1=reading 2=ready 3=awaiting-h2d
  int nio, submitted, pending;
  Chunk ch;
};

int main(int argc, char** argv) {
  if (argc < 6) { fprintf(stderr,"usage: %s <idx_dir> <raw_path> <K> <M4> <nq> [--sync] [--buffered] [--qd N]\n", argv[0]); return 1; }
  std::string dir = argv[1], rawp = argv[2];
  int K = atoi(argv[3]), M4 = atoi(argv[4]), nq = atoi(argv[5]);
  bool sync_mode = false, buffered = false; int QD = 64;
  for (int i = 6; i < argc; ++i) { std::string a=argv[i];
    if (a=="--sync") sync_mode=true; else if (a=="--buffered") buffered=true;
    else if (a=="--qd" && i+1<argc) QD=atoi(argv[++i]); }

  FILE* mf = fopen((dir+"/meta.txt").c_str(), "r"); char kk[64]; long val;
  while (fscanf(mf,"%63s %ld",kk,&val)==2){ std::string s=kk; if(s=="N")N=val;else if(s=="d")d=val;else if(s=="nq")nq_total=val;else if(s=="nlist")nlist=val;else if(s=="nprobe")nprobe=val; } fclose(mf);
  if (nq > nq_total) nq = nq_total;
  std::string gtf = (K==100000)? "gt100k_1677.i32" : (K==1000000)? "gt1m_1677.i32" : "";
  if (gtf.empty()) { fprintf(stderr,"K must be 100000 or 1000000\n"); return 1; }
  printf("[msmarco] mode=%s io=%s K=%d M4=%d nq=%d QB=%d SPLITS=%d MAXC=%d SUP=%d CHUNK=%d qd=%d N=%d d=%d nlist=%d nprobe=%d\n",
         sync_mode?"sync":"async", buffered?"buffered":"O_DIRECT", K, M4, nq, QB, SPLITS, MAXC, SUP, CHUNK, QD, N, d, nlist, nprobe);

  auto h_cent=load<float>(dir+"/centroids.f32",(size_t)nlist*d); auto h_P=load<float>(dir+"/P.f32",(size_t)d*d);
  auto h_code=load<uint32_t>(dir+"/rbq_code.u32",(size_t)N*WORDS); auto h_sx=load<float>(dir+"/sqr_x.f32",N);
  auto h_fip=load<float>(dir+"/f_ip.f32",N); auto h_eb=load<float>(dir+"/e_base.f32",N);
  auto h_off=load<int>(dir+"/list_offsets.i32",nlist+1); auto h_lid=load<int>(dir+"/list_ids.i32",N);
  auto h_q=load<float>(dir+"/queries.f32",(size_t)nq_total*d); auto h_pr=load<int>(dir+"/probes.i32",(size_t)nq_total*nprobe);
  auto h_gt=load<int>(dir+"/"+gtf,(size_t)nq*K);

  int fd = open(rawp.c_str(), O_RDONLY | (buffered?0:O_DIRECT));
  if (fd < 0) { fprintf(stderr,"open raw %s: %s\n", rawp.c_str(), strerror(errno)); return 1; }

  float *d_cent,*d_P,*d_sx,*d_fip,*d_eb,*d_q; uint32_t* d_code; int *d_off,*d_lid,*d_pr;
  auto MF=[&](float**p,const std::vector<float>&h){CK(cudaMalloc(p,h.size()*4));CK(cudaMemcpy(*p,h.data(),h.size()*4,cudaMemcpyHostToDevice));};
  auto MI=[&](int**p,const std::vector<int>&h){CK(cudaMalloc(p,h.size()*4));CK(cudaMemcpy(*p,h.data(),h.size()*4,cudaMemcpyHostToDevice));};
  MF(&d_cent,h_cent);MF(&d_P,h_P);MF(&d_sx,h_sx);MF(&d_fip,h_fip);MF(&d_eb,h_eb);MF(&d_q,h_q);
  MI(&d_off,h_off);MI(&d_lid,h_lid);MI(&d_pr,h_pr);
  CK(cudaMalloc(&d_code,h_code.size()*4));CK(cudaMemcpy(d_code,h_code.data(),h_code.size()*4,cudaMemcpyHostToDevice));

  // double-buffered scan slots and superset slots
  float *g_est[2],*g_lo[2]; int *g_id[2],*g_cnt[2],*g_totals[2]; unsigned *g_fmin[2],*g_fmax[2];
  int *blk_sup_id[2],*blk_sup_cnt[2],*blk_sup_raw[2];
  float *sup_ex[2]; int *sup_id[2];
  for (int s=0;s<2;++s){
    CK(cudaMalloc(&g_est[s],(size_t)QB*MAXC*4));CK(cudaMalloc(&g_lo[s],(size_t)QB*MAXC*4));CK(cudaMalloc(&g_id[s],(size_t)QB*MAXC*4));
    CK(cudaMalloc(&g_cnt[s],QB*4));CK(cudaMalloc(&g_totals[s],(size_t)QB*SPLITS*4));CK(cudaMalloc(&g_fmin[s],QB*4));CK(cudaMalloc(&g_fmax[s],QB*4));
    CK(cudaMalloc(&blk_sup_id[s],(size_t)QB*SUP*4));CK(cudaMalloc(&blk_sup_cnt[s],QB*4));CK(cudaMalloc(&blk_sup_raw[s],QB*4));
    CK(cudaMalloc(&sup_ex[s],(size_t)QB*SUP*4));CK(cudaMalloc(&sup_id[s],(size_t)QB*SUP*4));
  }
  int *sup_cnt_d,*out_id; CK(cudaMalloc(&sup_cnt_d,QB*4)); CK(cudaMalloc(&out_id,(size_t)QB*K*4));

  Slot slots[NBUF];
  for (int s=0;s<NBUF;++s){
    void* p=nullptr; if (posix_memalign(&p,4096,(size_t)CHUNK*(d*4+4))){ fprintf(stderr,"memalign\n"); return 1; }
    CK(cudaHostRegister(p,(size_t)CHUNK*(d*4+4),cudaHostRegisterDefault));
    slots[s].stg=(float*)p; CK(cudaMalloc(&slots[s].dbuf,(size_t)CHUNK*(d*4+4)));
    slots[s].cbs=(iocb*)calloc(CHUNK,sizeof(iocb)); slots[s].cbp=(iocb**)malloc(CHUNK*sizeof(iocb*));
    CK(cudaEventCreate(&slots[s].evH2D)); slots[s].state=0;
  }
  int *h_ids[2],*h_cnt[2],*h_rawc[2],*h_cand[2];
  for (int s=0;s<2;++s){ CK(cudaHostAlloc((void**)&h_ids[s],(size_t)QB*SUP*4,cudaHostAllocDefault));
    CK(cudaHostAlloc((void**)&h_cnt[s],QB*4,cudaHostAllocDefault)); CK(cudaHostAlloc((void**)&h_rawc[s],QB*4,cudaHostAllocDefault));
    CK(cudaHostAlloc((void**)&h_cand[s],QB*4,cudaHostAllocDefault)); }

  cudaStream_t scanS,d2hS,collS,xfer[NS];
  CK(cudaStreamCreate(&scanS));CK(cudaStreamCreate(&d2hS));CK(cudaStreamCreate(&collS));
  for(int s=0;s<NS;++s) CK(cudaStreamCreate(&xfer[s]));

  const int nblk=(nq+QB-1)/QB;
  std::vector<cudaEvent_t> evSB(nblk),evSE(nblk),evCB(nblk),evCE(nblk);
  for(int b=0;b<nblk;++b){ CK(cudaEventCreate(&evSB[b]));CK(cudaEventCreate(&evSE[b]));CK(cudaEventCreate(&evCB[b]));CK(cudaEventCreate(&evCE[b])); }
  cudaEvent_t evXferStart[NS],evXferEnd[NS],evBlkDone[NS];
  bool started[NS]={};
  for(int s=0;s<NS;++s){ CK(cudaEventCreate(&evXferStart[s]));CK(cudaEventCreate(&evXferEnd[s]));CK(cudaEventCreate(&evBlkDone[s])); }

  auto launch_scan=[&](int blk,cudaStream_t st){
    int slot=blk&1, q0=blk*QB, qb=std::min(QB,nq-q0);
    CK(cudaMemsetAsync(g_fmin[slot],0xFF,QB*4,st));CK(cudaMemsetAsync(g_fmax[slot],0,QB*4,st));
    CK(cudaEventRecord(evSB[blk],st));
    partTotals<<<qb*SPLITS,THREADS,0,st>>>(q0,d_off,d_pr,g_totals[slot],nprobe);
    scanEst<<<qb*SPLITS,THREADS,0,st>>>(q0,d_q,d_cent,d_P,d_code,d_sx,d_fip,d_eb,d_off,d_lid,d_pr,g_totals[slot],
        g_est[slot],g_lo[slot],g_id[slot],g_cnt[slot],g_fmin[slot],g_fmax[slot],d,nprobe);
    tauPrune<<<qb,THREADS,0,st>>>(g_est[slot],g_lo[slot],g_id[slot],g_cnt[slot],g_fmin[slot],g_fmax[slot],
        blk_sup_id[slot],blk_sup_cnt[slot],blk_sup_raw[slot],M4);
    CK(cudaEventRecord(evSE[blk],st));
  };

  std::vector<int> out((size_t)nq*K);
  double t_ids_ms=0, t_disk_ms=0, t_h2d_ms=0, t_rerank_ms=0, t_coll_sync=0;
  long long disk_bytes=0, h2d_bytes=0;
  long chunks_total=0, io_errors=0;
  int trunc_cand=0, trunc_sup=0; double sum_rr=0;
  auto wall0=std::chrono::steady_clock::now();

  if (sync_mode) {
    // ---------------- GPU-sync mode: serial per chunk, no overlap ----------------
    for (int blk=0;blk<nblk;++blk){
      int slot=blk&1, q0=blk*QB, qb=std::min(QB,nq-q0);
      launch_scan(blk,0); CK(cudaDeviceSynchronize());
      auto t0=std::chrono::steady_clock::now();
      CK(cudaMemcpy(h_cnt[slot],blk_sup_cnt[slot],qb*4,cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(h_rawc[slot],blk_sup_raw[slot],qb*4,cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(h_cand[slot],g_cnt[slot],qb*4,cudaMemcpyDeviceToHost));
      for(int l=0;l<qb;++l) CK(cudaMemcpy(h_ids[slot]+(size_t)l*SUP,blk_sup_id[slot]+(size_t)l*SUP,(size_t)h_cnt[slot][l]*4,cudaMemcpyDeviceToHost));
      t_ids_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count();
      for(int l=0;l<qb;++l){ sum_rr+=h_cnt[slot][l]; if(h_rawc[slot][l]>=SUP)++trunc_sup; if(h_cand[slot][l]>=MAXC)++trunc_cand; }

      for(int l=0;l<qb;++l){
        int qi=q0+l, cnt=h_cnt[slot][l];
        for(int base=0;base<cnt;base+=CHUNK){
          int n=std::min(CHUNK,cnt-base); ++chunks_total;
          Slot& sl=slots[0];
          const int* ids=h_ids[slot]+(size_t)l*SUP+base;
          t0=std::chrono::steady_clock::now();
          for(int j=0;j<n;++j){ ssize_t r=pread(fd,(char*)sl.stg+(size_t)j*d*4,(size_t)d*4,(off_t)ids[j]*d*4);
            if(r!=(ssize_t)d*4){fprintf(stderr,"pread %s\n",strerror(errno));return 1;} }
          t_disk_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count();
          disk_bytes+=(long long)n*d*4;
          memcpy((char*)sl.stg+(size_t)n*d*4,ids,(size_t)n*4);
          t0=std::chrono::steady_clock::now();
          CK(cudaMemcpy(sl.dbuf,sl.stg,(size_t)n*(d*4+4),cudaMemcpyHostToDevice));
          t_h2d_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count();
          h2d_bytes+=(long long)n*(d*4+4);
          t0=std::chrono::steady_clock::now();
          rerankChunk<<<(n+THREADS-1)/THREADS,THREADS>>>(sl.dbuf,(const int*)(sl.dbuf+(size_t)n*d),n,
              d_q+(size_t)qi*d,sup_ex[slot]+(size_t)l*SUP+base,sup_id[slot]+(size_t)l*SUP+base,d);
          CK(cudaDeviceSynchronize());
          t_rerank_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count();
        }
      }
      auto c0=std::chrono::steady_clock::now();
      CK(cudaMemcpy(sup_cnt_d,h_cnt[slot],qb*4,cudaMemcpyHostToDevice));
      CK(cudaMemset(out_id,0xFF,(size_t)qb*K*4));
      bucketTopK<<<qb,THREADS>>>(sup_ex[slot],sup_id[slot],sup_cnt_d,out_id,K,SUP);
      CK(cudaMemcpy(out.data()+(size_t)q0*K,out_id,(size_t)qb*K*4,cudaMemcpyDeviceToHost));
      CK(cudaDeviceSynchronize());
      t_coll_sync+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-c0).count();
    }
  } else {
    // ---------------- async pipeline: libaio -> pinned slots -> 4 streams ----------------
    if (io_setup_wrap(QD*2,&aio_ctx)<0){ fprintf(stderr,"io_setup %s\n",strerror(errno)); return 1; }
    std::vector<io_event> evs(64); timespec ts0{0,0};
    bool disk_span_begun=false; std::chrono::steady_clock::time_point disk_t0,disk_t1;
    int rr=0;

    launch_scan(0,scanS);
    for (int blk=0;blk<nblk;++blk){
      int slot=blk&1, q0=blk*QB, qb=std::min(QB,nq-q0);
      if(blk+1<nblk) launch_scan(blk+1,scanS);
      CK(cudaEventSynchronize(evSE[blk]));
      if(blk>=2) CK(cudaEventSynchronize(evCE[blk-2]));   // sup slot + h_cnt parity free
      auto t0=std::chrono::steady_clock::now();
      CK(cudaMemcpyAsync(h_cnt[slot],blk_sup_cnt[slot],qb*4,cudaMemcpyDeviceToHost,d2hS));
      CK(cudaMemcpyAsync(h_rawc[slot],blk_sup_raw[slot],qb*4,cudaMemcpyDeviceToHost,d2hS));
      CK(cudaMemcpyAsync(h_cand[slot],g_cnt[slot],qb*4,cudaMemcpyDeviceToHost,d2hS));
      CK(cudaStreamSynchronize(d2hS));
      for(int l=0;l<qb;++l) CK(cudaMemcpyAsync(h_ids[slot]+(size_t)l*SUP,blk_sup_id[slot]+(size_t)l*SUP,(size_t)h_cnt[slot][l]*4,cudaMemcpyDeviceToHost,d2hS));
      CK(cudaStreamSynchronize(d2hS));
      t_ids_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count();
      for(int l=0;l<qb;++l){ sum_rr+=h_cnt[slot][l]; if(h_rawc[slot][l]>=SUP)++trunc_sup; if(h_cand[slot][l]>=MAXC)++trunc_cand; }

      std::vector<Chunk> chunks;
      for(int l=0;l<qb;++l){ int cnt=h_cnt[slot][l]; for(int base=0;base<cnt;base+=CHUNK) chunks.push_back({l,base,std::min(CHUNK,cnt-base)}); }
      chunks_total+=chunks.size();

      size_t next_chunk=0; int active=0, outstanding=0;
      while(next_chunk<chunks.size() || active>0){
        bool progress=false;
        // assign free slots to chunks; submit IOs within the QD window
        while(outstanding<QD){
          Slot* t=nullptr;
          for(int s=0;s<NBUF;++s) if(slots[s].state==1 && slots[s].submitted<slots[s].nio){ t=&slots[s]; break; }
          if(!t && next_chunk<chunks.size()){
            for(int s=0;s<NBUF;++s) if(slots[s].state==0){ t=&slots[s]; t->state=1;
              t->ch=chunks[next_chunk++]; t->nio=t->ch.n; t->submitted=0; t->pending=0;
              const int* ids=h_ids[slot]+(size_t)t->ch.lqi*SUP+t->ch.base;
              for(int j=0;j<t->nio;++j){ iocb* cb=&t->cbs[j]; memset(cb,0,sizeof(*cb));
                cb->aio_data=s; cb->aio_lio_opcode=IOCB_CMD_PREAD; cb->aio_fildes=fd;
                cb->aio_buf=(uint64_t)((char*)t->stg+(size_t)j*d*4); cb->aio_nbytes=d*4;
                cb->aio_offset=(off_t)ids[j]*d*4; t->cbp[j]=cb; }
              ++active; break; } }
          if(!t) break;
          int want=std::min(QD-outstanding,t->nio-t->submitted);
          int r=io_submit_wrap(aio_ctx,want,t->cbp+t->submitted);
          if(r<0){ if(errno==EAGAIN||errno==EINTR) break; fprintf(stderr,"io_submit %s\n",strerror(errno)); return 1; }
          if(r==0) break;
          if(!disk_span_begun){ disk_t0=std::chrono::steady_clock::now(); disk_span_begun=true; }
          t->submitted+=r; t->pending+=r; outstanding+=r; progress=true;
        }
        // reap completions
        int ne=io_getevents_wrap(aio_ctx,0,64,evs.data(),&ts0);
        if(ne>0){ progress=true; disk_t1=std::chrono::steady_clock::now();
          for(int i=0;i<ne;++i){ int si=(int)evs[i].data;
            if((long)evs[i].res!=d*4){ ++io_errors; fprintf(stderr,"aio res=%ld\n",(long)evs[i].res); }
            // ready only when ALL ios for this chunk were submitted AND completed
            if(--slots[si].pending==0 && slots[si].submitted==slots[si].nio) slots[si].state=2; }
          outstanding-=ne; }
        // issue H2D + rerank for ready slots
        for(int s=0;s<NBUF;++s) if(slots[s].state==2){ Slot& t=slots[s];
          memcpy((char*)t.stg+(size_t)t.ch.n*d*4, h_ids[slot]+(size_t)t.ch.lqi*SUP+t.ch.base, (size_t)t.ch.n*4);
          int st=rr++%NS;
          if(!started[st]){ CK(cudaEventRecord(evXferStart[st],xfer[st])); started[st]=true; }
          size_t bytes=(size_t)t.ch.n*(d*4+4);
          CK(cudaMemcpyAsync(t.dbuf,t.stg,bytes,cudaMemcpyHostToDevice,xfer[st]));
          h2d_bytes+=(long long)bytes; disk_bytes+=(long long)t.ch.n*d*4;
          rerankChunk<<<(t.ch.n+THREADS-1)/THREADS,THREADS,0,xfer[st]>>>(t.dbuf,(const int*)(t.dbuf+(size_t)t.ch.n*d),t.ch.n,
              d_q+(size_t)(q0+t.ch.lqi)*d,sup_ex[slot]+(size_t)t.ch.lqi*SUP+t.ch.base,sup_id[slot]+(size_t)t.ch.lqi*SUP+t.ch.base,d);
          CK(cudaEventRecord(t.evH2D,xfer[st])); t.state=3;   // retires only after rerank done (dbuf+staging safe to reuse)
          progress=true; }
        // retire slots whose H2D has completed
        for(int s=0;s<NBUF;++s) if(slots[s].state==3 && cudaEventQuery(slots[s].evH2D)==cudaSuccess){ slots[s].state=0; --active; progress=true; }
        if(!progress){
          if(outstanding>0){ int ne2=io_getevents_wrap(aio_ctx,1,64,evs.data(),nullptr);
            if(ne2>0){ disk_t1=std::chrono::steady_clock::now();
              for(int i=0;i<ne2;++i){ int si=(int)evs[i].data;
                if((long)evs[i].res!=d*4) ++io_errors;
                if(--slots[si].pending==0 && slots[si].submitted==slots[si].nio) slots[si].state=2; }
              outstanding-=ne2; } }
          else { for(int s=0;s<NBUF;++s) if(slots[s].state==3 && cudaEventQuery(slots[s].evH2D)==cudaSuccess){ slots[s].state=0; --active; } }
        }
      }
      if(disk_span_begun) t_disk_ms+=std::chrono::duration<double,std::milli>(disk_t1-disk_t0).count(), disk_span_begun=false;

      // collector on collS after all reranks of this block
      for(int s=0;s<NS;++s){ CK(cudaEventRecord(evBlkDone[s],xfer[s])); CK(cudaStreamWaitEvent(collS,evBlkDone[s],0)); }
      CK(cudaEventRecord(evCB[blk],collS));
      CK(cudaMemcpyAsync(sup_cnt_d,h_cnt[slot],qb*4,cudaMemcpyHostToDevice,collS));
      CK(cudaMemsetAsync(out_id,0xFF,(size_t)qb*K*4,collS));
      bucketTopK<<<qb,THREADS,0,collS>>>(sup_ex[slot],sup_id[slot],sup_cnt_d,out_id,K,SUP);
      CK(cudaEventRecord(evCE[blk],collS));
      CK(cudaMemcpyAsync(out.data()+(size_t)q0*K,out_id,(size_t)qb*K*4,cudaMemcpyDeviceToHost,collS));
      for(int s=0;s<NS;++s) CK(cudaEventRecord(evXferEnd[s],xfer[s]));
    }
  }

  CK(cudaDeviceSynchronize());
  auto wall1=std::chrono::steady_clock::now();

  long hit=0;
  for(int qi=0;qi<nq;++qi){ std::unordered_set<int> g(h_gt.begin()+(size_t)qi*K,h_gt.begin()+(size_t)qi*K+K);
    for(int j=0;j<K;++j){int id=out[(size_t)qi*K+j]; if(id>=0&&g.count(id))++hit;} }
  double rec=(double)hit/((double)nq*K);

  double scan_ms=0; for(int b=0;b<nblk;++b){ float ms; CK(cudaEventElapsedTime(&ms,evSB[b],evSE[b])); scan_ms+=ms; }
  double coll_ms=0; if(!sync_mode){ for(int b=0;b<nblk;++b){ float ms; CK(cudaEventElapsedTime(&ms,evCB[b],evCE[b])); coll_ms+=ms; } }
  double h2d_span_ms=0; if(!sync_mode){ for(int s=0;s<NS;++s){ if(!started[s])continue; float ms; CK(cudaEventElapsedTime(&ms,evXferStart[s],evXferEnd[s])); h2d_span_ms=std::max(h2d_span_ms,(double)ms); } }
  double wall_ms=std::chrono::duration<double,std::milli>(wall1-wall0).count();

  printf("\nsurvivors/query: %.0f (SUP cap %d, truncated %d queries; MAXC truncated %d)\n",sum_rr/nq,SUP,trunc_sup,trunc_cand);
  printf("chunks total: %ld, io_errors: %ld\n",chunks_total,io_errors);
  printf("recall@%d      : %.6f\n",K,rec);
  printf("stage scan     : %.3f ms\n",scan_ms);
  printf("stage ids D2H  : %.3f ms\n",t_ids_ms);
  if(sync_mode){
    printf("stage disk read: %.3f ms, %.2f GB -> %.2f MB/s effective (blocking QD1)\n",t_disk_ms,disk_bytes/1e9,disk_bytes/1e6/(t_disk_ms/1e3));
    printf("stage H2D      : %.3f ms, %.2f GB -> %.2f GB/s\n",t_h2d_ms,h2d_bytes/1e9,h2d_bytes/1e9/(t_h2d_ms/1e3));
    printf("stage rerank   : %.3f ms\n",t_rerank_ms);
    printf("stage collector(+out D2H): %.3f ms\n",t_coll_sync);
  } else {
    printf("stage disk read: %.3f ms span, %.2f GB -> %.2f MB/s effective (libaio qd=%d)\n",t_disk_ms,disk_bytes/1e9,disk_bytes/1e6/(t_disk_ms/1e3),QD);
    printf("stage H2D+rerank span: %.3f ms, %.2f GB -> %.2f GB/s\n",h2d_span_ms,h2d_bytes/1e9,h2d_bytes/1e9/(h2d_span_ms/1e3));
    printf("stage collector: %.3f ms\n",coll_ms);
  }
  printf("wall total     : %.3f ms  (%.4f ms/query)\n",wall_ms,wall_ms/nq);
  return 0;
}
