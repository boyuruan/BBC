// GPU + async-IO 1M prototype.
//
// Pipeline (per query batch), all on the GPU:
//   scan   : per-(query,probed-list) ADC LUT build + list scan -> approx dists
//   select : per-query top-CB candidate selection (bitonic in shared mem)
//   gather : assemble survivors' RAW vectors (host) into a contiguous buffer
//   rerank : transfer raw vecs host->GPU + exact L2 + final top-k
//
// The point is the "boundary B" host->GPU transfer of rerank vectors. Survivor
// RAW vectors are kept in HOST memory (emulating the 10M case where they don't
// fit in VRAM) and streamed to the GPU during rerank. We compare four data
// paths for the rerank-vector transfer:
//   [VRAM]        vectors resident in device memory       (no PCIe; lower bound)
//   [COPY x1]     pinned host + cudaMemcpyAsync, 1 stream  (PCIe serialized)
//   [COPY xN]     pinned host + cudaMemcpyAsync, N streams (PCIe overlapped) <- the design
//   [ZEROCOPY xN] kernel reads host-mapped memory          (anti-pattern, for contrast)

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>
#include <algorithm>
#include <unordered_set>
#include <unordered_map>
#include <utility>
#include <chrono>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ \
  fprintf(stderr,"CUDA error %s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); exit(1);} } while(0)

static const int CB     = 256;   // survivors reranked per query
static const int K_OUT  = 100;   // final top-k (== k_gt for recall)
static const int NSTREAMS = 4;
static const int NCHUNKS  = 16;
static const float INF = 1e30f;

int N, d, nq, nlist, M, ksub, DSUB, nprobe, k_gt, max_cand, MAXC;

// ---------------- device helpers ----------------
__device__ inline void bitonic(float* k, int* v, int n) {
  for (int size = 2; size <= n; size <<= 1)
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      for (int i = threadIdx.x; i < n; i += blockDim.x) {
        int j = i ^ stride;
        if (j > i) {
          bool up = ((i & size) == 0);              // ascending overall
          if ((k[i] > k[j]) == up) {
            float tk = k[i]; k[i] = k[j]; k[j] = tk;
            int   tv = v[i]; v[i] = v[j]; v[j] = tv;
          }
        }
      }
      __syncthreads();
    }
}

// ---------------- kernels ----------------
__global__ void scanKernel(const float* queries, const float* centroids,
                            const float* pq, const int* offsets,
                            const uint8_t* codes, const int* list_ids,
                            const int* probes, float* cand_d, int* cand_i,
                            int* cand_cnt, int d, int M, int ksub, int dsub,
                            int nprobe, int MAXC) {
  extern __shared__ float lut[];                    // [M*ksub]
  int qi = blockIdx.x;
  const float* q = queries + (size_t)qi * d;
  int npair = M * ksub;
  for (int p = 0; p < nprobe; ++p) {
    int L = probes[qi * nprobe + p];
    if (L < 0) continue;
    const float* cent = centroids + (size_t)L * d;
    for (int pr = threadIdx.x; pr < npair; pr += blockDim.x) {
      int m = pr / ksub, code = pr % ksub;
      const float* qs = q + m * dsub;
      const float* cs = cent + m * dsub;
      const float* ps = pq + (size_t)(m * ksub + code) * dsub;
      float s = 0.f;
      for (int j = 0; j < dsub; ++j) { float df = (qs[j] - cs[j]) - ps[j]; s += df * df; }
      lut[pr] = s;
    }
    __syncthreads();
    int b = offsets[L], e = offsets[L + 1];
    for (int idx = b + threadIdx.x; idx < e; idx += blockDim.x) {
      const uint8_t* c = codes + (size_t)idx * M;
      float dist = 0.f;
      for (int m = 0; m < M; ++m) dist += lut[m * ksub + c[m]];
      int slot = atomicAdd(&cand_cnt[qi], 1);
      if (slot < MAXC) { cand_d[qi * MAXC + slot] = dist; cand_i[qi * MAXC + slot] = list_ids[idx]; }
    }
    __syncthreads();
  }
}

__global__ void selectKernel(const float* cand_d, const int* cand_i,
                             const int* cand_cnt, float* surv_d, int* surv_i,
                             int MAXC, int CB) {
  extern __shared__ float sm[];
  float* sk = sm;
  int*   sv = (int*)(sm + MAXC);
  int qi = blockIdx.x;
  int cnt = min(cand_cnt[qi], MAXC);
  for (int i = threadIdx.x; i < MAXC; i += blockDim.x) {
    sk[i] = i < cnt ? cand_d[qi * MAXC + i] : INF;
    sv[i] = i < cnt ? cand_i[qi * MAXC + i] : -1;
  }
  __syncthreads();
  bitonic(sk, sv, MAXC);
  for (int j = threadIdx.x; j < CB; j += blockDim.x) {
    surv_d[qi * CB + j] = sk[j];
    surv_i[qi * CB + j] = sv[j];
  }
}

// zero-copy gather: read survivor raw vectors from host-mapped base over PCIe
__global__ void gatherKernel(const float* base_ptr, const int* surv_i,
                             float* staging, int q0, int nqc, int CB, int d) {
  long item = (long)blockIdx.x * blockDim.x + threadIdx.x;
  long total = (long)nqc * CB;
  if (item >= total) return;
  int local_q = item / CB, j = item % CB;
  int qi = q0 + local_q;
  int id = surv_i[(size_t)qi * CB + j];
  if (id < 0) return;
  const float* src = base_ptr + (size_t)id * d;
  float* dst = staging + ((size_t)qi * CB + j) * d;
  for (int k = 0; k < d; ++k) dst[k] = src[k];
}

__global__ void rerankKernel(const float* queries, const float* staging,
                            const int* surv_i, int* out_id, int q0, int nqc,
                            int CB, int d, int K_OUT) {
  extern __shared__ float sm[];
  float* sk = sm;
  int*   sv = (int*)(sm + CB);
  int local = blockIdx.x;
  if (local >= nqc) return;
  int qi = q0 + local;
  const float* q = queries + (size_t)qi * d;
  for (int j = threadIdx.x; j < CB; j += blockDim.x) {
    int id = surv_i[(size_t)qi * CB + j];
    float dist = INF;
    if (id >= 0) {
      const float* v = staging + ((size_t)qi * CB + j) * d;
      dist = 0.f;
      for (int k = 0; k < d; ++k) { float df = q[k] - v[k]; dist += df * df; }
    }
    sk[j] = dist; sv[j] = id;
  }
  __syncthreads();
  bitonic(sk, sv, CB);
  for (int j = threadIdx.x; j < K_OUT; j += blockDim.x)
    out_id[qi * K_OUT + j] = sv[j];
}

// rerank reading deduplicated unique vectors via a (query,survivor)->slot map
__global__ void rerankDedup(const float* queries, const float* staging_u,
                            const int* slot_of, const int* surv_i, int* out_id,
                            int q0, int nqc, int CB, int d, int K_OUT) {
  extern __shared__ float sm[];
  float* sk = sm;
  int*   sv = (int*)(sm + CB);
  int local = blockIdx.x;
  if (local >= nqc) return;
  int qi = q0 + local;
  const float* q = queries + (size_t)qi * d;
  for (int j = threadIdx.x; j < CB; j += blockDim.x) {
    size_t t = (size_t)qi * CB + j;
    int id = surv_i[t];
    float dist = INF;
    if (id >= 0) {
      const float* v = staging_u + (size_t)slot_of[t] * d;
      dist = 0.f;
      for (int k = 0; k < d; ++k) { float df = q[k] - v[k]; dist += df * df; }
    }
    sk[j] = dist; sv[j] = id;
  }
  __syncthreads();
  bitonic(sk, sv, CB);
  for (int j = threadIdx.x; j < K_OUT; j += blockDim.x)
    out_id[qi * K_OUT + j] = sv[j];
}

// ---------------- host IO ----------------
template <class T> std::vector<T> load(const std::string& p, size_t n) {
  FILE* f = fopen(p.c_str(), "rb");
  if (!f) { fprintf(stderr, "cannot open %s\n", p.c_str()); exit(1); }
  std::vector<T> v(n);
  size_t got = fread(v.data(), sizeof(T), n, f);
  if (got != n) { fprintf(stderr, "short read %s: %zu/%zu\n", p.c_str(), got, n); exit(1); }
  fclose(f);
  return v;
}

static int pow2_ceil(int x) { int p = 1; while (p < x) p <<= 1; return p; }
static float median3(float* t) { std::sort(t, t + 3); return t[1]; }

int main(int argc, char** argv) {
  std::string dir = argc > 1 ? argv[1] : "/work/index";
  FILE* mf = fopen((dir + "/meta.txt").c_str(), "r");
  if (!mf) { fprintf(stderr, "no meta.txt in %s\n", dir.c_str()); return 1; }
  char key[64]; long val;
  while (fscanf(mf, "%63s %ld", key, &val) == 2) {
    std::string k = key;
    if (k == "N") N = val; else if (k == "d") d = val; else if (k == "nq") nq = val;
    else if (k == "nlist") nlist = val; else if (k == "M") M = val;
    else if (k == "ksub") ksub = val; else if (k == "dsub") DSUB = val;
    else if (k == "nprobe") nprobe = val; else if (k == "k_gt") k_gt = val;
    else if (k == "max_cand") max_cand = val;
  }
  fclose(mf);
  MAXC = std::min(pow2_ceil(max_cand), 8192);
  printf("[proto] N=%d d=%d nq=%d nlist=%d M=%d ksub=%d nprobe=%d MAXC=%d CB=%d\n",
         N, d, nq, nlist, M, ksub, nprobe, MAXC, CB);

  // ---- load index ----
  auto h_cent   = load<float>(dir + "/centroids.f32",   (size_t)nlist * d);
  auto h_pq     = load<float>(dir + "/pq_centroids.f32", (size_t)M * ksub * DSUB);
  auto h_off    = load<int>  (dir + "/list_offsets.i32", nlist + 1);
  auto h_ids    = load<int>  (dir + "/list_ids.i32",     N);
  auto h_codes  = load<uint8_t>(dir + "/list_codes.u8",  (size_t)N * M);
  auto h_q      = load<float>(dir + "/queries.f32",      (size_t)nq * d);
  auto h_probes = load<int>  (dir + "/query_probes.i32", (size_t)nq * nprobe);
  auto h_base   = load<float>(dir + "/base_raw.f32",     (size_t)N * d);
  auto h_gt     = load<int>  (dir + "/gt.i32",           (size_t)nq * k_gt);

  CK(cudaSetDeviceFlags(cudaDeviceMapHost));

  // ---- device index buffers ----
  float *d_cent, *d_pq, *d_q; int *d_off, *d_ids, *d_probes; uint8_t* d_codes;
  CK(cudaMalloc(&d_cent, h_cent.size() * 4));   CK(cudaMemcpy(d_cent, h_cent.data(), h_cent.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMalloc(&d_pq, h_pq.size() * 4));       CK(cudaMemcpy(d_pq, h_pq.data(), h_pq.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMalloc(&d_off, h_off.size() * 4));     CK(cudaMemcpy(d_off, h_off.data(), h_off.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMalloc(&d_ids, h_ids.size() * 4));     CK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMalloc(&d_codes, h_codes.size()));     CK(cudaMemcpy(d_codes, h_codes.data(), h_codes.size(), cudaMemcpyHostToDevice));
  CK(cudaMalloc(&d_q, h_q.size() * 4));         CK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMalloc(&d_probes, h_probes.size() * 4)); CK(cudaMemcpy(d_probes, h_probes.data(), h_probes.size() * 4, cudaMemcpyHostToDevice));

  // base raw kept host-mapped for the zero-copy contrast path
  float* base_mapped_h; float* base_mapped_dev;
  CK(cudaHostAlloc(&base_mapped_h, (size_t)N * d * 4, cudaHostAllocMapped));
  memcpy(base_mapped_h, h_base.data(), (size_t)N * d * 4);
  CK(cudaHostGetDevicePointer(&base_mapped_dev, base_mapped_h, 0));

  // ---- work buffers ----
  float *cand_d, *surv_d, *staging; int *cand_i, *cand_cnt, *surv_i, *out_id;
  CK(cudaMalloc(&cand_d, (size_t)nq * MAXC * 4));
  CK(cudaMalloc(&cand_i, (size_t)nq * MAXC * 4));
  CK(cudaMalloc(&cand_cnt, (size_t)nq * 4));
  CK(cudaMalloc(&surv_d, (size_t)nq * CB * 4));
  CK(cudaMalloc(&surv_i, (size_t)nq * CB * 4));
  CK(cudaMalloc(&staging, (size_t)nq * CB * d * 4));
  CK(cudaMalloc(&out_id, (size_t)nq * K_OUT * 4));

  cudaStream_t streams[NSTREAMS];
  for (int i = 0; i < NSTREAMS; ++i) CK(cudaStreamCreate(&streams[i]));

  size_t scan_sh = (size_t)M * ksub * 4;
  size_t sel_sh  = (size_t)MAXC * 8;
  size_t rr_sh   = (size_t)CB * 8;
  if (sel_sh > 48 * 1024)
    CK(cudaFuncSetAttribute(selectKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sel_sh));

  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  auto timeit = [&](auto fn) { float ms; CK(cudaEventRecord(e0)); fn(); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); CK(cudaEventElapsedTime(&ms, e0, e1)); return ms; };

  // ---- scan + select (once) ----
  CK(cudaMemset(cand_cnt, 0, (size_t)nq * 4));
  float t_scan = timeit([&]{ scanKernel<<<nq, 128, scan_sh>>>(d_q, d_cent, d_pq, d_off, d_codes, d_ids, d_probes, cand_d, cand_i, cand_cnt, d, M, ksub, DSUB, nprobe, MAXC); });
  float t_sel  = timeit([&]{ selectKernel<<<nq, 256, sel_sh>>>(cand_d, cand_i, cand_cnt, surv_d, surv_i, MAXC, CB); });
  CK(cudaGetLastError());

  // ---- assemble survivor raw vectors on host into a contiguous PINNED buffer
  //      (this is the host-side cost: AsyncVectorMap gathering from pool/disk) ----
  std::vector<int> h_surv((size_t)nq * CB);
  CK(cudaMemcpy(h_surv.data(), surv_i, h_surv.size() * 4, cudaMemcpyDeviceToHost));
  float* pinned;
  CK(cudaHostAlloc(&pinned, (size_t)nq * CB * d * 4, cudaHostAllocDefault));
  auto cpu_gather = [&]() {
    for (size_t t = 0; t < (size_t)nq * CB; ++t) {
      int id = h_surv[t];
      if (id >= 0) memcpy(pinned + t * d, h_base.data() + (size_t)id * d, d * 4);
      else memset(pinned + t * d, 0, d * 4);
    }
  };
  auto tg0 = std::chrono::high_resolution_clock::now();
  cpu_gather();
  double t_cpu = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tg0).count();

  int chunk = (nq + NCHUNKS - 1) / NCHUNKS;
  auto rerank_chunk = [&](int c, cudaStream_t s) {
    int q0 = c * chunk; if (q0 >= nq) return; int nqc = std::min(chunk, nq - q0);
    rerankKernel<<<nqc, 128, rr_sh, s>>>(d_q, staging, surv_i, out_id, q0, nqc, CB, d, K_OUT);
  };
  auto phase_vram = [&]() { for (int c = 0; c < NCHUNKS; ++c) rerank_chunk(c, streams[0]); };
  auto phase_copy = [&](int ns) {
    for (int c = 0; c < NCHUNKS; ++c) { int q0 = c * chunk; if (q0 >= nq) break; int nqc = std::min(chunk, nq - q0);
      cudaStream_t s = streams[ns == 1 ? 0 : (c % ns)];
      size_t off = (size_t)q0 * CB * d;
      CK(cudaMemcpyAsync(staging + off, pinned + off, (size_t)nqc * CB * d * 4, cudaMemcpyHostToDevice, s));
      rerank_chunk(c, s); }
  };
  auto phase_zc = [&](int ns) {
    for (int c = 0; c < NCHUNKS; ++c) { int q0 = c * chunk; if (q0 >= nq) break; int nqc = std::min(chunk, nq - q0);
      cudaStream_t s = streams[ns == 1 ? 0 : (c % ns)];
      long items = (long)nqc * CB; int gb = (items + 127) / 128;
      gatherKernel<<<gb, 128, 0, s>>>(base_mapped_dev, surv_i, staging, q0, nqc, CB, d);
      rerank_chunk(c, s); }
  };
  auto bench = [&](auto fn) { fn(); CK(cudaDeviceSynchronize()); float t[3]; for (int r = 0; r < 3; ++r) t[r] = timeit(fn); return median3(t); };

  CK(cudaMemcpy(staging, pinned, (size_t)nq * CB * d * 4, cudaMemcpyHostToDevice));  // for VRAM mode
  float t_vram  = bench([&]{ phase_vram(); });
  float t_copy1 = bench([&]{ phase_copy(1); });
  float t_copyN = bench([&]{ phase_copy(NSTREAMS); });
  float t_zcN   = bench([&]{ phase_zc(NSTREAMS); });
  CK(cudaGetLastError());

  // explicit copy-only -> effective H2D PCIe bandwidth
  auto copy_only = [&](int ns) { for (int c = 0; c < NCHUNKS; ++c) { int q0 = c * chunk; if (q0 >= nq) break; int nqc = std::min(chunk, nq - q0);
      cudaStream_t s = streams[ns == 1 ? 0 : (c % ns)]; size_t off = (size_t)q0 * CB * d;
      CK(cudaMemcpyAsync(staging + off, pinned + off, (size_t)nqc * CB * d * 4, cudaMemcpyHostToDevice, s)); } };
  float tc[3]; for (int r = 0; r < 3; ++r) tc[r] = timeit([&]{ copy_only(NSTREAMS); });
  float t_copyonly = median3(tc);
  double bytes = (double)nq * CB * d * 4.0;
  double pcie_gbps = bytes / (t_copyonly / 1e3) / 1e9;
  double zc_gbps   = bytes / (t_zcN / 1e3) / 1e9;

  // ---- clean rerank run for correct out_id, then recall ----
  phase_copy(NSTREAMS); CK(cudaDeviceSynchronize());
  std::vector<int> h_out((size_t)nq * K_OUT);
  CK(cudaMemcpy(h_out.data(), out_id, h_out.size() * 4, cudaMemcpyDeviceToHost));
  auto recall = [&](const std::vector<int>& res, int kk, int stride) {
    long hit = 0;
    for (int qi = 0; qi < nq; ++qi) {
      std::unordered_set<int> g(h_gt.begin() + (size_t)qi * k_gt, h_gt.begin() + (size_t)qi * k_gt + K_OUT);
      for (int j = 0; j < kk; ++j) if (g.count(res[(size_t)qi * stride + j])) ++hit;
    }
    return (double)hit / ((double)nq * kk);
  };
  double rec_exact  = recall(h_out, K_OUT, K_OUT);
  double rec_approx = recall(h_surv, K_OUT, CB);

  // ---- BBC-style collector: batch-level dedup of survivor vectors ----
  // Queries probing nearby lists share base vectors -> the same vector is
  // fetched many times. Fetch each UNIQUE vector once; rerank via a slot map.
  std::unordered_map<int, int> id2slot; id2slot.reserve((size_t)nq * CB);
  std::vector<int> slot_of((size_t)nq * CB);
  std::vector<int> uniq; uniq.reserve((size_t)nq * CB);
  long valid_pairs = 0;
  for (size_t t = 0; t < (size_t)nq * CB; ++t) {
    int id = h_surv[t];
    if (id < 0) { slot_of[t] = -1; continue; }
    ++valid_pairs;
    auto it = id2slot.find(id);
    if (it != id2slot.end()) slot_of[t] = it->second;
    else { int s = (int)uniq.size(); id2slot.emplace(id, s); uniq.push_back(id); slot_of[t] = s; }
  }
  int n_uniq = (int)uniq.size();

  int* d_slot; CK(cudaMalloc(&d_slot, (size_t)nq * CB * 4));
  CK(cudaMemcpy(d_slot, slot_of.data(), (size_t)nq * CB * 4, cudaMemcpyHostToDevice));
  float* pinned_u; CK(cudaHostAlloc(&pinned_u, (size_t)n_uniq * d * 4, cudaHostAllocDefault));
  float* staging_u; CK(cudaMalloc(&staging_u, (size_t)n_uniq * d * 4));

  auto gather_uniq = [&]() { for (int s = 0; s < n_uniq; ++s) memcpy(pinned_u + (size_t)s * d, h_base.data() + (size_t)uniq[s] * d, d * 4); };
  auto tu0 = std::chrono::high_resolution_clock::now();
  gather_uniq();
  double t_cpu_u = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tu0).count();

  int uchunk = (n_uniq + NCHUNKS - 1) / NCHUNKS;
  auto phase_dedup = [&](int ns) {
    for (int c = 0; c < NCHUNKS; ++c) { int s0 = c * uchunk; if (s0 >= n_uniq) break; int sn = std::min(uchunk, n_uniq - s0);
      cudaStream_t s = streams[ns == 1 ? 0 : (c % ns)];
      CK(cudaMemcpyAsync(staging_u + (size_t)s0 * d, pinned_u + (size_t)s0 * d, (size_t)sn * d * 4, cudaMemcpyHostToDevice, s)); }
    for (int i = 0; i < NSTREAMS; ++i) CK(cudaStreamSynchronize(streams[i]));   // all unique present before rerank
    for (int c = 0; c < NCHUNKS; ++c) { int q0 = c * chunk; if (q0 >= nq) break; int nqc = std::min(chunk, nq - q0);
      rerankDedup<<<nqc, 128, rr_sh, streams[ns == 1 ? 0 : (c % ns)]>>>(d_q, staging_u, d_slot, surv_i, out_id, q0, nqc, CB, d, K_OUT); }
  };
  float t_dedup = bench([&]{ phase_dedup(NSTREAMS); });
  double bytes_all  = (double)valid_pairs * d * 4.0;
  double bytes_uniq = (double)n_uniq * d * 4.0;

  phase_dedup(NSTREAMS); CK(cudaDeviceSynchronize());
  std::vector<int> h_out_d((size_t)nq * K_OUT);
  CK(cudaMemcpy(h_out_d.data(), out_id, h_out_d.size() * 4, cudaMemcpyDeviceToHost));
  double rec_dedup = recall(h_out_d, K_OUT, K_OUT);

  // ---- report ----
  printf("\n================  RESULTS  (1M x %dd, nq=%d, nprobe=%d, CB=%d)  ================\n", d, nq, nprobe, CB);
  printf("recall@%d  ADC-only (no rerank) : %.4f\n", K_OUT, rec_approx);
  printf("recall@%d  exact rerank         : %.4f\n", K_OUT, rec_exact);
  printf("\nstage timings (whole %d-query batch):\n", nq);
  printf("  scan   (ADC LUT + list scan)  : %8.3f ms\n", t_scan);
  printf("  select (top-%d per query)     : %8.3f ms\n", CB, t_sel);
  printf("  host gather survivor vecs     : %8.3f ms   (CPU; emulates AsyncVectorMap)\n", t_cpu);
  printf("\nrerank-vector transfer (host->GPU) + exact L2 + top-k:\n");
  printf("  [VRAM]        resident device : %8.3f ms   (no PCIe; lower bound)\n", t_vram);
  printf("  [COPY  x1]    pinned memcpyAsync: %6.3f ms   (PCIe serialized, 1 stream)\n", t_copy1);
  printf("  [COPY  x%d]    pinned memcpyAsync: %6.3f ms   (PCIe OVERLAPPED, %d streams)\n", NSTREAMS, t_copyN, NSTREAMS);
  printf("  [ZEROCOPY x%d] mapped host reads : %6.3f ms   (anti-pattern, for contrast)\n", NSTREAMS, t_zcN);
  printf("\noverlap recovery: COPYx1 -> COPYx%d = %.2fx faster; gap to VRAM closed = %.0f%%\n",
         NSTREAMS, t_copy1 / t_copyN, 100.0 * (t_copy1 - t_copyN) / (t_copy1 - t_vram + 1e-6));
  printf("H2D bandwidth: explicit pinned = %.1f GB/s vs zero-copy = %.2f GB/s  (%.0fx)\n",
         pcie_gbps, zc_gbps, pcie_gbps / zc_gbps);
  printf("\nBBC collector idea -- batch-level survivor dedup (lossless):\n");
  printf("  survivor (query,vector) pairs : %ld\n", valid_pairs);
  printf("  unique vectors to fetch       : %d   (%.2fx fewer, %.0f%% less data moved)\n",
         n_uniq, (double)valid_pairs / n_uniq, 100.0 * (1.0 - (double)n_uniq / valid_pairs));
  printf("  data moved host->GPU          : %6.1f MB  ->  %6.1f MB\n", bytes_all / 1e6, bytes_uniq / 1e6);
  printf("  host gather survivor vecs     : %7.3f ms  ->  %7.3f ms\n", t_cpu, t_cpu_u);
  printf("  rerank phase (copy+rerank)    : %7.3f ms  ->  %7.3f ms\n", t_copyN, t_dedup);
  printf("  recall@%d (must be unchanged) : %.4f  ->  %.4f\n", K_OUT, rec_exact, rec_dedup);

  double e2e = t_scan + t_sel + t_cpu + t_copyN;
  double e2e_d = t_scan + t_sel + t_cpu_u + t_dedup;
  printf("\nend-to-end  baseline : %.3f ms -> %.0f q/s\n", e2e, nq / (e2e / 1e3));
  printf("end-to-end  + dedup  : %.3f ms -> %.0f q/s\n", e2e_d, nq / (e2e_d / 1e3));

  // ---- data-movement vs recall frontier: how few candidates must we rerank? ----
  // The collector's real lever for data movement is the rerank budget cb.
  // Survivors are sorted by ADC dist, so top-cb = first cb. Host-exact rerank.
  printf("\ndata-movement vs recall frontier (the collector's budget knob):\n");
  printf("    cb   unique_vecs   data_MB(dedup)   recall@%d\n", K_OUT);
  for (int cb : {16, 32, 64, 128, 192, 256}) {
    std::unordered_set<int> us; us.reserve((size_t)nq * cb);
    long hit = 0;
    std::vector<std::pair<float, int>> tmp; tmp.reserve(cb);
    for (int qi = 0; qi < nq; ++qi) {
      const float* q = h_q.data() + (size_t)qi * d;
      tmp.clear();
      for (int j = 0; j < cb; ++j) {
        int id = h_surv[(size_t)qi * CB + j];
        if (id < 0) continue;
        us.insert(id);
        const float* v = h_base.data() + (size_t)id * d;
        float s = 0.f; for (int k = 0; k < d; ++k) { float df = q[k] - v[k]; s += df * df; }
        tmp.push_back({s, id});
      }
      int kk = std::min((int)tmp.size(), K_OUT);
      std::partial_sort(tmp.begin(), tmp.begin() + kk, tmp.end());
      std::unordered_set<int> g(h_gt.begin() + (size_t)qi * k_gt, h_gt.begin() + (size_t)qi * k_gt + K_OUT);
      for (int j = 0; j < kk; ++j) if (g.count(tmp[j].second)) ++hit;
    }
    printf("  %5d   %9d   %11.1f      %.4f\n", cb, (int)us.size(),
           (double)us.size() * d * 4 / 1e6, (double)hit / ((double)nq * K_OUT));
  }
  printf("==================================================================================\n");
  return 0;
}
