// Exact top-1M L2 ground truth for 10M MS MARCO (1024-d) on GPU.
//
// Method: stream base_raw.bin in chunks; per chunk cublas SGEMM gives
// QX = Q·X^T; squared L2 d2 = ||q||^2 + ||x||^2 - 2*QX (compared as fp32,
// no sqrt needed). Per query a running candidate set is kept in VRAM as
// uint64 keys key = (ordered_float_bits(d2) << 32) | id, filtered by the
// current K-th threshold key; when a query's buffer grows past COMPACT_AT
// it is sorted and cut back to exactly K (new threshold). Keys embed the
// id, so ordering is total and the final per-query sort gives the exact
// top-K by (d2, id) with deterministic tie-break.
//
// Queries are processed in batches of QB; base is re-streamed per batch.
// Checkpointing: after each batch, results are written at the right offset
// of the output file and the batch start is appended to a .ckpt file, so a
// rerun skips completed batches.
//
// Build: nvcc -O3 -arch=sm_89 gt1m.cu -o gt1m -lcublas
// Run:   ./gt1m /data/base_raw.bin /data/idx/queries.f32 /out/gt1m_1677.i32
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <unistd.h>
#include <time.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <thrust/sort.h>
#include <thrust/execution_policy.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(1);} } while (0)
#define CB(x) do { cublasStatus_t s = (x); if (s != CUBLAS_STATUS_SUCCESS) { \
  fprintf(stderr, "cuBLAS error %d at %s:%d\n", (int)s, __FILE__, __LINE__); exit(1);} } while (0)

static const long long N = 10000000LL;
static const int D = 1024;
static const int NQ = 1677;
static const int K = 1000000;
static const int QB = 512;
static const int CHUNK = 500000;            // base vectors per chunk (2 GB fp32)
static const long long CAP = 1700000LL;     // candidate slots per query
static const int COMPACT_AT = 1100000;      // compact when cnt exceeds this

__global__ void normKernel(const float* __restrict__ x, float* __restrict__ out, long long n, int d) {
  long long row = blockIdx.x;
  if (row >= n) return;
  const float* p = x + row * d;
  float s = 0.f;
  for (int j = threadIdx.x; j < d; j += blockDim.x) s += p[j] * p[j];
  // warp + shared reduction
  __shared__ float sh[32];
  for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
  int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  if (lane == 0) sh[wid] = s;
  __syncthreads();
  if (wid == 0) {
    s = (lane < (blockDim.x + 31) / 32) ? sh[lane] : 0.f;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if (lane == 0) out[row] = s;
  }
}

__global__ void filterKernel(const float* __restrict__ C,      // col-major (chunk x qb), ld=chunk: C(i,q)
                             const float* __restrict__ qn,
                             const float* __restrict__ xn,
                             unsigned long long* __restrict__ cand,
                             int* __restrict__ cnt,
                             const unsigned long long* __restrict__ thr,
                             int* __restrict__ overflow,
                             int qb, int chunk, long long baseId, long long cap) {
  int q = blockIdx.y;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (q >= qb || i >= chunk) return;
  float qx = C[(long long)q * chunk + i];   // GEMM alpha=-2: C = -2 * Q·X^T
  float d2 = qn[q] + xn[i] + qx;            // d2 = ||q||^2 + ||x||^2 - 2 Q·X
  // order-preserving map of float to uint32
  uint32_t b = __float_as_uint(d2);
  uint32_t ob = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
  unsigned long long key = ((unsigned long long)ob << 32) | (uint32_t)(baseId + i);
  if (key < thr[q]) {
    long long p = atomicAdd(&cnt[q], 1);
    if (p < cap) cand[(long long)q * cap + p] = key;
    else atomicExch(overflow, 1);
  }
}

__global__ void fixupKernel(unsigned long long* __restrict__ cand,
                            int* __restrict__ cnt,
                            unsigned long long* __restrict__ thr,
                            int qb, int k, int compactAt, long long cap) {
  int q = blockIdx.x * blockDim.x + threadIdx.x;
  if (q >= qb) return;
  if (cnt[q] > compactAt) {
    cnt[q] = k;
    thr[q] = cand[(long long)q * cap + (k - 1)];
  }
}

__global__ void extractKernel(const unsigned long long* __restrict__ cand,
                              int* __restrict__ out, int q, int k, long long cap) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < k) out[i] = (int)(uint32_t)(cand[(long long)q * cap + i] & 0xffffffffULL);
}

int main(int argc, char** argv) {
  if (argc < 4) { fprintf(stderr, "usage: %s base_raw.bin queries.f32 out.i32\n", argv[0]); return 1; }
  const char* basePath = argv[1];
  const char* queryPath = argv[2];
  const char* outPath = argv[3];
  char ckptPath[4096]; snprintf(ckptPath, sizeof(ckptPath), "%s.ckpt", outPath);

  // ---- load queries ----
  std::vector<float> hQall((long long)NQ * D);
  FILE* fq = fopen(queryPath, "rb");
  if (!fq || fread(hQall.data(), 4, hQall.size(), fq) != hQall.size()) { fprintf(stderr, "query read fail\n"); return 1; }
  fclose(fq);

  // ---- checkpoint ----
  std::vector<int> doneBatches;
  if (FILE* fc = fopen(ckptPath, "r")) { int b; while (fscanf(fc, "%d", &b) == 1) doneBatches.push_back(b); fclose(fc); }

  // ---- output file (preallocate, random access per batch) ----
  FILE* fo = fopen(outPath, "r+b");
  if (!fo) {
    fo = fopen(outPath, "w+b");
    if (!fo) { fprintf(stderr, "cannot open out\n"); return 1; }
    if (ftruncate(fileno(fo), (off_t)NQ * K * 4) != 0) { fprintf(stderr, "ftruncate fail\n"); return 1; }
  }

  // ---- device buffers ----
  float *dX, *dQ, *dC, *dXn, *dQn;
  unsigned long long *dCand, *dThr;
  int *dCnt, *dOverflow, *dOut;
  CK(cudaMalloc(&dX, (size_t)CHUNK * D * 4));
  CK(cudaMalloc(&dQ, (size_t)QB * D * 4));
  CK(cudaMalloc(&dC, (size_t)QB * CHUNK * 4));
  CK(cudaMalloc(&dXn, CHUNK * 4));
  CK(cudaMalloc(&dQn, QB * 4));
  CK(cudaMalloc(&dCand, (size_t)QB * CAP * 8));
  CK(cudaMalloc(&dThr, QB * 8));
  CK(cudaMalloc(&dCnt, QB * 4));
  CK(cudaMalloc(&dOverflow, 4));
  CK(cudaMalloc(&dOut, K * 4));
  float* hX;
  CK(cudaHostAlloc(&hX, (size_t)CHUNK * D * 4, cudaHostAllocDefault));
  std::vector<int> hCnt(QB), hOut(K);

  cublasHandle_t h;
  CB(cublasCreate(&h));

  FILE* fb = fopen(basePath, "rb");
  if (!fb) { fprintf(stderr, "cannot open base\n"); return 1; }

  double tAll = 0;
  for (int q0 = 0; q0 < NQ; q0 += QB) {
    if (std::find(doneBatches.begin(), doneBatches.end(), q0) != doneBatches.end()) {
      printf("[skip] batch q0=%d already done\n", q0); fflush(stdout); continue;
    }
    int qb = std::min(QB, NQ - q0);
    struct timespec ts0, ts1; clock_gettime(CLOCK_MONOTONIC, &ts0);

    CK(cudaMemcpy(dQ, hQall.data() + (long long)q0 * D, (size_t)qb * D * 4, cudaMemcpyHostToDevice));
    normKernel<<<qb, 128>>>(dQ, dQn, qb, D);
    CK(cudaMemset(dCnt, 0, qb * 4));
    CK(cudaMemset(dThr, 0xff, qb * 8));
    CK(cudaMemset(dOverflow, 0, 4));

    int nChunks = (int)((N + CHUNK - 1) / CHUNK);
    for (int c = 0; c < nChunks; c++) {
      long long baseId = (long long)c * CHUNK;
      int cn = (int)std::min((long long)CHUNK, N - baseId);
      size_t bytes = (size_t)cn * D * 4;
      if (fread(hX, 1, bytes, fb) != bytes) { fprintf(stderr, "base read fail chunk %d\n", c); return 1; }
      CK(cudaMemcpy(dX, hX, bytes, cudaMemcpyHostToDevice));
      normKernel<<<cn, 128>>>(dX, dXn, cn, D);
      // C(col-major, chunk x qb, ld=chunk)(i,q) = -2 * sum_j X(i,j) Q(q,j)
      float alpha = -2.f, beta = 0.f;
      CB(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, cn, qb, D, &alpha,
                     dX, D, dQ, D, &beta, dC, cn));
      dim3 grid((cn + 255) / 256, qb);
      filterKernel<<<grid, 256>>>(dC, dQn, dXn, dCand, dCnt, dThr, dOverflow, qb, cn, baseId, CAP);
      CK(cudaGetLastError());
      // compaction check
      CK(cudaMemcpy(hCnt.data(), dCnt, qb * 4, cudaMemcpyDeviceToHost));
      bool any = false;
      for (int q = 0; q < qb; q++) {
        if (hCnt[q] > COMPACT_AT) {
          thrust::sort(thrust::device, dCand + (long long)q * CAP, dCand + (long long)q * CAP + hCnt[q]);
          any = true;
        }
      }
      if (any) {
        fixupKernel<<<(qb + 127) / 128, 128>>>(dCand, dCnt, dThr, qb, K, COMPACT_AT, CAP);
        CK(cudaGetLastError());
      }
      int ov = 0;
      CK(cudaMemcpy(&ov, dOverflow, 4, cudaMemcpyDeviceToHost));
      if (ov) { fprintf(stderr, "FATAL: candidate overflow q0=%d chunk=%d\n", q0, c); return 1; }
      printf("[q0=%d] chunk %d/%d done\n", q0, c + 1, nChunks); fflush(stdout);
    }
    rewind(fb);

    // ---- final per-query sort + emit ----
    CK(cudaMemcpy(hCnt.data(), dCnt, qb * 4, cudaMemcpyDeviceToHost));
    for (int q = 0; q < qb; q++) {
      if (hCnt[q] < K) { fprintf(stderr, "FATAL: q=%d cnt=%d < K\n", q0 + q, hCnt[q]); return 1; }
      thrust::sort(thrust::device, dCand + (long long)q * CAP, dCand + (long long)q * CAP + hCnt[q]);
      extractKernel<<<(K + 255) / 256, 256>>>(dCand, dOut, q, K, CAP);
      CK(cudaGetLastError());
      CK(cudaMemcpy(hOut.data(), dOut, K * 4, cudaMemcpyDeviceToHost));
      if (fseeko(fo, (off_t)(q0 + q) * K * 4, SEEK_SET) != 0 ||
          fwrite(hOut.data(), 4, K, fo) != (size_t)K) { fprintf(stderr, "write fail\n"); return 1; }
    }
    fflush(fo);
    FILE* fc = fopen(ckptPath, "a"); fprintf(fc, "%d\n", q0); fclose(fc);

    clock_gettime(CLOCK_MONOTONIC, &ts1);
    double dt = (ts1.tv_sec - ts0.tv_sec) + 1e-9 * (ts1.tv_nsec - ts0.tv_nsec);
    tAll += dt;
    printf("[batch] q0=%d qb=%d done in %.1fs (cum %.1fs)\n", q0, qb, dt, tAll); fflush(stdout);
  }
  printf("[done] all batches, total compute time %.1fs\n", tAll);
  return 0;
}
