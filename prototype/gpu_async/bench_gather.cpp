// Host-gather microbenchmark: random 512B vectors from a 512MB src,
// measuring achievable aggregate gather bandwidth vs strategy/threads.
//   mode A: per-chunk omp fork-join (parallel over vectors inside a chunk)
//   mode B: chunk-level parallelism (parallel over chunks, serial fill inside)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <vector>
#include <random>
#include <algorithm>
#include <omp.h>

static const size_t SRC_MB = 512, D = 128;
int main(int argc, char** argv) {
  size_t src_floats = SRC_MB * 1024 * 1024 / 4;
  size_t N = src_floats / D;                    // 1M vectors
  float* src = (float*)aligned_alloc(64, src_floats * 4);
  for (size_t i = 0; i < src_floats; ++i) src[i] = (float)i * 1e-6f;

  size_t total_vec = 44000000;                  // ~44M survivors like the real run
  std::vector<int> ids(total_vec);
  std::mt19937 rng(42);
  for (auto& x : ids) x = (int)(rng() % N);

  const int SLOTS = 8;
  for (int T : {1, 4, 8, 16, 32}) {
    omp_set_num_threads(T);
    for (size_t CH : {2048ul, 8192ul, 16384ul}) {
      size_t chunk_bytes = CH * D * 4;
      float* dst = (float*)aligned_alloc(64, SLOTS * chunk_bytes);
      // ---- mode A: fork-join inside each chunk ----
      auto t0 = std::chrono::steady_clock::now();
      for (size_t c = 0; c < total_vec / CH; ++c) {
        float* d = dst + (c % SLOTS) * CH * D;
        const int* id = ids.data() + c * CH;
        #pragma omp parallel for schedule(static)
        for (size_t j = 0; j < CH; ++j) memcpy(d + j * D, src + (size_t)id[j] * D, D * 4);
      }
      double ta = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      // ---- mode B: parallel over chunks ----
      t0 = std::chrono::steady_clock::now();
      #pragma omp parallel for schedule(static)
      for (size_t c = 0; c < total_vec / CH; ++c) {
        float* d = dst + (c % SLOTS) * CH * D;
        const int* id = ids.data() + c * CH;
        for (size_t j = 0; j < CH; ++j) memcpy(d + j * D, src + (size_t)id[j] * D, D * 4);
      }
      double tb = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      double gb = total_vec * D * 4 / 1e9;
      printf("T=%2d CH=%5zu  A(forkjoin)=%6.2f GB/s   B(chunk-par)=%6.2f GB/s\n",
             T, CH, gb / ta, gb / tb);
      free(dst);
    }
  }
  return 0;
}
