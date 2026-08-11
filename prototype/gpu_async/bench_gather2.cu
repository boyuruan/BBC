// Isolate why the real gather is slow: pinned vs malloc src/dst, omp active check.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <vector>
#include <random>
#include <omp.h>
#include <cuda_runtime.h>

static const size_t D = 128;
int main() {
  size_t N = 1000000;
  size_t src_floats = N * D;
  float *mm = (float*)aligned_alloc(64, src_floats * 4);
  float *pm; cudaHostAlloc((void**)&pm, src_floats * 4, cudaHostAllocDefault);
  for (size_t i = 0; i < src_floats; ++i) { mm[i] = pm[i] = (float)i * 1e-6f; }

  size_t total_vec = 8800000;   // ~8.8M vectors = 4.5GB per measurement
  std::vector<int> ids(total_vec);
  std::mt19937 rng(42);
  for (auto& x : ids) ids[&x - ids.data()] = (int)(rng() % N);

  const size_t CH = 2048, SLOTS = 8;
  float *md = (float*)aligned_alloc(64, SLOTS * CH * D * 4);
  float *pd; cudaHostAlloc((void**)&pd, SLOTS * CH * D * 4, cudaHostAllocDefault);

  printf("omp max threads: %d\n", omp_get_max_threads());
  struct Cfg { const char* name; float* src; float* dst; };
  Cfg cfgs[4] = {{"malloc->malloc", mm, md}, {"pinned->malloc", pm, md},
                 {"malloc->pinned", mm, pd}, {"pinned->pinned", pm, pd}};
  for (int T : {1, 8, 32}) {
    omp_set_num_threads(T);
    for (auto& c : cfgs) {
      auto t0 = std::chrono::steady_clock::now();
      for (size_t cc = 0; cc < total_vec / CH; ++cc) {
        float* d = c.dst + (cc % SLOTS) * CH * D;
        const int* id = ids.data() + cc * CH;
        #pragma omp parallel for schedule(static)
        for (size_t j = 0; j < CH; ++j) memcpy(d + j * D, c.src + (size_t)id[j] * D, D * 4);
      }
      double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      printf("T=%2d %-16s %6.2f GB/s\n", T, c.name, total_vec * D * 4 / 1e9 / t);
    }
  }
  return 0;
}
