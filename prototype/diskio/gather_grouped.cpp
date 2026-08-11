// Build base_aligned_grouped.fvecs for the 10M MS MARCO out-of-core run.
//
// out[i] = base_raw[list_ids[i]]  (CSR / cluster-stable order, RAW float32,
// 4096 B/record, no per-record headers -- AsyncVectorMap preads at
// local_id * D * 4).
//
// Two-sided IO pattern: sequential writes, reads randomized but sorted within
// each output chunk (libaio, O_DIRECT both sides, < chunk_rows*4KiB RAM).
//
// usage: gather_grouped <base_raw> <list_ids.i32> <out> <N> <D>
//          [chunk_rows=1000000] [qd=256]
#define _GNU_SOURCE
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <libaio.h>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>
#include <chrono>

int main(int argc, char **argv) {
  if (argc < 6) {
    fprintf(stderr,
            "usage: %s <base_raw> <list_ids.i32> <out> <N> <D> "
            "[chunk_rows=1000000] [qd=256]\n", argv[0]);
    return 2;
  }
  const char *base_path = argv[1];
  const char *ids_path = argv[2];
  const char *out_path = argv[3];
  uint64_t N = strtoull(argv[4], nullptr, 10);
  uint64_t D = strtoull(argv[5], nullptr, 10);
  uint64_t chunk_rows = argc > 6 ? strtoull(argv[6], nullptr, 10) : 1000000;
  int qd = argc > 7 ? atoi(argv[7]) : 256;
  const uint64_t rec = D * sizeof(float);

  std::vector<uint32_t> ids(N);
  {
    FILE *f = fopen(ids_path, "rb");
    if (!f) { perror("open list_ids"); return 1; }
    if (fread(ids.data(), 4, N, f) != N) { fprintf(stderr, "short list_ids\n"); return 1; }
    fclose(f);
  }

  int bfd = open(base_path, O_RDONLY | O_DIRECT);
  if (bfd < 0) { perror("open base"); return 1; }
  int ofd = open(out_path, O_WRONLY | O_CREAT | O_TRUNC | O_DIRECT, 0644);
  if (ofd < 0) { perror("open out"); return 1; }

  uint8_t *staging = nullptr;
  if (posix_memalign((void **)&staging, 4096, chunk_rows * rec) != 0) {
    fprintf(stderr, "staging alloc failed\n"); return 1;
  }

  io_context_t ctx = 0;
  if (io_setup(qd, &ctx) != 0) { perror("io_setup"); return 1; }
  std::vector<struct iocb> cbs(qd);
  std::vector<struct iocb *> pcbs(qd);
  std::vector<struct io_event> evs(qd);

  auto t_all = std::chrono::steady_clock::now();
  for (uint64_t i0 = 0; i0 < N; i0 += chunk_rows) {
    auto t0 = std::chrono::steady_clock::now();
    uint64_t i1 = std::min(i0 + chunk_rows, N);
    uint64_t m = i1 - i0;

    // sort this chunk's source ids so the random reads are ascending
    std::vector<std::pair<uint32_t, uint32_t>> order(m);
    for (uint64_t j = 0; j < m; ++j) order[j] = {ids[i0 + j], (uint32_t)j};
    std::sort(order.begin(), order.end());

    // issue reads QD at a time; each read lands at its output position
    uint64_t done = 0;
    while (done < m) {
      uint64_t batch = std::min((uint64_t)qd, m - done);
      for (uint64_t j = 0; j < batch; ++j) {
        uint64_t src = order[done + j].first;
        uint64_t dst = order[done + j].second;
        io_prep_pread(&cbs[j], bfd, staging + dst * rec, rec, (off_t)(src * rec));
        pcbs[j] = &cbs[j];
      }
      uint64_t sub = 0, comp = 0;
      while (comp < batch) {
        while (sub < batch) {
          int r = io_submit(ctx, batch - sub, pcbs.data() + sub);
          if (r > 0) sub += r;
          else if (r == -EAGAIN) break;
          else { fprintf(stderr, "io_submit: %s\n", strerror(-r)); return 1; }
        }
        int r = io_getevents(ctx, 1, batch - sub > 0 ? 1 : (int)(sub - comp),
                             evs.data(), nullptr);
        if (r > 0) {
          for (int e = 0; e < r; ++e)
            if ((int64_t)evs[e].res != (int64_t)rec) {
              fprintf(stderr, "short read\n"); return 1;
            }
          comp += r;
        } else if (r < 0) { fprintf(stderr, "io_getevents: %s\n", strerror(-r)); return 1; }
      }
      done += batch;
    }

    // sequential write of the whole chunk
    uint64_t written = 0;
    while (written < m * rec) {
      size_t want = std::min<uint64_t>(m * rec - written, 256ull << 20);
      ssize_t w = pwrite(ofd, staging + written, want, (off_t)(i0 * rec + written));
      if (w <= 0) { perror("pwrite"); return 1; }
      written += w;
    }
    auto t1 = std::chrono::steady_clock::now();
    fprintf(stderr, "chunk [%lu, %lu): %.1f s\n", (unsigned long)i0,
            (unsigned long)i1, std::chrono::duration<double>(t1 - t0).count());
  }
  fsync(ofd);
  fprintf(stderr, "total %.1f s\n",
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count());
  io_destroy(ctx);
  close(bfd);
  close(ofd);
  free(staging);
  return 0;
}
