// Raw 4 KiB random-read bandwidth ceiling for the 10M MS MARCO out-of-core
// runs (base_raw.bin, 4096 B/record). Measures:
//   sync : blocking pread, queue depth 1
//   aio  : libaio with a fixed number of requests in flight (QD)
// Both use O_DIRECT so page cache does not distort the numbers.
//
// usage: disk_bench_4k <file> <sync|aio> <seconds> [qd=64]
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <libaio.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static double now_s(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static uint64_t rng_state = 0x9E3779B97F4A7C15ull;
static uint64_t xorshift(void) { // xorshift64*
  rng_state ^= rng_state >> 12;
  rng_state ^= rng_state << 25;
  rng_state ^= rng_state >> 27;
  return rng_state * 0x2545F4914F6CDD1Dull;
}

int main(int argc, char **argv) {
  if (argc < 4) {
    fprintf(stderr, "usage: %s <file> <sync|aio> <seconds> [qd=64]\n", argv[0]);
    return 2;
  }
  const char *path = argv[1];
  const char *mode = argv[2];
  double seconds = atof(argv[3]);
  int qd = argc > 4 ? atoi(argv[4]) : 64;

  int direct = 1;
  int fd = open(path, O_RDONLY | O_DIRECT);
  if (fd < 0) { // fall back to buffered IO
    direct = 0;
    fd = open(path, O_RDONLY);
    if (fd < 0) {
      perror("open");
      return 1;
    }
  }
  off_t fsize = lseek(fd, 0, SEEK_END);
  uint64_t nrec = (uint64_t)fsize / 4096;
  printf("file=%s size=%.2f GiB records=%lu mode=%s O_DIRECT=%d\n", path,
         (double)fsize / (1ull << 30), (unsigned long)nrec, mode, direct);

  if (strcmp(mode, "sync") == 0) {
    void *buf;
    if (posix_memalign(&buf, 4096, 4096) != 0) return 1;
    uint64_t ios = 0;
    double t0 = now_s(), t1 = t0;
    while (t1 - t0 < seconds) {
      for (int i = 0; i < 1024; ++i) {
        off_t off = (off_t)(xorshift() % nrec) * 4096;
        ssize_t r = pread(fd, buf, 4096, off);
        if (r != 4096) { perror("pread"); return 1; }
      }
      ios += 1024;
      t1 = now_s();
    }
    double el = t1 - t0;
    printf("sync QD=1: %lu ios in %.1f s -> %.0f IOPS, %.2f MiB/s, "
           "avg latency %.1f us\n", (unsigned long)ios, el, ios / el,
           ios / el * 4096 / (1 << 20), el / ios * 1e6);
  } else if (strcmp(mode, "aio") == 0) {
    io_context_t ctx = 0;
    if (io_setup(qd, &ctx) != 0) { perror("io_setup"); return 1; }
    struct iocb *cbs = calloc(qd, sizeof(struct iocb));
    struct iocb **pcbs = calloc(qd, sizeof(struct iocb *));
    struct io_event *evs = calloc(qd, sizeof(struct io_event));
    for (int i = 0; i < qd; ++i) {
      void *buf;
      if (posix_memalign(&buf, 4096, 4096) != 0) return 1;
      io_prep_pread(&cbs[i], fd, buf, 4096, (off_t)(xorshift() % nrec) * 4096);
      pcbs[i] = &cbs[i];
    }
    uint64_t ios = 0;
    double t0 = now_s();
    int submitted = 0, in_flight = 0;
    while (submitted < qd) {
      int r = io_submit(ctx, qd - submitted, pcbs + submitted);
      if (r < 0) { fprintf(stderr, "io_submit: %s\n", strerror(-r)); return 1; }
      submitted += r; in_flight += r;
    }
    double t1 = now_s();
    while (t1 - t0 < seconds) {
      int r = io_getevents(ctx, 1, in_flight, evs, NULL);
      if (r < 0) { fprintf(stderr, "io_getevents: %s\n", strerror(-r)); return 1; }
      for (int i = 0; i < r; ++i) {
        struct iocb *cb = evs[i].obj;
        if ((int64_t)evs[i].res != 4096) { fprintf(stderr, "short read\n"); return 1; }
        io_prep_pread(cb, fd, cb->u.c.buf, 4096, (off_t)(xorshift() % nrec) * 4096);
        pcbs[i] = cb;
      }
      int done = 0;
      while (done < r) {
        int s = io_submit(ctx, r - done, pcbs + done);
        if (s < 0) { fprintf(stderr, "io_submit: %s\n", strerror(-s)); return 1; }
        done += s;
      }
      ios += r;
      t1 = now_s();
    }
    double el = t1 - t0;
    printf("aio QD=%d: %lu ios in %.1f s -> %.0f IOPS, %.2f MiB/s, "
           "implied avg latency %.1f us (QD/IOPS)\n", qd, (unsigned long)ios,
           el, ios / el, ios / el * 4096 / (1 << 20), qd / (ios / el) * 1e6);
  } else {
    fprintf(stderr, "unknown mode %s\n", mode);
    return 2;
  }
  close(fd);
  return 0;
}
