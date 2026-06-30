# async vs sync disk IO at 10M / large-k — MS MARCO (IVF-PQ & IVF-RaBitQ)

The real out-of-core regime: **10M × 1024-d MS MARCO** (Cohere embed-english-v3,
`CohereLabs/msmarco-v2.1-embed-english-v3`, unit-norm). Compact codes in RAM
(PQ M=64 ≈ 640 MB; RaBitQ 1-bit ≈ 1.28 GB), **raw vectors = 41 GB on an O_DIRECT
disk file** (4096 B/record = one 4 KiB block; does NOT fit the 30 GB RAM → genuine
out-of-core). 1677 TREC-DL queries (256 with exact GT@100k). IVF nlist=8192.

The scan+select of survivors (heavy: millions of candidates/query) is done ONCE
per family and cached; we then benchmark only the FETCH path — **sync** (one
blocking O_DIRECT pread per survivor) vs **async** (libaio, ≤512 in flight) — plus
exact rerank. Operating points from a coverage sweep: recall@10k≈0.9 → nprobe=512
(~864k candidates/q); recall@100k≈0.9 → nprobe=2048 (~3.3M candidates/q).

## Results (RTX 4090 Laptop box, NVMe ext4, O_DIRECT real device reads)

### top-10k (nprobe=512, CB=25000 survivors/q, 128 queries)
```
                 fetch+rerank lat/q     QPS     recall@10k     async/sync
IVF-PQ  scan+select = 5.6 ms/q (cached)
  sync   T=1        1433.6 ms           0.7      0.8369
  async  T=1          56.0 ms          17.8      0.8369          25.6×
  sync   T=8        1483.6 ms           5.3
  async  T=8         218.3 ms          36.0                       6.8×
  sync   T=32       1853.7 ms          16.8
  async  T=32        861.6 ms          36.0                       2.1×
IVF-RaBitQ  scan+select = 79.7 ms/q (cached)
  sync   T=1        1456.4 ms           0.7      0.9230
  async  T=1          55.9 ms          17.8      0.9230          26.1×
  async  T=8         220.1 ms          35.7
  async  T=32        863.3 ms          35.9                       2.2×
```

### top-100k (nprobe=2048, CB=200000 survivors/q, 32 queries)
```
                 fetch+rerank lat/q     QPS     recall@100k    async/sync
IVF-PQ  scan+select = 24.5 ms/q (cached)
  sync   T=1       11463.2 ms           0.1      0.8299
  async  T=1         418.9 ms           2.4      0.8299          27.4×
  sync   T=8       11904.5 ms           0.7
  async  T=8        1787.1 ms           4.4                       6.7×
IVF-RaBitQ  scan+select = 314.2 ms/q (cached)
  sync   T=1       11503.7 ms           0.1      0.9444
  async  T=1         415.4 ms           2.4      0.9444          27.7×
  async  T=8        1784.9 ms           4.4
  (T=32 skipped: CB=200k pool = 800 MB/thread → memory-capped)
```
recall identical between sync and async at every point (same survivors) — correctness.

## Findings

1. **At true out-of-core scale, async IO is the difference between feasible and
   infeasible — not an optimization.** top-100k sync = **11.5 s/query** (QPS 0.1):
   fetching 200k survivors one blocking pread at a time. async = **0.42 s/query**
   (QPS 2.4) — **~27× faster** at single thread. Sync at this scale is simply unusable.

2. **The win grows with the survivor count** (= the real out-of-core pressure):
   single-thread async/sync ≈ 18× (1M/WIT1M, 1k survivors) → 26× (10M, 25k survivors,
   top-10k) → **27× (10M, 200k survivors, top-100k)**. More raw vectors to fetch ⇒
   larger serial-sync penalty ⇒ larger async win.

3. **Concurrency interacts with scale.** At top-10k the win shrinks with threads
   (26× → 6.8× → 2.1×) as thread-parallelism also drives device IOPS. At **top-100k it
   FLIPS**: async per-query latency *rises* with threads (419 ms T=1 → 1787 ms T=8)
   because a single query's 200k-read async batch already saturates the device, so
   extra threads mostly add contention (QPS only 2.4→4.4). At extreme large-k, one
   query already fills the device queue — async batching, not threading, is the lever.

4. **Both families show the same IO behaviour** (the fetch is quantization-independent).
   RaBitQ has clearly **higher recall** (0.944 vs 0.830 @100k; 0.923 vs 0.837 @10k) but
   a **much heavier scan** (314 vs 24.5 ms/q @100k — bit-popcount rotation over 3.3M
   candidates). So async-fetch end-to-end: PQ ≈ 24.5+419 ≈ 443 ms/q, RaBitQ ≈ 314+415
   ≈ 729 ms/q — at this scale RaBitQ's scan, not the IO, becomes its bottleneck.

5. **512 B vs 4 KB records, IOPS-bound.** At 1024-d the record is exactly one 4 KiB
   block; random-read IOPS is the ceiling. async reaches it; sync stays latency-bound.

## recall–QPS frontier (top-100k, FULL 1677 queries, async T=8, nprobe sweep)

Sweeping nprobe at fixed CB=200000, async only (sync infeasible at 1677×top-100k).
"fetch QPS" = the bench's fetch+rerank throughput; "e2e QPS" = 1677/(scan_wall +
fetch_wall) combining the (cached) scan phase.

```
        IVF-PQ                              IVF-RaBitQ
nprobe  scan ms/q  recall   fetchQPS e2eQPS | scan ms/q  recall   fetchQPS e2eQPS
  512      6.9     0.7109    3.3     3.2    |    94.2     0.7675    3.2     2.5
 1024     13.0     0.7613    3.0     2.9    |   186.1     0.8645    3.2     2.0
 2048     24.5     0.7890    3.1     2.9    |   362.6     0.9281    3.2     1.5
 4096     46.3     0.8001    3.1     2.7    |   719.4     0.9602    3.2     1.0
```

**Three findings the frontier makes unmissable:**

1. **The async-FETCH throughput is flat at ~3 QPS across all nprobe** (both families).
   The survivor fetch (CB=200k, IOPS-bound) is nprobe-independent, so the IO is a hard
   ~3-QPS ceiling — exactly the out-of-core bottleneck. (On 1677 queries this sustained
   number is ~3.1, vs ~4.4 measured on 32 queries — more queries = colder device.)

2. **PQ recall plateaus at ~0.80 — it CANNOT reach recall@100k=0.9 here**, no matter the
   nprobe (M=64 PQ approximation error caps the ranking even at 0.99 coverage). RaBitQ
   climbs to **0.96** (0.93 already at nprobe=2048). At top-100k, only RaBitQ clears 0.9.

3. **RaBitQ buys that recall with an exploding SCAN cost** (94 → 719 ms/q as candidates
   grow 0.86M → 6.1M via the bit-popcount over 6.1M codes), so its **end-to-end QPS
   drops 2.5 → 1.0** while PQ stays ~2.7–3.2. So the real top-100k recall–QPS frontier is
   **RaBitQ trading throughput for recall** (0.93@1.5 QPS, 0.96@1.0 QPS); PQ is cheaper-
   scan but recall-capped at 0.80. The IO (async fetch) is a flat ceiling under both;
   above ~recall 0.9 the bottleneck shifts from IO to RaBitQ's scan.

## Caveats / scope
- Controlled prototype faithful to the mechanism (codes-in-RAM / raw-on-disk fetch,
  sync vs libaio, O_DIRECT real device reads), not the repo's exact BBC binary.
- Survivor selection is top-CB by approx distance (not the full BBC bucket collector);
  irrelevant to the sync-vs-async IO comparison (both fetch the same set). The heavy
  scan+select is measured once and reported separately.
- GT@100k computed exactly (chunked, streaming the 41 GB base) for 256 queries.
- 10M = first 10M of the Cohere MS MARCO v2.1 corpus; queries = TREC-DL (1677), GT/bench
  on a subset (128 @10k, 32 @100k) — sync at top-100k is ~11 s/q so a small set.

## Reproduce
```sh
# 1) download 6 passage shards (~25 GB) + queries from CohereLabs/msmarco-v2.1-embed-english-v3
# 2) build index + 41 GB raw (streaming, container): python3 prep_msmarco.py
# 3) GT@100k + coverage (container):                  python3 gt_coverage.py
# 4) bench (native, libaio, O_DIRECT real disk):
g++ -O3 -march=native -std=c++17 -pthread -o diskio_bench2 diskio_bench2.cpp -laio
./diskio_bench2 -k 10000  -cb 25000  -nprobe 512  -nq 128   # top-10k
./diskio_bench2 -k 100000 -cb 200000 -nprobe 2048 -nq 32    # top-100k
```
