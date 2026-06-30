# async vs sync disk IO — IVF-PQ & IVF-RaBitQ (codes in RAM, raw vectors on disk)

A controlled CPU prototype of the BBC `improved_search_on_disk_asy` mechanism:
compact codes (PQ or RaBitQ) live in RAM; raw float vectors live in an **O_DIRECT
disk file** (`base_raw.bin`, 512 B/record = one logical block). Per query: scan
probed clusters in RAM → top-CB survivors → **fetch their raw vectors from disk** →
exact L2 rerank → top-k. The only thing that varies is the fetch path:
- **sync** — one blocking O_DIRECT `pread` per survivor (serial, latency-bound).
- **async** — `libaio`: submit all survivor reads (up to QD=512 in flight), reap
  (batched, IOPS-bound) — the `AsyncVectorMap` idea.

`prep_diskio.py` (WIT1M, shared IVF) → `diskio_bench.cpp` (native g++ + libaio).
O_DIRECT is REQUIRED: WIT1M raw (512 MB) fits RAM, so without it both modes would
hit the page cache and measure nothing. CB=1000 survivors/query, 300 queries.

## Results (RTX 4090 Laptop box, NVMe ext4, 512 B O_DIRECT random reads)

```
IVF-PQ                 lat/q      QPS    recall@100   async/sync QPS
  sync   T=1          52.6 ms     19.0    0.8810
  async  T=1           2.9 ms    339.8    0.8810        18.0×
  sync   T=8          48.5 ms    160.2    0.8810
  async  T=8           7.9 ms    901.3    0.8810         5.6×
  sync   T=32         64.8 ms    442.8    0.8810
  async  T=32         31.4 ms    896.4    0.8810         2.0×

IVF-RaBitQ             lat/q      QPS    recall@100   async/sync QPS
  sync   T=1          57.1 ms     17.5    0.8938
  async  T=1           4.6 ms    212.9    0.8938        12.2×
  sync   T=8          51.7 ms    150.0    0.8938
  async  T=8           9.2 ms    778.9    0.8938         5.2×
  sync   T=32         69.2 ms    410.5    0.8938
  async  T=32         31.7 ms    846.7    0.8938         2.1×
```

Recall is identical between sync and async (same survivors, same rerank) — the
fetch path is the only difference.

## Findings

1. **Async IO buys a large end-to-end win when raw vectors are on disk — for BOTH
   families.** At single thread: **PQ 18×, RaBitQ 12× QPS**, and per-query latency
   collapses from ~53–57 ms to ~3–5 ms. Mechanism: fetching 1000 survivors serially
   (sync) is latency-bound (~50 µs × 1000 ≈ 50 ms); `libaio` issues them all at once
   so the NVMe services them in parallel up to its random-read **IOPS ceiling**.

2. **The win shrinks with thread count: ~12–18× (T=1) → ~5× (T=8) → ~2× (T=32).**
   At high thread count, running many queries concurrently *also* drives device
   IOPS, so async's marginal advantage shrinks — exactly the concurrency caveat
   from the DiskANN async line (`BBC-async`) and the earlier analysis. But it does
   **not vanish** here (still ~2× at T=32, and async hits the device ceiling at T=8
   while sync never catches it) because each query fetches a *large* batch (1000),
   so per-query batching adds parallelism beyond what 32 threads alone provide.

3. **Async wins on per-query LATENCY at every thread count** (e.g. T=32: 31 ms vs
   65 ms ≈ 2×): each query's fetch is batched rather than serialized, regardless of
   how many queries run in parallel.

4. **Both families behave the same on the IO axis** (the fetch is quantization-
   independent). RaBitQ's async-T1 win is a bit smaller (12× vs 18×) only because
   its scan is heavier (bit-popcount rotation): once async makes the fetch cheap,
   the ~1.7 ms heavier RaBitQ scan becomes a larger fixed fraction (async-T1 latency
   4.6 ms vs PQ 2.9 ms).

5. **512 B random reads are IOPS-bound, not bandwidth-bound.** Async plateaus at
   ~900 QPS × 1000 reads ≈ **900k IOPS**, near a Gen4 NVMe's random-read ceiling;
   sync stays latency-bound and never reaches it.

## Honest caveats / scope

- Controlled prototype faithful to the *mechanism* (codes-in-RAM / raw-on-disk
  fetch, sync vs libaio), not the repo's exact BBC binary. Survivor selection is a
  simple top-CB by approx distance (not the full BBC bucket collector) — irrelevant
  to the IO comparison since both modes fetch the same set.
- O_DIRECT bypasses the OS page cache (real device reads); the device's own DRAM
  cache may serve some reads, but it affects sync and async equally so the *ratio*
  is the signal. Survivors differ per query, so reads are spread over the 512 MB
  file.
- The async win scales with the survivor count (more reads/query → larger sync
  penalty). CB=1000 here; a CB sweep would push the single-thread ratio higher.

## Reproduce
```sh
# prep (in the CUDA container, has faiss/numpy): writes codes + base_raw.bin to this dir
docker run --rm -v /home/ruanboyu/annlite-data-hetero:/data:ro \
  -v $PWD:/work/diskio bbc-gpu-async:latest python3 /work/diskio/prep_diskio.py
# bench (native, needs libaio-dev; O_DIRECT requires a real disk, NOT tmpfs)
g++ -O3 -march=native -std=c++17 -pthread -o diskio_bench diskio_bench.cpp -laio
./diskio_bench -cb 1000 -n 300
```
