# GLOSSARY

Project vocabulary. Entries in **awaiting confirmation** have passed the
adversarial naive-reader loop but are not yet approved by the user; entries in
**confirmed** may be used freely in explanations, docs, and naming.

## Confirmed

(none yet)

## Awaiting confirmation

### GPU BBC query pipeline (sync and async variants)

**What problem it solves in this project**: two separate ones. BBC expands to
Bucket-Based result Collector — the project's name for its histogram-based
top-K collector, described as step 5 below; "the BBC pipeline" means the query
pipeline that uses that collector. (1) In large-K ANN search (K = 10^4 to 10^6
results per query), the final step — picking the K smallest exact distances
out of hundreds of thousands — is normally a sort, and on GPU that sort costs
~10x more than the rest of the collection logic; the BBC collector exists to
make this step O(n) instead. (2) When the raw vectors do not fit in GPU memory
(41 GB at the 10M scale vs 16 GB of VRAM), the exact-distance step must fetch
vectors from outside the card; without an overlapped ("async") fetch pipeline,
the GPU starves behind single-queue disk latency (52 MB/s instead of the
2.0 GB/s the disk can actually do). The GPU implementation lives in
`prototype/gpu_async/` (`proto_largek.cu`, `proto_largek_async.cu`,
`proto_msmarco.cu`); the repository also ships CPU versions of the same
pipeline for comparison. Without these two pieces a GPU large-K system here
either pays ~10x on selection or ~38x on IO.

**What it is**: both variants, at both scales (1M vectors of 128 dimensions;
10M vectors of 1024 dimensions), share one front-end, run entirely on the GPU:

1. Scan: for each query, the GPU scans the probed IVF lists' compressed codes
   (1-bit-per-dimension RaBitQ codes, resident in VRAM) and computes, for every
   candidate vector, two numbers: `est`, an unbiased estimate of its true
   distance to the query, and `lo = est − ε`, the estimate minus a per-vector
   error allowance that the quantization scheme provides. `lo` is a lower bound
   on the true distance (up to the scheme's probabilistic error control), and
   by construction `lo ≤ est` pointwise.
2. Threshold: a per-query histogram of `est` (4096 bins between the candidates'
   min and max estimate) yields a threshold tau chosen so that roughly M4
   candidates have `est ≤ tau`; M4 is the work/recall knob.
3. Bound-prune: keep candidates with `lo ≤ tau`, discard the rest. Because
   `lo ≤ est`, every candidate counted under the histogram's threshold passes,
   plus extra ones whose `est` exceeds tau but whose `lo` does not — so the
   survivor count always exceeds M4 (in the example below: tau at M4=200,000,
   survivors 319,666). The prune is sound up to the same probabilistic error
   control as `lo`: a discarded candidate's true distance is, with high
   probability, above tau. The survivors are typically 6-20x fewer than the
   scanned candidates.
4. Rerank: the survivors' raw (uncompressed) vectors are fetched and their
   exact L2 distances to the query are computed.
5. Collect (this is the BBC part): the exact distances are histogrammed into
   4096 bins between their min and max; bins are walked from the smallest until
   the cumulative count reaches K, which identifies the crossing bin; then a
   second linear pass over the exact distances emits every vector whose
   distance falls at or below the crossing bin's upper edge — two O(n) passes
   plus the bin walk, no sort anywhere.

"sync" and "async" describe where the raw vectors live and how step 4 gets
them:

- At 1M (raw = 512 MB): sync = raw vectors are loaded into VRAM like
  everything else, and rerank reads VRAM directly. async = raw vectors stay in
  pinned host RAM (page-locked memory the GPU can copy from without CPU
  involvement), and survivor vectors cross the PCIe bus on demand, using the
  same block/stream machinery as at 10M (query blocks of 64, 4 transfer
  streams, staged copies with rerank kernels behind them). At this scale async
  is deliberately self-inflicted: the raw data fits VRAM, but it is kept
  outside on purpose to emulate the 10M regime and to measure the fetch path's
  overlap mechanics before building the real thing.
- At 10M (raw = 41 GB, fits neither VRAM nor the 30 GB host RAM): sync = for
  each chunk of survivors, a blocking disk read (single outstanding request,
  O_DIRECT) brings vectors into a staging buffer, then a copy to VRAM, then
  rerank — strictly serial. async = the OS async-IO interface (libaio, 64
  outstanding requests, O_DIRECT) reads survivor vectors into a ring of pinned
  staging slots; each full slot is copied to the GPU on one of 4 CUDA streams
  with the rerank kernel launched right behind the copy, and queries are
  processed in blocks of 4 so that one block's scan overlaps the previous
  block's transfers.
- The two modes share the same scan, prune, rerank, and collector code and the
  same survivor set, so their recalls are bit-identical; only the IO strategy
  differs.

**Why this choice**: for the collector, the plain GPU alternative is a
segmented radix sort (cub) of all exact distances per query; measured on this
project it takes 16 ms where the histogram collector takes 1.6 ms — a 10x
collector speedup, though at 1M the collector is only ~7% of end-to-end time
because the scan dominates. For the IO side, "just load everything" is
impossible at 41 GB, so fetch-on-demand is forced; the only question is
overlap. Measured overlap is worth 35-38x end-to-end — on the GPU pipeline
described here, and also on the repository's CPU versions of the same pipeline
(blocking reads vs libaio), which exist precisely to make this a controlled
comparison.

**Boundaries**: recall is lost in three places, and they are measured
separately: (a) the IVF probing itself only contains a fraction of the true
top-K (the "ceiling", 0.9885 at K=100K and 0.9395 at K=1M for this probing
depth); (b) the bound-prune discards a few true members when their `lo` slack
fails — this is what M4 controls, and setting it too small collapses recall
(at K=1M, M4=500,000 gives recall 0.69 against the 0.94 ceiling); (c) the
collector's bin granularity — this share was isolated by running the sort and
the histogram collector on the same survivor sets from the 1M dataset: 0.9089
(histogram) vs 0.9103 (sort), i.e. the BBC collector itself costs about
0.1-0.2 recall points. The collector also emits slightly more than K results
(the whole crossing bin is gathered) and needs a min/max pass over the exact
distances first. The async pipeline is pure overhead when data fits: at 1M it
runs 8x slower than sync because PCIe is much slower than VRAM. At 10M the
whole design is disk-bound: the GPU scan (~30 ms per query) and the PCIe link
(12.5 GB/s capable, 2.0 GB/s used) are both starved by the NVMe, so the disk
sets the ceiling. Two per-query buffer caps must be sized above reality or
results are silently truncated: MAXC (candidates scanned per query) and SUP
(survivors per query).

**A small numeric example**: one query at 10M, K=100,000 (1024-dimensional
float32 vectors: 128-byte code, 4 KB raw). Scan reads 6.1M candidates and
their estimates; the histogram picks tau at M4=200,000; bound-prune keeps
319,666 survivors (200,000 from the est-threshold plus 119,666 more admitted
via the `lo` slack). Rerank must fetch 319,666 x 4 KB = 1.31 GB of raw
vectors: the sync mode spends ~25 s (52 MB/s blocking disk), the async mode
~0.66 s (2.0 GB/s), both computing identical exact distances. The collector
then bins those 319,666 distances into 4096 bins between min and max,
accumulates bin counts from the smallest until the running total passes
100,000 — say the crossing happens at bin 41 — and a second pass emits every
vector with distance at most bin 41's upper edge, producing the top-100,000
(plus a small bin-granularity surplus) without ever sorting the 319,666
values.

**The standard name**: the collector is histogram-based selection ("bucket
select"; the same family as selection-by-sampling and distributional top-k);
BBC is this project's name for it. The IO architecture is out-of-core /
disk-resident ANN with asynchronous I/O (the DiskANN / SPANN lineage) plus
CUDA stream overlap, i.e. software pipelining. The 1-bit estimator is RaBitQ
(arXiv:2405.12497). Useful searches: "histogram-based top-k selection",
"out-of-core ANN asynchronous IO", "RaBitQ quantization".
