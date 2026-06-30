# GPU + async-IO 1M prototype

A minimal, self-contained prototype validating the **"boundary B" overlap** from
`docs/gpu-async-io.md`: on a 1M dataset, scan compact PQ codes on the GPU, then
stream the survivors' **raw vectors from host memory to the GPU** (emulating the
10M case where they do not fit in VRAM) and rerank — overlapping the PCIe
transfer with compute via CUDA streams.

Runs entirely inside a GPU-enabled Docker container.

## What it does

- **Data**: WIT1M (1,000,000 × 128-d OpenAI embeddings, L2).
- **prep.py** (faiss-cpu): build IVF-PQ (nlist=8192, M=16, nbits=8, residual PQ),
  export raw arrays + exact top-100 ground truth.
- **proto.cu** (CUDA, sm_89): GPU pipeline `scan → select → gather → rerank`,
  comparing four data paths for the rerank-vector transfer:
  | path | meaning |
  | --- | --- |
  | `[VRAM]` | vectors resident in device memory — no PCIe, compute lower bound |
  | `[COPY x1]` | pinned host + `cudaMemcpyAsync`, single stream (PCIe serialized) |
  | `[COPY xN]` | pinned host + `cudaMemcpyAsync`, N streams (**PCIe overlapped — the design**) |
  | `[ZEROCOPY xN]` | kernel reads host-mapped memory directly (anti-pattern, for contrast) |

## Run

```bash
cd prototype/gpu_async
BBC_DATA_DIR=/home/ruanboyu/annlite-data-hetero ./run.sh
```

`run.sh` builds the image, runs `prep.py` (skipped if `index/meta.txt` exists),
compiles `proto.cu`, and runs it — all in the container with `--gpus all`.

## Measured results (RTX 4090 Laptop, 16 GB, this machine)

```
recall@100  ADC-only (no rerank) : 0.4200
recall@100  exact rerank         : 0.5681
scan   (ADC LUT + list scan)     :   1.982 ms   (1000 queries)
select (top-256 per query)       :   4.659 ms
host gather survivor vecs (CPU)  :  16.668 ms

rerank-vector transfer + exact L2 + top-k:
  [VRAM]        resident device   :   0.657 ms   (no PCIe; lower bound)
  [COPY  x1]    pinned memcpyAsync:  11.070 ms   (PCIe serialized)
  [COPY  x4]    pinned memcpyAsync:   7.841 ms   (PCIe OVERLAPPED)
  [ZEROCOPY x4] mapped host reads :  354.396 ms

overlap recovery: COPYx1 -> COPYx4 = 1.41x; gap to VRAM closed = 31%
H2D bandwidth: explicit pinned = 12.7 GB/s  vs  zero-copy = 0.37 GB/s  (34x)
end-to-end (scan+select+gather+overlap rerank): 31.2 ms -> ~32,100 queries/s
```

## Findings (what this teaches us for the real design)

1. **The overlap mechanism works**: multi-stream `cudaMemcpyAsync` of rerank
   vectors overlapping compute gives **1.41×** and closes 31% of the gap to the
   no-PCIe lower bound. Modest *because the phase is PCIe-bound* (copy ~10 ms ≫
   rerank compute 0.66 ms), so overlap can only hide the small compute part.
   This empirically confirms `gpu-async-io.md` R1: **PQ rerank on this hardware
   is data-movement-bound, not compute-bound.**

2. **Zero-copy mapped memory is the wrong tool** (34× slower, 0.37 GB/s): scattered
   per-thread 4-byte reads over PCIe never coalesce into bulk DMA. The realistic
   path is **explicit pinned + `cudaMemcpyAsync`** (12.7 GB/s — the real link
   bandwidth on this laptop). Reinforces "don't rely on GDS/zero-copy here".

3. **The host gather (16.7 ms) is the single biggest rerank cost** — bigger than
   the PCIe copy itself. Scatter-gathering survivor vectors by id from a 512 MB
   host pool is ~7.7 GB/s of random access; at true 10M it becomes **disk** random
   reads (the libaio/io_uring `AsyncVectorMap` path). This is exactly why the
   design must (a) **reduce the number of reranked candidates** (BBC's lever),
   and (b) **dedup survivor ids across the whole batch** (R4) — both cut bytes
   moved, which is the bottleneck.

## Collector experiment — can we reduce data movement? (direction 1)

Replaced the placeholder select with two BBC-aligned levers and measured them.

**(a) Batch-level survivor dedup (lossless).** Queries probing nearby lists share
base vectors, so the same raw vector is fetched many times. Fetching each *unique*
vector once instead of `nq*CB` times:

```
survivor (query,vector) pairs : 256000
unique vectors to fetch       : 217683   (1.18x fewer -> 15% less data moved)
data moved host->GPU          : 131.1 MB -> 111.5 MB
host gather                   : 17.09 ms -> 14.00 ms
rerank phase (copy+rerank)    :  7.82 ms ->  9.15 ms   (slightly worse, see below)
recall@100                    : 0.5680  -> 0.5680      (identical -> lossless)
```

- **15% reduction at 1000 queries** — modest because diverse queries don't overlap
  much. The overlap **grows with batch size**; at the paper's batch=10^4 it would be
  far higher. 15% is a floor, not a ceiling.
- **Dedup conflicts with overlap**: a deduplicated vector may be referenced by any
  query, so *all* unique vectors must arrive before rerank starts (a barrier),
  which sacrifices the streaming overlap. Net was a small end-to-end win
  (31.5 -> 29.8 ms) coming mostly from the cheaper host gather, not the transfer.

**(b) Rerank-budget (CB) frontier — the collector's real data-movement knob.**

```
   cb   unique_vecs   data_MB(dedup)   recall@100
   16       15801           8.1          0.1239
   32       31275          16.0          0.2123
   64       61181          31.3          0.3334
  128      117344          60.1          0.4654
  192      169421          86.7          0.5308
  256      217683         111.5          0.5684   <- still climbing, no plateau
```

- Recall scales **almost linearly with candidates reranked** and has **not
  plateaued** at CB=256. So in this PQ regime you **cannot cut data movement by
  reranking fewer without losing recall** — there is no free knee.

**Conclusion (honest).** For IVF-PQ, host->GPU data movement is **recall-bound**:
the number of raw vectors you must rerank is set by the recall target and the
quantization quality, not by collector cleverness. Dedup helps a bounded, batch-
dependent amount (~15% here). The real way to cut this data movement is to **not
move raw vectors at all** — i.e. multi-bit RaBitQ ex-codes resident in VRAM (the
RaBitQ path), or better codes so fewer candidates suffice. This is exactly why the
RaBitQ family (no raw rerank) is the more promising GPU target, consistent with
`docs/gpu-ivfpq.md §6` and `docs/gpu-feasibility.md`.

## RaBitQ vs PQ — does a lower bound cut fetches? (`rabitq_compare.py`)

Same IVF / same probed candidate sets (avg 2742 candidates/query, 16 bytes/vec for
both codes). The only difference is how each decides what to rerank (= fetch).
Candidate-set ceiling recall@100 (rerank everything exactly) = **0.6325**.

```
fixed-budget rerank (blind top-N by approx dist):
 budget N | PQ recall | RaBitQ recall      (RaBitQ's estimate alone is a bit better)
      128 |   0.4625  |   0.5174
      256 |   0.5655  |   0.6019
      512 |   0.6181  |   0.6284
     1024 |   0.6310  |   0.6322

RaBitQ BOUND collector (lossless prune by lower bound; conf c is the recall knob):
 conf c | avg reranks | recall@100   data/query
   1.0  |    346      |   0.6167     0.18 MB
   2.0  |    645      |   0.6307     0.33 MB
   2.5  |    845      |   0.6324     0.43 MB   <- reaches the exact ceiling
   3.0  |   1069      |   0.6324     0.55 MB
```

**Findings — confirms "the bound reduces fetches, and it's about tightness":**

1. **The bound genuinely reduces fetches losslessly.** At conf c=2.5 the collector
   reaches the **exact ceiling recall (0.6324 ≈ 0.6325)** while reranking only
   **845 of 2742** candidates — i.e. it *proves* it can skip ~1900 candidates. To
   **guarantee** that same ceiling, PQ (no usable bound) must rerank **all 2742**.
   → **~2.6–3.2× fewer fetches at the ceiling = ~0.43 MB vs 1.40 MB/query (~69% less data moved).**

2. **The advantage is largest near the ceiling, smaller below it.** At a lower
   target (~0.617) RaBitQ-bound fetches 346 vs PQ's ~512 → ~1.5×. PQ's blind budget
   needs a long tail of fetches to catch the last few true neighbors; the bound
   fetches only those it cannot rule out.

3. **`conf c` is the recall/cost knob** and shows the bound's validity: c≥2.5 is
   lossless (hits ceiling); c=1.0 is too tight (0.617 < ceiling — prunes a few true
   neighbors). Tune c to "lossless" and you get the minimal fetch set.

4. **Part of RaBitQ's edge is just a better estimate** (fixed-budget RaBitQ beats PQ
   by ~3–5 recall points at equal N). The *bound* adds the extra, structural ability
   to prune losslessly toward the ceiling — which PQ lacks. This is "tightness, not
   existence": PQ *could* get a triangle-inequality bound (`d(q,o) ≥ d(q,ô) − ‖o−ô‖`)
   by storing per-vector quantization error, but at 16 B/vec that bound is too loose
   to prune much. RaBitQ's bound is data-adaptive and concentrated by the random
   rotation — tight by design.

**Bottom line**: in the GPU+async-IO setting where fetches = data movement = the
bottleneck, RaBitQ's tight bound cuts the data moved ~2.6× at matched (ceiling)
recall, losslessly — exactly the lever PQ cannot pull. This is why the RaBitQ family
is the better GPU target (consistent with `docs/gpu-ivfpq.md`, `docs/gpu-async-io.md`).

## Large-k (top-10000) GPU: w/o BBC vs w BBC — STRICT collector comparison

Operating point: nlist=2048, nprobe=600 → ~285k candidates/query, recall@10000
ceiling ~0.93. Both systems run an IDENTICAL pipeline (scan RaBitQ est+lower
bound → bound-prune rerank set {lo ≤ τ} → exact L2 → same superset) and differ
ONLY in how top-10000 is selected from the reranked superset:
`prep_largek.py` + `proto_largek.cu`.

```
common (scan + bound-prune rerank): 220.06 ms, 43951 reranks/query (15.4% of 285262)

                  collector   latency/query   QPS      recall@10000
w/o BBC (sort)    16.0 ms      0.236 ms       4236       0.9103
w  BBC  (bucket)   1.6 ms      0.222 ms       4511       0.9089

collector speedup (sort -> bucket): 9.96x ;  end-to-end: 1.06x
```

**Findings (the turn-1 tension, nailed with data):**

1. **BBC's bucket collector beats sorting ~10× on the collection step** — its core
   thesis holds even on GPU. (The "sort" here is the strong GPU baseline; the
   repo's actual heap baseline would be even slower on GPU, so 10× is conservative
   for BBC.)
2. **But end-to-end the GPU gain is only ~6%**, because GPU latency is dominated by
   the **scan of ~285k candidates (220 ms, ~93%)**, identical for both systems. The
   collector is a thin ~7% slice, so a 10× collector speedup barely moves the total.
3. **BBC's advantage is CPU-centric.** On CPU the collector (a 10000-element heap)
   is a major cost and there is no massively-parallel scan, so BBC's reported gains
   are up to 3.8×. On GPU the scan is so cheap that the collector stops being the
   bottleneck → BBC shrinks to marginal. This is exactly the GPU-vs-collector
   tension flagged at the very start of this investigation.

Caveat: the scan kernel here is not maximally optimized; a faster scan would raise
the collector's share and thus BBC's relative end-to-end benefit somewhat — but the
scan inherently touches far more data (285k) than the collector (44k), so BBC's
end-to-end GPU benefit stays modest. The CPU pair (systems 1,2) is next and should
show BBC's large-k advantage in its native, collector-bound regime.

## Scope / caveats

- This validates the **host→GPU (boundary B)** leg with raw vectors in host RAM.
  The **NVMe→host (boundary A)** leg is the repo's existing `AsyncVectorMap`
  (libaio/io_uring) and is not re-implemented here.
- Raw vectors at 1M (512 MB) actually fit VRAM; we keep them in host *on purpose*
  to emulate the 10M regime (40 GB, doesn't fit).
- Recall (0.568) is modest — a small PQ (M=16) at aggressive nprobe/CB. The
  prototype targets the *transfer/overlap mechanics*, not recall tuning; raising
  nprobe / CB / M lifts it but does not change the overlap conclusions.
- `select` uses a full bitonic sort of MAXC=8192 per query — a placeholder; the
  large-k GPU collector (the research wedge) is out of scope for this prototype.
