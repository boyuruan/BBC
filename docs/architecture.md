# Architecture

BBC accelerates the result collection and reranking phase for large-k ANN
queries. The repository has four implementation families:

| Family | Location | Collector |
| --- | --- | --- |
| IVF+PQ | `src/baselines/opq` | max heap over approximate PQ scores |
| IVF+PQ+BBC | `src/bbc/opq` | bucketed SoA collector over PQ scores |
| IVF+RaBitQ | `src/baselines/rabitq` | max heap with RaBitQ error-bound pruning |
| IVF+RaBitQ+BBC | `src/bbc/rabitq` | bucketed SoA collector over RaBitQ bounds |

## Query Pipeline

1. Load query vectors and optional transformed query vectors.
2. Select the nearest IVF centroids with `partial_sort`.
3. Build per-probe lookup tables for SIMD approximate scoring.
4. Scan selected inverted lists.
5. Collect candidates.
6. Rerank selected candidates with exact L2 distance.
7. Compare IDs against `top<K>_results.ivecs` for recall reporting.

## BBC Collector

The BBC-enhanced implementations replace the heap with a bucketed
structure-of-arrays buffer. A small sample from early probes estimates the
distance range. Logical buckets describe the distance range; physical buckets
group logical buckets to keep insertion and threshold updates cheap.

The collector maintains a threshold bucket as scanning progresses. Candidates
above the threshold can be ignored or postponed, while candidates below it are
kept for exact reranking.

## Disk-Backed Queries

Disk-backed code keeps index metadata and compact codes in memory. Full vectors
are fetched only for candidates that survive collection. The async paths are
intended to overlap full-vector reads with scanning later probes.
