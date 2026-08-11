# GaussVector IVF-BBC Subindex Port

This directory contains the first production-port implementation of the
independent IVF-BBC subindex layers.

The implementation is intentionally isolated from the legacy BBC components
already present in the target repository. Its source of truth is the OPQ BBC
algorithm in this repository and the reconstructed public production IVF
contract documented in
`docs/ivf-bbc-integration/ivf-abstraction.md`.

## Version 1 scope

Version 1 supports:

- the production level-1 IVF host;
- identity vector transforms;
- original and quantized vector formats;
- squared L2 scores where smaller is better;
- exact-score bucket collection and final selection;
- bounded approximate-score collection followed by exact rerank;
- threshold-bucket pruning that bounds retained candidate metadata;
- leaf document and leaf-local offset candidate identity;
- generic external value types through an ordinal-to-value mapping.

Version 1 does not support:

- the top-level `index/ivf_bbc.h` facade, which is deliberately deferred;
- inner product or cosine metrics;
- RaBitQ lower/upper-bound refinement;
- production BBC hooks or components.

The port mirrors both production layers without modifying either production
IVF header. `subindex/ivf_bbc/mem_ivfflat.h` owns the storage-independent BBC
query state. `subindex/ivf_bbc/ivfflat.h` owns the persistent
open/scan/close traversal and feeds the leaf document and local vector offset
to that state before the existing `Ivf::compute_all` contract can flatten
the identity to an external value.

The collector, rerank path, memory scan, and persistent traversal compile
locally. The executor only needs to implement a narrow `HostStorage` adapter
against the live production symbols. It must select the same probed leaves as
`IvfInternal`, runtime-dispatch and scan each encoded leaf once, emit
`(distance, value, local_offset)`, close every opened leaf, and resolve
`original_vectors[local_offset]` within `leaf_id` for exact rerank. The
persistent subindex batches retained locations by leaf, so the adapter only
opens each exact-rerank leaf once.

Production landing status on 2026-07-31: the sibling subindex and host adapter
headers compiled in the production component target, and
`vindex.ivf_bbc_components_test` passed.
The later synthetic `RandomizedPersistentQuantizedDifferential` case also
compiled and passed in that production target. A real production quantization
format and persisted original-vector differential remain untested.
The first target that genuinely instantiates `ProductionHostStorage` against a
file-backed LVQ index does not compile yet. The remote adapter now contains a
`scan_leaf` replacement for its earlier hardcoded-distance stub, but
compilation currently stops before that wrapper is instantiated: it selects
the recursive internal type instead of the IVF facade for creation, treats
the environment traits type as a runtime index-file owner, copies a
non-copyable level-zero bucket, omits centroid-search option arguments, and
reaches members hidden by the bucket's private inheritance. These are host
mapping failures, not evidence of a collector or rerank defect.
The host adapter must include `<cfloat>`, `<iostream>`, and `<memory>` before
the production IVF headers because those transitive headers are not currently
self-contained.

## Layout

- `include/lite/subindex/ivf_bbc/mem_ivfflat.h` implements the
  storage-independent leaf scan contract. It retains leaf document and local
  offset identity, applies value/null filtering, updates the threshold after
  each leaf, and owns query-local finalization.
- `include/lite/subindex/ivf_bbc/topk_buffer_soa.h` implements the query-local
  exact-score bucket collector. Each threshold update prunes the boundary
  bucket to the candidate budget.
- `include/lite/subindex/ivf_bbc/bbc_rerank.h` implements exact-score final
  selection and bounded approximate-candidate rerank.
- `include/lite/subindex/ivf_bbc/exact_result_sink.h` adapts the production
  `ResultSet::emplace_back(distance, value)` contract to the collector.
- `include/lite/subindex/ivf_bbc/quantized_result_sink.h` retains candidate
  locations, compacts ordinals after pruning, and invokes one exact-distance
  batch for the bounded candidate set.
- `include/lite/subindex/ivf_bbc/ivfflat.h` implements the persistent
  open/scan/close traversal and the company-shaped subindex facade against a
  narrow host-storage contract.
- `tests/ivf_bbc_components_test.cpp` provides deterministic differential and
  edge-case coverage for the locally compilable components. Its randomized
  persistent differential covers probes, nullable values, filtering, bounded
  approximate selection, and leaf-grouped exact rerank against a two-stage
  full-sort oracle.

## Local verification

```bash
cmake -S ports/gaussvector -B /tmp/bbc-gaussvector-build \
  -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/bbc-gaussvector-build --parallel
ctest --test-dir /tmp/bbc-gaussvector-build --output-on-failure
```
