# IVF-BBC Subindex Executor Handoff

## Subindex-only scope

Land only the files under `include/lite/subindex/ivf_bbc/`. Do not create or
modify `include/lite/index/` files in this phase. Do not modify the existing
IVF subindex headers.

The BBC algorithm, candidate storage, threshold maintenance, exact rerank,
leaf grouping, and exception-safe open/close flow are complete in this port.
The production executor owns symbol mapping and compilation only.

## Files to land unchanged

Keep these algorithm headers unchanged unless a production compiler error
identifies a language or platform incompatibility:

- `topk_buffer_soa.h`
- `bbc_rerank.h`
- `exact_result_sink.h`
- `quantized_result_sink.h`
- `mem_ivfflat.h`

Start production integration in `ivfflat.h` and, if needed, one sibling
host-adapter header in the same directory.

The production host adapter must include these standard headers before the
production IVF headers:

```cpp
#include <cfloat>
#include <iostream>
#include <memory>
```

The first production compile showed that existing arithmetic and logging
headers depend transitively on `<cfloat>` and `<iostream>`. The new adapter
itself requires `<memory>` for `std::unique_ptr` and `std::make_unique`.

## HostStorage contract

`IvfBbc<KeyBase, ValueType, DocumentID, HostStorage>` owns `HostStorage` and
forwards the production-shaped lifecycle:

| Operation | Required host role |
| --- | --- |
| `static create(factory, id, options, count)` | Create metadata, root, and persistent arrays |
| `open(options)` | Open metadata, root, contexts, and persistent handles |
| `close()` | Close all subindex-owned handles |
| `build_from(source, runner, memory_stats, time_stats)` | Run the existing IVF clustering/classification/storage build pattern |
| `emplace_back_in_closest_bucket(key, dim, value)` | Locate a leaf and append aligned vector/value/original-vector entries |
| `load_quantization_context()` | Load the persisted encode context |
| `load_transform_context()` | Load the persisted transform context |
| `options()` | Return the persisted IVF options |

The query traversal requires these adapter operations:

| Operation | Required host role |
| --- | --- |
| `adapt_search_options(options)` | Clamp each active probe count to the configured list count |
| `select_leaf_documents(key, dim, options)` | Return leaf document IDs in the same probe semantics as the existing persistent IVF traversal |
| `open_leaf(leaf_id)` | Open encoded vectors and nullable values for one selected leaf |
| `close_leaf(leaf)` | Close the scan leaf handles |
| `scan_leaf(leaf, key, dim, emit)` | Runtime-dispatch the encoded format once, scan aligned vector/value offsets, skip nulls, and call `emit(distance, value, local_offset)` |

Quantized exact rerank requires:

| Operation | Required host role |
| --- | --- |
| `open_exact_leaf(leaf_id)` | Open the original-vector array for one retained leaf |
| `close_exact_leaf(leaf)` | Close the original-vector reader |
| `exact_distance(leaf, key, dim, offset)` | Evaluate normalized squared L2 against `original_vectors[offset]` |

`PersistentIvfBbc::make_exact_distances` sorts retained locations by leaf
document and guarantees one exact-leaf open/close pair per retained leaf.
The host adapter must not add per-candidate reopen behavior.

## Production mapping rules

1. Preserve the production template order and aliases at the public sibling
   boundary. Map them to the generic `IvfBbc` implementation internally.
2. Use the existing production allocator, document factory, metadata,
   transform context, quantization context, disk-array, iterator, and WAL
   abstractions.
3. Reproduce the existing IVF build and centroid-probe behavior. Do not route
   query candidates through the existing two-field
   `(distance, external_value)` leaf result path because it loses leaf ID and
   local offset.
4. Implement `scan_leaf` with the production Splitter format dispatch and a
   BBC-specific scan wrapper. Use one explicit local-offset counter shared by
   encoded vector and value iterators. The original-vector array uses the same
   offset.
5. Force original-vector persistence for every non-original vector format.
6. Keep the score convention normalized to smaller-is-better. This phase
   supports squared L2 only.
7. Keep all collector and rerank state query-local. Do not place mutable BBC
   buffers on the persistent subindex object.

## Forbidden changes

- Do not implement the top-level index facade.
- Do not edit existing IVF headers.
- Do not substitute any production BBC top-k or rerank component.
- Do not recover leaf location from the external value.
- Do not flatten `(leaf_id, local_offset)` before quantized exact rerank.
- Do not add inner product, cosine, RaBitQ bounds, or non-identity transforms.
- Do not paste production source into reports. Return sanitized symbol roles
  and compiler-error categories.

## Verification sequence

1. Compile the five algorithm headers without host changes.
2. Instantiate the sibling subindex for the production level-1 IVF
   configuration.
3. Compile `create`, read/write `open`, `close`, `build_from`, and insertion.
4. Compile original-format squared-L2 `compute_all`.
5. Compile one quantized format with original-vector persistence and batched
   exact rerank.
6. Run `RandomizedPersistentQuantizedDifferential` after copying the latest
   component test; it validates the complete host boundary against a
   two-stage full-sort oracle.
7. Run a differential query against the existing IVF subindex with identical
   centroids, probes, filter, and original-format vectors.
8. Run a quantized differential query whose approximate ordering differs from
   original-vector exact ordering.
9. Confirm every scan and exact-rerank leaf is closed on normal completion and
   callback failure.
10. Confirm exact-distance calls never exceed `candidate_budget`.
11. Confirm retained metadata returns to `candidate_budget` after threshold
    updates.

Report only:

- mapped semantic role to production symbol;
- compile-error category and sanitized signature shape;
- verification command category;
- pass/fail count;
- any behavior mismatch with a minimal synthetic example.

## Current real-host compile round

The first target that instantiates `ProductionHostStorage` against a
file-backed LVQ index does not compile yet. The failures occur before the
BBC-specific scan wrapper is instantiated, so do not change the collector,
reranker, `scan_leaf` callback shape, or existing production IVF headers in
response to this log.

Apply the following corrections in order:

1. Copy the POSIX include preamble from the nearest existing file-backed
   production test. In particular, the declaration provider for `access`,
   `F_OK`, `close`, and `ftruncate64` must precede the file-environment
   header. Do not patch the existing storage header.
2. Split the adapter aliases by role. The persistent owner must be the IVF
   metadata facade, because its static `create` accepts IVF options. The
   level-zero type is only the leaf bucket. Calling `create` on the leaf or
   recursive internal type incorrectly selects the vector-map overload.
3. Store the production index-file handle directly in the adapter and pass
   it to the IVF and leaf constructors. The environment template is a traits
   container; it has no runtime `index_file()` member.
4. Reproduce the existing level-1 centroid-search call exactly, including
   the original transform options, original format options, their temporary
   contexts, and the final boolean argument. Return only the count reported
   by that call. Do not pass the persisted leaf contexts into the option
   parameters.
5. Make scan and exact leaf handles move-only owners of a
   `unique_ptr<level-zero bucket>`. Construct the bucket directly with the
   index-file handle, leaf document ID, read options, and allocator. The
   bucket is non-default-constructible, non-copyable, and non-assignable.
6. Do not call the leaf's inherited `open()` or `options()`: they are behind
   private inheritance. The read-options constructor opens the bucket.
   Use the leaf's public vector/value/original-vector accessors. For this
   version's identity-transform, squared-L2 scope, obtain the persisted
   vector-format configuration through the public IVF facade helper and
   construct identity transform options explicitly.
7. Remove the obsolete per-offset `leaf_size` path from the smoke test.
   Count candidates in the `scan_leaf` callback. If a helper remains, it
   must accept a mutable handle because the production `size()` accessor is
   not const-qualified.
8. Make the test choose one coherent lifecycle:
   - To open a prebuilt index, use the existing subindex document ID exactly
     as the production IVF index open path does. Do not allocate a new ID or
     call `create`.
   - To create a new index, build vectors into it before asserting that a
     leaf emits candidates.

Use the same architecture-specific instruction-set selection as the
production IVF index rather than forcing the scalar placeholder. After these
items compile, return the first errors from the actual scan-wrapper
instantiation; deleted-copy cascades from the old leaf handle are not
independent errors.

## Landing status

On 2026-07-31, the production `vindex.ivf_bbc_components_test` target compiled
and all of its tests passed after adding the three standard includes above.
The subsequently added synthetic `RandomizedPersistentQuantizedDifferential`
case also compiled and passed in the production target.
This validates the current HostStorage and subindex template signature shape.
It does not instantiate real production quantization or replace the
production differential and quantized dataset tests listed in the
verification sequence.

Current blocker: the production host adapter still has the obsolete
hardcoded-`0.0f` per-offset `approximate_distance()` operation in its last
compile-validated revision. A replacement `scan_leaf` implementation now
exists remotely, but the first real-host LVQ target currently fails earlier
on facade selection, runtime handle mapping, centroid-search arguments, and
non-copyable leaf ownership. Do not start the top-level index or claim
production search readiness until the ordered corrections above compile and
the real scan test runs.
