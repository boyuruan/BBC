# Production IVF Abstraction for IVF-BBC Integration

## Status

This document records the current reconstruction of the production IVF
implementation that will host a new, independent IVF-BBC index type.

The production repository is not available in this workspace. Exact production
signatures and line references were captured by an executor from that
repository. They must be checked again against live source before
implementation. The BBC algorithm observations are grounded in the
`modernize-repo` branch of this repository.

The production repository supplies only the IVF host abstractions. Its
existing BBC collectors, rerank helpers, and integration attempts are not
inputs to the new design.

This document now records both the reconstructed host and the implemented
port boundary.

## Scope

The intended change has the following boundaries:

- Add a new top-level production index header for IVF-BBC.
- Add a new sibling production subindex header for IVF-BBC.
- Do not modify the existing production `include/lite/index/ivf.h`.
- Do not modify the existing production
  `include/lite/subindex/ivf/ivfflat.h`.
- Reuse the production index lifecycle, IVF storage, metric, filter,
  allocator, threading, and persistence abstractions.
- Implement a sibling subindex traversal so the BBC scan can retain leaf
  document and local-offset identity.
- Derive a new BBC collector and rerank/finalization path from the algorithms
  in this repository, then adapt them to the production host.
- Do not read or reuse the production repository's existing BBC collector,
  rerank helper, `search_with_bbc_buffer`, `AnyTopKBufferSoA`, `searcher.h`,
  or `beam_searcher.h` wiring.
- Keep BBC mutable state local to a search invocation.

## Reconstructed Class Model

```mermaid
classDiagram
    class Index {
        <<template K, Value, Env>>
        +open(bool)
        +close()
        +train(DataSource, IndexOptions)
        +add(K, Value, IndexOptions)
        +search(Value[], max_count, K, IndexOptions)
        +search(Value[], max_count, K, Filter, IndexOptions)
        +mark_delete(Filter)
        +bulk_delete(Filter, IndexOptions)
    }

    class IvfIndex {
        <<top-level product index>>
        -Env* m_env_impl
        -ToolkitEnv m_toolkit
        -Allocator m_alloc
        -uint32_t m_subindex_id
        -SubIndex* m_subindex
    }

    class Ivf {
        <<public subindex facade>>
        +create(factory, id, options)
        +open(options)
        +close()
        +build_from(source, pool, statistics)
        +compute_all(key, dim, ResultSet, options, filter)
        +emplace_back_in_closest_bucket(key, dim, value)
    }

    class IvfInternalN {
        <<recursive centroid level>>
        -VectorMap~float, DocID~
        +compute_all(ResultSet)
    }

    class IvfInternal0 {
        <<leaf bucket>>
        -VectorMap~float, Value~
        +compute_all(ResultSet)
    }

    class VectorMap {
        +compute_all(ResultSet)
        +similarity_search()
        +similarity_search_offset()
    }

    class ResultSet {
        <<concept>>
        +emplace_back(float distance, Value value)
    }

    class IvfBbcIndex {
        <<new sibling index>>
        -SubIndex* m_subindex
        +search(Value[], max_count, K, IndexOptions)
    }

    class IvfBbc {
        <<new sibling subindex>>
        +search_bbc(Value[], final_k, K, options, filter)
    }

    class BbcResultSink {
        <<new query-local adapter>>
        +emplace_back(float score, Value value, leaf_id, local_offset)
        +finalize(Value[], final_k)
    }

    Index <|-- IvfIndex
    Index <|-- IvfBbcIndex
    IvfIndex *-- Ivf
    Ivf <|-- IvfBbc
    IvfBbcIndex *-- IvfBbc
    Ivf *-- IvfInternalN
    IvfInternalN *-- IvfInternal0
    IvfInternalN *-- VectorMap
    IvfInternal0 *-- VectorMap
    VectorMap --> ResultSet
    BbcResultSink ..|> ResultSet
    IvfBbcIndex *-- BbcResultSink
```

### Base index

The production base is reconstructed as:

```cpp
template <typename K, typename Value, class Env>
struct Index {
    explicit Index(Env *env);
    virtual ~Index() = default; // Must be verified from live source.

    virtual void open(bool modifiable = true) = 0;
    virtual void close() = 0;
    virtual void train(
        LightEnv::template DataSource<K, Value> *data_source,
        const IndexOptions &options) = 0;
    virtual void add(
        const K *key,
        size_t dim,
        const Value &value,
        const IndexOptions &options) = 0;
    virtual size_t search(
        Value *results,
        size_t max_count,
        const K *key,
        size_t dim,
        const IndexOptions &options) = 0;
    virtual size_t search(
        Value *results,
        size_t max_count,
        const K *key,
        size_t dim,
        Filter<Value> &filter,
        const IndexOptions &options) = 0;
    virtual void mark_delete(Filter<Value> &filter) = 0;
    virtual void bulk_delete(
        Filter<Value> &filter,
        const IndexOptions &options) = 0;
};
```

No reusable protected state was reported in the base class. Each concrete
index owns its environment pointer, toolkit wrapper, allocator, subindex
document ID, and subindex object.

### Existing top-level IVF index

The relevant production aliases and members are:

```cpp
template <typename K, typename Value, class LightEnvImpl>
struct IvfIndex : public Index<K, Value, LightEnvImpl> {
    using ToolkitEnv = ToolKitEnv<LightEnvImpl>;
    using Allocator = typename ToolkitEnv::Memory::Allocator;
    static constexpr size_t ivf_levels = 2;
    using IndexType =
        Ivf<float, Value, instruction_set, ToolkitEnv, ivf_levels - 1>;

private:
    LightEnvImpl *m_env_impl;
    ToolkitEnv m_toolkit;
    Allocator m_alloc;
    uint32_t m_subindex_id;
    IndexType *m_subindex;
};
```

`m_subindex` is private. A new IVF-BBC index therefore cannot usefully derive
from `IvfIndex`; it should be a sibling concrete index that composes the same
`Ivf` subindex type.

### IVF facade

The production `Ivf` type privately inherits both its metadata page and its
recursive internal implementation:

```cpp
template <
    typename KeyBase,
    typename ValueType,
    InstructionSet iset,
    class Env,
    uint32_t level = 1>
struct Ivf
    : private Env::Storage::template SmallItem<IvfMetadata>,
      private IvfInternal<KeyBase, ValueType, iset, Env, level> {
    template <class ResultSet, class ValueFilter>
    size_t compute_all(
        const KeyBase *key,
        size_t dim,
        ResultSet &results,
        IvfSearchOptions &options,
        ValueFilter &filter);
};
```

`Ivf::compute_all` is a public template and is sufficient for an exact-score
collector because the emitted score is already final. It is not the
principal seam for quantized IVF-BBC because it discards the leaf document
and local offset before rerank. The quantized path therefore belongs in a
sibling subindex traversal below the top-level index adapter.

### Recursive centroid levels

For `level > 0`, `IvfInternal` privately inherits a
`VectorMap<KeyBase, DocID, ...>` containing centroids and child document IDs.
Its search path:

1. Reads `options.probes[level]`.
2. Selects the nearest centroids into a local offset array.
3. Opens each selected child document.
4. Recurses until reaching a level-zero bucket.

The `TopkFilter` used at these levels selects centroid or child offsets. It is
not the final candidate collector and is not a BBC replacement target.

### Leaf buckets

The level-zero specialization privately inherits
`VectorMap<KeyBase, ValueType, ...>`. Its `compute_all` delegates directly to
the vector map:

```cpp
template <class ResultSet, class ValueFilter>
size_t compute_all(
    const KeyBase *key,
    size_t dim,
    ResultSet &results,
    const IvfSearchOptions &options,
    ValueFilter &filter,
    const TransformContext &transform_context,
    const QuantizationContext &quantization_context) {
    return BaseType::compute_all(
        key,
        dim,
        results,
        filter,
        transform_context,
        quantization_context);
}
```

The vector-map scan filters values before computing and emitting a result:

```cpp
if (!value_filter(value)) {
    continue;
}

const float distance = ruler.distance_to(vector);
results.emplace_back(distance, value);
```

Based on the captured implementation, the result concept required by the
candidate scan is only:

```cpp
void emplace_back(float distance, Value value);
```

The local centroid-selection arrays and their `TopkFilter` instances do not
impose a contiguous-storage requirement on the final result sink.

## Existing Search Flow

The existing top-level search performs:

```text
IvfIndex::search
  -> load quantization context
  -> load transform context
  -> extract probes into IvfSearchOptions
  -> allocate Array<Pair<float, Value>>(2,000,000)
  -> Ivf::compute_all
      -> select centroid documents
      -> recurse into selected children
      -> scan leaf VectorMap entries
      -> apply Filter<Value>
      -> result_set.emplace_back(distance, external_value)
  -> select final max_count with TopkFilter
  -> sort selected Pair<float, Value> values
  -> copy Value fields to caller output
```

The hard-coded two-million-entry array belongs to `IvfIndex::search`, not to
`Ivf::compute_all`. A custom result sink can avoid that fixed intermediate
array.

## Verified Host Search Contract

The latest production excerpts establish the following host behavior.

### Candidate identity

Leaf storage writes encoded vectors, external values, and optional original
vectors at the same leaf-local offset. However, `compute_all` emits only:

```text
(computed distance, external Value)
```

It does not emit the leaf document ID or leaf-local offset. No reverse mapping
from external `Value` to `(leaf document, local offset)` was found.

Consequently, the public `Ivf::compute_all` seam cannot locate an original
vector for a later exact rerank. Having an `original_vectors` array is not
sufficient after candidate identity has been flattened to an external
`Value`.

### Ordering

The production `Pair<Key, Value>` comparison operators compare only `Key`.
Equal keys do not use `Value` as a tie-breaker.

For the existing L2 path,
`TopkFilter<Pair<float, Value>, std::greater<...>>` treats a larger distance
as worse and retains the smallest distances. The final `std::sort` orders
retained pairs by ascending distance. Ordering among equal distances is not
specified.

Metric direction beyond squared L2 remains unverified because the ruler may
apply a reverse-distance convention before emitting a score.

### Active IVF level

The current top-level index instantiates `Ivf<..., level = 1>`. Its active
configuration is:

```text
lists[1]  -> bucket_count[1]
probes[1] -> nprobe for level 1
```

The captured tests explicitly set `lists[0] = 0`, `lists[1] = lists`,
`probes[0] = 0`, and `probes[1] = probe`.

`IvfSearchOptions` zero-initializes `probes`. `IndexOptions::extract` leaves
an output unchanged when a key is absent. Omitting `probes[1]` therefore
leaves the active probe count at zero.

### Zero-result requests

The existing `IvfIndex::search` constructs a zero-capacity `SmallArray` when
`max_count == 0` and then indexes element zero to obtain storage for
`TopkFilter`. The array implementation rejects that access. A new
`IvfBbcIndex::search` must return zero before allocating or indexing any
result buffer.

## Lifecycle and Persistence

The existing top-level IVF lifecycle is:

```text
train
  -> assert index is not open
  -> parse build options
  -> allocate a subindex document ID
  -> Ivf::create
  -> open in write mode
  -> Ivf::build_from

open
  -> construct Ivf over the existing subindex document ID
  -> open in read or write mode

add
  -> load quantization context
  -> load transform context
  -> emplace_back_in_closest_bucket

close
  -> Ivf::close
  -> delete the owned Ivf object
  -> clear the pointer
```

The underlying format uses `IvfMetadata` and the existing IVF-flat metadata
type ID. No BBC query state should be serialized. Reusing the same underlying
format is plausible because the proposed index changes result collection, not
index construction or storage, but live-source verification is still required
for any top-level type identity outside that metadata.

## Search Parameters

The following parameters must remain semantically distinct:

| Parameter | Meaning | Current status |
| --- | --- | --- |
| `max_count` / `final_k` | Results returned to the caller | Existing search argument |
| IVF `nprobe` | Number of centroid lists scanned | `probes[1]` for the current level-1 index |
| `candidate_budget` / `num_cand` | Candidates retained for optional exact rerank | Missing as a formal IVF option |
| `physical_bucket_count` | Number of physical BBC storage buckets | To be designed |
| `logical_bucket_count` | Resolution of distance-to-bucket mapping | To be designed |
| `sample_count` | Distances used to calibrate BBC bucket boundaries | To be designed |
| `bbc_factor` | Optional retained-candidate expansion | Inclusion and semantics to be derived from the reference algorithm |

`nprobe`, `candidate_budget`, and `final_k` must never be inferred from one
another. In particular, an existing use of a field named `probes` as the BBC
buffer capacity is not part of the proposed design.

The current reconstruction also indicates:

- `IvfSearchOptions::keep_null` exists but is not populated by the captured
  top-level search.
- `probes[0]` is parsed but is not active for the current level-1
  instantiation.
- Missing `probes[1]` leaves the active probe count at zero.
- The existing intermediate result capacity is hard-coded to 2,000,000.

## BBC Algorithm Boundary

### Applicable collector family

The production IVF leaf scan currently exposes one scalar score per vector.
It does not expose the lower/upper distance bounds required by the RaBitQ BBC
refinement algorithm. The first integration should therefore use an OPQ-style
bucket collector.

RaBitQ traits, lower buckets, and upper/lower refinement are out of scope
unless a future production scan surface provides valid bounds.

### Reference OPQ behavior

The reference OPQ path performs:

```text
sample early probed lists
  -> estimate the useful distance range
  -> build logical-to-physical bucket mapping
  -> scan each probed list
  -> push approximate candidates into buckets
  -> update the threshold after each list
  -> exact-rerank all earlier buckets
  -> partially select the threshold bucket
  -> exact-rerank the selected boundary candidates
  -> select and sort final_k
```

The reference `TopKBufferSoA` constructor receives `num_cand`, while final
`k` is a separate rerank argument. The buffer's internal `k_` is therefore a
collector candidate budget in the OPQ path, despite legacy comments calling
it top-k.

### Limit of reusing the existing subindex unchanged

The public `Ivf::compute_all` seam exposes a stream of
`(distance, external Value)` pairs but no confirmed probe/list boundary hook.
Without such a hook, an adapter cannot faithfully reproduce the reference
per-probe threshold update.

The currently supportable integration modes are:

1. Full-scan bucket selection: scan all selected IVF entries and use BBC to
   replace the final large-k selection.
2. Lazy calibration: buffer an initial candidate sample, build the codebook,
   replay the sample, and bucket subsequent candidates without claiming
   per-probe equivalence.
3. Faithful streaming BBC: unavailable through the unchanged `Ivf` facade.

This is not a limitation of the two-layer production architecture. A sibling
`subindex/ivf_bbc/ivfflat.h` can traverse the same persisted IVF structure,
retain `(leaf_id, local_offset)`, expose probe boundaries, and read
`original_vectors[local_offset]` for exact rerank without modifying the
existing IVF headers.

## IVF-BBC Boundary

The current implementation boundary stops at the subindex. A future
top-level `IvfBbcIndex` remains a sibling of `IvfIndex`, but its header and
lifecycle adapter are deliberately deferred until the two subindex headers
compile against the live production tree.

### Subindex traversal adapter

The verified production `mem_ivfflat.h` is a build-time classifier, not an
independent query index. The new BBC memory header therefore does not inherit
query behavior from it. Instead,
`ports/gaussvector/include/lite/subindex/ivf_bbc/mem_ivfflat.h` contains the
storage-independent query-local pipeline that the persistent sibling feeds
one leaf at a time.

Its `compute_all`-shaped API receives a leaf document ID, entry count, and
callbacks for approximate distance, value, validity, and filtering. The
local offset is the loop index and is placed directly in
`CandidateLocation`; it is never reconstructed from an external value.
`finish_leaf` updates the BBC threshold at the verified persistent
open/scan/close boundary.

`ports/gaussvector/include/lite/subindex/ivf_bbc/ivfflat.h` implements the
persistent traversal once, against a narrow production storage adapter:

```cpp
template <typename KeyBase, typename DocumentID, typename HostStorage>
class PersistentIvfBbc;
```

The same header exposes the company-shaped facade used for subindex landing:

```cpp
template <
    typename KeyBase,
    typename ValueType,
    typename DocumentID,
    typename HostStorage>
class IvfBbc {
public:
    static bool create(
        DocumentFactory &factory,
        DocumentID id,
        const Options &options,
        size_t count = 0);
    void open(const OpenOptions &options);
    void close();
    size_t build_from(
        DataSource &source,
        ComputeTaskRunner *runner,
        MemoryStatistics *memory_statistics,
        TimeStatistics *time_statistics);
    void emplace_back_in_closest_bucket(
        const KeyBase *key,
        size_t dim,
        const ValueType &value);
    size_t compute_all(
        const KeyBase *key,
        size_t dim,
        ResultSet &results,
        SearchOptions &search_options,
        ValueFilter &value_filter);
};
```

The executor maps these host operations to the live production symbols:

```cpp
void adapt_search_options(SearchOptions &options);
auto select_leaf_documents(
    const KeyBase *key,
    size_t dim,
    const SearchOptions &options);
auto open_leaf(DocumentID leaf_id);
void close_leaf(LeafHandle &leaf);
template <typename EmitCandidate>
void scan_leaf(
    LeafHandle &leaf,
    const KeyBase *key,
    size_t dim,
    EmitCandidate emit_candidate);
auto open_exact_leaf(DocumentID leaf_id);
void close_exact_leaf(ExactLeafHandle &leaf);
float exact_distance(
    const ExactLeafHandle &leaf,
    const KeyBase *key,
    size_t dim,
    size_t local_offset);
```

`PersistentIvfBbc::compute_all` adapts probe counts, obtains leaf document
IDs, opens one leaf at a time, consumes one `scan_leaf` callback stream, and
closes the leaf both on success and when filtering or distance evaluation
throws. The production adapter implements `scan_leaf` with one Splitter
runtime-format dispatch per leaf and a BBC-specific wrapper that emits
`(distance, value, local_offset)` while the vector and value iterators advance
in lockstep.
`make_exact_distances` groups the bounded rerank candidates by leaf document,
opens each retained leaf once, reads every requested local offset, and closes
the leaf on success or failure. For an original-format leaf,
`exact_distance` may read the stored vector directly. For a quantized leaf,
it reads `original_vectors[local_offset]`. Candidate bounding, grouping,
threshold evolution, rerank, and final selection remain in the locally
implemented BBC components; they are not responsibilities of the production
adapter.

### Query-local result sink

The implemented adapters own the query-local bridge between generic
production values and the collector's compact integer IDs. The quantized
adapter additionally retains a production location:

```cpp
template <typename Value, typename Location, typename ExactDistances>
class QuantizedResultSink {
public:
    void emplace_back(
        float approximate_distance,
        const Value &value,
        const Location &location);
    size_t finalize(Value *results, size_t final_k);

private:
    TopKBufferSoA buffer_;
    std::vector<Candidate<Value, Location>> candidates_;
    ExactDistances exact_distances_;
};
```

The collector stores a `uint32_t` ordinal, not a production `Value`. This
prevents narrowing when `Value` is not an integer and separates local
candidate identity from external labels.

The adapter should have an explicit state machine:

```text
empty
  -> sampling
  -> calibrated
  -> collecting
  -> finalized
```

Required transitions and edge cases include:

- no candidates;
- fewer candidates than the calibration sample;
- fewer candidates than `final_k`;
- `candidate_budget < final_k`;
- identical sampled distances;
- non-finite distances;
- distances outside the sampled range;
- repeated `reset`;
- `final_k == 0`;
- more candidates than a 32-bit ordinal can represent.

### Finalization and rerank

The exact-score path supports original-format squared L2 and orders the
emitted score directly.

The quantized path uses approximate scores only to select at most
`candidate_budget` candidates. It sends their locations to one batched
exact-distance provider, which groups by leaf and reads all selected offsets
under one open/close lifecycle per retained leaf. It then selects `final_k`
by those exact scores and maps internal ordinals back to the generic external
`Value`.

Threshold updates also prune the boundary physical bucket to the exact
candidate budget and compact the ordinal-to-candidate mapping. Consequently,
retained bucket and metadata storage returns to `candidate_budget` after each
leaf or interval update. Between interval updates it is bounded by
`candidate_budget + threshold_update_interval`.

Identity transforms remain the first implementation boundary. Quantized
formats force original-vector persistence during training because exact
rerank cannot be completed from encoded vectors alone.

The reference rerank routines use `uint32_t` result IDs. That legacy choice
must not define the public output type of a generic `IvfBbcIndex<Value>`.
The new production-facing design should keep rerank results in ordinal space
and map them back to `Value`, or make the new rerank API generic over its
output label type.

### Metric direction

The reference BBC implementation assumes smaller scores are better. Squared
L2 in the first implementation follows that convention. Before supporting
another production metric, verify the score convention produced by
`AnyRuler::distance_to()`:

- squared L2 should normally be minimized;
- inner product may be negated or otherwise normalized into a minimized
  distance;
- tie ordering must match the existing `Pair<float, Value>` and
  `TopkFilter` behavior.

BBC must consume the normalized ordering used by the existing IVF search,
not infer direction from the metric name.

## Concurrency and Ownership

- `IvfBbcIndex` owns its `IvfBbc` sibling subindex exactly as `IvfIndex`
  owns its `Ivf` subindex.
- Collector, sampling, cursors, ordinal maps, and rerank scratch storage are
  local to one search invocation.
- No mutable BBC buffer is stored on the index instance.
- Reusing scratch capacity is allowed only through an existing
  production-provided per-thread or per-query context.
- The new collector is not assumed thread-safe and will not be shared across
  concurrent searches.
- The shared `Ivf` search concurrency contract remains to be verified.

## Evidence Map

Production paths captured by the executor:

- `include/lite/index/index.h`
- `include/lite/index/ivf.h`
- `include/lite/subindex/ivf/ivfflat.h`
- `include/lite/subindex/idmap/vectormap.h`
- `include/lite/index/toolkit/memory.h`

Reference BBC paths in this repository:

- `src/bbc/opq/utils.hpp`
- `src/bbc/opq/fastscan.hpp`
- `src/bbc/opq/query.cpp`
- `src/bbc/rabitq/src/utils.h`
- `src/bbc/rabitq/src/ivf_rabitq.h`
- `src/bbc/rabitq/src/search.cpp`

## Open Questions

The following items must be resolved before implementation:

1. What exact score convention does each non-L2 metric expose to
   `ResultSet::emplace_back`?
2. Is existing `Ivf::compute_all` safe for concurrent searches on one open
   subindex?
3. Does any production layer persist or identify the concrete top-level
   index type outside `IvfMetadata`?
4. Does the build system require explicit registration for a new header-only
    index type?
5. Which exact production splitter and iterator symbols should implement the
   narrow `HostStorage` operations without copying unrelated build code?

## Version 1 Implementation Status

The first implementation is under `ports/gaussvector` and includes:

- a query-local SoA bucket collector;
- lazy calibration and threshold updates at each leaf boundary;
- a generic `Value` adapter backed by compact candidate ordinals;
- exact-score final selection with `candidate_budget` independent from
  `final_k`;
- bounded approximate-score selection with location-based exact rerank;
- strict threshold-bucket pruning and compact candidate metadata;
- a storage-independent memory scan and persistent open/scan/close traversal;
- a company-shaped `IvfBbc` subindex facade for create/open/close, build,
  insert, context loading, and query traversal;
- deterministic edge-case tests and randomized differential tests against a
  full exact sort.

The collector, sink, memory scan, persistent traversal, subindex facade, and
finalizer compile and pass standalone C++17 tests. The persistent traversal
is also tested for leaf closure when a scan callback throws. No top-level
index header is implemented in this phase.

On 2026-07-31, the production sibling subindex and HostStorage adapter also
compiled, and the production `vindex.ivf_bbc_components_test` target passed
all of its tests. The only compile fixes were `<cfloat>`, `<iostream>`, and
`<memory>` includes placed in the new host adapter before the existing
production IVF headers.

That compile is not functional host validation. A later investigation found
that the production adapter's old per-offset `approximate_distance()` returns
`0.0f`. The port now requires a per-leaf `scan_leaf` operation compatible with
the production Splitter's runtime format dispatch. Real production search is
blocked on implementing that encoded-leaf scan.

The remaining production landing checks are:

- implement real encoded-vector approximate distance in the production
  HostStorage leaf scan;
- add a subindex differential query test against `Ivf` using identical
  transform, metric, filter, and probe options;
- add a quantized differential test that verifies exact rerank against the
  original vectors;
- confirm concurrent calls to the shared `Ivf` search surface are supported.

The top-level `index/ivf_bbc.h` work begins only after these subindex landing
checks pass.
