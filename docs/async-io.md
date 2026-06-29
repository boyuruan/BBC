# Async IO Notes

The async reranking path is useful when compact codes fit in memory but exact
vectors do not.

## Intended Flow

1. Scan compact codes in selected IVF lists.
2. Add promising local reordered IDs to the BBC bucket collector.
3. Convert local reordered IDs to vector-file row IDs.
4. Submit full-vector reads for newly selected candidates.
5. Continue scanning later probes while reads are in flight.
6. Wait for all pending reads before final exact reranking.

## File Expectations

The async vector file is raw row-major `float32`:

```text
offset = row_id * D * sizeof(float)
```

The reader does not account for `.fvecs` row headers. If your source data is in
standard `.fvecs` format, export an aligned raw file first.

## Implementations

- `src/bbc/rabitq/src/utils.h` contains a libaio-backed `AsyncVectorMap`.
- `src/bbc/opq/utils.hpp` contains an io_uring-backed `AsyncVectorMap` and a
  synchronous aligned fallback.

Both implementations should receive the vector file path from the query entry
point; absolute paths in source code are treated as legacy leftovers.
