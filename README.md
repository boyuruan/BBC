# BBC: Bucket-Based Result Collector

BBC is a C++/Python research system for large-k approximate nearest-neighbor
search. The repository contains two baseline families and their BBC-enhanced
counterparts:

- `IVF + PQ`
- `IVF + PQ + BBC`
- `IVF + RaBitQ`
- `IVF + RaBitQ + BBC`

The codebase is organized as an implementation repo rather than a collection of
one-off experiment folders. Legacy scripts are still kept next to the original
implementations, but new work should start from the top-level scripts and CMake
configuration.

## Repository Layout

```text
configs/                 Example dataset/build configuration
docs/                    Architecture and data-format notes
python/bbc_prep/         Python data preparation tools
scripts/                 Parameterized build and run entry points
src/baselines/opq/       IVF+PQ baseline
src/baselines/rabitq/    IVF+RaBitQ baseline
src/bbc/opq/             IVF+PQ+BBC implementation
src/bbc/rabitq/          IVF+RaBitQ+BBC implementation
```

## Dependencies

Core C++ targets require:

- CMake 3.20+
- a C++17 compiler with AVX2 support
- Eigen 3.4

Optional targets require:

- Faiss and OpenBLAS for OPQ/PQ index builders
- `libaio` for disk-backed async reranking
- `liburing` for the OPQ io_uring path
- `x86-simd-sort` headers, and library for targets that call
  `x86simdsort::qselect` / `keyvalue_select`

Python preparation tools use `numpy`, `faiss-cpu`, `tqdm`, and optionally
`torch`, `hnswlib`, and `matplotlib` for the legacy helper scripts.

## Build

Use a config file to keep dataset paths and compile-time dimensions out of the
source tree:

```bash
cp configs/c4-10m.env configs/local.env
${EDITOR:-vi} configs/local.env
scripts/build.sh configs/local.env
```

The main CMake cache variables are:

- `BBC_DIM`: vector dimension used by template-based RaBitQ targets
- `BBC_BITS`: padded RaBitQ bit width
- `BBC_NUM_CENTROIDS`: IVF centroid count
- `BBC_X86_SIMD_SORT_INCLUDE_DIR`: path to `x86-simd-sort/lib`
- `BBC_X86_SIMD_SORT_LIBRARY_DIR`: path to the built x86-simd-sort library
- `BBC_BUILD_OPQ`: build OPQ query/index targets
- `BBC_BUILD_BBC`: build BBC-enhanced targets
- `BBC_BUILD_ASYNC_IO`: build disk-backed async query targets

## Data Preparation

The canonical dataset directory contains the vector files consumed by both
families:

```text
base.fvecs
query.fvecs
top<K>_results.ivecs
centroid_<C>.fvecs
dist_to_centroid_<C>.fvecs
cluster_id_<C>.ivecs
```

RaBitQ additionally consumes:

```text
P_C<C>_B<B>.fvecs
RandCentroid_C<C>_B<B>.fvecs
RandNet_C<C>_B<B>.Ivecs
x0_C<C>_B<B>.fvecs
```

OPQ additionally consumes:

```text
rotation_<dataset>.fvecs
ivfpq_<dataset>.index
```

Legacy generators are available under `python/bbc_prep/`. They are being kept
compatible with the original paper workflow while the C++ entry points move to
parameterized scripts.

## Run

After building, use the top-level runner rather than editing source files:

```bash
scripts/run_query.sh configs/local.env rabitq-baseline
scripts/run_query.sh configs/local.env rabitq-bbc
scripts/run_query.sh configs/local.env opq-baseline
scripts/run_query.sh configs/local.env opq-bbc
```

Disk-backed variants use:

```bash
scripts/run_query.sh configs/local.env rabitq-bbc-async
scripts/run_query.sh configs/local.env opq-bbc-async
```

## Notes

This repository still includes legacy experiment scripts in implementation
directories for reproducibility. They may contain historical absolute paths or
profiling commands; prefer the top-level `scripts/` wrappers for new runs.
