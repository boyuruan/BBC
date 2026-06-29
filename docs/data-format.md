# Data Format

The C++ matrix readers expect standard ANN binary vector formats:

- `.fvecs`: repeated `[int32 dimension][float32 values...]`
- `.ivecs`: repeated `[int32 dimension][uint32 values...]`
- `.Ivecs`: repeated `[uint32 dimension][uint64 values...]`

Disk-backed async reranking can also consume an aligned raw float file:

```text
base_aligned_grouped.fvecs
```

Despite the historical extension, that aligned file is expected to be raw
`float32[N][D]` with no per-row dimension header. It must use the same reordered
ID space as the saved index.

## Dataset Directory

Each dataset directory should contain:

```text
base.fvecs
query.fvecs
top<K>_results.ivecs
centroid_<C>.fvecs
dist_to_centroid_<C>.fvecs
cluster_id_<C>.ivecs
```

RaBitQ index construction also needs:

```text
P_C<C>_B<B>.fvecs
RandCentroid_C<C>_B<B>.fvecs
RandNet_C<C>_B<B>.Ivecs
x0_C<C>_B<B>.fvecs
```

OPQ query code expects:

```text
rotation_<dataset>.fvecs
ivfpq_<dataset>.index
```
