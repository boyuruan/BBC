#!/usr/bin/env python3
"""Export CPU-side BBC-RaBitQ inputs from the GPU index_lk artifacts.

Reads (prototype/gpu_async/index_lk): centroids.f32, P.f32, list_offsets.i32,
list_ids.i32, base_raw.f32, gt.i32, queries.f32. Writes the files that
src/bbc/rabitq (index.cpp / search.cpp / search_on_disk.cpp) expects into
~/bbc-data/wit1m/ so that the CPU systems share the GPU partition and GT.

Format decisions (verified against src/bbc/rabitq/src):
  - dist_to_centroid_2048.fvecs : [N,1] fvecs, plain L2 distance ||x - c||
    (NOT squared): IVFRN::load computes sqr_x = dist_to_c^2 and
    x_x0 = dist_to_c / x0 (ivf_rabitq.h).
  - x0_C2048_B128.fvecs : [N,1] fvecs, RaBitQ x0 = <|XP|,1> / (sqrt(B)*||XP||)
    with XP = (x - c) @ P; non-finite -> 0.8 (python/bbc_prep/batch_rabitq.py).
  - RandNet_C2048_B128.Ivecs : [N, B/64=2] uint64 records with an int32 dim
    header (=2) per record, packed exactly like batch_rabitq.py
    (packbits of byte-reversed 8x8 bit groups, little-endian uint64),
    in ORIGINAL base order (the IVFRN constructor re-groups internally).
  - RandCentroid_C2048_B128.fvecs : [2048,128] fvecs, centroids @ P.
  - P_C2048_B128.fvecs : [128,128] fvecs, P as stored in index_lk.
  - cluster_id_2048.ivecs : [N,1] uint32 ivecs, cluster per base vector,
    original order (inverted from list_offsets/list_ids).
  - centroid_2048.fvecs : [2048,128] fvecs (reference copy; not read by the
    binaries, which consume RandCentroid instead).
  - top10000_results.ivecs : [1000,10000] uint32 ivecs from gt.i32, each row
    sorted ascending by id (search.cpp's recall merge-walk requires it;
    index_lk's gt.i32 is in rank order).
  - base_aligned_grouped.fvecs : RAW float32 [N,128] with NO per-record header,
    vectors in grouped (cluster-stable) order base_raw[list_ids];
    AsyncVectorMap preads at local_id * D * 4 (utils.h).
"""
import os
import sys
import numpy as np

LK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index_lk")
OUT = os.path.expanduser("~/bbc-data/wit1m")
NLIST, D, B, K = 2048, 128, 128, 10000


def write_vecs(path, arr):
    """Generic *vecs writer: [int32 dim][payload] x N records."""
    arr = np.ascontiguousarray(arr)
    n, d = arr.shape
    row_bytes = d * arr.dtype.itemsize
    buf = np.empty((n, 4 + row_bytes), dtype=np.uint8)
    buf[:, 0:4] = np.array([d], dtype=np.int32).view(np.uint8).reshape(1, 4)
    buf[:, 4:] = arr.view(np.uint8).reshape(n, row_bytes)
    buf.tofile(path)
    print(f"wrote {path}: n={n} d={d} dtype={arr.dtype}")


def read_fvecs(p):
    a = np.fromfile(p, dtype=np.int32)
    d = a[0]
    return np.ascontiguousarray(a.reshape(-1, d + 1)[:, 1:].view(np.float32))


def main():
    os.makedirs(OUT, exist_ok=True)
    cent = np.fromfile(f"{LK}/centroids.f32", np.float32).reshape(NLIST, D)
    P = np.fromfile(f"{LK}/P.f32", np.float32).reshape(D, D)
    offs = np.fromfile(f"{LK}/list_offsets.i32", np.int32)
    ids = np.fromfile(f"{LK}/list_ids.i32", np.int32).astype(np.int64)
    xb = np.fromfile(f"{LK}/base_raw.f32", np.float32).reshape(-1, D)
    gt = np.fromfile(f"{LK}/gt.i32", np.int32).reshape(-1, K)
    # CPU search.cpp counts recall with a merge-intersection walk that
    # requires GT rows sorted ascending by id (see bbc_prep/preprocess_topk.py
    # which does row.sort()); index_lk's gt.i32 is in rank order instead.
    gt = np.sort(gt, axis=1)
    xq = np.fromfile(f"{LK}/queries.f32", np.float32).reshape(-1, D)
    N = xb.shape[0]
    print(f"N={N} D={D} nq={xq.shape[0]} nlist={NLIST} K={K}")

    # ---- sanity checks -------------------------------------------------
    ortho_err = np.abs(P @ P.T - np.eye(D, dtype=np.float32)).max()
    print(f"P orthogonality max|PP^T - I| = {ortho_err:.3e}")
    assert ortho_err < 1e-4, "P is not orthogonal"

    assert offs[0] == 0 and offs[-1] == N and len(offs) == NLIST + 1
    # cluster id per base vector (original order), inverted from CSR
    cid = np.empty(N, np.int64)
    cid[ids] = np.repeat(np.arange(NLIST, dtype=np.int64), np.diff(offs))
    assert np.array_equal(ids, np.argsort(cid, kind="stable")), (
        "list_ids is not a stable sort by cluster; IVFRN constructor order "
        "would differ")
    print("list_ids == stable argsort(cluster_id): OK")

    xb_src = read_fvecs(os.path.join(OUT, "base.fvecs"))
    assert xb_src.shape == xb.shape and np.array_equal(xb_src, xb), (
        "base.fvecs != index_lk/base_raw.f32")
    xq_src = read_fvecs(os.path.join(OUT, "query.fvecs"))
    assert xq_src.shape == xq.shape and np.array_equal(xq_src, xq), (
        "query.fvecs != index_lk/queries.f32")
    print("base.fvecs == base_raw.f32, query.fvecs == queries.f32: OK")

    # ---- RaBitQ quantities (batch_rabitq.py conventions, P from index_lk)
    res = xb - cent[cid]                      # [N,D] float32 residuals
    t = res @ P                               # XP = (x - c) @ P
    bits = t > 0
    v = np.linalg.norm(res, axis=1)           # L2 distance to centroid
    # x0 = <|XP|, 1> / (sqrt(B) * ||XP||); non-finite -> 0.8
    x0 = (np.sum(t * (2 * bits.astype(np.float32) - 1) / np.sqrt(B),
                 axis=1, keepdims=True)
          / np.linalg.norm(t, axis=1, keepdims=True)).astype(np.float32)
    n_bad = int((~np.isfinite(x0)).sum())
    x0[~np.isfinite(x0)] = 0.8
    print(f"x0: min={x0.min():.4f} max={x0.max():.4f} mean={x0.mean():.4f} "
          f"non-finite-fixed={n_bad}")
    assert float(x0.min()) > 0 and float(x0.max()) <= 1.0

    # pack sign bits exactly like batch_rabitq.py -> uint64 [N, B/64]
    b_flat = bits[:, :B].flatten()
    u64 = np.packbits(b_flat.reshape(-1, 8, 8)[:, ::-1]).view(np.uint64)
    u64 = np.ascontiguousarray(u64.reshape(-1, B >> 6))

    CP = (cent @ P).astype(np.float32)        # randomized centroids
    grouped = np.ascontiguousarray(xb[ids])   # cluster-stable order

    # ---- write ----------------------------------------------------------
    write_vecs(f"{OUT}/centroid_{NLIST}.fvecs", cent)
    write_vecs(f"{OUT}/cluster_id_{NLIST}.ivecs",
               cid.astype(np.uint32).reshape(-1, 1))
    write_vecs(f"{OUT}/dist_to_centroid_{NLIST}.fvecs",
               v.astype(np.float32).reshape(-1, 1))
    write_vecs(f"{OUT}/P_C{NLIST}_B{B}.fvecs", P)
    write_vecs(f"{OUT}/top{K}_results.ivecs", gt.astype(np.uint32))
    grouped.tofile(f"{OUT}/base_aligned_grouped.fvecs")
    print(f"wrote {OUT}/base_aligned_grouped.fvecs: RAW float32 "
          f"{grouped.shape} (no headers)")
    write_vecs(f"{OUT}/x0_C{NLIST}_B{B}.fvecs", x0.reshape(-1, 1))
    write_vecs(f"{OUT}/RandCentroid_C{NLIST}_B{B}.fvecs", CP)
    write_vecs(f"{OUT}/RandNet_C{NLIST}_B{B}.Ivecs", u64)
    print("export done ->", OUT)


if __name__ == "__main__":
    sys.exit(main())
