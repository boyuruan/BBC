#!/usr/bin/env python3
"""Export CPU-side BBC-RaBitQ inputs for the 10M MS MARCO 1024-d run.

Reads /home/ruanboyu/msmarco-data/idx (index_lk style, N=10M d=1024
nlist=8192): P.f32, centroids.f32, rbq_code.u32 [N,32], sqr_x/f_ip/e_base.f32,
list_offsets/list_ids CSR, queries.f32. Writes the files that src/bbc/rabitq
expects into ~/bbc-data/msmarco/, WITHOUT touching the 41GB base_raw.bin
(no bbc_rabitq_index run: the .index is written separately by
write_index_msmarco.py).

Conventions (same as export_cpu_from_index_lk.py, verified numerically below):
  - GPU rbq_code: bit j of uint32 word w <-> dim 32*w+j (prep_largek.py).
  - CPU RandNet Ivecs: [N, B/64=16] uint64 with int32 dim header; uint64 word
    w bit p <-> dim 64*w+63-p (batch_rabitq.py packbits layout). Conversion:
    cpu_word(cw) = bitrev32(gpu_word(2cw))<<32 | bitrev32(gpu_word(2cw+1)),
    done here via unpackbits(little)/reverse/packbits(little).
  - x0 = sqrt(sqr_x) / (sqrt(1024) * f_ip)  (f_ip = ||res||/(sqrt(d)*x0)).
  - dist_to_centroid = sqrt(sqr_x) = ||x - c|| (plain L2, NOT squared).
  - RandCentroid = centroids @ P.
  - Codes/x0/dist/cluster_id are written in ORIGINAL base order; the .index
    writer re-groups by cluster (constructor order == list_ids order).
"""
import os
import sys
import numpy as np

IDX = "/home/ruanboyu/msmarco-data/idx"
BASE_RAW = "/home/ruanboyu/msmarco-data/base_raw.bin"
OUT = os.path.expanduser("~/bbc-data/msmarco")
N, D, B, NLIST = 10_000_000, 1024, 1024, 8192


def write_vecs_chunked(path, dtype_dim, chunk_iter):
    """Write *vecs file ([int32 dim][payload] x N) from row chunks."""
    d = dtype_dim
    n_total = 0
    with open(path, "wb") as f:
        for arr in chunk_iter:
            arr = np.ascontiguousarray(arr)
            assert arr.ndim == 2 and arr.shape[1] == d
            n = arr.shape[0]
            row_bytes = d * arr.dtype.itemsize
            buf = np.empty((n, 4 + row_bytes), dtype=np.uint8)
            buf[:, 0:4] = np.array([d], dtype=np.int32).view(np.uint8).reshape(1, 4)
            buf[:, 4:] = arr.view(np.uint8).reshape(n, row_bytes)
            f.write(buf.tobytes())
            n_total += n
    print(f"wrote {path}: n={n_total} d={d}")
    return n_total


def write_vecs(path, arr):
    arr = np.ascontiguousarray(arr)
    n, d = arr.shape
    row_bytes = d * arr.dtype.itemsize
    buf = np.empty((n, 4 + row_bytes), dtype=np.uint8)
    buf[:, 0:4] = np.array([d], dtype=np.int32).view(np.uint8).reshape(1, 4)
    buf[:, 4:] = arr.view(np.uint8).reshape(n, row_bytes)
    buf.tofile(path)
    print(f"wrote {path}: n={n} d={d} dtype={arr.dtype}")


def gpu_to_cpu_words(u32_chunk):
    """[n,32] uint32 GPU codes -> [n,16] uint64 CPU FastScan codes."""
    n = u32_chunk.shape[0]
    bits = np.unpackbits(u32_chunk.view(np.uint8).reshape(n, 128), axis=1,
                         bitorder="little")           # bit i <-> dim i
    bits = bits.reshape(n, B // 64, 64)[:, :, ::-1]   # reverse within 64-group
    return np.packbits(bits, axis=2, bitorder="little").view(np.uint64) \
        .reshape(n, B // 64)


def cpu_pack_from_bits(bits):
    """bits bool [n,B] (dim order) -> CPU uint64 layout, wit1m packbits way."""
    n = bits.shape[0]
    return np.packbits(bits.reshape(-1, 8, 8)[:, ::-1]).view(np.uint64) \
        .reshape(n, B // 64)


def main():
    os.makedirs(OUT, exist_ok=True)
    P = np.fromfile(f"{IDX}/P.f32", np.float32).reshape(D, D)
    cent = np.fromfile(f"{IDX}/centroids.f32", np.float32).reshape(NLIST, D)
    offs = np.fromfile(f"{IDX}/list_offsets.i32", np.int32)
    ids = np.fromfile(f"{IDX}/list_ids.i32", np.int32).astype(np.int64)
    sqr_x = np.fromfile(f"{IDX}/sqr_x.f32", np.float32)
    f_ip = np.fromfile(f"{IDX}/f_ip.f32", np.float32)
    xq = np.fromfile(f"{IDX}/queries.f32", np.float32).reshape(-1, D)
    print(f"N={N} D={D} nq={xq.shape[0]} nlist={NLIST}")

    assert offs[0] == 0 and offs[-1] == N and len(offs) == NLIST + 1
    assert sqr_x.shape == (N,) and f_ip.shape == (N,)
    assert np.isfinite(sqr_x).all() and np.isfinite(f_ip).all()
    cid = np.empty(N, np.int64)
    cid[ids] = np.repeat(np.arange(NLIST, dtype=np.int64), np.diff(offs))
    assert np.array_equal(ids, np.argsort(cid, kind="stable")), \
        "list_ids is not a stable sort by cluster"
    print("CSR consistent; list_ids == stable argsort(cluster_id): OK")

    ortho_err = np.abs(P.astype(np.float64) @ P.T.astype(np.float64)
                       - np.eye(D)).max()
    print(f"P orthogonality max|PP^T - I| = {ortho_err:.3e}")
    assert ortho_err < 1e-4

    # ---- numeric validation of the whole semantic chain on sampled rows ----
    rng = np.random.default_rng(0)
    sample = np.sort(rng.choice(N, 64, replace=False))
    fd = os.open(BASE_RAW, os.O_RDONLY)
    xb = np.empty((len(sample), D), np.float32)
    for i, row in enumerate(sample):
        xb[i] = np.frombuffer(os.pread(fd, D * 4, int(row) * D * 4), np.float32)
    os.close(fd)
    code32 = np.fromfile(f"{IDX}/rbq_code.u32", np.uint32).reshape(N, 32)
    res = xb - cent[cid[sample]]
    t = res @ P
    bits_ref = t > 0
    # GPU layout: bit j of word w == bits_ref[32w+j]
    gpu_bits = np.unpackbits(code32[sample].view(np.uint8), axis=1,
                             bitorder="little")
    print("GPU rbq_code matches sign(x-c)@P on samples:",
          bool((gpu_bits == bits_ref).all()))
    assert (gpu_bits == bits_ref).all()
    # CPU conversion must equal the wit1m packbits path
    cpu_ref = cpu_pack_from_bits(bits_ref)
    cpu_conv = gpu_to_cpu_words(code32[sample])
    assert np.array_equal(cpu_ref, cpu_conv)
    print("rbq_code.u32 -> CPU uint64 conversion matches packbits path: OK")
    # x0 / dist semantics
    v = np.linalg.norm(res, axis=1)
    x0_ref = np.abs(t).sum(1) / (np.sqrt(D) * v)
    x0_der = np.sqrt(sqr_x[sample]) / (np.sqrt(D) * f_ip[sample])
    print(f"x0: max|derived-recomputed| = "
          f"{np.abs(x0_der - x0_ref).max():.3e}")
    assert np.abs(x0_der - x0_ref).max() < 1e-4
    print(f"dist: max|sqrt(sqr_x)-||x-c||| = "
          f"{np.abs(np.sqrt(sqr_x[sample]) - v).max():.3e}")
    assert np.abs(np.sqrt(sqr_x[sample]) - v).max() < 1e-2

    # ---- per-vector scalars ----------------------------------------------
    dist = np.sqrt(sqr_x, dtype=np.float32)            # v = ||x - c||
    x0 = (dist / (np.sqrt(D, dtype=np.float32) * f_ip)).astype(np.float32)
    n_lo = int((x0 < 1e-3).sum()); n_hi = int((x0 > 1.0).sum())
    x0 = np.clip(x0, 1e-3, 1.0).astype(np.float32)
    print(f"x0: min={x0.min():.4f} max={x0.max():.4f} mean={x0.mean():.4f} "
          f"clipped-lo={n_lo} clipped-hi={n_hi}")

    # ---- write ------------------------------------------------------------
    write_vecs(f"{OUT}/query.fvecs", xq)
    write_vecs(f"{OUT}/P_C{NLIST}_B{B}.fvecs", P)
    write_vecs(f"{OUT}/centroid_{NLIST}.fvecs", cent)
    CP = (cent.astype(np.float64) @ P.astype(np.float64)).astype(np.float32)
    write_vecs(f"{OUT}/RandCentroid_C{NLIST}_B{B}.fvecs", CP)
    write_vecs(f"{OUT}/cluster_id_{NLIST}.ivecs",
               cid.astype(np.uint32).reshape(-1, 1))
    write_vecs(f"{OUT}/dist_to_centroid_{NLIST}.fvecs", dist.reshape(-1, 1))
    write_vecs(f"{OUT}/x0_C{NLIST}_B{B}.fvecs", x0.reshape(-1, 1))

    CH = 500_000
    def code_chunks():
        for i0 in range(0, N, CH):
            i1 = min(i0 + CH, N)
            yield np.ascontiguousarray(gpu_to_cpu_words(code32[i0:i1]))
            print(f"  codes {i1}/{N}", flush=True)
    write_vecs_chunked(f"{OUT}/RandNet_C{NLIST}_B{B}.Ivecs", B // 64,
                       code_chunks())
    print("export done ->", OUT)


if __name__ == "__main__":
    sys.exit(main())
