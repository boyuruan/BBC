#!/usr/bin/env python3
"""Train OPQ+PQ (M=256, ksub=16, 4-bit) for the 10M MS MARCO out-of-core
IVF-PQ runs and write the CPU FastScan index.

Reads: ~/msmarco-data/base_raw.bin (10M x 1024 raw f32), idx/centroids.f32,
idx/list_offsets.i32, idx/list_ids.i32 (same partition as the RaBitQ runs).

Writes (~/bbc-data/msmarco):
  rotation_msmarco.fvecs  [1024,1024] fvecs -- faiss OPQ A TRANSPOSED:
    faiss LinearTransform applies y = x @ A.T while the C++ binaries apply
    RandQ = query @ file, so the file must hold A.T (verified numerically).
  ivfpq_msmarco.index     save_disk layout (fastscan.hpp):
    6xu32 header (N,D,C,M=256,ksub=16,pq_code_size=128) + start[C] + len[C]
    + id[N] (= list_ids, grouped -> original) + centroid[C*1024] (UNROTATED;
    rotate_centroid() rotates at load) + cookbook[256*16*4] f32
    + pq_codes[N*128] u8 in grouped order (byte j = sub[2j] | sub[2j+1]<<4,
    matching pack_codes in src/bbc/opq/utils.hpp).

Peak RAM: ~9GB (4GB training sample + 1.28GB codes + batch buffers).
"""
import os
import sys
import time
import numpy as np
import faiss

IDX = "/home/ruanboyu/msmarco-data/idx"
BASE_RAW = "/home/ruanboyu/msmarco-data/base_raw.bin"
OUT = os.path.expanduser("~/bbc-data/msmarco")
N, D, C, M, KSUB = 10_000_000, 1024, 8192, 256, 16
CODE_SIZE = M * 4 // 8  # 128
SAMPLE_EVERY = 10       # 1M training rows, full-span stride sample
BATCH = 200_000


def write_vecs(path, arr):
    arr = np.ascontiguousarray(arr)
    n, d = arr.shape
    row_bytes = d * arr.dtype.itemsize
    buf = np.empty((n, 4 + row_bytes), dtype=np.uint8)
    buf[:, 0:4] = np.array([d], dtype=np.int32).view(np.uint8).reshape(1, 4)
    buf[:, 4:] = arr.view(np.uint8).reshape(n, row_bytes)
    buf.tofile(path)
    print(f"wrote {path}: n={n} d={d} dtype={arr.dtype}", flush=True)


def main():
    t_start = time.time()
    cent = np.fromfile(f"{IDX}/centroids.f32", np.float32).reshape(C, D)
    offs = np.fromfile(f"{IDX}/list_offsets.i32", np.int32)
    ids = np.fromfile(f"{IDX}/list_ids.i32", np.int32).astype(np.int64)
    assert offs[0] == 0 and offs[-1] == N and len(offs) == C + 1
    cid = np.empty(N, np.int64)
    cid[ids] = np.repeat(np.arange(C, dtype=np.int64), np.diff(offs))

    # ---- pass 1: stride-sample 1M training vectors -------------------------
    n_train = N // SAMPLE_EVERY
    sample = np.empty((n_train, D), np.float32)
    sample_idx = np.arange(0, N, SAMPLE_EVERY, dtype=np.int64)
    pos = 0
    row = 0
    with open(BASE_RAW, "rb") as f:
        while pos < n_train:
            take_rows = min(BATCH, N - row)
            chunk = np.fromfile(f, np.float32, take_rows * D).reshape(-1, D)
            # global indices of this chunk: [row, row+take_rows)
            lo = (row + SAMPLE_EVERY - 1) // SAMPLE_EVERY * SAMPLE_EVERY
            hits = np.arange(lo, row + take_rows, SAMPLE_EVERY) - row
            sample[pos:pos + len(hits)] = chunk[hits]
            pos += len(hits)
            row += take_rows
    assert pos == n_train, (pos, n_train)
    print(f"sample {sample.shape} in {time.time()-t_start:.0f}s", flush=True)

    res = sample - cent[cid[sample_idx]]

    # ---- OPQ rotation -------------------------------------------------------
    t0 = time.time()
    opq = faiss.OPQMatrix(D, M)
    opq.train(np.ascontiguousarray(res))
    A = faiss.vector_to_array(opq.A).reshape(D, D)
    ortho = np.abs(A.astype(np.float64) @ A.T.astype(np.float64)
                   - np.eye(D)).max()
    print(f"OPQ trained in {time.time()-t0:.0f}s, ortho err {ortho:.3e}",
          flush=True)
    AT = np.ascontiguousarray(A.T)   # file holds A.T (faiss applies x@A.T)
    write_vecs(f"{OUT}/rotation_msmarco.fvecs", AT)

    res_rot = np.ascontiguousarray(res @ AT)
    del res

    # ---- PQ codebook (M=256, ksub=16, nbits=4) ------------------------------
    t0 = time.time()
    pq = faiss.ProductQuantizer(D, M, 4)
    pq.train(res_rot)
    cookbook = faiss.vector_to_array(pq.centroids).reshape(M, KSUB, D // M)
    cookbook = np.ascontiguousarray(cookbook, dtype=np.float32)
    print(f"PQ trained in {time.time()-t0:.0f}s, cookbook {cookbook.shape}",
          flush=True)
    del res_rot, sample

    # ---- pass 2: encode the full base (original order) ----------------------
    codes = np.empty((N, CODE_SIZE), np.uint8)
    t0 = time.time()
    with open(BASE_RAW, "rb") as f:
        for row in range(0, N, BATCH):
            take = min(BATCH, N - row)
            chunk = np.fromfile(f, np.float32, take * D).reshape(take, D)
            rot = (chunk - cent[cid[row:row + take]]) @ AT
            rot = rot.reshape(take, M, D // M)
            sub = np.empty((take, M), np.uint8)
            for sq in range(M):
                d2 = ((rot[:, sq, None, :] - cookbook[None, sq]) ** 2).sum(-1)
                sub[:, sq] = d2.argmin(-1)
            codes[row:row + take] = sub[:, 0::2] | (sub[:, 1::2] << 4)
            print(f"  encode {row + take}/{N} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    del chunk, rot

    # ---- validation: recompute 100 random rows ------------------------------
    rng = np.random.default_rng(0)
    vs = np.sort(rng.choice(N, 100, replace=False))
    fd = os.open(BASE_RAW, os.O_RDONLY)
    xq = np.empty((100, D), np.float32)
    for i, r in enumerate(vs):
        xq[i] = np.frombuffer(os.pread(fd, D * 4, int(r) * D * 4), np.float32)
    os.close(fd)
    rot = ((xq - cent[cid[vs]]) @ AT).reshape(100, M, D // M)
    sub = np.empty((100, M), np.uint8)
    for sq in range(M):
        d2 = ((rot[:, sq, None, :] - cookbook[None, sq]) ** 2).sum(-1)
        sub[:, sq] = d2.argmin(-1)
    packed = sub[:, 0::2] | (sub[:, 1::2] << 4)
    ok = bool((packed == codes[vs]).all())
    print("recomputed 100 codes match:", ok, flush=True)
    assert ok

    # ---- write index (save_disk layout) -------------------------------------
    index_path = f"{OUT}/ivfpq_msmarco.index"
    with open(index_path, "wb") as f:
        np.array([N, D, C, M, KSUB, CODE_SIZE], np.uint32).tofile(f)
        offs[:-1].astype(np.uint32).tofile(f)          # start
        np.diff(offs).astype(np.uint32).tofile(f)      # len
        ids.astype(np.uint32).tofile(f)                # id: grouped->original
        cent.astype(np.float32).tofile(f)              # UNROTATED centroids
        cookbook.tofile(f)
        CH = 500_000
        for i0 in range(0, N, CH):
            i1 = min(i0 + CH, N)
            np.ascontiguousarray(codes[ids[i0:i1]]).tofile(f)
            print(f"  pq_codes {i1}/{N}", flush=True)
    expect = (24 + 2 * C * 4 + N * 4 + C * D * 4 + M * KSUB * (D // M) * 4
              + N * CODE_SIZE)
    actual = os.path.getsize(index_path)
    print(f"wrote {index_path}: {actual} bytes (expected {expect})", flush=True)
    assert actual == expect
    print(f"done in {time.time()-t_start:.0f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
