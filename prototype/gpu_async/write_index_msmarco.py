#!/usr/bin/env python3
"""Write ivfrabitq8192_B1024.index for the 10M MS MARCO run WITHOUT the raw
data block (plan A): load_disk() decides from the remaining file size whether
a data block is present, so the 41GB grouped copy inside the index is skipped.

Layout follows IVFRN::save() (src/bbc/rabitq/src/ivf_rabitq.h):
  header N,d,C,b (uint32 x4)
  start[C] len[C] id[N] (uint32)
  dist_to_c[N] x0[N] (float32)          -- all in grouped (list_ids) order
  centroid[C*B] (float32)               -- RandCentroid (centroids @ P)
  binary_code[N*(B/64)] (uint64)        -- grouped order
  (the data[N*D] block between centroid and binary_code is omitted)

Inputs are the files exported by export_cpu_msmarco.py plus the CSR files in
/home/ruanboyu/msmarco-data/idx. Streams the 1.28GB code section in chunks.
"""
import os
import sys
import numpy as np

IDX = "/home/ruanboyu/msmarco-data/idx"
OUT = os.path.expanduser("~/bbc-data/msmarco")
N, D, B, C = 10_000_000, 1024, 1024, 8192
CH = 500_000


def load_vecs(path, dtype):
    """Read *vecs file into an ndarray [n, d] of dtype."""
    itemsize = np.dtype(dtype).itemsize
    raw = np.fromfile(path, dtype=np.uint8)
    d = int(np.frombuffer(raw[:4], dtype=np.int32)[0])
    rec = 4 + d * itemsize
    assert raw.size % rec == 0, f"{path}: size {raw.size} not multiple of {rec}"
    n = raw.size // rec
    arr = raw.reshape(n, rec)[:, 4:].copy().view(dtype)
    return arr.reshape(n, d)


def main():
    offs = np.fromfile(f"{IDX}/list_offsets.i32", np.int32).astype(np.int64)
    ids = np.fromfile(f"{IDX}/list_ids.i32", np.int32).astype(np.int64)
    assert offs[0] == 0 and offs[-1] == N and len(offs) == C + 1
    start = offs[:-1].astype(np.uint32)
    length = np.diff(offs).astype(np.uint32)

    dist = load_vecs(f"{OUT}/dist_to_centroid_{C}.fvecs", np.float32).reshape(-1)
    x0 = load_vecs(f"{OUT}/x0_C{C}_B{B}.fvecs", np.float32).reshape(-1)
    cent = load_vecs(f"{OUT}/RandCentroid_C{C}_B{B}.fvecs", np.float32)
    assert dist.shape == (N,) and x0.shape == (N,) and cent.shape == (C, B)

    code_rec = np.dtype([("h", "<i4"), ("v", "<u8", (B // 64,))])
    codes = np.memmap(f"{OUT}/RandNet_C{C}_B{B}.Ivecs", dtype=code_rec,
                      mode="r")
    assert codes.shape[0] == N and codes["h"][0] == B // 64

    index_path = f"{OUT}/ivfrabitq{C}_B{B}.index"
    with open(index_path, "wb") as f:
        np.array([N, D, C, B], np.uint32).tofile(f)
        start.tofile(f)
        length.tofile(f)
        ids.astype(np.uint32).tofile(f)
        dist[ids].astype(np.float32).tofile(f)
        x0[ids].astype(np.float32).tofile(f)
        cent.astype(np.float32).tofile(f)
        for i0 in range(0, N, CH):
            i1 = min(i0 + CH, N)
            block = np.ascontiguousarray(codes["v"][ids[i0:i1]])
            block.tofile(f)
            print(f"  binary_code {i1}/{N}", flush=True)

    expect = (16 + 2 * C * 4 + 3 * N * 4 + C * B * 4
              + N * (B // 64) * 8)
    actual = os.path.getsize(index_path)
    print(f"wrote {index_path}: {actual} bytes (expected {expect})")
    assert actual == expect

    # ---- layout spot check -------------------------------------------------
    with open(index_path, "rb") as f:
        hdr = np.frombuffer(f.read(16), np.uint32)
        assert (hdr == [N, D, C, B]).all()
        st = np.frombuffer(f.read(4 * C), np.uint32)
        ln = np.frombuffer(f.read(4 * C), np.uint32)
        assert np.array_equal(st, start) and np.array_equal(ln, length)
        id_head = np.frombuffer(f.read(4 * 1024), np.uint32)
        assert np.array_equal(id_head, ids[:1024].astype(np.uint32))
        f.seek(16 + 2 * C * 4 + 3 * N * 4)
        cp = np.frombuffer(f.read(4 * B), np.float32)
        assert np.array_equal(cp, cent[0])
        # last code row == codes[ids[-1]]
        f.seek(-(B // 64) * 8, os.SEEK_END)
        last = np.frombuffer(f.read((B // 64) * 8), np.uint64)
        assert np.array_equal(last, codes["v"][ids[-1]])
    print("index layout spot check: OK")


if __name__ == "__main__":
    sys.exit(main())
