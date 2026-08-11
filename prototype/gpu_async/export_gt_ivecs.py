#!/usr/bin/env python3
"""Export rank-ordered GT .i32 [nq,K] -> .ivecs with each row sorted by id asc.

Usage: python3 export_gt_ivecs.py <in.i32> <out.ivecs> <nq> <K>
"""
import sys
import numpy as np

src, dst, nq, K = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
gt = np.memmap(src, dtype=np.int32, mode="r", shape=(nq, K))
out = np.memmap(dst, dtype=np.int32, mode="w+", shape=(nq, K + 1))
BS = 64
for i in range(0, nq, BS):
    rows = np.sort(np.asarray(gt[i:i + BS]), axis=1)
    out[i:i + BS, 0] = K
    out[i:i + BS, 1:] = rows
out.flush()
print(f"[ivecs] wrote {dst}: nq={nq} K={K}, rows sorted by id asc")
