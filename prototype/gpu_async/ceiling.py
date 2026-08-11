#!/usr/bin/env python3
"""Recall ceiling for nprobe=4096 candidate sets on 10M MS MARCO.

Candidate set per query = union of inverted lists listed in probes (CSR).
ceiling@K = mean over queries of |GT_K ∩ cand| / K.

Usage: python3 ceiling.py <gt.i32> <K> [label]
"""
import sys, time
import numpy as np

IDX = "/home/ruanboyu/msmarco-data/idx"
N, nq, nlist, nprobe = 10_000_000, 1677, 8192, 4096

gt_path, K = sys.argv[1], int(sys.argv[2])
label = sys.argv[3] if len(sys.argv) > 3 else gt_path

offs = np.fromfile(f"{IDX}/list_offsets.i32", dtype=np.int32).astype(np.int64)
lids = np.fromfile(f"{IDX}/list_ids.i32", dtype=np.int32)
probes = np.fromfile(f"{IDX}/probes.i32", dtype=np.int32).reshape(nq, nprobe)
gt = np.memmap(gt_path, dtype=np.int32, mode="r", shape=(nq, K))

marker = np.zeros(N, dtype=bool)
hits_sum = 0.0
cand_sizes = []
t0 = time.time()
for qi in range(nq):
    p = probes[qi].astype(np.int64)
    starts, lens = offs[p], offs[p + 1] - offs[p]
    cs = np.cumsum(lens)
    total = int(cs[-1])
    idx = np.arange(total) - np.repeat(cs - lens, lens) + np.repeat(starts, lens)
    cand = lids[idx]
    marker[cand] = True
    hits_sum += marker[np.asarray(gt[qi], dtype=np.int64)].sum()
    marker[cand] = False
    cand_sizes.append(total)
    if (qi + 1) % 200 == 0:
        print(f"  [{label}] {qi+1}/{nq} ({time.time()-t0:.0f}s)", flush=True)

ceil = hits_sum / (nq * K)
print(f"[ceiling] {label}: K={K} ceiling = {ceil:.6f}  "
      f"(avg cand/query = {np.mean(cand_sizes):.0f}, "
      f"elapsed {time.time()-t0:.0f}s)")
