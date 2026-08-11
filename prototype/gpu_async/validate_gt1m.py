#!/usr/bin/env python3
"""Validate gt1m_1677.i32 (GPU fp32 SGEMM exact top-1M).

Check A: 2 random queries recomputed on CPU in float64 over all 10M vectors;
         set-level comparison against the GPU result (ties at the K boundary
         may legitimately differ; report the count).
Check B: 5 queries: GPU gt1m first 100k (as a set) vs existing gt100k_1677
         (independently generated); report containment |inter|/100k.
Check C: rank-order sanity: for 2 queries recompute d2 (fp64) of the emitted
         ids and verify nondecreasing along the row (within fp32/fp64 gap).
"""
import time
import numpy as np

DATA = "/home/ruanboyu/msmarco-data"
IDX = f"{DATA}/idx"
N, d, nq, K = 10_000_000, 1024, 1677, 1_000_000
CH = 250000

base = np.memmap(f"{DATA}/base_raw.bin", dtype=np.float32, mode="r", shape=(N, d))
queries = np.fromfile(f"{IDX}/queries.f32", dtype=np.float32).reshape(nq, d)
gt1m = np.memmap(f"{IDX}/gt1m_1677.i32", dtype=np.int32, mode="r", shape=(nq, K))
gt100k = np.memmap(f"{IDX}/gt100k_1677.i32", dtype=np.int32, mode="r", shape=(nq, 100000))

rng = np.random.RandomState(777)
val_qs = rng.choice(nq, 2, replace=False)
print(f"[A] CPU fp64 exact recompute for queries {val_qs.tolist()}")

def cpu_top1m(q):
    q64 = q.astype(np.float64)
    qn = (q64 * q64).sum()
    best_d = np.full(K, np.inf)
    best_i = np.full(K, -1, dtype=np.int64)
    t0 = time.time()
    for c in range(0, N, CH):
        cn = min(CH, N - c)
        X = np.asarray(base[c:c + cn], dtype=np.float64)
        xn = (X * X).sum(1)
        d2 = xn + qn - 2.0 * (X @ q64)
        ids = np.arange(c, c + cn, dtype=np.int64)
        all_d = np.concatenate([best_d, d2])
        all_i = np.concatenate([best_i, ids])
        sel = np.argpartition(all_d, K - 1)[:K]
        best_d, best_i = all_d[sel], all_i[sel]
    order = np.lexsort((best_i, best_d))  # by (dist, id)
    print(f"    cpu pass done in {time.time()-t0:.0f}s; boundary gap d[999999]={best_d[order[-1]]:.6f} d[999998]={best_d[order[-2]]:.6f}")
    return best_i[order], best_d[order]

for qi in val_qs:
    ref_ids, ref_d = cpu_top1m(queries[qi])
    gpu_ids = np.asarray(gt1m[qi], dtype=np.int64)
    inter = np.intersect1d(ref_ids, gpu_ids).size
    print(f"    q={qi}: |CPU∩GPU|/1M = {inter/K:.6f} (diff {K-inter})")
    # rank-order sanity on GPU row (fp64 distances of emitted ids, sampled)
    sub = gpu_ids[:2000]
    ds = ((np.asarray(base[sub], dtype=np.float64) - queries[qi].astype(np.float64)) ** 2).sum(1)
    viol = int((np.diff(ds) < -1e-3).sum())
    print(f"    q={qi}: first-2000 rank order violations (fp64, tol 1e-3): {viol}")

print("[B] containment of gt100k in gt1m[:100k]")
qs5 = rng.choice(nq, 5, replace=False)
for qi in qs5:
    a = np.unique(np.asarray(gt1m[qi, :100000], dtype=np.int64))
    b = np.unique(np.asarray(gt100k[qi], dtype=np.int64))
    inter = np.intersect1d(a, b).size
    print(f"    q={qi}: |gt1m[:100k] ∩ gt100k|/100k = {inter/100000:.6f}")
print("[done]")
