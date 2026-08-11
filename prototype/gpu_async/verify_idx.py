#!/usr/bin/env python3
"""Semantic numeric verification of /data/idx (10M MS MARCO index_lk-style files).

Recomputes RaBitQ code / sqr_x / f_ip / e_base from base_raw.bin for a sample
(~100 random ids + first 2 ids of each cluster) and compares against the idx
files. Also checks CSR consistency, probes == nearest nprobe centroids, and
queries_msmarco.f32 == idx/queries.f32.

Conventions under test (from prep_largek.py):
  res = x - centroids[assign]; t = res @ P
  bit j of uint32 word w = dim 32*w+j, set iff t > 0
  x0 = |t|.sum()/(||res||*sqrt(d)) clipped to [1e-3, 1]
  f_ip = ||res||/(sqrt(d)*x0); sqr_x = ||res||^2
  e_base = 2*||res||*sqrt(1-x0^2)/(x0*sqrt(d-1))
  assign = nearest centroid (L2); CSR = stable argsort by assign
"""
import numpy as np
import time

DATA = "/data"
IDX = "/data/idx"
N, d, nq, nlist, nprobe = 10_000_000, 1024, 1677, 8192, 4096

t0 = time.time()
base = np.memmap(f"{DATA}/base_raw.bin", dtype=np.float32, mode="r", shape=(N, d))
P = np.fromfile(f"{IDX}/P.f32", dtype=np.float32).reshape(d, d)
cent = np.fromfile(f"{IDX}/centroids.f32", dtype=np.float32).reshape(nlist, d)
code = np.memmap(f"{IDX}/rbq_code.u32", dtype=np.uint32, mode="r", shape=(N, d // 32))
sqr_x = np.memmap(f"{IDX}/sqr_x.f32", dtype=np.float32, mode="r")
f_ip = np.memmap(f"{IDX}/f_ip.f32", dtype=np.float32, mode="r")
e_base = np.memmap(f"{IDX}/e_base.f32", dtype=np.float32, mode="r")
offs = np.fromfile(f"{IDX}/list_offsets.i32", dtype=np.int32)
lids = np.fromfile(f"{IDX}/list_ids.i32", dtype=np.int32)
probes = np.fromfile(f"{IDX}/probes.i32", dtype=np.int32).reshape(nq, nprobe)
q_idx = np.fromfile(f"{IDX}/queries.f32", dtype=np.float32).reshape(nq, d)
q_raw = np.fromfile(f"{DATA}/queries_msmarco.f32", dtype=np.float32).reshape(nq, d)
print(f"[load] {time.time()-t0:.1f}s")

# ---------- sample ids: 100 random + head 2 of each cluster ----------
rng = np.random.RandomState(12345)
rand_ids = rng.choice(N, 100, replace=False)
head_ids = []
for c in range(nlist):
    b, e = int(offs[c]), int(offs[c + 1])
    if e > b:
        head_ids.append(int(lids[b]))
    if e > b + 1:
        head_ids.append(int(lids[b + 1]))
ids = np.unique(np.concatenate([rand_ids, np.array(head_ids, dtype=np.int64)]))
m = len(ids)
print(f"[sample] {m} vectors ({len(rand_ids)} random + {len(head_ids)} cluster heads)")

# ---------- recompute assign (nearest centroid, L2) ----------
t0 = time.time()
X = np.asarray(base[ids])  # [m, d]
cn2 = (cent.astype(np.float64) ** 2).sum(1)
xn2 = (X.astype(np.float64) ** 2).sum(1, keepdims=True)
assign = np.zeros(m, dtype=np.int64)
BS = 2048
for i in range(0, m, BS):
    xb = X[i:i + BS].astype(np.float64)
    d2 = xn2[i:i + BS] + cn2[None, :] - 2.0 * (xb @ cent.astype(np.float64).T)
    assign[i:i + BS] = d2.argmin(1)
print(f"[assign] {time.time()-t0:.1f}s")

# ---------- CSR / assign consistency ----------
t0 = time.time()
ok_csr = True
if not (np.diff(offs.astype(np.int64)) >= 0).all():
    print("[csr] FAIL: offsets not monotone"); ok_csr = False
if offs[0] != 0 or offs[-1] != N:
    print(f"[csr] FAIL: offs[0]={offs[0]} offs[-1]={offs[-1]}"); ok_csr = False
if np.unique(lids.astype(np.int64)).size != N:
    print("[csr] FAIL: list_ids not a permutation"); ok_csr = False
# check every sampled id sits in its assign list and head lists are homogeneous
in_list = 0
for k in range(m):
    c = assign[k]
    b, e = int(offs[c]), int(offs[c + 1])
    if ids[k] in lids[b:e]:
        in_list += 1
print(f"[csr] monotone/permutation ok={ok_csr}; sampled ids inside their assign list: {in_list}/{m}")

# ---------- recompute RaBitQ code + factors ----------
t0 = time.time()
res = X - cent[assign]
t = res.astype(np.float32) @ P  # float32 like the generator
v = np.linalg.norm(res.astype(np.float64), axis=1) + 1e-12
bits = (t > 0)
rec_code = np.zeros((m, d // 32), np.uint32)
w32 = (1 << np.arange(32)).astype(np.uint32)
for w in range(d // 32):
    rec_code[:, w] = (bits[:, w * 32:(w + 1) * 32] * w32).sum(1).astype(np.uint32)
stored = np.asarray(code[ids])
xor = (rec_code ^ stored)
mism_bits = np.bitwise_count(xor).sum() if hasattr(np, "bitwise_count") else \
    np.unpackbits(xor.view(np.uint8)).sum()
total_bits = m * d
bad_rows = (xor != 0).any(1).sum()
print(f"[code] mismatch bits = {mism_bits}/{total_bits} ({mism_bits/total_bits:.3e}), rows with any mismatch = {bad_rows}/{m}")

# float64 recompute to see if mismatches are fp-rounding sign flips near zero
t64 = res.astype(np.float64) @ P.astype(np.float64)
near0 = np.abs(t64) < 1e-4 * (np.abs(t64).mean() + 1e-30)
print(f"[code] |t| near-zero (<1e-4*mean) entries: {near0.sum()}/{t64.size}")

x0 = np.abs(t64).sum(1) / (v * np.sqrt(d)); x0 = np.clip(x0, 1e-3, 1.0)
rec_fip = (v / (np.sqrt(d) * x0)).astype(np.float32)
rec_sqr = (v * v).astype(np.float32)
rec_eb = (2.0 * v * np.sqrt(np.maximum(1 - x0 * x0, 0)) / (x0 * np.sqrt(d - 1))).astype(np.float32)

def rel_err(a, b):
    a = a.astype(np.float64); b = np.asarray(b).astype(np.float64)
    return np.abs(a - b) / np.maximum(np.abs(b), 1e-30)

re_fip = rel_err(rec_fip, f_ip[ids]); re_sqr = rel_err(rec_sqr, sqr_x[ids]); re_eb = rel_err(rec_eb, e_base[ids])
print(f"[factors] f_ip  max rel err = {re_fip.max():.3e}  mean = {re_fip.mean():.3e}")
print(f"[factors] sqr_x max rel err = {re_sqr.max():.3e}  mean = {re_sqr.mean():.3e}")
print(f"[factors] e_base max rel err = {re_eb.max():.3e}  mean = {re_eb.mean():.3e}")
print(f"[recompute] {time.time()-t0:.1f}s")

# ---------- probes == nearest nprobe centroids ----------
t0 = time.time()
qs = rng.choice(nq, 10, replace=False)
for qi in qs:
    qq = q_idx[qi].astype(np.float64)
    d2 = ((cent.astype(np.float64) - qq) ** 2).sum(1)
    ref = np.argsort(d2)[:nprobe]
    st = probes[qi].astype(np.int64)
    same_set = len(np.intersect1d(ref, st)) / nprobe
    same_order = (ref == st).all()
    print(f"[probes] q={qi}: set overlap={same_set:.4f} exact-order={same_order}")
print(f"[probes] {time.time()-t0:.1f}s")

# ---------- queries file identity ----------
same = np.array_equal(q_idx, q_raw)
maxdiff = np.abs(q_idx.astype(np.float64) - q_raw.astype(np.float64)).max()
print(f"[queries] idx/queries.f32 == queries_msmarco.f32: {same} (max abs diff {maxdiff:.3e})")

# ---------- gt100k basic sanity ----------
gt = np.memmap(f"{IDX}/gt100k_1677.i32", dtype=np.int32, mode="r", shape=(nq, 100000))
g0 = gt[0]
print(f"[gt100k] q0 head ids {g0[:5].tolist()} sorted-by-rank (not id); unique in row0={np.unique(g0).size}")
print("[done]")
