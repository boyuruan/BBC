#!/usr/bin/env python3
"""
Data prep for the large-k (top-10000) GPU benchmark.
Operating point: nlist=2048, nprobe=600  -> recall@10000 ceiling ~0.93 (>=0.9).

Writes (to /work/index_lk):
  meta.txt            N d nq nlist nprobe K ...
  centroids.f32       [nlist,d]
  P.f32               [d,d]            random rotation
  code.u32            [N,4]            128-bit RaBitQ sign code (4x uint32)
  sqr_x.f32 f_ip.f32 e_base.f32  [N]   per-vector RaBitQ factors
  list_offsets.i32    [nlist+1]        CSR
  list_ids.i32        [N]
  queries.f32         [nq,d]
  probes.i32          [nq,nprobe]
  base_raw.f32        [N,d]            for exact rerank (in VRAM at 1M)
  gt.i32              [nq,K]           exact top-K ground truth
"""
import os, time
import numpy as np
import faiss

DATA = os.environ.get("BBC_DATA", "/data")
OUT = "/work/index_lk"
BASE = os.path.join(DATA, "wit1m_5col_openai_128d_base_caption_ref.fvecs")
QUERY = os.path.join(DATA, "wit1m_5col_openai_128d_query_caption_ref.fvecs")
NLIST, NPROBE, K = 2048, 600, 10000


def read_fvecs(p):
    a = np.fromfile(p, dtype=np.int32); d = a[0]
    return np.ascontiguousarray(a.reshape(-1, d + 1)[:, 1:].view(np.float32))


def main():
    os.makedirs(OUT, exist_ok=True)
    xb = read_fvecs(BASE); xq = read_fvecs(QUERY)
    N, d = xb.shape; nq = xq.shape[0]
    assert d == 128
    rs = np.random.RandomState(0)

    # ---- IVF coarse ----
    quant = faiss.IndexFlatL2(d)
    ivf = faiss.IndexIVFFlat(quant, d, NLIST)
    ivf.train(xb[rs.choice(N, 200000, replace=False)])
    cent = quant.reconstruct_n(0, NLIST).astype(np.float32)
    _, assign = quant.search(xb, 1); assign = assign.ravel().astype(np.int64)
    _, probes = quant.search(xq, NPROBE); probes = probes.astype(np.int32)

    # CSR inverted lists (sorted by cluster)
    order = np.argsort(assign, kind="stable")
    list_ids = order.astype(np.int32)
    sizes = np.bincount(assign, minlength=NLIST)
    offsets = np.zeros(NLIST + 1, np.int32); offsets[1:] = np.cumsum(sizes)

    # ---- RaBitQ 1-bit encode (residual, random rotation, sign bits) ----
    G = rs.randn(d, d).astype(np.float32); P, _ = np.linalg.qr(G)
    res = xb - cent[assign]
    t = res @ P
    v = np.linalg.norm(res, axis=1) + 1e-12
    bits = (t > 0)
    x0 = np.abs(t).sum(1) / (v * np.sqrt(d)); x0 = np.clip(x0, 1e-3, 1.0)
    f_ip = (v / (np.sqrt(d) * x0)).astype(np.float32)
    sqr_x = (v * v).astype(np.float32)
    e_base = (2.0 * v * np.sqrt(np.maximum(1 - x0 * x0, 0)) / (x0 * np.sqrt(d - 1))).astype(np.float32)
    # pack 128 sign bits -> 4 x uint32 (bit j of word w = dim 32*w+j)
    code = np.zeros((N, 4), np.uint32)
    for w in range(4):
        chunk = bits[:, w * 32:(w + 1) * 32]
        weights = (1 << np.arange(32)).astype(np.uint32)
        code[:, w] = (chunk * weights).sum(1).astype(np.uint32)

    # ---- ground truth (reuse if present) ----
    gt_path = os.path.join(OUT, "gt.i32")
    cached = os.path.join("/work/index", "gt10000.npy")
    if os.path.exists(cached):
        gt = np.load(cached)[:, :K].astype(np.int32)
    else:
        flat = faiss.IndexFlatL2(d); flat.add(xb)
        _, gt = flat.search(xq, K); gt = gt.astype(np.int32)

    def w(name, arr): arr.tofile(os.path.join(OUT, name))
    w("centroids.f32", cent); w("P.f32", P.astype(np.float32))
    w("code.u32", code); w("sqr_x.f32", sqr_x); w("f_ip.f32", f_ip); w("e_base.f32", e_base)
    w("list_offsets.i32", offsets); w("list_ids.i32", list_ids)
    w("queries.f32", xq.astype(np.float32)); w("probes.i32", probes)
    w("base_raw.f32", xb.astype(np.float32)); w("gt.i32", gt)
    with open(os.path.join(OUT, "meta.txt"), "w") as f:
        for k, vv in dict(N=N, d=d, nq=nq, nlist=NLIST, nprobe=NPROBE, K=K).items():
            f.write(f"{k} {vv}\n")
    avg_cand = float(sizes[probes].sum(1).mean())
    print(f"[prep_lk] N={N} d={d} nq={nq} nlist={NLIST} nprobe={NPROBE} K={K}")
    print(f"[prep_lk] avg candidates/query = {avg_cand:.0f}; list size mean={sizes.mean():.0f} max={sizes.max()}")
    print("[prep_lk] done ->", OUT)


if __name__ == "__main__":
    main()
