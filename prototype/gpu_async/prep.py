#!/usr/bin/env python3
"""
Prepare a 1M IVF-PQ index for the GPU + async-IO prototype.

Reads WIT1M (1M x 128 OpenAI embeddings), builds an IVF-PQ index with faiss,
and exports the *raw arrays* the CUDA prototype consumes (no faiss at run time):

  meta.txt            key value pairs (dims / params)
  centroids.f32       [nlist, d]          coarse (IVF) centroids
  pq_centroids.f32    [M, ksub, dsub]     PQ sub-codebooks (residual PQ)
  list_offsets.i32    [nlist+1]           CSR offsets into the inverted lists
  list_ids.i32        [N]                 original vector id of each list member
  list_codes.u8       [N, M]              PQ code of each list member
  queries.f32         [nq, d]
  query_probes.i32    [nq, nprobe]        nprobe nearest lists per query (host coarse)
  base_raw.f32        [N, d]              raw vectors in ORIGINAL id order (rerank source)
  gt.i32              [nq, k_gt]          exact top-k ids (for recall)

The CUDA prototype does the rest on the GPU: per-(query,list) ADC LUT build,
list scan, candidate selection, and async-overlapped exact rerank.
"""
import os
import sys
import json
import numpy as np
import faiss

# ------------------------------------------------------------------ params
DATA = os.environ.get("BBC_DATA", "/data")
OUT = os.environ.get("BBC_OUT", "/work/index")
BASE = os.path.join(DATA, "wit1m_5col_openai_128d_base_caption_ref.fvecs")
QUERY = os.path.join(DATA, "wit1m_5col_openai_128d_query_caption_ref.fvecs")

NLIST = int(os.environ.get("BBC_NLIST", 8192))
M = int(os.environ.get("BBC_M", 16))      # PQ subquantizers
NBITS = 8                                  # 256 centroids/subquantizer
NPROBE = int(os.environ.get("BBC_NPROBE", 16))
K_GT = int(os.environ.get("BBC_KGT", 100))
TRAIN_N = int(os.environ.get("BBC_TRAIN_N", 200000))


def read_fvecs(path):
    a = np.fromfile(path, dtype=np.int32)
    d = a[0]
    a = a.reshape(-1, d + 1)
    return np.ascontiguousarray(a[:, 1:].view(np.float32))


def main():
    os.makedirs(OUT, exist_ok=True)
    print(f"[prep] reading {BASE}")
    xb = read_fvecs(BASE)
    xq = read_fvecs(QUERY)
    N, d = xb.shape
    nq = xq.shape[0]
    ksub, dsub = 1 << NBITS, d // M
    print(f"[prep] N={N} d={d} nq={nq} nlist={NLIST} M={M} ksub={ksub} dsub={dsub}")

    # ---- build IVF-PQ (residual PQ by default) -----------------------------
    quantizer = faiss.IndexFlatL2(d)
    index = faiss.IndexIVFPQ(quantizer, d, NLIST, M, NBITS)
    rs = np.random.RandomState(0)
    tr = xb[rs.choice(N, min(TRAIN_N, N), replace=False)]
    print(f"[prep] training on {tr.shape[0]} vectors ...")
    index.train(tr)
    index.add(xb)
    assert index.by_residual, "expected residual PQ"

    # ---- extract raw arrays ------------------------------------------------
    centroids = index.quantizer.reconstruct_n(0, NLIST).astype(np.float32)  # [nlist,d]
    pq_cent = faiss.vector_to_array(index.pq.centroids).astype(np.float32)   # [M*ksub*dsub]
    pq_cent = pq_cent.reshape(M, ksub, dsub)

    il = index.invlists
    offsets = np.zeros(NLIST + 1, dtype=np.int64)
    ids_parts, codes_parts = [], []
    for l in range(NLIST):
        sz = il.list_size(l)
        offsets[l + 1] = offsets[l] + sz
        if sz == 0:
            continue
        ids = faiss.rev_swig_ptr(il.get_ids(l), sz).copy()
        codes = faiss.rev_swig_ptr(il.get_codes(l), sz * M).copy()
        ids_parts.append(ids.astype(np.int64))
        codes_parts.append(codes.astype(np.uint8))
    list_ids = np.concatenate(ids_parts).astype(np.int32)        # [N]
    list_codes = np.concatenate(codes_parts).astype(np.uint8)    # [N*M]
    assert offsets[-1] == N == list_ids.shape[0]
    sizes = np.diff(offsets)
    print(f"[prep] list sizes: mean={sizes.mean():.1f} max={sizes.max()} min={sizes.min()}")

    # ---- per-query coarse probes (host) ------------------------------------
    _, probes = index.quantizer.search(xq, NPROBE)               # [nq,nprobe]
    probes = probes.astype(np.int32)
    max_cand = int(sizes[probes].sum(axis=1).max())
    print(f"[prep] max candidates per query over its {NPROBE} probes = {max_cand}")

    # ---- exact ground truth -------------------------------------------------
    flat = faiss.IndexFlatL2(d)
    flat.add(xb)
    _, gt = flat.search(xq, K_GT)
    gt = gt.astype(np.int32)

    # ---- write --------------------------------------------------------------
    def w(name, arr):
        p = os.path.join(OUT, name)
        arr.tofile(p)
        print(f"[prep] wrote {name:18s} {arr.dtype} {arr.shape} -> {os.path.getsize(p)/1e6:.1f}MB")

    centroids.tofile(os.path.join(OUT, "centroids.f32"))
    pq_cent.tofile(os.path.join(OUT, "pq_centroids.f32"))
    offsets.astype(np.int32).tofile(os.path.join(OUT, "list_offsets.i32"))
    w("list_ids.i32", list_ids)
    w("list_codes.u8", list_codes)
    xq.astype(np.float32).tofile(os.path.join(OUT, "queries.f32"))
    probes.tofile(os.path.join(OUT, "query_probes.i32"))
    xb.astype(np.float32).tofile(os.path.join(OUT, "base_raw.f32"))
    gt.tofile(os.path.join(OUT, "gt.i32"))

    meta = {
        "N": N, "d": d, "nq": nq, "nlist": NLIST, "M": M, "ksub": ksub,
        "dsub": dsub, "nprobe": NPROBE, "k_gt": K_GT, "max_cand": max_cand,
    }
    with open(os.path.join(OUT, "meta.txt"), "w") as f:
        for k, v in meta.items():
            f.write(f"{k} {v}\n")
    print("[prep] meta:", json.dumps(meta))
    print("[prep] done.")


if __name__ == "__main__":
    sys.exit(main())
