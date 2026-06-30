#!/usr/bin/env python3
"""
Streaming prep for MS MARCO 10M (1024-d, Cohere embed-english-v3) — codes in RAM,
raw vectors on a 40 GB O_DIRECT disk file. 10M x 1024 fp32 = 40 GB > RAM, so we
NEVER hold all vectors: train IVF/PQ on a subsample, then stream each parquet shard
(assign + PQ + RaBitQ codes into RAM-resident code arrays, append raw fp32 to disk).

Outputs to OUT (/m/idx):
  meta.txt, centroids.f32 [nlist,d], pq_centroids.f32 [M,256,dsub], pq_codes.u8 [N,M]
  P.f32 [d,d], rbq_code.u32 [N, d/32], sqr_x/f_ip/e_base.f32 [N]
  list_offsets.i32 [nlist+1], list_ids.i32 [N], probes.i32 [nq,nprobe], queries.f32 [nq,d]
  /m/base_raw.bin   float32[N][1024], 4096 B/record (one 4 KiB block) -> the on-disk raw file
"""
import os, sys, glob, numpy as np, faiss, pyarrow.parquet as pq

M_DIR = os.environ.get("M_DIR", "/m")
OUT = os.environ.get("OUT", "/m/idx")
TARGET_N = int(os.environ.get("TARGET_N", 10_000_000))
NLIST = int(os.environ.get("NLIST", 16384))
PQM = int(os.environ.get("PQM", 64))           # PQ subquantizers (1024/64 = 16-d subvecs)
NPROBE = int(os.environ.get("NPROBE", 1024))   # generous; coverage tuned later
TRAIN_N = int(os.environ.get("TRAIN_N", 600_000))


def shard_embs(path):
    # zero-copy: ListArray child .values reshaped -> (rows, dim). NEVER to_pylist()
    # (to_pylist on a 1.76M x 1024 column builds a ~50 GB Python object -> OOM).
    t = pq.read_table(path, columns=["emb"])
    col = t.column("emb").combine_chunks()
    flat = col.values.to_numpy(zero_copy_only=False)
    return np.ascontiguousarray(flat.reshape(len(col), -1)).astype(np.float32, copy=False)


def main():
    os.makedirs(OUT, exist_ok=True)
    shards = sorted(glob.glob(os.path.join(M_DIR, "msmarco_v2.1_doc_segmented_*.parquet")))
    assert shards, "no passage parquet shards found"
    print(f"[prep] {len(shards)} shards; target N={TARGET_N} nlist={NLIST} PQM={PQM}", flush=True)

    d = 1024; ksub, dsub = 256, d // PQM
    # ---- train IVF + PQ on a subsample from shard 0 ----
    s0 = shard_embs(shards[0])
    tr = s0[np.random.RandomState(0).choice(len(s0), min(TRAIN_N, len(s0)), replace=False)]
    quant = faiss.IndexFlatL2(d); index = faiss.IndexIVFPQ(quant, d, NLIST, PQM, 8)
    print(f"[prep] training IVF-PQ on {len(tr)} ..."); index.train(tr)
    cent = quant.reconstruct_n(0, NLIST).astype(np.float32)
    pq_cent = faiss.vector_to_array(index.pq.centroids).reshape(PQM, ksub, dsub).astype(np.float32)
    rs = np.random.RandomState(1); G = rs.randn(d, d).astype(np.float32); P, _ = np.linalg.qr(G)
    print("[prep] trained; rotation P ready")

    nwords = d // 32
    pq_codes = np.empty((TARGET_N, PQM), np.uint8)
    rbq = np.empty((TARGET_N, nwords), np.uint32)
    sqr_x = np.empty(TARGET_N, np.float32); f_ip = np.empty(TARGET_N, np.float32); e_base = np.empty(TARGET_N, np.float32)
    assign_all = np.empty(TARGET_N, np.int64)
    raw = open(os.path.join(M_DIR, "base_raw.bin"), "wb")

    CH = 500_000; wts = (1 << np.arange(32)).astype(np.uint32)
    n = 0
    for si, sh in enumerate(shards):
        if n >= TARGET_N: break
        emb = s0 if si == 0 else shard_embs(sh)
        if si == 0: s0 = None
        take = min(len(emb), TARGET_N - n); emb = emb[:take]
        emb.tofile(raw)                                            # append raw fp32 -> 4096 B/record
        for c0 in range(0, take, CH):                             # sub-chunk to cap peak RAM ~11 GB
            e = emb[c0:c0+CH]; m = len(e); g = n + c0
            a = quant.search(e, 1)[1].ravel(); assign_all[g:g+m] = a
            res = e - cent[a]
            pq_codes[g:g+m] = index.pq.compute_codes(res)         # residual PQ
            t = res @ P; v = np.linalg.norm(res, axis=1) + 1e-12
            x0 = np.clip(np.abs(t).sum(1) / (v*np.sqrt(d)), 1e-3, 1.0)
            f_ip[g:g+m] = v/(np.sqrt(d)*x0); sqr_x[g:g+m] = v*v
            e_base[g:g+m] = 2.0*v*np.sqrt(np.maximum(1-x0*x0,0))/(x0*np.sqrt(d-1))
            for w in range(nwords):
                rbq[g:g+m, w] = ((t[:, w*32:(w+1)*32] > 0)*wts).sum(1).astype(np.uint32)
            del res, t
        del emb
        n += take
        print(f"[prep] shard {si}: +{take} -> N={n}  ({n*4096/1e9:.1f} GB raw written)", flush=True)
    raw.close()
    N = n
    pq_codes=pq_codes[:N]; rbq=rbq[:N]; sqr_x=sqr_x[:N]; f_ip=f_ip[:N]; e_base=e_base[:N]; assign_all=assign_all[:N]

    order = np.argsort(assign_all, kind="stable").astype(np.int32)
    sizes = np.bincount(assign_all, minlength=NLIST); offsets=np.zeros(NLIST+1,np.int32); offsets[1:]=np.cumsum(sizes)
    # reorder codes into CSR (list) order so a cluster's members are contiguous? keep id-indexed; CSR via list_ids
    xq = np.fromfile(os.path.join(M_DIR, "queries_msmarco.f32"), np.float32).reshape(-1, d)
    _, probes = quant.search(xq, NPROBE)

    def w(nm, a): a.tofile(os.path.join(OUT, nm))
    w("centroids.f32", cent); w("pq_centroids.f32", pq_cent); w("pq_codes.u8", pq_codes)
    w("P.f32", P.astype(np.float32)); w("rbq_code.u32", rbq)
    w("sqr_x.f32", sqr_x); w("f_ip.f32", f_ip); w("e_base.f32", e_base)
    w("list_offsets.i32", offsets); w("list_ids.i32", order)
    w("probes.i32", probes.astype(np.int32)); w("queries.f32", xq.astype(np.float32))
    with open(os.path.join(OUT,"meta.txt"),"w") as f:
        for k,v in dict(N=N,d=d,nq=len(xq),nlist=NLIST,nprobe=NPROBE,M=PQM,ksub=ksub,dsub=dsub).items(): f.write(f"{k} {v}\n")
    print(f"[prep] DONE N={N} nq={len(xq)} avg_cand@nprobe={sizes[probes].sum(1).mean():.0f}; raw=/m/base_raw.bin")


if __name__ == "__main__":
    main()
