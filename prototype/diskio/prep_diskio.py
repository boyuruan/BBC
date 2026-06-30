#!/usr/bin/env python3
"""
Prep for the async-vs-sync IO test (codes in RAM, raw vectors on O_DIRECT disk).
Both families (IVF-PQ and IVF-RaBitQ) share ONE IVF so the candidate sets match.

Outputs to /work/diskio:
  meta.txt
  centroids.f32 [nlist,d]
  pq_centroids.f32 [M,ksub,dsub]   pq_codes.u8 [N,M]              (IVF-PQ codes, in RAM)
  P.f32 [d,d]  rbq_code.u32 [N,4]  sqr_x/f_ip/e_base.f32 [N]      (IVF-RaBitQ codes, in RAM)
  list_offsets.i32 [nlist+1]  list_ids.i32 [N]   probes.i32 [nq,nprobe]
  queries.f32 [nq,d]   gt.i32 [nq,k_gt]
  base_raw.bin   float32[N][d] row-major, NO header -> record = D*4 = 512 B = 1 block
                 (offset = id*512; read 512 B O_DIRECT). THIS is the on-disk raw file.
"""
import os, numpy as np, faiss

DATA = os.environ.get("BBC_DATA", "/data")
OUT = "/work/diskio"
BASE = os.path.join(DATA, "wit1m_5col_openai_128d_base_caption_ref.fvecs")
QUERY = os.path.join(DATA, "wit1m_5col_openai_128d_query_caption_ref.fvecs")
NLIST, NPROBE, M, NBITS, K_GT = 2048, 64, 16, 8, 100


def read_fvecs(p):
    a = np.fromfile(p, dtype=np.int32); d = a[0]
    return np.ascontiguousarray(a.reshape(-1, d + 1)[:, 1:].view(np.float32))


def main():
    os.makedirs(OUT, exist_ok=True)
    xb = read_fvecs(BASE); xq = read_fvecs(QUERY)
    N, d = xb.shape; nq = xq.shape[0]; ksub, dsub = 1 << NBITS, d // M
    rs = np.random.RandomState(0)
    assert d * 4 == 512, "this test assumes D*4 == 512 B (one logical block)"

    quant = faiss.IndexFlatL2(d)
    index = faiss.IndexIVFPQ(quant, d, NLIST, M, NBITS)
    index.train(xb[rs.choice(N, 200000, replace=False)]); index.add(xb)
    cent = index.quantizer.reconstruct_n(0, NLIST).astype(np.float32)
    pq_cent = faiss.vector_to_array(index.pq.centroids).reshape(M, ksub, dsub).astype(np.float32)
    _, assign = index.quantizer.search(xb, 1); assign = assign.ravel().astype(np.int64)
    _, probes = index.quantizer.search(xq, NPROBE); probes = probes.astype(np.int32)

    il = index.invlists; pq_code = np.zeros((N, M), np.uint8)
    order = np.argsort(assign, kind="stable").astype(np.int32)
    sizes = np.bincount(assign, minlength=NLIST); offsets = np.zeros(NLIST + 1, np.int32); offsets[1:] = np.cumsum(sizes)
    for l in range(NLIST):
        sz = il.list_size(l)
        if sz == 0: continue
        ids = faiss.rev_swig_ptr(il.get_ids(l), sz)
        cod = faiss.rev_swig_ptr(il.get_codes(l), sz * M).reshape(sz, M)
        pq_code[ids] = cod

    # RaBitQ 1-bit on the same residuals
    G = rs.randn(d, d).astype(np.float32); P, _ = np.linalg.qr(G)
    res = xb - cent[assign]; t = res @ P; v = np.linalg.norm(res, axis=1) + 1e-12
    x0 = np.clip(np.abs(t).sum(1) / (v * np.sqrt(d)), 1e-3, 1.0)
    f_ip = (v / (np.sqrt(d) * x0)).astype(np.float32); sqr_x = (v * v).astype(np.float32)
    e_base = (2.0 * v * np.sqrt(np.maximum(1 - x0 * x0, 0)) / (x0 * np.sqrt(d - 1))).astype(np.float32)
    code = np.zeros((N, 4), np.uint32)
    for w in range(4):
        wts = (1 << np.arange(32)).astype(np.uint32)
        code[:, w] = ((t[:, w * 32:(w + 1) * 32] > 0) * wts).sum(1).astype(np.uint32)

    flat = faiss.IndexFlatL2(d); flat.add(xb); _, gt = flat.search(xq, K_GT); gt = gt.astype(np.int32)

    def w(n, a): a.tofile(os.path.join(OUT, n))
    w("centroids.f32", cent); w("pq_centroids.f32", pq_cent); w("pq_codes.u8", pq_code)
    w("P.f32", P.astype(np.float32)); w("rbq_code.u32", code)
    w("sqr_x.f32", sqr_x); w("f_ip.f32", f_ip); w("e_base.f32", e_base)
    w("list_offsets.i32", offsets); w("list_ids.i32", order)
    w("probes.i32", probes); w("queries.f32", xq.astype(np.float32)); w("gt.i32", gt)
    xb.astype(np.float32).tofile(os.path.join(OUT, "base_raw.bin"))   # 512 MB raw, 512 B/record

    with open(os.path.join(OUT, "meta.txt"), "w") as f:
        for kk, vv in dict(N=N, d=d, nq=nq, nlist=NLIST, nprobe=NPROBE, M=M, ksub=ksub, dsub=dsub, k_gt=K_GT).items():
            f.write(f"{kk} {vv}\n")
    print(f"[prep] N={N} d={d} nq={nq} nlist={NLIST} nprobe={NPROBE} avg_cand/q={sizes[probes].sum(1).mean():.0f}")
    print(f"[prep] base_raw.bin = {N*d*4/1e6:.0f} MB ({d*4} B/record); done -> {OUT}")


if __name__ == "__main__":
    main()
