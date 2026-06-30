#!/usr/bin/env python3
"""
Foundation for the large-k (top-10000) benchmark: find the operating point.

All four systems (CPU/GPU x with/without BBC) share the same IVF candidate set at
a given nprobe, so they reach the SAME recall there -- the experiment is a speed
comparison at a fixed recall. This script finds the nprobe at which the probed
clusters cover >= 90% of the true top-10000 (recall@10000 >= 0.9), and reports the
resulting candidate-set size (which drives every implementation's scale).
"""
import os, time
import numpy as np
import faiss

DATA = os.environ.get("BBC_DATA", "/data")
BASE = os.path.join(DATA, "wit1m_5col_openai_128d_base_caption_ref.fvecs")
QUERY = os.path.join(DATA, "wit1m_5col_openai_128d_query_caption_ref.fvecs")
K = 10000
TARGET = 0.90


def read_fvecs(p):
    a = np.fromfile(p, dtype=np.int32); d = a[0]
    return np.ascontiguousarray(a.reshape(-1, d + 1)[:, 1:].view(np.float32))


def main():
    xb = read_fvecs(BASE); xq = read_fvecs(QUERY)
    N, d = xb.shape; nq = xq.shape[0]
    print(f"N={N} d={d} nq={nq}  K={K}")

    print("computing exact top-%d ground truth ..." % K)
    t0 = time.time()
    flat = faiss.IndexFlatL2(d); flat.add(xb)
    _, gt = flat.search(xq, K)                       # (nq, K)
    print(f"  done in {time.time()-t0:.1f}s")
    np.save("/work/index/gt10000.npy", gt.astype(np.int32))

    for nlist in [1024, 2048, 4096]:
        quant = faiss.IndexFlatL2(d)
        ivf = faiss.IndexIVFFlat(quant, d, nlist)
        ivf.train(xb[np.random.RandomState(0).choice(N, 200000, replace=False)])
        _, assign = quant.search(xb, 1); assign = assign.ravel()      # base -> cluster
        sizes = np.bincount(assign, minlength=nlist)
        _, qc = quant.search(xq, nlist)                               # all clusters ranked per query
        gt_clusters = assign[gt]                                       # (nq,K) cluster of each GT neighbor

        print(f"\nnlist={nlist}  avg cluster size={sizes.mean():.0f}")
        print(f"  {'nprobe':>7} {'avg cand':>10} {'coverage(recall@%d ceiling)' % K:>28}")
        best = None
        for nprobe in [50, 100, 200, 400, 600, 800, 1200, min(1600, nlist)]:
            if nprobe > nlist: break
            covs, cands = [], []
            for i in range(nq):
                probed = qc[i, :nprobe]
                covs.append(np.isin(gt_clusters[i], probed).mean())
                cands.append(int(sizes[probed].sum()))
            cov = float(np.mean(covs)); cand = float(np.mean(cands))
            print(f"  {nprobe:>7} {cand:>10.0f} {cov:>28.4f}")
            if best is None and cov >= TARGET:
                best = (nprobe, cand, cov)
        if best:
            print(f"  -> recall@{K}>={TARGET} at nprobe={best[0]} (avg {best[1]:.0f} candidates/query)")
        else:
            print(f"  -> {TARGET} not reached within tested nprobe")


if __name__ == "__main__":
    main()
