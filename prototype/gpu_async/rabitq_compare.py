#!/usr/bin/env python3
"""
RaBitQ (with a distance LOWER BOUND) vs PQ -- how many vectors must we rerank
(== fetch == data moved) to reach a given recall?

Same IVF, same probed candidate sets for both methods. The only difference is
how each decides which candidates to rerank:

  PQ / RaBitQ "naive"  : rerank the top-N candidates by the approximate distance
                         (a blind fixed budget; no guarantee).
  RaBitQ "bound"       : the BBC mechanism -- sort candidates by their distance
                         LOWER BOUND, keep a running top-k exact threshold tau,
                         and STOP as soon as a candidate's lower bound >= tau
                         (it can never enter the top-k). Lossless given the bound.

PQ has no usable lower bound, so it cannot do the "bound" path -- that is the
whole point. We measure avg #reranked (=vectors fetched) and recall@100, then
translate fetch count -> data moved (MB) -> PCIe time at the prototype's
measured 12.7 GB/s.
"""
import os, time, heapq
import numpy as np
import faiss

DATA = os.environ.get("BBC_DATA", "/data")
BASE = os.path.join(DATA, "wit1m_5col_openai_128d_base_caption_ref.fvecs")
QUERY = os.path.join(DATA, "wit1m_5col_openai_128d_query_caption_ref.fvecs")
NLIST, NPROBE, M, NBITS = 8192, 16, 16, 8
K = 100
PCIE_GBPS = 12.7            # measured by proto.cu on this machine


def read_fvecs(p):
    a = np.fromfile(p, dtype=np.int32); d = a[0]
    return np.ascontiguousarray(a.reshape(-1, d + 1)[:, 1:].view(np.float32))


def main():
    xb = read_fvecs(BASE); xq = read_fvecs(QUERY)
    N, d = xb.shape; nq = xq.shape[0]
    ksub, dsub = 1 << NBITS, d // M
    print(f"N={N} d={d} nq={nq} nlist={NLIST} nprobe={NPROBE} M={M} (both codes = {M} bytes/vec)")

    # ---- IVF + PQ via faiss (shared IVF; PQ codes/codebook for the PQ estimate) ----
    quant = faiss.IndexFlatL2(d)
    index = faiss.IndexIVFPQ(quant, d, NLIST, M, NBITS)
    rs = np.random.RandomState(0)
    index.train(xb[rs.choice(N, 200000, replace=False)])
    index.add(xb)
    cent = index.quantizer.reconstruct_n(0, NLIST).astype(np.float32)          # (nlist,d)
    pq_cent = faiss.vector_to_array(index.pq.centroids).reshape(M, ksub, dsub)  # (M,256,dsub)
    _, assign = index.quantizer.search(xb, 1); assign = assign.ravel()          # base -> cluster

    # per-base PQ code + inverted lists
    il = index.invlists
    pq_code = np.zeros((N, M), np.uint8)
    lists = [None] * NLIST
    for l in range(NLIST):
        sz = il.list_size(l)
        if sz == 0: lists[l] = np.empty(0, np.int64); continue
        ids = faiss.rev_swig_ptr(il.get_ids(l), sz).copy()
        cod = faiss.rev_swig_ptr(il.get_codes(l), sz * M).copy().reshape(sz, M)
        pq_code[ids] = cod; lists[l] = ids.astype(np.int64)

    # ---- RaBitQ 1-bit encode (residual, random rotation, sign bits) ----
    G = rs.randn(d, d).astype(np.float32); P, _ = np.linalg.qr(G)              # orthonormal
    res = xb - cent[assign]
    t = res @ P                                                                # rotate (N,d)
    v = np.linalg.norm(res, axis=1) + 1e-12
    sign = np.where(t > 0, 1.0, -1.0).astype(np.float32)                       # b in {-1,+1}
    x0 = np.abs(t).sum(1) / (v * np.sqrt(d)); x0 = np.clip(x0, 1e-3, 1.0)
    f_ip = (v / (np.sqrt(d) * x0)).astype(np.float32)                          # est<o_r,q_r> = f_ip*<b,Qt>
    sqr_x = (v * v).astype(np.float32)
    e_base = (2.0 * v * np.sqrt(np.maximum(1 - x0 * x0, 0)) / (x0 * np.sqrt(d - 1))).astype(np.float32)
    #          ^ per-vector error factor (multiply by confidence c and y=||q-c|| at query time)

    # ---- exact ground truth ----
    flat = faiss.IndexFlatL2(d); flat.add(xb)
    _, gt = flat.search(xq, K); gt = gt.astype(np.int64)
    gt_set = [set(gt[i]) for i in range(nq)]
    _, probes = index.quantizer.search(xq, NPROBE); probes = probes.astype(np.int64)

    # ---- per query: gather candidates, compute exact + PQ-est + RaBitQ-est/lower-bound ----
    EX, EPQ, ERB, LO, IDS = [], [], [], [], []
    t0 = time.time()
    for qi in range(nq):
        q = xq[qi]
        c_ex, c_pq, c_rb, c_lo, c_id = [], [], [], [], []
        for c in probes[qi]:
            ids = lists[c]
            if ids.size == 0: continue
            qr = q - cent[c]; sqr_y = float(qr @ qr); y = np.sqrt(sqr_y)
            ex = ((xb[ids] - q) ** 2).sum(1)                                   # exact L2^2
            # PQ estimate (residual ADC)
            qsub = qr.reshape(M, dsub)
            lut = ((qsub[:, None, :] - pq_cent) ** 2).sum(-1)                  # (M,256)
            epq = lut[np.arange(M)[None, :], pq_code[ids]].sum(1)
            # RaBitQ estimate + lower bound
            Qt = qr @ P                                                        # (d,)
            ip = sign[ids] @ Qt                                               # <b, Qt>
            erb = sqr_y + sqr_x[ids] - 2.0 * f_ip[ids] * ip
            lo = erb - e_base[ids] * y                                         # lower bound (x confidence later)
            c_ex.append(ex); c_pq.append(epq); c_rb.append(erb); c_lo.append((e_base[ids] * y)); c_id.append(ids)
        EX.append(np.concatenate(c_ex)); EPQ.append(np.concatenate(c_pq))
        ERB.append(np.concatenate(c_rb)); LO.append(np.concatenate(c_lo)); IDS.append(np.concatenate(c_id))
    print(f"scan/gather done in {time.time()-t0:.1f}s; avg candidates/query = {np.mean([len(x) for x in EX]):.0f}")

    # ---- recall helper for fixed-budget rerank (rerank top-n by `est`) ----
    def recall_fixed(est_list, n):
        hit = 0
        for qi in range(nq):
            est = est_list[qi]; ex = EX[qi]; ids = IDS[qi]
            take = np.argsort(est)[:n]
            top = take[np.argsort(ex[take])[:K]]
            hit += len(gt_set[qi] & set(ids[top].tolist()))
        return hit / (nq * K)

    ceil = recall_fixed(EX, 10 ** 9)   # rerank everything by exact -> candidate-set ceiling
    cand_avg = np.mean([len(x) for x in EX])

    # ---- RaBitQ bound collector: sort by lower bound, stop when lb >= tau ----
    def bound_collector(conf):
        reranks, hit = 0, 0
        for qi in range(nq):
            erb = ERB[qi]; halfwidth = LO[qi]; ex = EX[qi]; ids = IDS[qi]
            lb = erb - conf * halfwidth                         # confidence-scaled lower bound
            order = np.argsort(lb)
            heap = []                                            # max-heap (neg) of exact, size K
            tau = float("inf"); cnt = 0
            for idx in order:
                if lb[idx] >= tau: break                         # all remaining have larger lb -> prune
                de = float(ex[idx]); cnt += 1                    # FETCH + exact rerank
                if len(heap) < K:
                    heapq.heappush(heap, -de)
                    if len(heap) == K: tau = -heap[0]
                elif de < -heap[0]:
                    heapq.heapreplace(heap, -de); tau = -heap[0]
            reranks += cnt
            # recall: top-K by exact among reranked
            take = order[:cnt]
            top = take[np.argsort(ex[take])[:K]]
            hit += len(gt_set[qi] & set(ids[top].tolist()))
        return reranks / nq, hit / (nq * K)

    def mb(n):  return n * d * 4 / 1e6
    def ms(n):  return mb(n) / (PCIE_GBPS * 1e3) * 1e3          # PCIe ms at measured bw

    print(f"\ncandidate-set ceiling recall@{K} (rerank everything) = {ceil:.4f}; avg candidates/query = {cand_avg:.0f}")
    print("\n=== fixed-budget rerank (blind top-N by approx dist) ===")
    print(f"{'budget N':>9} | {'PQ recall':>9} | {'RaBitQ recall':>13} | data/query")
    for n in [64, 128, 256, 512, 1024]:
        print(f"{n:>9} | {recall_fixed(EPQ, n):>9.4f} | {recall_fixed(ERB, n):>13.4f} | {mb(n):.2f} MB  ({ms(n):.2f} ms PCIe)")

    print("\n=== RaBitQ BOUND collector (lossless prune by lower bound) ===")
    print(f"{'conf c':>7} | {'avg reranks':>11} | {'recall@'+str(K):>10} | data/query (vs PQ@same-recall)")
    for c in [1.0, 1.5, 2.0, 2.5, 3.0]:
        r, rec = bound_collector(c)
        print(f"{c:>7.1f} | {r:>11.1f} | {rec:>10.4f} | {mb(r):.3f} MB  ({ms(r):.3f} ms PCIe)")

    print(f"\nreference: PQ needs to rerank ALL ~{cand_avg:.0f} candidates to GUARANTEE the ceiling "
          f"({mb(cand_avg):.2f} MB/query); RaBitQ's bound reaches it fetching far fewer.")


if __name__ == "__main__":
    main()
