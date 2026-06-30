#!/usr/bin/env python3
"""
Exact GT@100k for a query subset (chunked, streams base_raw.bin so it never holds
10M x 1024 in RAM) + coverage sweep to find the nprobe giving recall@k >= 0.9 for
k=10k and k=100k. Cohere embeddings are unit-norm -> IP ranking == L2 ranking.
"""
import os, numpy as np

IDX = "/m/idx"; RAW = "/m/base_raw.bin"
NQG = int(os.environ.get("NQG", 256))      # queries to build GT for (subset)
KMAX = 100000
CHUNK = int(os.environ.get("CHUNK", 250_000))


def meta():
    m = {}
    for line in open(os.path.join(IDX, "meta.txt")):
        k, v = line.split(); m[k] = int(v)
    return m


def main():
    m = meta(); N, d, nlist, nprobe_max = m["N"], m["d"], m["nlist"], m["nprobe"]
    xq = np.fromfile(os.path.join(IDX, "queries.f32"), np.float32).reshape(-1, d)[:NQG]
    print(f"GT for {len(xq)} queries over N={N}, d={d}; k_max={KMAX}", flush=True)

    run_d = np.full((NQG, KMAX), -1e30, np.float32)     # running top-KMAX by IP (desc)
    run_i = np.full((NQG, KMAX), -1, np.int64)
    raw = open(RAW, "rb")
    off = 0
    while off < N:
        cnt = min(CHUNK, N - off)
        buf = np.fromfile(raw, np.float32, count=cnt * d).reshape(cnt, d)
        ip = xq @ buf.T                                  # (NQG, cnt) inner products
        kk = min(KMAX, cnt)
        idx = np.argpartition(-ip, kk - 1, axis=1)[:, :kk]      # top-kk of this chunk
        cd = np.take_along_axis(ip, idx, 1); ci = idx + off
        # merge running + chunk -> keep top-KMAX
        md = np.concatenate([run_d, cd], 1); mi = np.concatenate([run_i, ci], 1)
        sel = np.argpartition(-md, KMAX - 1, axis=1)[:, :KMAX]
        run_d = np.take_along_axis(md, sel, 1); run_i = np.take_along_axis(mi, sel, 1)
        off += cnt; print(f"  chunk -> {off}/{N}", flush=True)
    raw.close()
    # sort each row desc by ip
    order = np.argsort(-run_d, axis=1); gt = np.take_along_axis(run_i, order, 1).astype(np.int32)
    out_name = f"gt100k_{NQG}.i32"
    gt.tofile(os.path.join(IDX, out_name))
    print(f"wrote {out_name}  shape={gt.shape}", flush=True)
    if os.environ.get("GT_ONLY"):
        print("GT_ONLY set; skipping coverage sweep", flush=True); return

    # ---- coverage: which nprobe covers 90% of true top-k ? ----
    offsets = np.fromfile(os.path.join(IDX, "list_offsets.i32"), np.int32)
    list_ids = np.fromfile(os.path.join(IDX, "list_ids.i32"), np.int32)
    cluster_of = np.empty(N, np.int32)
    for c in range(nlist): cluster_of[list_ids[offsets[c]:offsets[c+1]]] = c
    probes = np.fromfile(os.path.join(IDX, "probes.i32"), np.int32).reshape(-1, nprobe_max)[:NQG]
    gtc = cluster_of[gt]                                  # (NQG, KMAX) cluster of each GT nbr
    print("\nnprobe   cand/q     cov@10k   cov@100k", flush=True)
    for npb in [128, 256, 512, 1024, 2048, 4096]:
        if npb > nprobe_max: break
        pr = probes[:, :npb]
        c10 = c100 = 0.0
        for q in range(NQG):
            s = set(pr[q].tolist())
            inq = np.fromiter((cl in s for cl in gtc[q]), bool, KMAX)
            c100 += inq.mean(); c10 += inq[:10000].mean()
        sizes = np.bincount(cluster_of, minlength=nlist)
        cand = sizes[pr].sum(1).mean()
        print(f"{npb:6d}  {cand:9.0f}   {c10/NQG:.4f}    {c100/NQG:.4f}", flush=True)


if __name__ == "__main__":
    main()
