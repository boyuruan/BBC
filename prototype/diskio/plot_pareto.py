#!/usr/bin/env python3
"""Pareto frontier: recall@100k vs QPS, MS MARCO 10M, top-100k, async out-of-core."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

nprobe = [512, 1024, 2048, 4096]
# top-100k, FULL 1677 queries, async T=8, CB=200000
pq   = dict(recall=[0.7109, 0.7613, 0.7890, 0.8001], e2e=[3.23, 2.89, 2.88, 2.71], scan=[6.9, 13.0, 24.5, 46.3])
rbq  = dict(recall=[0.7675, 0.8645, 0.9281, 0.9602], e2e=[2.46, 2.01, 1.48, 0.97], scan=[94.2, 186.1, 362.6, 719.4])
FETCH_CEIL = 3.1   # async fetch+rerank QPS, flat across nprobe (IOPS-bound)

fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4))

# ---- left: the Pareto frontier (recall vs end-to-end QPS) ----
ax.axhline(FETCH_CEIL, ls="--", lw=1.3, color="#888",
           label=f"async fetch ceiling (~{FETCH_CEIL} QPS, IOPS-bound)")
ax.axvline(0.90, ls=":", lw=1.3, color="#c0392b", label="recall@100k = 0.90 target")
for name, dat, col, mk in [("IVF-PQ (M=64)", pq, "#2c7fb8", "o"),
                           ("IVF-RaBitQ (1-bit)", rbq, "#e8702a", "s")]:
    ax.plot(dat["recall"], dat["e2e"], "-", color=col, marker=mk, ms=8, lw=2, label=name)
    for r, q, np_ in zip(dat["recall"], dat["e2e"], nprobe):
        ax.annotate(f"np={np_}", (r, q), textcoords="offset points",
                    xytext=(6, 6), fontsize=8, color=col)
ax.set_xlabel("recall@100k"); ax.set_ylabel("end-to-end QPS (scan + async fetch + rerank)")
ax.set_title("Pareto: recall vs QPS — MS MARCO 10M, top-100k\n(codes in RAM, 41 GB raw on O_DIRECT disk, async T=8, 1677 q)")
ax.grid(alpha=0.3); ax.legend(loc="upper right", fontsize=9); ax.set_ylim(0, 3.6)

# ---- right: why RaBitQ's QPS falls — scan cost explodes with nprobe ----
ax2.plot(nprobe, pq["scan"], "-o", color="#2c7fb8", lw=2, ms=7, label="IVF-PQ scan")
ax2.plot(nprobe, rbq["scan"], "-s", color="#e8702a", lw=2, ms=7, label="IVF-RaBitQ scan")
ax2.set_xscale("log", base=2); ax2.set_xticks(nprobe); ax2.set_xticklabels(nprobe)
ax2.set_xlabel("nprobe (candidates/query: 0.86M → 6.1M)"); ax2.set_ylabel("scan+select latency (ms/query)")
ax2.set_title("Scan cost vs nprobe\n(why RaBitQ trades QPS for recall)")
ax2.grid(alpha=0.3); ax2.legend(loc="upper left", fontsize=9)
for x, y in zip(nprobe, rbq["scan"]): ax2.annotate(f"{y:.0f}", (x, y), textcoords="offset points", xytext=(4, 5), fontsize=8, color="#e8702a")

fig.tight_layout()
fig.savefig("pareto_msmarco10m_top100k.png", dpi=140, bbox_inches="tight")
print("wrote pareto_msmarco10m_top100k.png")
