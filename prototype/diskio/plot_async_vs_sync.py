#!/usr/bin/env python3
"""async vs sync disk IO — MS MARCO 10M out-of-core (IVF-PQ+BBC & IVF-RaBitQ+BBC).
Fetch+rerank latency (log scale) vs thread count, at top-10k and top-100k."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ---- measured latency (ms/query), MS MARCO 10M, codes in RAM, 41GB raw on O_DIRECT disk ----
# top-10k (nprobe=512, CB=25000)
T10 = [1, 8, 32]
pq_s10,  pq_a10  = [1433.6, 1483.6, 1853.7], [56.0, 218.3, 861.6]
rb_s10,  rb_a10  = [1456.4, 1509.1, 1864.5], [55.9, 220.1, 863.3]
# top-100k (nprobe=2048, CB=200000)  -- T=32 memory-capped (200k*4KB pool/thread)
T100 = [1, 8]
pq_s100, pq_a100 = [11463.2, 11904.5], [418.9, 1787.1]
rb_s100, rb_a100 = [11503.7, 12088.8], [415.4, 1784.9]

RED, GRN = "#d1495b", "#2a9d4a"
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6))

def panel(ax, Ts, pq_s, pq_a, rb_s, rb_a, title):
    ax.plot(Ts, pq_s, "-o", color=RED, lw=2, ms=8, label="sync (IVF-PQ+BBC)")
    ax.plot(Ts, rb_s, "--s", color=RED, lw=1.8, ms=7, mfc="none", label="sync (IVF-RaBitQ+BBC)")
    ax.plot(Ts, pq_a, "-o", color=GRN, lw=2, ms=8, label="async (IVF-PQ+BBC)")
    ax.plot(Ts, rb_a, "--s", color=GRN, lw=1.8, ms=7, mfc="none", label="async (IVF-RaBitQ+BBC)")
    for i, t in enumerate(Ts):                              # speedup = sync/async (avg of families)
        sp = (pq_s[i] + rb_s[i]) / (pq_a[i] + rb_a[i])
        ymid = (pq_a[i] * pq_s[i]) ** 0.5
        ax.annotate(f"{sp:.0f}×", (t, ymid), ha="center", va="center", fontsize=11,
                    fontweight="bold", color="#222",
                    bbox=dict(boxstyle="round,pad=0.2", fc="#fff3cd", ec="#d6b656"))
    ax.set_yscale("log"); ax.set_xscale("log", base=2); ax.set_xticks(Ts); ax.set_xticklabels(Ts)
    ax.set_xlabel("threads"); ax.set_ylabel("fetch + rerank latency  (ms/query, log)")
    ax.set_title(title); ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8.5, loc="lower left")

panel(axes[0], T10, pq_s10, pq_a10, rb_s10, rb_a10,
      "top-10k  (25k survivors fetched/query)")
panel(axes[1], T100, pq_s100, pq_a100, rb_s100, rb_a100,
      "top-100k  (200k survivors fetched/query)")
fig.suptitle("async vs sync disk IO — MS MARCO 10M, codes in RAM / 41 GB raw on O_DIRECT disk\n"
             "(sync = one blocking pread per survivor;  async = libaio batched in-flight;  yellow = async speedup)",
             fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig("async_vs_sync_msmarco10m.png", dpi=140, bbox_inches="tight")
print("wrote async_vs_sync_msmarco10m.png")
