# GPU 上能否把 BBC 收集器的 10x 提速转成大-k 端到端真实提速？——技术调研报告（敌意校验版）

> 唯一问题：在 GPU 上，BBC bucket-collector 的 10x 提速（收集器本身 16ms→1.6ms，但端到端只有 ~6%，因为 scan 占 ~93%），能否经由 async IO 或其他手段，在 large-k（top-10000@recall0.9）下变成真实的 END-TO-END 提速？
> 本报告对 7 个角度逐一**采信敌意 skeptic 的裁决**，对 refuted/overstated 的乐观叙事按 `corrected_gain` 折价，先讲经得起推敲的部分。

---

## 0. 速览结论（post-skeptic verdict table）

| # | 角度 | 移动瓶颈? | 真实 e2e 增益（校验后） | 一句话 |
| --- | --- | --- | --- | --- |
| 1 | Async IO + 多流/多查询 pipelining，把 collector 移出关键路径 | partial | 显存内 **~0%**；≥10M IO 态 **~1.3–2x** 但增益归属于 **fetch/emitter**，非 BBC 最终 collector | 已经下游又便宜的 stage 再挪开省不出东西；只有**选择性**（少传字节）能转化，不是 10x 的**速度** |
| 2 | THRESHOLD FEEDBACK → 自适应 scan 早停（把 collector 的渐进 k-th 阈值回灌剪枝 cluster/候选） | **no** | **~0%，可能为负**（refuted） | 错配 regime：large-k 是 coverage-bound 不是 threshold-bound；阈值与 collector 速度无关；GPU 批扫无在途 k-th 值 |
| 3 | 分级 scan，由 collector 的 running k-th 门控（1-bit→门控→ex-code 精修→exact-L2） | partial | 显存内 **~0–8%（可能净负）**；≥10M **~1.3–1.8x** | 真正的 1-bit scan（dominant）动不了；large-k 下门很松；显存内加 ex-code 是净负担 |
| 4 | 把 collector 融进 scan：在线维护 running τ，精排前就地剪枝 | partial | 1M **~3–8%**（不优于直接换上 BBC）；≥10M **~10–20%** | 干活的是**阈值**不是 BBC 的排序速度；只剪 Stage-2，dominant 的 1-bit Stage-1 不动 |
| 5 | **重写 1-bit RaBitQ scan 内核**（bit-plane AND+POPCNT + 紧界缩小 rerank 集） | **yes** | scan 提速 **~1.5–2.3x**，端到端真实提速；collector 份额从 ~6% 升到 **~10–15%** | **真正的大头**，但它是**攻 scan**取胜；collector 只是被动升为 junior partner |
| 6 | 批调度/吞吐：更便宜的 collector 经 occupancy/persistent/fusion 把 QPS 抬过 6% | partial | 测得 regime **~0–6%（pipelining 下趋 0）**；融合微批最多 ~1.1–1.5x | Amdahl 硬顶 1.064x；正确的 pipelining 反而把 collector 边际贡献压到 0 |
| 7 | 基本极限 & regime map | partial | 所问 regime **~1.00–1.07x**（collector 实占已部署系统 ~0.7%）；≥10M **~1.3–2x** | 唯一 >1x 的合法路径是**削 PCIe rerank 字节**或 overlap，都不是 bucket 排序的 10x |

---

## 1. 诚实的头条答案

**在所问的那个 regime（1M、全驻显存 in-VRAM、IVF nprobe≈600、top-10000@recall0.9）里：不能。** collector 的 10x 排序速度无法变成端到端提速，硬顶在 Amdahl ~1.06x；而且对照**已部署的快 collector**（系统已是 220+1.6ms，4500 QPS），collector 只占运行时 ~0.7%，进一步可榨空间 <1.02x。原因结构性且单一：93% 的 scan（对全部 ~285k 候选做 1-bit RaBitQ 估计+下界）是 **collector-independent** 的工作下限，由 recall→nprobe 和索引几何决定，跟你多快收集 top-k 没有关系。

**唯一能转化成真实大-k 端到端提速的，是两条都不靠"排序速度"的路径：**

1. **攻 scan 本身**（角度 5）——重写 1-bit 扫描内核。这是显存内最大、最确定的真实赢面（~1.5–2.3x），但它是 scan 的胜利，collector 只是水涨船高升到 ~10–15% 份额，**不是 BBC 的胜利**。
2. **≥10M IO 态下，把 collector 重构为 survivor-ID emitter / prefetch 门**（角度 1、3、7 的交集）——经由**选择性**（少传 PCIe 字节），而非排序速度，realistically ~1.3–2x。前提是先把 streaming 路径建出来，且 1-bit 下界够紧、能 recall-safe 地少取向量。

一句话的诚实结论：**只有"攻 scan 的内核重写"在显存内 large-k 给 ~1.5–2.3x；只有"collector-as-prefetch-gate 的选择性"在 ≥10M IO 态给 ~1.3–2x；其余角度在所问 regime 都是 ~0–8% 的噪声或净负。BBC 那个 10x 的排序速度本身，在任何 GPU regime 都换不出端到端提速。**

---

## 2. 真正经得起推敲的 1–2 条路（机制 + 为何动得了 93% + 收益 regime）

### 路 A（首选，显存内）：重写 1-bit RaBitQ scan 内核——攻 scan，不攻 collector

**机制（角度 5）。** 现测内核对每个候选跑串行 `__ffs` 位循环：逐个置位位提取索引、gather 查询值、累加，128-d 约 30–64 次有依赖的迭代 + 散乱查表。最优形态（即 cuVS IVF-RaBitQ，[arXiv:2602.23999](https://arxiv.org/abs/2602.23999)）是 **bit-plane 分解**：查询量化到 B_q bit，对每个 32-dim word 做 `AND + __popc` 对每个 query bit-plane，按 2^j 加权。128-d 即 4 words × 4 planes = 16 次 `__popc` + 移位加，完全并行、无散乱 gather——指令数约少 8–15x、无串行依赖链。再配 **interleaved layout**（32 dims/uint32、一个 list 的候选连续）让 load 走 128-byte coalesced、常驻 L1/L2。1M 下 16MB 码全进 4090 的 72MB L2，scan 是 compute-bound，指令削减几乎直接转成 wall-clock。

**为何动得了 93%。** 因为它**直接攻 scan 本身**，而非寄望 collector 反作用于 scan。collector 的绝对节省固定在 14.4ms（16→1.6ms），优化 scan 不会放大它，只是缩小分母：scan 220→~95–150ms 时 collector 份额从 ~6% 升到 ~10–15%。

**诚实折价（skeptic）。** 220ms 是 1-bit 估计与 44k exact-L2 **rerank gather** 的**未实测**拆分，POPCNT 只碰前者。rerank 每 query 从 512MB raw 集散乱 gather ~22.5MB，很可能 ~75–100ms 是 gather-bound、POPCNT 帮不上。故现实落点是 scan **~1.5–2.3x**（不是乐观的 60ms/3.7x），collector 升到 ~10–15%（不是 30–45%）。**注意陷阱**：cuVS 的便宜 scan 走的是 **rerank-free**，那会移除定义了 BBC 10x 的 44k rerank 超集——优化目标若走到 rerank-free，反而可能**溶解 BBC 的实测优势**。

**收益 regime。** 1M、全驻显存、compute-bound、large-k——此处 collector 升势最大，与 large-k 相互加强。≥10M 反转为 IO-bound 时此路收益趋零。

### 路 B（次选，仅 ≥10M IO 态）：collector-as-prefetch-gate / survivor-ID emitter——攻选择性，不攻速度

**机制（角度 1/3/7 交集，本仓 `docs/gpu-async-io.md` 的"边界 B"）。** ≥10M 时 raw rerank 向量（40GB）装不下显存，须经 PCIe 以 ~12.7 GB/s 流入；关键路径变成 exact-rerank 超集的 fetch（1M 尺度 ~22MB/query、~1.7ms，10M+ 升到数百 MB/query、~10–17ms），远超 ~2ms 的 GPU 计算。BANG/HAVEN 的做法：在排序前**急切吐出 candidate ID**、async 预取 base 向量，让 PCIe 藏在 compute 之后（multi-stream pinned `cudaMemcpyAsync` 双缓冲）。([BANG arXiv:2401.11324](https://arxiv.org/html/2401.11324)、[HAVEN arXiv:2603.01175](https://arxiv.org/pdf/2603.01175)）

**为何动得了关键路径。** 此处关键路径是 PCIe fetch 字节量。把 BBC 的 relaxed-threshold bucket 结构**重构为 survivor-ID emitter**，产出**更紧/更早**的候选集——更少字节、更早流出。若同等 recall 下把 reranked 超集削 ~2x，占关键路径 70–90% 的 PCIe 大致减半 → **~1.5–2x 端到端**。

**诚实折价（skeptic）。** 关键区分：BBC 那个被测的 collector 是 **post-rerank 的 top-k 选择器**，结构上在 IO 之下游，**不能**被 pipeline 到 fetch 之前；把它和 bound-prune emitter 混为一谈会高估收益。能转化的不是 1.6 vs 16ms 的**速度**（它本就藏在 10–17ms 的 fetch 之下成为噪声），而是 emitter 的**选择性**（字节）。系统已经 285k→44k bound-prune；要 fetch <44k 需渐进收紧阈值并承担 recall 风险——这是 **early-termination rerank 调度**，不是 bucket 排序速度。消费级 4090 无真正 GDS，fetch 走 pinned-host + `cudaMemcpyAsync`，封顶 ~12.7 GB/s 且受 CPU gather/dedup 限。

**收益 regime。** 仅 ≥10M、raw 向量从 host/NVMe 经 PCIe 流入、fetch 主导关键路径时。本仓 prototype 已实测该重叠成立：`COPYx1→COPYx4 = 1.41x`、对 VRAM 下界的 gap 收 31%（`prototype/gpu_async/README.md`）。

---

## 3. 听起来很美但不帮端到端的路（别去追）

- **THRESHOLD FEEDBACK → scan 早停（角度 2，refuted）。** 三处独立致命点：(1) **coverage ≠ refinement**——top-10000 的真邻居物理上散在 ~600 个分区，nprobe=600 是覆盖要求；k-th 阈值坐在候选分布的 ~top-3.5%（285262/10000≈28x 比 top-10 松），几乎所有 600 个按中心排序的 cluster 的中心下界都落在阈值之下，可剪的只有个位数尾部 cluster。(2) **已经在做**——候选级下界剪枝（285k→44k）已由 RaBitQ 1-bit pass 用同一 k-th 阈值完成；那 34k "浪费"的 rerank 是 RaBitQ false positive，要消除得用**更紧的下界（更多 bit=scan 质量改动）**，不是更快的 collector。(3) **GPU 结构性阻断**——批扫是一个 1000-query 内核，**没有在途 k-th 值**，阈值只在 scan 之后才存在；要暴露渐进阈值得把扫描串行化成有 host/device 同步的 cluster 波，正好毁掉给出 0.22ms/query 的并行。**决定性的是：BBC 的 10x collector 产出的是同一个阈值，只是早 ~14ms 到，零额外剪枝。** 该技术的真正战场在**相反 regime**（k≤100、recall≥0.99），[DARTH](https://helios2.mi.parisdescartes.fr/~themisp/publications/sigmod26-darth.pdf) 报 IVF 最高 41.8x/中位 8.1x、[SIGMOD'20 Learned Early Termination](https://dl.acm.org/doi/10.1145/3318464.3380600) 针对 top-1/100 的最后几个百分点 recall——都不迁移到 top-10000@0.9。

- **把 collector 跨流/跨查询 pipeline 掉（角度 1 的机制 1、角度 6）。** 显存内是 no-op：220ms 的 scan/rerank 是 compute-bound、吃满 SM，没有空闲资源给 1.6ms 的 collector 重叠进去；且 collector 已是数据依赖于 rerank 输出的下游 stage，本就 off-path。把一个**已经便宜、已经下游**的 stage 再挪开，省 ~0。更糟：正确的 server pipelining 会把 collector 的边际 QPS 贡献压向 0，比朴素的 6% 还低。

- **融合 + occupancy 抬吞吐（角度 6，overstated）。** Amdahl 硬顶 1/(1-0.06)=1.064x。所谓"k=10000 的 80KB top-k 状态把 occupancy 压到 1 block/SM、紧凑 BBC 桶可 3–6x occupancy → scan 提速 1.5–3x"混淆了 blocks/SM 与 warps/SM：Ada 上单个 1024-thread block = 32 warps ≈ 67% occupancy，对 gather-latency-bound 内核已足够藏延迟，紧凑 collector 的边际 occupancy 收益很小。roofline 也显示 scan 远未 BW 饱和（~27GB/query-batch、576 GB/s 下底 ~47ms vs 实测 220ms，仅 ~21%），它是 gather/latency-bound，不是 occupancy-starved。融合微批顶多 ~1.1–1.5x，且需先证明融合 scan 是 occupancy-bound（Nsight）。

- **就地 τ 融合（角度 4，overstated）。** 只剪 Stage-2 的 44k rerank，不动 dominant 的 1-bit Stage-1（cuVS 原文："the inner-product computation between the query and the 1-bit RaBitQ codes in Stage 1 dominates"）。1M 下 ~3–8%，不优于"直接把 BBC 当最终 collector 换上去"的 ~6%；而且干活的是**阈值质量**——BBC 作为便宜但**松**的 τ oracle 在剪枝上是**负债**不是资产，那 10x 排序速度从不露面。

- **分级 ex-code 门控在显存内（角度 3，overstated）。** dominant 的 1-bit pass 必须对全部 285k 算估计来门控、无法移除；large-k 下 running k-th 门很松（保留 44k≈4.4x of k，坐在 3.5% 尾），剪枝力随 k 反比衰减；显存内 exact-L2 本就便宜，加 4-bit ex-code（16MB→64MB）+额外估计 pass 是**净负担**。cuVS 的 2.7x/skip-raw-rerank 是在**小 k**（recall@10 0.95）展示的，搬到 k=10000 是 regime 错配。

---

## 4. REGIME MAP：collector 何时才端到端要紧

把每-query 工作拆成 `W_total = W_scan + W_collect`。`N_cand`、`N_rerank` 由 (recall→nprobe) 与索引几何决定，**与 collector 无关**。collector 份额 `f_collect` 只在以下角落才变大：

- **当 overcollection 比 `N_cand/k` 很小（≲2–3x）时** —— 即 **graph/CAGRA 索引**，或低 nprobe / 低-中 recall（0.7–0.8）的 IVF。所问的 IVF nprobe=600、recall≥0.9 是 ~28x 过采，**坚定地落在 collector-irrelevant 区**。
- **当 per-candidate scan 极便宜（1-bit、低 d、无/少 rerank）时** —— O(k) 的选择常数才相对抬头。
- **当 k 绝对值很大（数千级）时** —— 选择常数 ~k·passes 抬头；但需配合上面两条才显著。
- **当 ≥10M、IO-bound 时** —— raw 向量经 PCIe 流入，collector**门控被取的 rerank 集**，其**选择性**（字节）直接削关键路径。这是显存外唯一让 collector 反作用于 W_scan 的杠杆。
- **brute-force/flat large-k** —— FAISS 证明 k-selection 此时确是瓶颈，10x collector ≈ 近 10x 相关子相。

**反过来——collector 不要紧的区（即所问配置）：** 高-recall IVF + 大 nprobe（28x 过采）+ 全驻显存 + d=128 + top-10000@0.9。这里对全候选的 1-bit scan 是不可约的 93%，你得**换索引（graph）**、或降到低-nprobe/低-recall、或推到 NVMe-streaming 尺度，才能进入 collector-relevant 区。注意：CPU 上 BBC 的 3.8x@k=100k 是 CPU 堆+cache-miss 的一阶效应，GPU 选择相对更便宜（[RadiK arXiv:2501.14336](https://arxiv.org/abs/2501.14336) 显示 GPU top-k 对 k 稳定），CPU 优势不保证迁移到 GPU。

---

## 5. 具体建议：在 RTX 4090 上接下来该原型化的 1–2 件事

**先做一件零成本但决定一切的测量（半天）：用 Nsight 拆开现 `proto_largek.cu` 那 220ms scan 中"1-bit `__ffs` 估计"与"44k exact-L2 gather rerank"各占多少。** 第 3、4、5 三个角度的全部数字都吊在这个未实测拆分上——若 rerank gather 是大头，POPCNT 收益缩水、真正的杠杆变成"紧界缩小 rerank 集"（trade recall）。

**原型 1（首选，显存内，对应 `docs/gpu-ivfpq.md` 的 large-k 缝隙）：把 `proto.cu`/`proto_largek.cu` 的串行 `__ffs` 1-bit scan 重写为 cuVS 式 bit-plane `AND + __popc` + interleaved coalesced layout**（[arXiv:2602.23999](https://arxiv.org/abs/2602.23999)）。
- 预期payoff：scan 提速 **~1.5–2.3x**（220→~95–150ms），端到端真实提速，collector 份额顺势升到 ~10–15%。这是显存内最大、最确定的赢面。
- 诚实定性：这是 **scan 的胜利，不是 BBC 的胜利**；并验证 bit-plane 查询量化下 recall@10000≥0.9 仍成立，且**不要**滑向 rerank-free（会溶解 BBC 的实测 10x 优势）。

**原型 2（仅当目标尺度是 ≥10M，对应 `docs/gpu-async-io.md` "边界 B" + 现 `prototype/gpu_async`）：把现 prototype 的 `scan→select→gather→rerank` 改为"边扫边急切吐 survivor-ID emitter + 多流 pinned `cudaMemcpyAsync` 双缓冲预取"，并把 BBC bucket 结构重定位为 emitter（产更紧/更早候选集）。**
- 预期payoff：**~1.3–2x**，但收益归属于**少传 PCIe 字节的选择性**，不是排序速度。prototype 已证重叠机制成立（`COPYx1→COPYx4=1.41x`，gap-to-VRAM 收 31%）；下一步是验证渐进阈值能否 recall-safe 地把 fetch 集从 44k 削到 ~12–15k（~3.7x 削字节 → ~1.5–2x）。
- 诚实定性：被测的 post-rerank top-k 选择器**在 IO 下游、不能前置 pipeline**；只有把它**重构成 bound-prune emitter**、按选择性而非延迟来量化，才转化。消费级 4090 无真 GDS，封顶 ~12.7 GB/s。

**不要投入：** 阈值回灌 scan 早停（角度 2，错 regime，~0/负）、把 collector 跨流 pipeline（~0）、occupancy/megakernel 抬吞吐（Amdahl 顶 6%、pipelining 下趋 0）、显存内 ex-code/τ 融合（~3–8%，可能净负）、tensor-core BMMA 做 IVF block-sparse scan（低 TC 利用、白费）。