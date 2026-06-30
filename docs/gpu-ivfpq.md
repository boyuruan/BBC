# IVF-PQ / OPQ 能否用 GPU 加速 —— 技术调研报告（OPQ 族）

> 状态：评估阶段，不含代码改动。配套文档：`docs/gpu-feasibility.md`（RaBitQ 侧）。
> 本报告回答唯一问题：本仓 OPQ 路线（`src/bbc/opq`、`src/baselines/opq`）能否上 GPU。

---

## 0. 速览结论

| 维度 | 适用性 | 一句话 |
| --- | --- | --- |
| **faiss-gpu (`GpuIndexIVFPQ`)** | ✅ 是 | 自 2017 年起就是生产级 GPU IVF-PQ 索引，至今活跃维护（v1.14.3, 2026-06-12）。 |
| **NVIDIA cuVS** | ✅ 是 | GPU 原生 IVF-PQ，build 快至 ~4.7×、search 延迟低至 ~8×，已作为 Faiss 可选后端并入。 |
| **OPQ 旋转** | ⚠️ 部分 | **不是 blocker**：只是一次 host 端 GEMM；但 Faiss 不在 GPU 上跑它，旋转留在 CPU，内层 IVF-PQ 上卡。 |
| **PQ/ADC 内核** | ⚠️ 部分 | ADC 查表+累加算法层完整可移植；但本仓的 **AVX2 `pshufb` 4-bit FastScan + BBS=32 打包布局不可移植**，须重写为 shared-memory LUT。 |
| **large-k (k=500..5000)** | ⚠️ 部分 | **真正的缝隙**：经典 GPU 索引 WarpSelect 硬卡 k,nprobe ≤ 2048，且 k=1000 时已掉到峰值 16%。k≈2049..5000 不被直接支持。 |

---

## 1. 头条答案：GPU IVF-PQ 是成熟、已解决的事

**是。** GPU 上的 IVF-PQ 不是研究问题，而是成熟的工程能力，有两套生产级实现：

- **Faiss `faiss::gpu::GpuIndexIVFPQ`**，源自奠基论文 Johnson, Douze, Jégou, *"Billion-scale similarity search with GPUs"* (2017, [arXiv:1702.08734](https://arxiv.org/abs/1702.08734))——该论文同时引入了驱动 Faiss GPU 检索的 GPU k-selection（WarpSelect）设计。它支持 GPU 训练/检索、CPU↔GPU 互转、precomputed tables、float16 查表，至今活跃（最新 v1.14.3，2026-06-12，见 [CHANGELOG](https://github.com/facebookresearch/faiss/blob/main/CHANGELOG.md)）。
- **NVIDIA cuVS**（原 RAFT/RAPIDS）：GPU 原生 IVF-PQ，自 Faiss v1.10.0 起可作为**可选后端**并入 Faiss（与经典 GPU 实现并存，非默认）。相对经典 faiss-gpu，IVF-PQ build 快至 ~4.7×、search 延迟低至 ~8×（5M×1536 数据集上达 8.1×），见 [Meta Engineering](https://engineering.fb.com/2025/05/08/data-infrastructure/accelerating-gpu-indexes-in-faiss-with-nvidia-cuvs/) 与 [NVIDIA blog](https://developer.nvidia.com/blog/enhancing-gpu-accelerated-vector-search-in-faiss-with-nvidia-cuvs/)。注：这些是厂商在 H100 + 特定数据集上的数字。

结论：**"能不能把 IVF-PQ 搬上 GPU"早已被解决**——除了 OPQ 旋转和 large-k 两点（下文详述），数学密集的核心都有现成内核。

---

## 2. 内核级：GPU 上的 ADC 怎么跑

PQ/ADC 检索的核心算法在 GPU 上与 CPU 完全一致：每个 query 构建一张 per-subquantizer 的 **lookup table (LUT)**（query 子向量到各 centroid 的距离），扫描 inverted list 时把每个码的距离累加为"LUT 项按子码索引求和"。([cuVS deep-dive](https://developer.nvidia.com/blog/accelerating-vector-search-nvidia-cuvs-ivf-pq-deep-dive-part-1/))

三处 GPU 特有的实现差异：

1. **LUT 放置**：GPU 把 LUT 放在 **shared memory**（放不下时溢出到 global memory），而非 CPU FastScan 那样放在向量寄存器里。`lut_size = sizeof(lut_dtype)·pq_dim·2^pq_bits`。
2. **k-selection（WarpSelect）**：状态全程驻留寄存器（每 lane 的 thread queue + 每 warp 的 warp queue），单趟扫描、无跨 warp 同步，用 merge-odd/sort-odd bitonic 原语。寄存器文件比 shared memory 大，所以经典实现支持 **k ≤ 1024**（v1.5.1 起放宽到 2048）。也有替代方案：radix-select（RadiK，[arXiv:2501.14336](https://arxiv.org/abs/2501.14336)）能扩到更大 k；cuVS 对小 k（**k ≤ 128**）用 fused fine-search 内核。
3. **FastScan 不过去**：CPU 端的 4-bit `pshufb`/SIMD-shuffle 技巧是**显式 CPU-SIMD 专属**的——它把 PQ 降到 4-bit（16 项 LUT）塞进一个向量寄存器，靠 `pshufb`(AVX2)/`tbl`(NEON) 读表（[Faiss FastScan wiki](https://github.com/facebookresearch/faiss/wiki/Fast-accumulation-of-PQ-and-AQ-codes-(FastScan))）。GPU 没有等价的"单寄存器 16 项字节查表 gather"原语（`__shfl`/`__byte_perm` 不等价），因此 GPU 一律改用 shared-memory LUT + 4–8 bit 码。**所以 GPU IVF-PQ 用的是 shared-memory LUT 路线，不是 register-shuffle FastScan。**

经典 GPU 内核的其他约束：实际只支持 **nbits=8**（每子量化器 1 字节，码长取自固定集合 1,2,3,4,8,…,96 字节）；≥56 字节/码须用 float16 LUT（shared memory 限制）。cuVS 则放宽到 **pq_bits ∈ [4,8]**。

---

## 3. OPQ 旋转：是不是 blocker？

**不是硬 blocker，但 Faiss 也不在 GPU 上跑它。**

- OPQ 在 Faiss 里是 `OPQMatrix`，一个 `LinearTransform`，对 PQ 编码前做一次正交旋转，使能量在各 PQ 子空间均衡。**它是纯旋转 `xt = A·x`**（`have_bias=false`，无 bias——切勿写成 `A·(x − b)`，那是 PCAMatrix 的中心化）。
- Faiss GPU 只实现了四种索引：`GpuIndexFlat / GpuIndexIVFFlat / GpuIndexIVFScalarQuantizer / GpuIndexIVFPQ`。**OPQ / `IndexPreTransform` 不在其列。**
- 当 `IndexPreTransform(OPQ, IVFPQ)` 被 `index_cpu_to_gpu` 搬上卡时，`GpuCloner` 把 `IndexPreTransform` 委派回 CPU cloner：内层 IVFPQ 递归克隆到 GPU，而 `OPQMatrix` 仍作为 **CPU `VectorTransform`** 保留。查询时 `IndexPreTransform::search` 先在 host 上 `apply_chain`（旋转），再把旋转后的 query 送 GPU 索引检索。（已对 main 分支 `faiss/gpu/GpuCloner.cpp` 与 `clone_index.cpp` 源码核实。）
- 旋转就是一次 `nq·D²` 的 GEMM，相对 IVF-PQ 的距离工作量可忽略——所以它**不阻塞 GPU 使用**，只是默认跑在 CPU。要让旋转也上卡，须自己用 cuBLAS GEMM（`A` 是 `LinearTransform` 的 public 成员）把向量预旋转后喂给裸 `GpuIndexIVFPQ`；这是逻辑上成立的 workaround，**非 Faiss 文档化功能**。
- cuVS IVF-PQ 同样不暴露 OPQ/pre-transform；cloner 逻辑与后端无关，所以经典后端和 cuVS 后端下 OPQ 都留在 host。
- OPQ **训练**（交替 PQ k-means + 用 SVD/Orthogonal-Procrustes 解旋转更新，`R = U·Vᵀ`）原理上可 GPU 加速，但 Faiss/cuVS 都没有 GPU OPQ trainer，`OPQMatrix::train` 是纯 CPU BLAS/LAPACK。

**一句话：旋转不是 blocker，只是默认留在 CPU——可接受，也可自行上卡。**

---

## 4. 映射到本仓 OPQ 路线：逐阶段拆解

本仓 OPQ 路线是教科书式的 IVF-PQ4（OPQ 旋转、residual ADC），两个收集器：max-heap 基线（`src/baselines/opq`）和本仓的招牌 **BBC 分桶 structure-of-arrays 收集器**（`src/bbc/opq`）。以下逐阶段（file:line 已逐条核实）：

| 阶段 | 位置 | GPU 去向 |
| --- | --- | --- |
| ① OPQ 旋转（整批 query 一次 `mul(RandQ, opq)`，质心载入时一次性旋转） | `query.cpp:149-150`、`fastscan.hpp:135-149` | ✅ 直接 cuBLAS GEMM（在 caller，不在 `improved_search` 内） |
| ② IVF coarse probe：暴力扫全部 C 个 centroid 算 residual+距离，再 `partial_sort` 取 nprobe（C 由索引文件给定，疑为 4096） | `fastscan.hpp:1144-1154` | ✅ GEMM + top-nprobe；但"给全部 C 存 residual"偏浪费 |
| ③ per-probe 4-bit PQ LUT build（M=D/4 子量化器，16 centroid，量化到 uint8） | `fastscan.hpp:277-314` | ✅ 高度并行（nprobe×M×16），GPU 友好 |
| ④ FastScan ADC 累加（AVX2 `_mm256_shuffle_epi8` 16 项寄存器查表，BBS=32 块） | `utils.hpp:1081-1131` | 🔁 ADC 算法可移植，但**此 SIMD-shuffle 内核 + BBS=32 打包布局不可移植，须重写为 shared-memory LUT** |
| ⑤ BBC 分桶收集（跨 probe 渐进阈值 `update_th_code`） | `utils.hpp:748-781`、`fastscan.hpp:1170-1180` | ❌ **主要 GPU blocker，见下** |
| ⑥ 精确 L2 rerank（对候选预算算全维 L2 + top-k 选择） | `fastscan.hpp:1042-1138` | ⚠️ L2 与选择可移植，但依赖 BBC 桶结构，且用 CPU `x86simdsort`/`nth_element` |

**真正的 blocker 是 BBC 收集器本身，它需要从头重设计，而非移植：**

- **有状态、串行**：一个共享距离阈值（`logical/physical_threshold_bucket_id_`）在**每个 probe 之后**更新并剪掉后续 probe，阈值范围由前几个 probe 采样 bootstrap。这条跨 probe 数据依赖把扫描串行化，与 SIMT 冲突。
- **GPU 敌对的桶插入**：标量 `_tzcnt_u32` 掩码位循环，写进会翻倍扩容的 `std::vector` 桶；且在热扫描循环里穿插 `push_exact` 的随机访问全维 L2——分支型 scatter 写 + 随机 gather L2 混在内核热路径里。
- **CPU/host-OS 专属外围**：disk/async 变体依赖 `io_uring`（`AsyncVectorMap`）和 `libaio`（`AlignedSyncVectorMap`，`O_DIRECT`），GPU 无对应物，须改 GPUDirect Storage 或常驻显存；harness 单 query 串行 + `getrusage` 计时，无 batch 结构，GPU 港须引入跨 query 批处理。

> 注意：faiss-gpu/cuVS 的 GPU IVF-PQ 用的是**不同（通常 8-bit、非 FastScan）的码布局**，本仓的 PQ4/BBS=32 register-shuffle ADC **不是 drop-in 复用**。"算法层可移植"指等价性，不等于工程轻松。

---

## 5. 16 GB 显存的影响：精排是关键取舍

与 RaBitQ 侧同样的硬约束。IVF-PQ 为达高召回**依赖 raw-vector reranking**——因为 PQ 距离只是近似、无精度保证（[IVF-RaBitQ paper](https://arxiv.org/html/2602.23999v1) 明确指出）。cuVS 的做法是 over-fetch 候选（k×倍数）后用原始向量重算精确距离，2× 倍数即可把 recall 从 0.85 拉到 0.95、最高 0.99，代价约 25% QPS（[cuVS tuning](https://developer.nvidia.com/blog/accelerating-vector-search-nvidia-cuvs-ivf-pq-performance-tuning-part-2/)）。

但 refine **必须保留原始向量**。按 10M×1024 算账：

- 原始向量 fp32 = **40 GB ❌**，装不进 16 GB。
- PQ 压缩码（M 字节/向量）远小，能装下；precomputed tables 可观但可在分配失败时关闭。

**推论**：在 RTX 4090 Laptop 16 GB / 10M 规模下，**raw-vector rerank 不可行**——而这正是本仓 `rerank()`（从内存 `data` 取原始向量算精确 L2，`fastscan.hpp:1042-1138`）的做法，这条在 GPU/10M 下不成立。可选项：(a) 用多比特量化做无精排（RaBitQ 路线的卖点）；(b) 精排留 CPU 异步；(c) 仅在 1M 级数据集上测精排。这与 `docs/gpu-feasibility.md §1` 的结论一致：**GPU 路径必须避免对原始向量做精排**。

---

## 6. large-k 缝隙：与 RaBitQ 情形的对照

这是 PQ 在 GPU 上**唯一仍是研究楔子**的点，也是本仓 BBC 思想的落点。

- **硬上限**：经典 Faiss GPU 索引 WarpSelect 卡死 **k, nprobe ≤ 2048**（v1.5.1 从 1024 放宽到 2048）。k=500..2000 没问题，但 **k≈2049..5000 不被 GPU 直接支持**，须拆 query / 多趟 merge / 回落 CPU（见 Faiss issues [#2103](https://github.com/facebookresearch/faiss/issues/2103)、[#4008](https://github.com/facebookresearch/faiss/issues/4008)）。**没有任何 primary source 证实 cuVS IVF-PQ 后端抬高了这个 2048 上限——把"cuVS 解除了该限制"当作未经证实。**
- **远在上限前就退化**：Faiss 论文 §6.1 原文——WarpSelect 在 k=100 时跑到峰值 55%，k=1000 时只剩 **16%**，因为更大 thread queue 和 merge/sort 网络的开销。RadiK 也确认 merge-based / on-chip-memory top-k "对 k 有受限上界"。
- **GPU 参考论文 IVF-RaBitQ 只测小 k**：[arXiv:2602.23999](https://arxiv.org/abs/2602.23999) 全程 **Recall@10**、batch=10⁴、L40S 48 GB、1M–10M 数据，**未评估 large k**。
- **对照 RaBitQ 情形**：RaBitQ 侧的工程基本"白送"（cuVS 已有 IVF-RaBitQ 融合内核）；PQ 侧的工程也基本白送（faiss-gpu/cuVS IVF-PQ）。**两族的研究楔子是同一个**——large-k GPU 结果收集。本仓 BBC 草稿（`BBC_for_VLDB.pdf`，Yin, Cong 等 NTU，针对 **k ≥ 5000**，CPU，recall@k=0.95 下至多 3.8×）用分桶 SoA 收集器替代 heap，正是要解决"几千候选塞不进 block shared memory、排序缓冲溢出"的问题。这条在 GPU IVF-PQ 上同样成立、且两篇论文都没覆盖。

> PQ 相对 RaBitQ 的一个**额外不利**：IVF-PQ 在 large-k 下若想保 recall 还得 refine，而 refine 在 16 GB 下因原始向量装不下而不可行（§5）。RaBitQ 凭其理论误差界可免 raw rerank——所以**若走 large-k GPU 研究路线，PQ 比 RaBitQ 多背一个"无精排还要保精度"的包袱**。这与 `gpu-feasibility.md` R3 的判断一致：精排那条贡献在 GPU 无精排设定下被消解，只剩 large-k 分桶收集是真护城河。

---

## 7. 风险/限度（如实列出）

- **R1 large-k 硬上限（高确定性）**：经典 GPU 索引 k,nprobe ≤ 2048；k=1000 已掉到峰值 16%。本仓 BBC 用 nprobe=500、num_cand=240000（即 k_=240000，`query.cpp:22-31`）——这是极端 large-candidate 工况，远超 GPU top-k 原语的舒适区。
- **R2 显存（高确定性，已有对策）**：原始向量 40 GB 放不下 16 GB，raw rerank 不可行。对策同 RaBitQ 侧。
- **R3 FastScan 不可移植（高）**：本仓 PQ4/BBS=32/`pshufb` ADC 须整段重写为 shared-memory LUT；不是 drop-in。
- **R4 BBC 收集器须重设计（中–高，研究关键）**：跨 probe 串行阈值 + `std::vector` 桶 + 内联随机 L2 与 SIMT 冲突，需重新设计共享内存预算与阈值原子传播——这是真难点，也是 novelty 所在。
- **R5 OPQ 旋转留 CPU（低）**：非 blocker，但默认不在 GPU；要上卡须自写 cuBLAS GEMM，非文档化路径。
- **R6 厂商基准（低–中）**：cuVS 的 4.7×/8× 数字来自 NVIDIA/Meta 在 H100 + 特定数据集，非中立第三方；本地 4090 16 GB 需实测。
- **R7 静态分析（低）**：本仓内核相对热点（FastScan 为主导）是从循环结构推断，未 build/profile。

---

## 8. 推荐：工程路径 vs 研究路径（与 RaBitQ 侧框架一致）

1. **若只要工程提速 → 直接用 cuVS / faiss-gpu 的 IVF-PQ**（小 k，k≤2000）。这是已解决的成熟能力，低风险、低 novelty。OPQ 旋转留 CPU、内层 IVF-PQ 上卡即可。本地先用 1M 级验证（可做 raw refine），10M 走压缩+无精排。
2. **构建侧无条件先做**：OPQ 旋转 GEMM、IVF k-means、PQ codebook 训练都能上卡，数天工作量，无悔投资。
3. **研究路径 = large-k GPU 收集**：这是 PQ 在 GPU 上**唯一未解的楔子**，与 BBC 现有工作直接连续。命题不是"把 BBC 翻译成 CUDA"，而是：**以 cuVS/faiss-gpu 的 GPU IVF-PQ 内核为底座，把 BBC 分桶收集思想注入 collection 阶段，攻 k=500..5000 的 GPU 检索。** 先用数据证实"large-k 在 GPU 上确实退化/卡上限"（拉 k 从 100→5000 画 QPS/recall 曲线），再决定是否投入完整内核改写。

**一句话**：GPU IVF-PQ 本身早已成熟（faiss-gpu + cuVS，源自 2017 Johnson 等的奠基工作），OPQ 旋转不是 blocker；真正没人补、也是本仓 BBC 能落子的，是 **large-k（k>2048）GPU 结果收集**——而 PQ 在这点上比 RaBitQ 还多背一个"16 GB 下无法 raw rerank 却仍要保精度"的包袱。