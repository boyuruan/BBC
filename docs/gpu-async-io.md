# GPU 加速 × 异步 IO —— 结合设计分析

> 状态：设计阶段，不含代码改动。配套：`docs/gpu-feasibility.md`(RaBitQ)、`docs/gpu-ivfpq.md`(PQ)。
> 本文回答：如何把 GPU 检索与本仓现有的异步 IO（`AsyncVectorMap`）拧到一起。

---

## 0. 速览结论

| 判断 | 结论 |
| --- | --- |
| 这俩该不该结合 | **该，而且是天生一对。** GPU 化的头号死结是 16GB 显存装不下 40GB 原始向量；而你现有 async IO 解决的正是同构的"原始向量装不下内存"问题。 |
| 改动性质 | **外科手术级，不是重写。** 现有 `AsyncVectorMap` 的池子换成 pinned 内存、加一道 `cudaMemcpyAsync`、把 io_uring 队列深度的角色交给 CUDA stream——流水线骨架原样保留。 |
| 你的 4090 现实 | GPUDirect Storage(盘→显存直连 DMA)在**消费/移动卡上通常退化为 compatibility mode（仍过 CPU bounce buffer）**。真正受益于直连的是数据中心卡(A100/H100)。所以本机走 **NVMe→pinned host→PCIe→显存** 这条 bounce 路径，反而是对的。 |
| 关键耦合点 | **GPU 收集器必须"边扫边渐进吐出 survivor ID"**，async 重叠才成立。这把本设计和前两轮的 large-k 收集楔子锁死在一起。 |
| 最受益的一支 | **PQ 路线**（必须 raw 精排 → 必须流式取向量）。RaBitQ 多比特凭误差界可免精排，10M 下码全进显存，反而不太需要这套。 |

---

## 1. 为什么这俩天生一对

前两份文档反复撞同一堵墙：**10M×1024 原始向量 = 40GB，装不进 16GB 显存，也装不进 30GB 主机内存**（连主机都装不下！）。而高召回的 IVF-PQ 必须用原始向量精排。

你现有的 async IO 设计（`improved_search_on_disk_asy` + `AsyncVectorMap`）解决的，正是这个问题在 CPU 侧的同构版：

> 压缩码常驻内存里扫 → BBC 收集器边扫边定幸存者 → `submit_ids_async()` 立即把幸存者向量的磁盘读请求异步提交 → 与下一个 cluster 的扫描重叠 → `wait_all()` 在精排前收割。

**把"内存"换成"显存"、"CPU 扫描"换成"GPU 内核"、"libaio"换成"CUDA stream + 取数通路"，整套流水线几乎 1:1 平移。** 这不是巧合——它本来就是"算得快、但数据放不下、得流式喂"这一类问题的标准解法。

---

## 2. 三层存储 + 两条异步边界

GPU 化之后，原来的"内存↔磁盘"两层，变成三层、两条异步边界：

```
  ┌─────────────── VRAM 16GB ───────────────┐
  │ 压缩码(1.3–9GB) + query批 + LUT + 收集器  │   ← GPU 内核在这层扫描/收集/精排
  │ + rerank staging buffer                  │
  └──────────────────────────────────────────┘
              ▲  边界B: PCIe (cudaMemcpyAsync)         ~14–28 GB/s
  ┌─────────── Host RAM 30GB ────────────────┐
  │ pinned staging pool（+ 可选热向量缓存）    │
  └──────────────────────────────────────────┘
              ▲  边界A: NVMe 读 (io_uring/libaio)      ~5–7 GB/s 顺序
  ┌─────────── NVMe SSD ─────────────────────┐
  │ base_aligned_grouped.fvecs（40GB 原始向量）│   ← 已是 raw 行主序对齐格式
  └──────────────────────────────────────────┘
```

- **边界 A**：`AsyncVectorMap` 现有的 libaio/io_uring 读，原样保留。
- **边界 B**：新增的一跳，把幸存者向量从 host pinned 池子搬进显存。
- **好消息**：你 docs/data-format.md 里要求的 `base_aligned_grouped.fvecs`（raw 行主序、无 per-row header、`offset = row_id·D·4`）**同时也是 cuFile/GDS 和 O_DIRECT 想要的对齐格式**——数据格式的活已经做完了。前提：id 空间须与重排后索引一致（现有约束已写明）。

---

## 3. 两条数据通路：bounce-buffer vs GPUDirect Storage

| | 通路1：bounce buffer | 通路2：GPUDirect Storage (cuFile) |
| --- | --- | --- |
| 路径 | NVMe → host pinned → PCIe → 显存 | NVMe → 显存 直连 DMA，绕过 CPU |
| 改动 | **小**：复用现有 `AsyncVectorMap`，池子改 `cudaHostAlloc` pinned，加一道 `cudaMemcpyAsync` | 大：换 cuFile API、依赖驱动/文件系统栈 |
| 你的 4090 Laptop | ✅ **可行、且是正解** | ⚠️ 消费/移动卡通常只有 compatibility mode（仍过 CPU bounce），无真正 P2P 收益；真直连需 A100/H100 级 + 受支持 NVMe（[NVIDIA GDS](https://developer.nvidia.com/blog/gpudirect-storage/)，[业界证实](https://arxiv.org/html/2508.08744) 直连 GPU→SSD 限数据中心卡） |
| 建议 | **本机首选** | 留作数据中心部署的后续优化；需在目标硬件实测能否真直连 |

结论：**在 RTX 4090 Laptop 上走通路 1。** GDS 不是必需，也大概率在这张卡上拿不到真收益——别为它增加复杂度。

---

## 4. 现有代码 → GPU 的映射（外科手术清单）

`AsyncVectorMap`（`src/bbc/rabitq/src/utils.h`、`src/bbc/opq/utils.hpp`）几乎不用动结构，只换三处：

| 现有 CPU 机制 | GPU 对应 | 改动 |
| --- | --- | --- |
| `posix_memalign` 的 host 池 `pool_base` | `cudaHostAlloc`(pinned) host 池 + 一块 VRAM rerank 缓冲 | 换分配器 |
| `io_prep_pread` → `io_submit`（边界A） | 不变（NVMe→pinned） | 无 |
| `get_vector(id)`（CPU 读池子算 L2） | 新增 `cudaMemcpyAsync`(pinned→VRAM) + GPU 精排内核 | 加边界B |
| `io_uring` 队列深度 / in-flight 管理 | **CUDA stream + cudaEvent**（同一套"提交-收割"语义） | 概念平移 |
| `submit_ids_async()`（边扫边提交） | 不变 + 在 stream 上追加 H2D 拷贝 | 加一行 |
| `wait_all()`（精排前 drain） | `cudaStreamSynchronize` / event 等待 | 概念平移 |

也就是说：**io_uring 的"提交 SQE / 收割 CQE / 控制 in-flight"语义，和 CUDA stream 的"enqueue 异步拷贝 / cudaEvent 同步 / 控制并发深度"语义，是一一对应的。** 你已经把异步流水线的思维模型建好了，平移到 stream 上是顺的。

> 注意 OPQ 侧的 `AsyncVectorMap` 用了 `O_DIRECT`（`record_size%512==0` 时）。pinned host 内存配 `O_DIRECT` 没问题；但若日后上 cuFile，`O_DIRECT` 与 GDS 的对齐要求要重新对齐。

---

## 5. 关键耦合点：收集器必须"渐进吐 ID"

这是最容易被忽略、却决定成败的一点：

**现有流水线之所以能重叠，是因为 BBC 收集器边扫边把幸存者 ID 提交出去**，IO 才能和"扫描后续 cluster"并行。如果 GPU 端图省事写成"先扫完所有 probe → 一次大 top-k → 再统一取向量精排"，**就把所有 IO 挤到末尾、串在计算之后，重叠彻底消失。**

所以：

> **GPU 收集器（前两轮认定的 large-k 研究楔子）必须设计成"分阶段、渐进地吐出 survivor ID"**，才能持续喂饱 PCIe 拷贝引擎。GPU+asyncIO 这件事，和"large-k GPU 收集器怎么做"是**同一个设计的两面**，不能分开做。

这也正是 BBC 分桶收集器的天然优势：它本来就是"扫描过程中按桶维护超集、阈值渐进收紧"，比"一次性全局 select"更容易做成 ID 渐进输出。**这是把 BBC 搬上 GPU 的一个额外、独立于召回的好处——它对异步 IO 流水线友好。**

---

## 6. 按规模分两种情形

| 规模 | 什么必须流式 | 对应方案 |
| --- | --- | --- |
| **≤10M（你的数据/硬件）** | 压缩码全进显存；**只有 raw 精排向量需要流式** | 本文主线：边界B 流式取精排向量。1M 级甚至可把 raw 全放 pinned host RAM、免磁盘（见 §9 分阶段） |
| **≫10M（100M–1B）** | 压缩码也溢出显存，**码 + 精排向量都要流** | BANG 区：[BANG](https://arxiv.org/abs/2401.11324) 压缩码驻 GPU、原始数据驻 CPU、流式重叠，单 A100 十亿级；[GPU 驱动异步 IO 框架](https://arxiv.org/pdf/2507.10070)、[HAVEN](https://arxiv.org/pdf/2603.01175)（专攻 IVF-PQ 精排数据搬运）是更进一步的近存方案 |

你当前落在第一行——**只需流式精排向量这一种数据**，是这套结合里最简单、最可控的形态。第二行是未来真要上十亿级时的方向，先知道路标即可。

---

## 7. 带宽现实账（决定值不值得、瓶颈在哪）

GPU 一旦把扫描提速 ~13×，**瓶颈就从"算"移到"搬"**。粗算一笔 PQ 精排的数据流量：

- 单 query 候选超集若到 num_cand 量级（OPQ 配置 `num_cand=240000`），原始向量 = 240000×1024×4 ≈ **940 MB/query**。
- 即便 batch 内跨 query 大量复用同簇向量（须做 **batch 级去重**，现有 `id_to_ptr_` 是 per-query 的，要改成 batch 级），总流量仍然巨大。
- NVMe 顺序 ~5–7 GB/s、PCIe ~14–28 GB/s（4090 Laptop 实际 lane 数需实测）——**PQ 精排在这张卡上大概率是 IO-bound**，不是 compute-bound。

由此两条硬推论：

1. **BBC 的"减少精排数量"那条贡献，在 GPU+asyncIO 下价值反而放大**——少取一个向量就少搬一次 PCIe/NVMe。原本在 CPU 上是省 cache miss，现在是省带宽，杠杆更大。
2. **RaBitQ 多比特(无精排)在这套里最舒服**：它根本不取原始向量，10M 压缩码(~1.3–9GB)全进显存，async IO 几乎不需要。**反过来说，GPU+asyncIO 的真正用武之地是 PQ 路线**——也正是它最难（IO-bound）的地方。这与 `gpu-ivfpq.md §6` 的"PQ 比 RaBitQ 多背一个无精排包袱"完全一致。

---

## 8. 业界先例（不是孤军）

- **BANG**（[arXiv:2401.11324](https://arxiv.org/abs/2401.11324)）：压缩码驻 GPU 算距离、图驻 CPU，prefetch/pipelining/CPU-GPU 负载均衡重叠通信与计算，单 A100 十亿级、0.9 召回下吞吐 40×。**核心思想与本设计同源。**
- **Breaking the Storage-Compute Bottleneck**（[arXiv:2507.10070](https://arxiv.org/pdf/2507.10070)）：直接就叫"GPU 驱动的异步 IO 框架"，针对十亿级 ANNS。
- **HAVEN**（[arXiv:2603.01175](https://arxiv.org/pdf/2603.01175)）：高带宽闪存增强，**专治 IVF-PQ 精排的容量与数据搬运瓶颈**——和本仓 PQ 路线的痛点逐字对应。
- **cuVS** 的 IVF-PQ 精排同样是 over-fetch 候选后用原始向量重算，工业界已把这条路走顺。

---

## 9. 风险 + 推荐分阶段路径

**风险/限度**
- R1（高）：PQ 精排在 16GB+消费卡上 **IO-bound**，GPU 算力会闲置；提速天花板由 PCIe/NVMe 带宽定，不是 GPU。
- R2（中）：GDS 在 4090 Laptop 大概率无真直连收益，别指望；按 bounce-buffer 设计。
- R3（中，研究关键）：收集器必须改成"渐进吐 ID"，否则重叠失效——与 large-k GPU 收集器是同一块硬骨头。
- R4（中）：去重要从 per-query 升到 **batch 级**，否则一批 query 重复取同簇向量，带宽白烧。
- R5（低）：主机 30GB 装不下 10M 全量 raw（40GB），host 缓存只能是部分热缓存，不能兜底全量。

**推荐分阶段（均不依赖数据中心卡，4090 可跑）**
1. **阶段1 — 纯 PCIe 重叠，免磁盘**：用 **1M 级数据集**，raw 向量(~4GB)全放 pinned host RAM，GPU 扫码 + `cudaMemcpyAsync` 取向量 + GPU 精排，CUDA stream 重叠。验证"边界B 重叠"这套机制，不引入磁盘复杂度。
2. **阶段2 — 加磁盘层(边界A)**：上 10M，raw 进 NVMe，复用现有 `AsyncVectorMap` 的 libaio/io_uring 喂 pinned 池，再接边界B。这才是完整三层流水线。
3. **阶段3 — 收集器渐进吐 ID + batch 级去重**：把 GPU 收集器与 IO 流水线真正咬合，量化重叠收益(GPU 利用率、有效带宽)。
4. **决策点**：用阶段2/3 的带宽数据判断 PQ-on-GPU+asyncIO 的提速天花板，决定是否值得继续，或转向 RaBitQ 无精排路线。

**一句话**：结合不仅可行，而且你已经把异步流水线的骨架写好了——GPU 化是把池子改 pinned、加一道 `cudaMemcpyAsync`、把 io_uring 的并发语义平移到 CUDA stream。真正的硬骨头不在 IO，而在**让 GPU 收集器渐进吐出 survivor ID** 来喂饱流水线——这和 large-k 收集楔子是同一件事；而最受益也最受带宽所限的，是 PQ 这一支。

---

## 10. 实测验证（1M 原型，RTX 4090 Laptop 16GB）

已用真·1M 数据（WIT1M, 128d, IVF-PQ）在容器内跑出第一组数字，代码见 `prototype/gpu_async/`（`docker + --gpus all` 一键复现）。逐条印证了上面的预测：

```
精排向量 host→GPU 传输 + 精确 L2 + top-k（1000 query 批）:
  [VRAM]        resident device   :  0.66 ms   无 PCIe，计算下界
  [COPY  x1]    pinned memcpyAsync: 11.07 ms   PCIe 串行
  [COPY  x4]    pinned memcpyAsync:  7.84 ms   PCIe 多流重叠 → 1.41x，补上 31% 差距
  [ZEROCOPY x4] mapped host reads :354.40 ms   反面教材
H2D 带宽: 显式 pinned 12.7 GB/s  vs  zero-copy 0.37 GB/s (34x)
另: CPU 聚集 survivor 向量 16.67 ms（比 PCIe 拷贝本身还贵）
```

三条实测结论：

1. **§3 的 `cudaMemcpyAsync` 多流重叠机制成立**：1.41x，补上 31% 到无-PCIe 下界的差距。提升有限是因为该阶段**拷贝(~10ms) ≫ 计算(0.66ms)**，重叠只能藏住那点计算——**这恰好实测确认了 R1：PQ 精排在本硬件上是数据搬运瓶颈，不是算力瓶颈。**
2. **zero-copy 是错的工具（实测慢 34x，0.37 GB/s）**：逐线程 4 字节散读凑不成大块 DMA。正路就是 §3 说的**显式 pinned + `cudaMemcpyAsync`**（实测 12.7 GB/s ＝ 这台笔记本的真实 PCIe 带宽）。这也佐证 §3「别指望 GDS/zero-copy」。
3. **CPU 聚集（16.67ms）是精排路径里最大的单项开销，比 PCIe 拷贝还贵**：按 id 从 512MB 池子散读 ~7.7 GB/s；到真 10M 这会变成**磁盘随机读**（libaio/io_uring 路径）。这把 R4（batch 级去重）和「减少精排候选数」（BBC 的杠杆）从"建议"变成了"实测必须"——因为搬的字节数就是瓶颈本身。

> 范围：本原型验证 **host→GPU（边界B）** 这条腿；**NVMe→host（边界A）** 是仓里现成的 `AsyncVectorMap`，未重测。1M 原始向量(512MB)其实塞得进显存，这里**故意**留在主机以模拟 10M(40GB)装不下的情形。recall=0.568 偏低（小 PQ + 激进 nprobe/CB），原型只为验证传输/重叠机制，不调召回。

### 10.1 收集器实验：能不能减少数据搬运？（方向1，已测）

把占位 select 换成两个 BBC 思路的杠杆，实测：

- **批级 survivor 去重（无损）**：唯一向量 21.77万 / 25.6万对 = **15% 无损削减**，recall 一字不变。但 15% 偏小（1000 个 query 太分散），且**去重与重叠相冲**——去重后任一 query 可引用任一唯一向量，必须"全到齐才能精排"（barrier），牺牲了流水线重叠。净赢主要来自更便宜的 CPU 聚集。重叠度**随 batch 增大而涨**，论文 batch=10⁴ 时远不止 15%。
- **精排预算 CB 前沿**（收集器真正的数据-搬运旋钮）：recall 随精排候选数**近乎线性增长、到 CB=256 仍未见平台**。即在此 PQ 配置下**无法靠"少精排"在不掉召回的前提下减少搬运**，没有免费的拐点。

**结论（如实）**：IVF-PQ 的 host→GPU 搬运量是**召回绑定**的——要精排多少原始向量，由召回目标和量化质量决定，不是收集器小聪明能省的。去重能省一个有界、随 batch 涨的量（这里 ~15%）。真正砍掉这块搬运的办法是**根本不搬原始向量**——即多比特 RaBitQ ex-code 常驻显存（RaBitQ 路线），或更好的码使更少候选即够。这再次指向：**RaBitQ 族（免 raw 精排）才是更优的 GPU 目标**，与 `gpu-ivfpq.md §6`、`gpu-feasibility.md` 一致。
