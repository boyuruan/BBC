# BBC large-k ANN 的 GPU 加速与 out-of-core 异步 IO —— 总报告

> 一份把整条调研线(GPU 检索加速 + CPU/out-of-core 异步 IO)收口的自洽报告。
> 详细数据见各分文档与 `prototype/` 下的 README；本报告给全貌、结论、与统一主线。
> 硬件：RTX 4090 Laptop（16 GB，Ada）、32 核 / 30 GB RAM、NVMe ext4、CUDA 13.1。
>
> **2026-07 补章见 §8**：用仓内真实 BBC 二进制 + 10M GPU 原型完成了受控四系统对比、
> CPU 两遍扫描实验、IVF-PQ 对照，§7 的"非精确 binary"边界已被补章覆盖。

---

## 0. 一段话结论

整条线收敛到**一条 Amdahl 主线**：**异步/并行带来的端到端收益，正比于它所攻击的那块占总时间的比例。**

- **GPU 上**，BBC 的桶收集器只占检索延迟的 ~6%（扫描占 ~93%）→ 把收集器提速 10× 也只换来 ~6% 端到端。GPU 的瓶颈是 **scan**，不是收集器。
- **CPU out-of-core 上**（原始向量放不下内存、落盘），异步 IO 攻击的是**压倒性的磁盘取数成本** → 单线程端到端 **最高 ~27×**。在 10M/top-100k 这个量级，**异步 IO 是"可行 vs 不可行"的分界，不是优化**。

同一个定律，两个相反的结论，只因"你撬的那块占多少"。

---

## 1. 缘起与脉络

目标：评估并实证 BBC（Bucket-based result Collector，large-k ANN 的桶式收集器）在 GPU 和 out-of-core 两个方向的加速可能。走过：可行性评估 → IVF-PQ 的 GPU 路 → GPU+异步IO 设计 → RaBitQ vs PQ 的下界剪枝 → large-k GPU 收集器严格对比 → "收集器提速能否落到端到端"调研 → CPU 异步 IO 分析 → 参照 BBC-async(DiskANN)仓 → 受控 async-vs-sync 实测(WIT1M 1M)→ **MS MARCO 10M / top-100k 真·out-of-core 全量实测 + recall-QPS 前沿**。

---

## 2. GPU 线

### 2.1 定位
- **参考论文 arXiv 2602.23999《GPU-Native ANNS with IVF-RaBitQ》**(NTU + NVIDIA, J. Gao 等)= 本仓 IVF-RaBitQ 路线的 GPU 原生版；它击败 12.5–13× 的 CPU 基线 "RaBitQLib" 正是本仓 `src/baselines/rabitq` 的同脉。**代码已开源并并入 NVIDIA cuVS**(作者 fork `Stardust-SJF/cuvs_rabitq` 分支 `cuvs_ivf_rabitq`)。详见 `docs/gpu-feasibility.md`、`docs/gpu-ivfpq.md`。
- **硬件约束**：16 GB 显存装得下 10M 压缩码(1-bit ~1.3GB)，装不下原始向量(40GB)→ GPU 路径须无 raw 精排或流式取数。
- **研究缝隙**：论文做常规 k(top-10~100)；本仓 BBC 专攻 **large-k(k≥5000)**。large-k 的 GPU 收集是两篇论文都没覆盖的点。

### 2.2 large-k GPU 收集器：严格对比(top-10000, 1M)
同一重排集、同 recall，只换收集器：**BBC 桶收集器比排序(GPU 标准 top-k)快 ~10×**(1.6 vs 16 ms)——**BBC 的核心论点在 GPU 上仍成立**。但**端到端只快 6%**，因为 scan(对 28 万候选算 1-bit 估计)占 ~93%、与收集器无关。

### 2.3 "收集器提速能否落到端到端" 调研(`docs/gpu-collector-e2e.md`)
7 角度 + 对抗式核验。结论:**在所问 regime(1M 全驻显存、high-recall large-k)下，不能**——Amdahl 硬顶 ~1.06×。唯二能转化的、且都不靠收集器排序速度：
1. **重写 1-bit scan 内核**(cuVS 式 bit-plane `AND+__popc` + 合并访存)→ scan 提速 ~1.5–2.3×(scan 的胜利)。
2. **≥10M IO 态**把收集器重构为 survivor-ID emitter + 多流预取 → ~1.3–2×(靠**少传字节**，非排序速度)。

### 2.4 一个关键机理:紧下界 = RaBitQ 的护城河
同 16 字节/向量、同 IVF 候选集下实测(`prototype/gpu_async/rabitq_compare.py`)：RaBitQ 的**下界门槛剪枝**在 ceiling 召回处只取 845/2742 候选(无损)，PQ 须取全部才能担保 → RaBitQ 少取 ~2.6–3.2×。结论是**"紧度而非有无"**：PQ 能用三角不等式得下界但太松；RaBitQ 的下界数据自适应 + 随机旋转集中=紧。这是 RaBitQ 族优于 PQ 的根因。

---

## 3. CPU / out-of-core 异步 IO 线(实测大头)

### 3.1 机制
原始向量放不下内存 → 落盘；**码在内存里扫(不碰盘)**，只有幸存者的原始向量需从盘取做精排。异步 IO(libaio/io_uring)把这些取数**批量在途、喂饱设备**(把延迟绑定变带宽/IOPS 绑定)，并可与后续扫描重叠。**O_DIRECT 是关键**(绕过页缓存测真盘读)。

### 3.2 参照：BBC-async(DiskANN)仓
图 DiskANN(`n == reads`，每次扩展即一次读)上，io_uring 单线程比 sync **最高 11.4×**(W32)，但 32 线程缩到 ~1.05×(线程并行已喂饱设备)。**异步 IO 主要是单查询时延/低并发的赢面。**

### 3.3 受控实测 1：WIT1M(1M × 128, `prototype/diskio/README.md`)
码在内存、原始 O_DIRECT 落盘，sync(逐条阻塞 pread) vs async(libaio 批量):
- 单线程 **PQ 18× / RaBitQ 12× QPS**；随线程收窄(T8 ~5.5×，T32 ~2×)。recall 全程 sync==async。两族 IO 一致。

### 3.4 受控实测 2：MS MARCO 10M（真·out-of-core，`prototype/diskio/README_msmarco10m.md`）
**10M × 1024-d**(Cohere `msmarco-v2.1-embed-english-v3`，归一化)。码在内存(PQ 640MB / RaBitQ 1.28GB)，**raw = 41 GB 在 O_DIRECT 盘**（4096 B/记录=一个 4KB 块，确实放不下 30GB 内存）。GT@100k 分块流式精确算 1677 query。scan+select 每族缓存一次，只测 fetch 的 sync-vs-async。

```
async vs sync（fetch+rerank 时延 / QPS / recall，单线程 T=1）：
  top-10k (取 2.5万/query)：  sync 1.45 s/q (QPS 0.7)  →  async 56 ms (QPS 17.8)   = 26×
  top-100k(取 20万/query)：   sync 11.5 s/q (QPS 0.1)  →  async 0.42 s (QPS 2.4)   = 27×
```
![async vs sync](../prototype/diskio/async_vs_sync_msmarco10m.png)

- **top-100k 下 sync 要 11.5 秒取一个 query 的 20 万 survivor——根本不可用**；async 压到 0.42 秒。
- **win 随 survivor 数增大**：1M/1千→18×，10M/2.5万→26×，10M/20万→27×。
- **并发交互**：top-10k 随线程收窄(26→7→2×)；top-100k 翻转——单个 query 的 20 万读批已喂满设备，加线程 async 时延反升(419→1787 ms)，QPS 仅 2.4→4.4。
- **两族 IO 行为一致**(取数与量化无关)，recall sync==async。

### 3.5 recall–QPS 前沿（top-100k，满 1677 query，async T=8）
```
        IVF-PQ                    IVF-RaBitQ
nprobe  scan    recall  e2eQPS  | scan     recall  e2eQPS
  512    6.9ms  0.711   3.2     |  94ms    0.768   2.5
 1024   13ms   0.761   2.9     | 186ms    0.865   2.0
 2048   25ms   0.789   2.9     | 363ms    0.928   1.5
 4096   46ms   0.800   2.7     | 719ms    0.960   1.0
```
![Pareto](../prototype/diskio/pareto_msmarco10m_top100k.png)

- **异步 fetch 的吞吐是一条 ~3 QPS 平线**(CB 恒定、IOPS-bound、与 nprobe 无关)——out-of-core 的 IO 硬天花板。
- **PQ recall 在 ~0.80 封顶**(M=64 近似误差)，top-100k 到不了 0.9；**只有 RaBitQ 能过 0.9**(0.93@nprobe2048, 0.96@4096)。
- **RaBitQ 用扫描爆涨换召回**(94→719 ms/q)→ 端到端 QPS 从 2.5 掉到 1.0。**recall 0.9 以上，瓶颈从 IO 交给了 RaBitQ 的 scan。**

---

## 4. 统一主线

| | 撬的那块 | 占总时间 | 端到端收益 |
|---|---|---|---|
| GPU：提速 BBC 收集器 | 收集器 | ~6% | ~1.06×（Amdahl 顶） |
| GPU：重写 scan 内核 | scan | ~93% | ~1.5–2.3× |
| CPU out-of-core：异步 IO | 磁盘取数 | 主导 | 单线程 ~27× |

**瓶颈永远是"你没去提速的那一块"**：GPU 上是 scan；CPU out-of-core 上是 IO（异步 IO 救活后，瓶颈又回到 scan——见 §3.5 RaBitQ 曲线）。这正是 GPU 线与 CPU 线互为镜像的根本原因。

---

## 5. 推荐 / 下一步

- **若做 GPU**：直接用/fork cuVS 的 IVF-RaBitQ（最难的融合内核已开源）；要自研就**重写 1-bit scan 内核**(bit-plane POPCNT)拿 ~1.5–2.3×。large-k GPU 收集器是真研究缝隙，但其 GPU 端到端收益被 Amdahl 限住，价值在"补缝隙"而非"提吞吐"。
- **若做 out-of-core CPU**：异步 IO 在 scale 上是刚需；BBC 的"减少精排数" + **batch 级去重** 与之叠乘(少搬字节)；**pipeline 模式**(扫描与取数重叠)是下一杠杆——尤其能把 RaBitQ 那 719 ms scan 藏到 2.5 s fetch 之下，救端到端 QPS。
- **未做但开放**：Nsight 拆 scan(1-bit 估计 vs rerank gather)、pipeline 重叠、CB 扫描的纯 IO 前沿、GPU+异步IO 的 10M 联合验证。

---

## 6. 产物索引

**设计/调研文档（`docs/`）**：`gpu-feasibility.md`(RaBitQ 可行性)、`gpu-ivfpq.md`(PQ 的 GPU 路)、`gpu-async-io.md`(GPU+异步IO 设计 + 1M 原型实测)、`gpu-collector-e2e.md`(收集器端到端调研)、本 `REPORT.md`。

**GPU 原型（`prototype/gpu_async/`）**：`proto.cu`(1M 异步IO重叠)、`rabitq_compare.py`(RaBitQ vs PQ 下界)、`proto_largek.cu`(large-k 系统3/4 严格对比)、`prep*.py`、`README.md`。

**out-of-core 异步IO 实测（`prototype/diskio/`）**：`diskio_bench.cpp`(WIT1M)、`diskio_bench2.cpp`(10M/large-k)、`prep_msmarco.py`(流式建 10M 索引)、`gt_coverage.py`(GT@100k+覆盖率)、`frontier.sh`、`plot_pareto.py`、`plot_async_vs_sync.py`、两张 PNG、`README.md`、`README_msmarco10m.md`。

**数据**：WIT1M(`/home/ruanboyu/annlite-data-hetero/`)；MS MARCO 10M 嵌入 + 41GB raw + 索引(`/home/ruanboyu/msmarco-data/`)。

---

## 7. 诚实的范围与边界

- 实验是**受控原型**，忠实于机制(码在内存/原始落盘的 sync vs libaio、O_DIRECT 真盘读、bit-plane 扫描)，**不是仓里 BBC 的精确 binary**；survivor 选择用 top-CB 近似(非完整 BBC 桶收集器)——不影响 sync-vs-async 的 IO 对比(两模式取同一集合)。
- 硬件是**消费/移动级 4090 16GB**：无真 GDS(走 bounce-buffer/pinned)、显存限制了 top-100k 的线程数(20万×4KB 池/线程)。
- MS MARCO 用前 10M、TREC-DL 1677 query；sync 在 top-100k ~11s/q 故部分配置用子集(32 query)，前沿用满 1677。
- GPU 端到端的 ~6% 受 scan 内核未极致优化影响(优化后收集器占比会升，但 scan 天然碰更多数据，收益仍有限)。
- 1677 query 的 fetch QPS ~3.1 比 32 query 的 4.4 低(更多 query=设备更冷)——以满量数为准。

---

## 8. 2026-07 补章：真二进制四系统对比、两遍扫描、IVF-PQ 对照

> 本章全部用**仓内真实 BBC 二进制**（`bbc_rabitq_search{,_async,_syncdisk}`，branch `cpu-two-pass` 工作区）与 **10M GPU 原型**（`prototype/gpu_async/proto_msmarco.cu`）实测，覆盖 §7"非精确 binary"的边界。
> 数据源文件：`results/wit1m-compare/SUMMARY.md`、`results/msmarco-compare/SUMMARY{,-2pass,-opq}.md`。
> 统一环境：i9-13900HX（CPU 二进制单线程）/ 30GB RAM；RTX 4090 Laptop 16GB；Samsung PM9A1 NVMe（4K 随机读 QD1 ~52MB/s、QD64 ~2.0-2.2GB/s，实测 `results/msmarco-compare/disk_bench.txt`）；全程 O_DIRECT。

### 8.1 四系统受控对比（全部 BBC 桶收集器）

**内存态**（WIT1M 1M×128，nlist=2048/nprobe=600/K=10000/nq=1000，recall 对齐 ~0.928，wall clock 中位）：

| | recall | 每 query | QPS |
|---|---|---|---|
| CPU sync（全驻 RAM） | 0.9269 | 4.88 ms | 205 |
| GPU sync（全驻 VRAM） | 0.9280 | 0.354 ms | 2827 |
| CPU async（raw 走 libaio） | 0.9242 | 47.4 ms | 21.1 |
| GPU async（raw 走 pinned→4流PCIe） | 0.9280 | 2.85 ms | 350 |

→ **GPU sync 13.8×、async 16.6×**。1M 下 async 是纯开销（两边 raw 都装得下，异步只是模拟）。

**磁盘态**（MS MARCO 10M×1024，raw 41GB O_DIRECT，码在 RAM/VRAM，nlist=8192/nprobe=4096 ~6.1M 候选/q，K=100K nq=16 / K=1M nq=8，recall 对齐）：

| K=100K（recall~0.98） | 每 query | K=1M（recall~0.907） | 每 query |
|---|---|---|---|
| CPU sync（阻塞 QD1） | 55.2 s | CPU sync | 262 s |
| GPU sync（阻塞 QD1） | 25.4 s | GPU sync | 118 s |
| CPU async（libaio QD64） | 1.57 s | CPU async | 7.4 s |
| GPU async（libaio→pinned→4流） | 0.663 s | GPU async | 3.08 s |

→ **GPU/CPU：sync 2.2×、async 2.4×（两个 K 一致）；每设备 async/sync 35-38×（=盘的 QD 效应）**。内存态的 13.8× 到磁盘态缩到 2.4×，且残余 2.4× 几乎 1:1 来自**取数字节差**（CPU 桶准入边扫边取 4.35GB/q vs GPU 先剪后取 1.31GB/q）——两侧都顶在同一块盘上限，计算完全被淹没。GPU async 实测 H2D 有效带宽 12.6 GB/s（pinned 上限的 99%）但在 10M 下被盘压到 2.0 GB/s。

### 8.2 两遍扫描（先剪后取）：CPU 补上取数纪律 → GPU 优势基本消失

`BBC_TWO_PASS=1`（branch `cpu-two-pass`）：第一遍扫码不发读；扫完按桶序（est 序）分批取、边取边精排，命中停止规则即不再发后续批次。同一套桶与停止规则 → **recall 与一遍逐位一致**（固定 `BBC_RQ_SEED` 同 seed A/B 验证）。

| 固定 seed，recall 完全相同 | 一遍 async | 两遍 async | 提升 |
|---|---|---|---|
| K=100K（0.977371） | 25.25 s/16q，取 65-81万/q | 10.63 s/16q，取 19-26万/q | **2.38×** |
| K=1M（0.934888） | 59.1 s/8q，取 390-545万/q | 32.5 s/8q，取 160-250万/q | **1.82×** |

sync 模式同样受益（K=100K 885s→294s，**3.0×**）。两遍的 submitted/rerank≈1.0（取的每一个都精排）；内存峰值 K=1M 从 26.2GB 降到 14.7GB（一遍在 6M pool 下还有爆池风险）。

**对照 GPU async：K=100K 0.66 vs 0.66 s/q 打平；K=1M 4.1 vs 3.1 s/q（GPU 剩 1.32×，来自更紧的 lo≤tau 剪枝 + 更深的预取流水 + 单线程精排暴露——全部是算法/工程差，非设备差）。** 这闭环验证了 §4 主线在磁盘态的形式：瓶颈是共享的盘，设备选型退居次席。

### 8.3 IVF-PQ 对照：无下界量化在磁盘态的代价

同 partition、同码长（PQ M=256×4bit = 128B/vec ≡ RaBitQ 1024-bit）、同查询/GT。PQ 的 ADC 是点估计、**无 per-vector 下界**，做不了 provable 先剪后取（只能"扫完按预算全取→全量精排"）：

- **K=100K recall 对齐 ~0.978**：PQ 取 80万/q（3.28GB）vs RaBitQ 两遍 ~25.6万/q（1.05GB）→ **PQ 多搬 3.1× 字节、慢 2.2×**。PQ vs RaBitQ 一遍几乎完全相等（80万 vs 65-81万、24.7s vs 25.1s）——PQ 的全取行为结构上就是一遍扫描。
- **K=1M 是可达性差距**：同取 250万/q，PQ recall 0.826 vs RaBitQ 0.935（**−10.9pt**）；PQ 在内存预算内根本到不了 0.935（外推到取 500万也只有 ~0.90-0.94）。K=1M 要捞数据集的 10%，点估计误差尾部的真邻居永远进不了候选；RaBitQ 的 lo=est−ε 恰好按误差形状放大超集。

**这把 §2.4 的"下界护城河"从剪枝效率问题升级为磁盘态的 recall 可达性问题。**

### 8.4 与 BBC 论文（VLDB）的对照

读原文（`BBC_for_VLDB.pdf`）后对本章结论的校准：

- 论文的 BBC = 桶式结果缓冲 + **两个**重排序算法：RaBitQ 线用上下界把候选分三类、只精排边缘（k=100k 精排数减半）；PQ 线明确 "cannot reduce the number of objects to be re-ranked"，early re-ranking 只降 cache miss。论文**全部是内存态实验**（128GB RAM），成本模型是 L1 miss + CPU 时间，通篇无 IO 讨论。
- 因此："桶收集器在磁盘态被磨平"与论文机制（收益全部来自 L1 cache）一致且被本章实测证实；"有收益的是重排序策略"应精确化为**"有收益的是精排数量的削减，而这只有带误差界的量化方法能做"**——论文的内存态不对称（1.8× vs 1.3×）在磁盘态放大为字节差 3.1×、直至 recall 不可达。
- 论文数据集含 MSMARCO 18M×768；本仓实验用的是 MS MARCO v2.1 doc segmented 10M×1024 变体，非同一份。

### 8.5 两个开放问题的分析（验证实验已设计未跑，标注为预测）

- **Q1 内存态 CPU 两遍 vs GPU**：预测**仍 ~13.8×**。内存态 CPU 的桶准入+早停本来就只精排最小集合（65k ≈ GPU 的 69k），两遍 patch 改的是磁盘取数调度，对内存态是恒等变换；13.8× 来自并行度。唯一未知：CPU 内存态相位分解（scan vs 精排随机访存）——若精排访存占大头，"无桶维护 lean 两遍"可能省 1.2-1.5×（GPU 优势降至 ~9-11×）。
- **Q2 磁盘态 GPU 是否零加速**：**不是零，但残余可全部归因**。K=100K 已打平；K=1M 的 1.32× = 剪枝松紧（CPU 桶 slack 多取 ~30%）+ 预取深度（一波 vs 8槽4流）+ 单线程精排暴露——全是设备无关的算法/工程差。**GPU 仍会赢的边界**：更快的盘（RAID/Optane 使计算重新成为瓶颈）、更高维度、多 GPU 吞吐、码也放不进 RAM 的 100M+ 规模。
- 两个验证实验（内存态相位分解 + lean 变体；两遍预取加深 K=1M 重跑）已在 plan 中定义，尚未执行。

### 8.6 方法论教训（后续实验必读）

- **K=1M 的 recall 随逐进程随机量化 seed 摆动可达 3pt**（90.5% vs 93.5% 同代码）——跨 seed 比较无意义，A/B 必须固定 `BBC_RQ_SEED`；K=100K 抖动 <0.3pt。
- CPU 二进制内部计时是 user CPU time，async 的 IO 等待不进账——**一律外用 wall clock**。
- CPU recall 计算要求 GT ivecs 每行按 id 升序（merge-intersection）；rank 序的 GT 会算出 ~0.1% 的假 recall。
- `bbc_rabitq_search_async` 的 fetch pool（`BBC_NUM_CAND`）耗尽是硬失败；一遍 K=1M 需 6M（24GB），两遍峰值 ≤11GB。
- 多系统共享一块 NVMe 时**必须串行跑**，并行会互相污染盘测量。

### 8.7 本章产物索引

- 结果：`results/wit1m-compare/SUMMARY.md`、`results/msmarco-compare/SUMMARY.md`（四系统）、`SUMMARY-2pass.md`（两遍）、`SUMMARY-opq.md`（IVF-PQ）、`disk_bench.txt`（QD 基准）；各 cell 原始 log 同目录。
- 代码（branch `cpu-two-pass` 工作区，未 commit）：`BBC_TWO_PASS`/`BBC_NUM_CAND`/`BBC_RQ_SEED`/`BBC_AIO_DIRECT` 开关 + `SyncVectorMap`/`bbc_rabitq_search_syncdisk` + `load_disk` seek 修复 + OPQ 侧 BucketContext 系数/env/sync 启用；`prototype/gpu_async/proto_msmarco.cu`（10M 双模式原型）、`proto_largek_{sync,async}.cu`、`prep_opq_msmarco.py`、`gt1m.cu`、`verify_idx.py`；`prototype/gpu_async/export_cpu_*.py`（index_lk/idx → CPU 格式）。
- 词汇：`GLOSSARY.md`（GPU BBC query pipeline 词条，待确认）。
