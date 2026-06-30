# BBC large-k ANN 的 GPU 加速与 out-of-core 异步 IO —— 总报告

> 一份把整条调研线(GPU 检索加速 + CPU/out-of-core 异步 IO)收口的自洽报告。
> 详细数据见各分文档与 `prototype/` 下的 README；本报告给全貌、结论、与统一主线。
> 硬件：RTX 4090 Laptop（16 GB，Ada）、32 核 / 30 GB RAM、NVMe ext4、CUDA 13.1。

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
