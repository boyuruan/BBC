# GPU 构建/检索加速 —— 可行性评估

> 状态：评估阶段，**不含代码改动**。供审阅后决定走哪条路径。
> 评估人：铃 ｜ 日期：2026-06-29

---

## 0. 结论速览

| 维度 | 判断 |
| --- | --- |
| 整体可行性 | **高。** 算法族与目标系统完全同源，且已有生产级 GPU 参考实现。 |
| 关键发现 | 参考论文就是本仓 IVF+RaBitQ 路线的 GPU 原生版，且**代码已开源、并入 NVIDIA cuVS**。我们不必从零写 CUDA 内核。 |
| 构建侧 | 几乎白送（faiss-gpu / cuVS k-means + GPU 量化），数天工作量。 |
| 检索侧（工程） | 直接采用 cuVS 的 IVF-RaBitQ 内核，低风险、低 novelty。 |
| 检索侧（研究） | **真正的缝隙：large-k GPU 检索。** 两篇论文都没覆盖，是 BBC 的 GPU follow-up 落点。 |
| 本地硬件 | RTX 4090 Laptop **16 GB**：压缩索引能整装显存，**原始向量装不下**——直接决定设计取舍（见 §1）。 |

---

## 1. 硬件现实检查（RTX 4090 Laptop, 16 GB）

环境：RTX 4090 Laptop GPU，16 GB 显存，Ada 架构（compute capability 8.9），CUDA 13.1 已安装；主机 32 核 / 30 GB 内存。开发与基准测试都能本地完成。

**16 GB 显存是唯一硬约束。** 按 c4-10m 配置（N=10M, D=1024）算账：

| 数据 | 公式 | 10M | 1M |
| --- | --- | --- | --- |
| 原始向量 fp32 | N·D·4 | **40 GB ❌** | 4 GB ✅ |
| RaBitQ 1-bit 码 | N·D/8 | 1.3 GB ✅ | 0.13 GB ✅ |
| RaBitQ 5-bit | N·D·5/8 | 6.4 GB ✅ | 0.64 GB ✅ |
| RaBitQ 7-bit | N·D·7/8 | ~9 GB ✅（偏紧） | 0.9 GB ✅ |
| IVF 质心 | C·D·4 | 16 MB ✅ | 16 MB ✅ |
| 查询批 (batch=10⁴) | 10⁴·D·4 | 40 MB ✅ | 40 MB ✅ |

**两条由此推出的硬设计结论：**

1. **整套 10M 压缩索引能塞进 16 GB**（1-bit ~1.3 GB，哪怕 7-bit ~9 GB），但**原始向量（40 GB）放不进显存**。
2. 因此 GPU 路径必须**避免对原始向量做精排**——这恰恰是参考论文的核心卖点（RaBitQ 误差界 + 多比特 ex-code，做到"无需 raw-vector rerank"）。本仓现版的 `rerank()` 走的是从内存 `data` 取原始向量算精确 L2，这条在 GPU/10M 下不成立，必须换形态（见 §6、§7）。

测试规模建议：本地优先用 1M 级数据集（论文里 GIST 960D/1M、OpenAI-1536/1M 都是同量级）；10M 全量走压缩索引、且不做 raw 精排。论文原文用的是 48 GB 的 L40S，我们卡小一半，要在规模上自觉一点。

---

## 2. 全景：两篇论文 + cuVS + 本仓

```
        本仓 CPU 实现                  参考论文 (GPU)                   产品化
  ┌──────────────────────┐    ┌──────────────────────────┐    ┌──────────────┐
  │ src/baselines/rabitq │ ←─ │ "RaBitQLib on Xeon"       │    │              │
  │ src/bbc/rabitq       │    │  ＝被它打 12.5–13× 的 CPU 基线 │    │              │
  └──────────────────────┘    │                          │ ─→ │ NVIDIA cuVS  │
                              │ GPU-Native IVF-RaBitQ     │    │ (已并入)      │
                              │ NTU + NVIDIA, J. Gao 等    │    │              │
                              └──────────────────────────┘    └──────────────┘
```

- **本仓 = CPU 基线的同脉。** 参考论文用来对比、并击败 12.5–13× 的 CPU 基线 "RaBitQLib"，正是 `src/baselines/rabitq` 这一支的血统。换句话说，**这篇论文已经替我们证明：本系统搬上 GPU 拿到 ~13× 提速是可达的**，并把每一步写明了。
- **参考代码已开源**：第一作者 Jifan Shi 的 cuVS fork [`Stardust-SJF/cuvs_rabitq`](https://github.com/Stardust-SJF/cuvs_rabitq)，IVF-RaBitQ 在分支 `cuvs_ivf_rabitq`。论文称已集成进 [NVIDIA cuVS](https://github.com/rapidsai/cuvs)（主线上游化进行中）。
- 论文 PDF：[arXiv 2602.23999](https://arxiv.org/abs/2602.23999)。本仓 BBC 草稿 `BBC_for_VLDB.pdf`：作者 Ziqi Yin, Gao Cong (NTU) 等，针对 **large-k（k ≥ 5000）**，CPU，提升至多 3.8× @ recall@k=0.95。

### 论文方法 ↔ 本仓代码对照

| 参考论文组件 | 对应本仓 | GPU 化手法 |
| --- | --- | --- |
| GPU 平衡 k-means + 随机正交旋转 | `python/bbc_prep/ivf.py`, `rabitq.py` | faiss-gpu / GEMM |
| GPU RaBitQ 量化（两阶段并行 grid-search 求 rescale 因子） | `rabitq.py` 符号位 + x0 | block-per-vector，>100 万向量/秒 |
| 两段式距离：1-bit 过滤 → ex-code 精化 | RaBitQ 误差界 + 精排 | **融合内核**，单 kernel 四阶段 |
| 1-bit 距离：LUT(U=4, 8KB) 或 位运算 AND+POPCOUNT(0.5KB) | `fast_scan.h` AVX2 `pshufb` 查表 | warp 合并访存 + shared memory |
| block-per-(query,cluster) 批处理 | `improved_search` 单 query 串行 | 跨 query 批处理 batch=10⁴ |
| CSR 式扁平布局 + 1-bit 交错布局 | `packed_code` 的 32-batch 布局 | 128B 合并事务 |
| in-block top-k（shared-mem 排序缓冲）+ 批量 merge | `TopKBufferSoA`（BBC 分桶收集器） | **见 §3——这里不一样** |

---

## 3. 核心战略判断：large-k 是没人补的缝隙

参考论文收集 top-k 的方式是：**每个 (query,cluster) block 用 shared memory 排序缓冲 + 原子阈值维护局部 top-k，最后跨 nprobe 做批量 merge。它没有用、也不需要 BBC 那套分桶收集器**——因为它做的是**常规 k（top-10～100）**，局部 top-k 装得进 shared memory / 寄存器。

而本仓 BBC 草稿明确针对 **large-k（k ≥ 5000）**。两者一拼，缝隙就清楚了：

> **在 large-k 下，参考论文那套"shared memory 装下整个 top-k"会失效**——几千个候选塞不进 block 共享内存，排序缓冲溢出，批量 merge 退化成瓶颈。**而这正是 BBC 分桶收集器当初在 CPU 上要解决的问题。**

所以研究路线的命题不是"把 BBC 翻译成 CUDA"，而是：
**以参考论文/cuVS 的融合 IVF-RaBitQ 内核为底座，把 BBC 的分桶收集思想注入它的 collection 阶段，攻 large-k GPU 检索。** 这是两篇论文都没覆盖、且与本仓现有 BBC 工作直接连续的点。

---

## 4. 三条路径

### 路径 0 ｜ 构建侧 GPU 化（建议无条件先做）
把 IVF k-means、RaBitQ 量化、ground-truth top-k 三个 Python 预处理步骤搬上卡。
- `ivf.py` 里已有注释掉的 `index_cpu_to_gpu` 三行——打开即用 faiss-gpu。
- `rabitq.py` 的 `X_pad @ P` 是 10M×1024 @ 1024×1024 GEMM，cupy/torch 一行上卡。
- `preprocess_topk.py` 本就是 torch 批量 GEMM+topk，`.cuda()` 即可。
- **工作量**：1–3 天。**风险**：极低。**收益**：构建/预处理立竿见影提速，且为后续提供 GPU 数据通路。

### 路径 1 ｜ 检索侧工程提速（采用 cuVS）
直接用 cuVS 的 IVF-RaBitQ（或作者 fork 分支）跑本仓数据集，做 apples-to-apples 基准。
- **工作量**：中（建库、数据格式对接、跑通 cuVS Bench）。**风险**：低。**novelty**：低。
- 适合"我只要快"。但注意：cuVS 面向常规 k，large-k 行为需实测确认（见 §6 风险 R3）。

### 路径 2 ｜ 检索侧研究（BBC × GPU，large-k）
fork `cuvs_ivf_rabitq`，在其融合内核的 collection 阶段替换/扩展为 BBC 风格的分桶收集，专攻 large-k。
- **工作量**：高（CUDA 内核改写、large-k 显存/共享内存预算重排、收敛性验证）。**风险**：中（见 §6）。**novelty**：高，可作 BBC 的 GPU follow-up。
- 这是与本仓研究目标最契合的一条。

**推荐组合**：无论最终走哪条，**路径 0 先做**（无悔投资）；研究目标则 0 → 1（拿到 cuVS 基线与代码理解）→ 2。

---

## 5. 工作分解（分阶段，均可在 16 GB 卡上验证）

**阶段 A — 摸底与基线（约 1 周）**
- A1 clone `Stardust-SJF/cuvs_rabitq` 的 `cuvs_ivf_rabitq` 分支，在 4090 上编译跑通官方 example。
- A2 通读其融合内核与索引布局源码，定位 collection / top-k 阶段的确切代码位置。
- A3 用 1M 级数据集跑 cuVS Bench，记录 recall–QPS–build time–显存，作为对照锚点。

**阶段 B — 构建侧落地（约 3–5 天，可与 A 并行）**
- B1 `ivf.py` 开启 faiss-gpu k-means；B2 `rabitq.py` 量化上卡；B3 `preprocess_topk.py` 上卡。
- B4 校验 GPU 产出与现有 CPU 产物数值一致（recall 不退化）。

**阶段 C — large-k 缝隙验证（研究路线，约 1–2 周）**
- C1 在 cuVS IVF-RaBitQ 上把 k 从 100 拉到 500/1000/5000，量化 QPS/recall 退化曲线 → **用数据证实 §3 的瓶颈假设**。
- C2 若瓶颈成立，设计 GPU 版分桶收集器原型（共享内存预算、阈值原子更新、批量 merge 替代方案）。
- C3 小规模端到端验证：large-k 下 BBC-GPU vs cuVS 原版的 QPS/recall。

**阶段 D — 决策点**：依据 C1 的数据，决定是否投入完整内核改写。

---

## 6. 风险点（如实列出）

- **R1 显存（高确定性，已有对策）**：原始向量 40 GB 放不下 16 GB。对策：全程压缩索引、禁用 raw 精排、测试用 1M 级。10M 仅在压缩+无精排下跑。
- **R2 RaBitQ 变体不一致（中）**：本仓是 **1-bit** RaBitQ（符号位 + x0）；论文/cuVS 是**多比特 Extended RaBitQ**（1-bit code + ex-code，给 5/7-bit 召回旋钮、且免 raw 精排）。采用 GPU 路径很可能要一并换成多比特量化。影响 §7 的可移植性分析。
- **R3 BBC 的核心贡献在 GPU 上可能部分蒸发（中–高，研究关键）**：BBC 草稿两大贡献是「分桶收集器」+「两种精排算法」。GPU + 多比特 + 无精排的设定下，**精排算法那条贡献基本被消解**；只剩「large-k 分桶收集」是真护城河。需在 C1 用数据确认这条在 GPU 上仍然成立且必要。
- **R4 BBC 阈值更新的串行性 vs SIMT（中）**：BBC 收集器靠"扫描时动态推进阈值"，本质串行；GPU 要并行化阈值传播（原子操作/分段归约），可能改变剪枝有效性。属内核设计的真难点。
- **R5 上游代码状态（低–中）**：IVF-RaBitQ 在作者 fork 分支、尚未合主线，API 可能变动、文档不全。需以源码为准。
- **R6 数值复现（低）**：要先在 CPU 复现本仓 baseline 的 recall/QPS，作为可信对照，再谈 GPU 提速倍数。

---

## 7. 可移植性分析：什么能搬、什么得换

| 本仓组件 | 去向 |
| --- | --- |
| IVF k-means、随机正交旋转 | ✅ 直接 GPU（faiss-gpu / GEMM） |
| 1-bit RaBitQ 量化 | ⚠️ 建议升级为多比特 Extended RaBitQ（cuVS 已有） |
| FastScan LUT（AVX2 `pshufb`） | 🔁 换成 GPU 版 LUT(U=4) 或位运算 AND+POPCOUNT（功能等价，实现重写） |
| 误差界 + raw 精排 `rerank()` | ❌ 10M/16GB 下不可行；改为多比特无精排，或精排留 CPU 异步 |
| **BBC 分桶收集器（large-k）** | ⭐ **核心可移植 idea，研究落点**——注入 GPU 融合内核的 collection 阶段 |
| BBC 两种精排算法 | ⚠️ 在无精排设定下大概率不适用，需重新论证其价值 |
| 磁盘异步 IO 路径 | ➖ IO-bound，GPU 相关性低；可作"压缩码在显存、原始向量在主机/盘"的混合层另议 |

---

## 8. 待验证项 / 我接下来要做的核查

1. **clone 并审读 `cuvs_ivf_rabitq` 分支源码**，精确定位 collection/top-k 内核，确认 §3 的 large-k 瓶颈在代码层成立。
2. 通读参考论文 §3.4（融合内核与 top-k）全文，核对 large-k 行为的论述。
3. 在 4090 上跑通 cuVS IVF-RaBitQ 的 1M 级 example，建立首个本地基线。
4. 确认 cuVS / 作者 fork 对多比特 RaBitQ、batch search、large-k 的 API 现状。

---

## 9. 推荐

1. **立刻做路径 0（构建侧）**——无悔、低风险、立竿见影。
2. **研究目标则按 0 → 1 → 2 推进**：先用 cuVS 拿到基线和代码理解（阶段 A），再用阶段 C1 的数据**判定 large-k 缝隙是否真实**——这是是否值得投入完整内核改写的硬性决策门。
3. 若只要工程提速，路径 1（直接用 cuVS）即可，不必碰内核。

**一句话**：可行性很高，最难的内核已有开源现成实现；真正要回答的不是"能不能搬上 GPU"，而是"**BBC 的 large-k 收集思想在 GPU 上还成不成立、值不值得做**"——这是下一步要用数据回答的问题。
