# 16 GB 显存笔记本上的 125B MoE 驻留式推理系统：中位 208.9 tok/s（峰值 256.3）、零 PCIe 颠簸与门控阴阳校验 99.0% 全栈准确度

> **摘要。** 在消费级 16 GB 显存笔记本上部署 125B MoE，核心矛盾不是「模型能不能跑起来」，而是两道系统约束同时成立：权重体积（81.6–122.6 GB）远超 GPU 显存，若专家无法在内存层次中稳定驻留，解码会坠入 PCIe / 磁盘颠簸，吞吐跌到 50 tok/s 以下；与此同时，本地模型缺少可复现的纠错门控与可沉淀的外部知识，裸考准确率会被口算、进制等可验证错误拖住。本文给出一套可复现的驻留式全栈方案，并在 Acer Shadow SH18-71（NVIDIA RTX 5080 Laptop 16 GB + 192 GB DDR5-4000 + Intel Core Ultra 9 275HX）上用 Basalt 0.5.6 完成原位实测。现役生产栈（IQ3_S，有效参数 `route-prior=1.5`、`prefill-cpu-share=0.5`、9 专家热路由）于 2026-12-03 23:49:37 至 2026-12-04 00:05:16（Asia/Shanghai，UTC+8）测得：**96 题考场中位 208.9 tok/s、峰值 256.3 tok/s**；代码生成 **194.9 tok/s**；14.5K 长上下文 **140.8 tok/s**（prefill 2,741 t/s，热专家命中率 **95.9%**，PCIe 换入 **0.0%**）。准确度沿「裸考 → 门控阴阳 → 全栈」单调上升且 **0 回退**：裸考 **83/96（86.5%）**，门控阴阳 **91/96（94.8%）**，全栈（阴阳 + Python）**95/96（99.0%）**；同日受控横评中 IQ3_S 全栈曾达 **96/96（100%）**。零显存知识库冷搜 3.78 s 即可沉淀，热命中 14 ms，生产库 SQLite FTS5 只读中位 **0.23 ms**。文末附脱敏配置、踩坑记录，以及可直接复现的开源材料。

**关键词：** 125B Mixture-of-Experts；驻留式推理；专家热路由；IQ3_S / IQ4_XS / NVFP4 DQ6；门控阴阳校验（0-regression）；零显存知识复利；消费级 16 GB 笔记本

---

## 1. 问题定义与主要结论

### 1.1 问题陈述

记模型权重规模为 \(W\)、GPU 显存为 \(C_{\mathrm{vram}}\)、主机内存为 \(C_{\mathrm{ram}}\)。本平台上 \(W \in \{81.6, 90.9, 122.6\}\) GB，而 \(C_{\mathrm{vram}} = 16\) GB，故 **\(W \gg C_{\mathrm{vram}}\)**，无法把 125B MoE 的全部专家常驻显存。若同时出现 \(W + C_{\mathrm{cache}} + C_{\mathrm{os}} > C_{\mathrm{ram}}\)，操作系统会把冷专家页换到磁盘，解码延迟由内存带宽退化成存储延迟。因此，本系统的第一约束是容量顶线：

> 必须把完整权重锁在 192 GB 物理内存之内，并把当前热专家集合放进 16 GB 显存；解码路径上不允许出现磁盘换页，也不允许可观测的 PCIe 专家颠簸。

第二约束是正确性。高吞吐若以「把可验证错误一起加速」为代价，则没有工程价值。我们要求：任何二次校验在挽救错题的同时，必须对已经做对的对照题保持 **零回退（0-regression）**。

第三约束是知识时效。本地权重是静态的，必须用零显存占用的检索—沉淀管线补外部事实，且单次注入要有严格的上下文预算。

### 1.2 主要结论（现役生产栈，原位单次实测）

| 指标 | 结果 | 含义 |
|---|---:|---|
| 96 题考场解码 | 中位 **208.9 tok/s**，峰值 **256.3 tok/s** | 消费级 16 GB 笔记本上的 125B MoE 已进入实用交互区间 |
| 代码生成 / 14.5K 长上下文 | **194.9** / **140.8 tok/s** | 长会话没有把系统打回 PCIe 颠簸区 |
| 热专家命中率 / PCIe | **95.9%** / **0.0%** | 解码阶段权重驻留成立，专家未在 GPU 总线上来回搬运 |
| 准确度轨迹 | **86.5% → 94.8% → 99.0%**（对照横评全栈 **100%**） | 门控阴阳与 Python 验算只捞错、不改对，0 回退 |
| 知识复利 | 冷 3.78 s → 热 14 ms；FTS5 中位 **0.23 ms** | 外部知识第一次花钱，之后几乎免费 |

方法贡献可以概括为四层：**驻留式内存配平 + 9 专家热路由**，抬升吞吐并消灭 PCIe 颠簸；**门控阴阳双遍校验**，用形式化接受条件保证 0 回退；**本地 Python 确定性验算**，把可判定题的最终裁决权交给程序；**零显存 SQLite + FTS5 + CRAG 知识复利库**，让外部事实跨会话积累。

---

## 2. 实验平台与参测模型

本机是消费级游戏本，不是工作站或多卡服务器。下列规格均经本机 WMI 与现役推理进程核对。

| 项目 | 规格（已核实） |
|---|---|
| 笔记本型号 | Acer Shadow SH18-71 |
| GPU | NVIDIA GeForce RTX 5080 Laptop 16 GB（TDP 约 150 W，支持原生 NVFP4） |
| 系统内存 | 192 GB 物理内存（4×48 GB Micron DDR5-4000） |
| CPU | Intel Core Ultra 9 275HX（24 核：8P+16E，无线程超线程；无 AVX-512，专家回退走 AVX-2） |
| 操作系统 | Windows 11，x64 |
| 推理引擎 | Basalt 0.5.6（提交 `1e205ae87c`），上下文长度 262,144，KV 量化 `kv: int8`，`kv-resident: 0` |
| 前端宿主 | DeepSeek Harness（DSH）→ 本机 OpenAI 兼容接口（`http://127.0.0.1:8091/v1` 代理）→ Basalt（`http://127.0.0.1:8090/v1`） |
| 知识增强 | `dsh-knowledge-boost`（Node 24 原生 `node:sqlite` + WAL + FTS5，零显存） |
| 现役实测时间 | 2026-12-03 23:49:37 – 2026-12-04 00:05:16（Asia/Shanghai，UTC+8），原位跑分，未停服务、未改配置 |
| 对照横评时间 | 2026-12-03 上午，同日、同引擎二进制、独立 `e9-p10` 配置 |

三款参测模型均为 Qwen3.8-FN 125B MoE 的不同量化（体积取磁盘实测 GiB，文中四舍五入到 0.1 GB）：

| 量化 | 精确文件名 | 体积 | 典型加载占用（显存 + 内存） | 角色 |
|---|---|---:|---|---|
| IQ3_S | `Qwen3.8-FN-GSQ-RCO-IQ3_S.basalt` | 81.6 GB | 约 13.0–13.1 GiB + 38.2–38.3 GiB | **现役日常主力**（别名 `basalt-iq3s`） |
| IQ4_XS | `Qwen3.8-FN-UD-IQ4_XS.basalt` | 90.9 GB | 约 13.1 GiB + 47.9 GiB | 同配置对照 |
| DQ6（NVFP4） | `Qwen3.8-FN-NVFP4-DQ6_K.basalt` | 122.6 GB | 约 13.3 GiB + 55.1 GiB | 高精度按需加载（别名 `basalt-nvfp4`） |

现役 `config-router.json` 默认只常驻 IQ3_S，DQ6 按需加载；IQ4_XS 仅出现在同日受控横评中，使用独立的 `e9-p10` 配置。

---

## 3. 容量顶线与瓶颈分析

本节不引入未实测的带宽数字，只根据已核实的容量、命中率与 PCIe 计数，给出本平台的瓶颈分层。这是后续全部调参的依据。

**第一层瓶颈是容量，不是算力峰值。** 三款权重均满足 \(W \gg 16\) GB。试图「把模型再量化到刚好塞进显存」会牺牲精度，也不是本平台的最优解。192 GB DDR5-4000 提供了另一条路：把 \(W\) 全部钉在主机内存，GPU 只保存热专家工作集。现役 IQ3_S 加载约 51.3 GiB（cuda0 = 13.0 GiB，ram = 38.3 GiB），远低于 192 GB 物理内存，为会话缓存、操作系统与桌面预留了余量。

**第二层瓶颈是驻留失效。** 一旦会话缓存、检查点池与权重之和压过物理内存，冷专家会被换到磁盘，延迟从内存访问退化成存储访问。早期 DQ6 调优中，过大的缓存预算就存在这一风险；同时，仅开启 `relaxed-drafting: 0.5` 的旧配置只有 48–60 tok/s、热专家命中率 60–65%。这是典型的「权重没有被当作一等公民」的配置错误，而不是 GPU 算不动。

**第三层瓶颈是专家是否打中显存工作集。** 权重在内存里只排除了磁盘换页；若路由频繁选中未驻留显存的专家，仍会在 GPU 总线上搬运，表现为可观测的 PCIe 计数上升、吞吐下跌。现役配置把 `route-prior` 提到 1.5，并保持每层 9 个激活专家与 `adapt-swaps=192`。14.5K 长上下文下热专家命中率达到 **95.9%**，PCIe 换入 **0.0%**——这是「驻留成立」的直接证据：解码阶段没有把专家在 PCIe 上来回颠簸。

**第四层瓶颈才是 CPU 预填充与内存带宽。** 275HX 无 AVX-512，专家回退走 AVX-2，DDR5-4000 的主机带宽有限。该瓶颈对更大的 DQ6（122.6 GB）更显著，受控横评因此采用 `prefill-cpu-share=0.2`；对更小的 IQ3_S（81.6 GB），现役 `prefill-cpu-share=0.5` 反而缩短了 TTFT，并把长上下文 prefill 推到 2,741 t/s。换言之，预填充的 CPU 份额必须按权重规模与带宽余量调节，不能从一张卡抄到另一张卡。

**一项被证伪的捷径：** 把每层专家从 9 个砍到 7 个并不能「让显存更宽裕所以更快」。DQ6 对照中，7 专家方案写代码从 120.0 tok/s 降到 106.3 tok/s，命中率从 89–92% 降到 82–86%，精度也受损。正确做法是提高「已在显存中的专家被再次选中」的先验，而不是砍掉激活专家。

DQ6 大内存配平的递进实测（同一组 3 道冷启动题）可作为这条顶线分析的旁证：

| 配置方案 | 短聊 Warmup | 中文长分析 | Python 写代码 | 热专家命中率 |
|---|---:|---:|---:|---:|
| 旧 `cfg-dq6-relaxed` | 52 tok/s | 52 tok/s | 60 tok/s | 60–65% |
| `ram192`（9 专家 / prior 0.5） | 91.7 tok/s | 106.4 tok/s | 120.0 tok/s | 89–92% |
| `ram192-e7`（7 专家 / prior 0.5） | 87.5 tok/s | 104.7 tok/s | 106.3 tok/s | 82–86% |
| `ram192-p10`（9 专家 / prior 1.0） | 107.2 tok/s | 125.1 tok/s | 133.0 tok/s | 89–93%（热态 95.4%） |

---

## 4. 全量实测对比数据

本节分三块：**（a）现役生产栈**是每天在用的配置；**（b）受控三机横评**把 IQ3_S / IQ4_XS / DQ6 锁在完全相同的 `e9-p10` 引擎参数下，避免把配置差异误读成量化差异；**（c）知识库 Track B** 验证冷搜沉淀、热命中与生产库只读延迟。

![Decode throughput comparison of IQ3_S Live, IQ3_S e9-p10, IQ4_XS and DQ6](assets/throughput-comparison.png)

**图 1.** 解码吞吐对比（单位 tok/s）。现役 IQ3_S：短文本 131.6、代码 194.9、14.5K 长上下文 140.8、96 题中位 208.9、峰值 256.3。DQ6 的短文本 / 代码 / 14.5K 当日未跑，图中标为 n/a，不把空值画成 0。

### 4.1 现役生产栈 Live Production IQ3_S

有效参数（模型块覆盖引擎默认后）：`route-tail-skip=9`，`route-prior=1.5`，`prefill-cpu-share=0.5`，`relaxed-drafting=0.5`，`spec=8`，`suffix-draft=3`，`adapt-swaps=192`，`vram-reserve-mib=512`，`kv=int8`，`kv-resident=0`。加载占用约 51.3 GiB（cuda0 = 13.0 GiB，ram = 38.3 GiB）。全程 `pcie=0.0%`。

| 场景 | 速度 | TTFT | 热专家命中率 | 其他 |
|---|---:|---:|---:|---|
| 短文本（512 生成 token） | **131.6 tok/s** | 0.41 s | 94.3% | PCIe 0.0% |
| 代码生成（512 生成 token） | **194.9 tok/s** | 0.59 s | 93.0% | PCIe 0.0% |
| 14.5K 长上下文（提示 14,562 token，生成 512） | **140.8 tok/s** | 5.36 s | **95.9%** | prefill **2,741 t/s**，PCIe 0.0% |
| 96 题考场解码 | 中位 **208.9 tok/s**，峰值 **256.3 tok/s**，均值 205.6 tok/s | 中位 0.52 s | — | 最低单题 125.7 tok/s |

准确度递进（同一套 96 题，两轮 × 48 题；门控规则见第 5.2 节）：

| 推理方案 | 得分 | 捞回 / 回退 | 说明 |
|---|---:|---|---|
| 裸考单遍 | **83 / 96（86.5%）** | — | 分项：代码 / 排序 / JSON / 长文捞针 12/12，日期 11/12，进制 8/12，口算 9/12，计数 7/12 |
| 门控阴阳双遍（3072 上限） | **91 / 96（94.8%）** | +8 / **0 回退** | 阴验均速 194.6 tok/s，17 次调用均时 12.6 s |
| **全栈（门控阴阳 + Python 验算）** | **95 / 96（99.0%）** | +12 / **0 回退** | 剩余 1 道口算题（`arith2.p0`）撞 3072 上限，门控保阳，未误改对题 |

与同日上午受控 `e9-p10`（`route-prior=1.0`，`prefill-cpu-share=0.2`）相比，现役配置把长上下文命中率从 93.0% 推到 95.9%，14.5K 解码从 126.7 tok/s 提到 140.8 tok/s，考场中位从 200.6 tok/s 提到 208.9 tok/s，裸考从 78/96（81.2%）提到 83/96（86.5%）。全栈从当时的 96/96 变为 95/96，差异来自那一道撞上限的口算题，不是回退。速度提升的主因是更高的 `route-prior` 与更积极的 `prefill-cpu-share`，而不是更大的会话缓存（现役缓存反而更小）。

### 4.2 受控三机横评（相同 `e9-p10` 引擎）

共享引擎参数：`route-tail-skip=9`，`route-prior=1.0`，`relaxed-drafting=0.5`，`spec=8`，`suffix-draft=3`，`adapt-swaps=192`，`vram-reserve-mib=400`，`prefill-cpu-share=0.2`，`kv=int8`，`max-context=262144`。DQ6 的短文本 / 代码 / 14.6K 套件当日未跑，表中记为「未测」，避免把空值填成 0。

| 指标 | IQ3_S（e9-p10） | IQ4_XS（e9-p10） | DQ6（ram192-p10） |
|---|---:|---:|---:|
| 文件体积 / 显存+内存（GiB） | 81.6（13.1+38.2） | 90.9（13.1+47.9） | 122.6（13.3+55.1） |
| 短文本 512 tok/s（命中率 / TTFT） | **125.7**（92.2% / 0.50 s） | 114.0（88.8% / 0.65 s） | 未测 |
| 写代码 512 tok/s（命中率 / TTFT） | **174.7**（89.5% / 0.83 s） | 143.9（86.2% / 0.83 s） | 未测 |
| 14.6K 长上下文 tok/s | **126.7**（93.0%，PCIe 0%） | 111.0（88.7%，PCIe 0%） | 未测 |
| 96 题裸考中位 / 峰值 | **200.6 / 238.7 tok/s** | 191.6 / 228.7 tok/s | 189.1 / 223.1 tok/s |
| 96 题裸考准确率 | 78 / 96（81.2%） | **84 / 96（87.5%）** | **84 / 96（87.5%）** |
| 门控纯模型阴阳（3072 上限） | **91 / 96（94.8%，0 回退）** | **91 / 96（94.8%，0 回退）** | 90 / 96（93.8%，0 回退） |
| 全栈（阴阳 + Python） | **96 / 96（100%，0 回退）** | 93 / 96（96.9%，0 回退） | 93 / 96（96.9%，0 回退） |
| 阴验时延 / 知识库冷→热 | 3.06 s / 3.9 s → 14 ms | 3.66 s / 3.2 s → 11 ms | 3.30 s / 3.1 s → 14 ms |

**选型结论。** 若只看裸考，IQ4_XS 与 DQ6 更高（87.5% vs 81.2%）；但 IQ3_S 的错题高度集中在可验算的口算、进制与计数。一旦叠上门控阴阳，三款量化都来到 93.8–94.8%；再加本地 Python 验算，IQ3_S 在受控横评中打出 96/96，同时速度全面领先。因此日常主力锁定更小、更快的 IQ3_S，DQ6 只在需要更高裸模型精度时按需切换。现役生产栈进一步把 `route-prior` 提到 1.5、`prefill-cpu-share` 提到 0.5 后，速度与命中率再上一个台阶，全栈稳定在 99.0%。

![96-question accuracy progression from bare exam to gated Yin-Yang to full-stack Python](assets/accuracy-progression.png)

**图 2.** 96 题准确度递进：裸考 → 门控阴阳（0 回退）→ 全栈 Python 验算（0 回退）。现役 IQ3_S 为 86.5%（83/96）→ 94.8%（91/96）→ 99.0%（95/96）；受控 e9-p10 的 IQ3_S 全栈达到 100%（96/96）。

### 4.3 知识库 Track B 与生产库只读查询

| 项目 | 结果 |
|---|---|
| Track B 冷启动（独立临时 SQLite，不碰生产库） | **3.78 s** 完成分析 + 搜索沉淀，写入 2 张知识卡 |
| Track B 热命中 | **14 ms**，0 次新搜索 |
| 阴验纠错样例 | 把错误十六进制草稿 `100` 纠正为 `ff`，耗时 3.62 s，决策 `use_verified` |
| 生产库只读查询 | 9 张知识卡 / 7 条三元组；冷查询中位 **0.29 ms**，热查询中位 **0.23 ms**（最快 0.07 ms） |
| 生产库完整性 | 只读打开，未写入、未增加命中计数 |

---

## 5. 四层核心架构与原理解析

整套系统是一条有明确接口的流水线：第一层把 125B MoE 从「能跑」变成「驻留且可交互」；第二、三层用形式化门控加上确定性工具，把可复核题的准确率拉到 99%–100%；第四层用零显存本地库把外部知识变成复利。

![Four-layer residency-first architecture: hot routing, gated Yin-Yang, Python checks, and zero-VRAM knowledge store](assets/architecture-4layer.png)

**图 3.** 四层驻留式系统架构。第一层把 81.6–122.6 GB 权重钉在 192 GB DDR5-4000、热专家放进 16 GB 显存（14.5K 命中率 95.9%，PCIe 0.0%）；第二层以形式化门控保证 0 回退；第三层把可判定题交给本地 Python；第四层以零显存 SQLite FTS5 + CRAG 做知识复利（生产库只读中位 0.23 ms）。

### 5.1 第一层：驻留式内存配平与 9 专家热路由

设计原则直接来自第 3 节的顶线分析：先锁权重，再抬热专家命中率，最后才谈推测解码。现役有效关键参数如下。

| 参数 | 现役取值 | 作用 |
|---|---|---|
| `route-tail-skip` | **9**（由 IQ3_S 模型块覆盖引擎默认 7） | 每层保留 9 个激活专家，保智商。受控实验里砍到 7 个反而更慢、更不准。 |
| `route-prior` | **1.5** | 更强地偏向「已经驻留在显存里的热专家」。这是命中率从约 93% 推到 **95.9%** 的主开关。 |
| `prefill-cpu-share` | **0.5** | 预填充阶段允许 CPU 分担一半计算。IQ3_S 体积较小，0.5 比 0.2 更能缩短 TTFT、提高长上下文 prefill（本机测到 2,741 t/s）。DQ6 在无 AVX-512 的 275HX 上更适合从 0.2 起测。 |
| `relaxed-drafting` | 0.5 | 放宽推测草稿接受阈值，提高草稿命中，直接拉升生成 tok/s。 |
| `spec` / `suffix-draft` | 8 / 3 | 推测解码宽度与后缀草稿深度。 |
| `adapt-swaps` | **192**（模型块覆盖引擎默认 96） | 冷对话前几轮就把热专家换进显存，命中率爬升更快。 |
| `vram-reserve-mib` | 512 | 给驱动与桌面预留显存，避免挤爆 16 GB。DQ6 横评里曾降到 400 以多挤热专家槽，需按实际桌面占用权衡。 |
| `kv` / `kv-resident` | `int8` / 0 | KV 用 int8 降低 262K 窗口的显存压力；不强制 KV 常驻，把显存优先让给热专家。 |
| `conversation-cache-mib` | 32768（32 GB） | 会话缓存必须给模型权重留出余量。总预算一旦接近或超过物理内存，冷专家会被换到盘上。 |
| `max-context` | 262144 | 与模型原生窗口对齐。 |

**有效配置不等于引擎默认值。** 本机配置文件的引擎段写的是 `route-tail-skip: 7`、`adapt-swaps: 96`，但 IQ3_S 模型块把它们覆盖成 9 和 192。复现时必须核对有效配置，不能只读引擎段。

`pcie=0.0%` 的充要直觉是：权重已全部在主机内存，路由先验又让显存热专家被反复命中，于是「显存未命中 → 经 PCIe 临时硬塞」这条慢路径在解码阶段没有被触发。

### 5.2 第二层：门控阴阳双遍校验（Gated Yin-Yang，0-regression）

高吞吐把单次生成压到秒级之后，才有资格把省下来的时间交给第二次独立推理。设阳推答案为 \(A_{\mathrm{yang}}\)，阴验在独立换法重新推导（alternate-method re-derivation）后给出候选 \(A_{\mathrm{yin}}\)。阴验的生成上限为 3072 token，这只是天花板，模型提前结束即停。

**接受规则（严格合取，否则一律 `keep_first`）：**

```text
ACCEPT(A_yin)  iff
    finish_reason === "stop"
    AND  VERDICT == "REVISED"
    AND  FINAL_ANSWER 非空

otherwise  keep_first  →  保留 A_yang
```

也就是说：截断、格式残缺、或阴验并未给出合法修订时，系统拒绝覆盖。`VERDICT` 为同意或未修订时，同样保留阳推。该门控的工程目标不是「让第二次采样更自信」，而是 **0-regression**：对照题不得被二次过程改错。

经验事实支持把门控视为必选项而非装饰。在 DQ6 的早期对照里，「无脑信阴」于 1536 上限下捞回 3 题、同时回退 3 题，净增益为零；加上门控后回退降为 0。现役生产栈上，门控阴阳把 83/96 提升到 91/96（94.8%），对照组 0 回退；再叠加第 5.3 节的 Python 验算后达到 95/96（99.0%），剩余的唯一失败是 `arith2.p0` 撞 3072 上限后门控保阳，而不是误改对题。

### 5.3 第三层：本地 Python 确定性验算

对能够用程序判定对错的题型，不把最终裁决权交给第二次采样，而是走本地确定性工具：四则运算与整除余数、进制换算、计数、以及 JSON 结构校验。这一层在现役生产栈上把 91/96 再推到 95/96，且对照组 0 回退。它补的是「模型会算错、但计算机不会算错」的那一类错误，不能代替需要外部知识的检索，也不能代替门控——工具失败或无法判定时，仍退回已门控的模型答案。

### 5.4 第四层：零显存本地知识复利库（`dsh-knowledge-boost`）

本地权重是静态的。`dsh-knowledge-boost` 把 Adaptive-RAG / CRAG / HippoRAG 2 的思路落成 DSH 插件，完全跑在 CPU 上，**零显存占用**，并与个人记忆系统严格隔离。

流水线分四段：

1. **缺口分类**（`knowledge_boost_analyze`）：常识、可心算、已在本地库的问题直接跳过网搜；
2. **并发搜索 + CRAG 消歧**（`knowledge_boost_learn`）：多源检索，遇反爬或投毒页面回退到 arXiv、备用 SERP 与官方文档，再按领域消歧打分，拒绝「词面很像但领域不对」的高分噪声；
3. **SQLite 沉淀**：Node 24 原生 `node:sqlite` + WAL；`knowledge_cards` 存知识卡，`knowledge_fts` 用中文单字 / 二字（uni/bi-gram）FTS5 索引，`knowledge_triples` 存实体三元组；按类型设 TTL（例如新闻 2 天、软件版本 14 天、默认 30 天、方法类 180 天、论文 365 天）；
4. **二次深度推理**：把命中卡片压缩后注入上下文，**单次不超过约 4,000 token**，避免 262K 窗口中段遗忘和噪声投毒。

对外暴露五个工具：`knowledge_boost_analyze`、`knowledge_boost_learn`、`knowledge_boost_lookup`、`knowledge_boost_stats`、`knowledge_boost_verify`。插件单元测试 45/45 通过。生产库只读检索中位 0.23 ms，冷搜 3.78 s 即可沉淀，热命中 14 ms——外部知识第一次付费获取，之后以毫秒级复利返回。

---

## 6. 从零复现手册

下文所有路径都是占位符，请按本机实际情况替换：

- `<MODELS_DIR>`：模型、引擎、配置与日志的根目录
- `<DSH_HOME>`：DeepSeek Harness 配置与插件根目录
- `<YOUR_USER>`：Windows 用户名
- `<BASALT_ROOT>`：Basalt 0.5.6 Windows 发行版解压目录（内含 `bin\basalt.exe` 与 `.venv`）

仓库的 `configs/` 目录提供了与本节一致的可复制模板。

### 步骤 1：Basalt 0.5.6 目录结构与 CUDA 13 启动脚本

建议目录：

```text
<MODELS_DIR>\
  v0.5.6\basalt-v0.5.6-windows-x64\    # <BASALT_ROOT>：bin\basalt.exe、.venv
  models\
    Qwen3.8-FN-GSQ-RCO-IQ3_S.basalt
    Qwen3.8-FN-UD-IQ4_XS.basalt          # 可选，用于横评
    Qwen3.8-FN-NVFP4-DQ6_K.basalt        # 可选，按需加载
  profiles\
  conv-cache\
  config-router.json
  start-basalt.cmd
  serve.log
  bin\                                   # 可选的额外工具目录
```

Windows 下必须把 CUDA 13 的 DLL 目录加入 `PATH`，否则 `basalt.exe` 可能以退出码 `3221225781`（缺少 DLL）直接退出。把 `configs/start-basalt.example.cmd` 复制为 `<MODELS_DIR>\start-basalt.cmd`，编码使用 **UTF-8 无 BOM**：

```bat
@echo off
set ROOT=<BASALT_ROOT>
set CUDA=%ROOT%\.venv\Lib\site-packages\nvidia\cu13\bin\x86_64
set PATH=%CUDA%;%ROOT%\bin;<MODELS_DIR>\bin;%PATH%
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
cd /d %ROOT%
bin\basalt.exe serve --config <MODELS_DIR>\config-router.json --python %ROOT%\.venv\Scripts\python.exe >> <MODELS_DIR>\serve.log 2>&1
```

启动后先访问 `http://127.0.0.1:8090/v1/models` 与 `/health`，确认 `id=basalt-iq3s`、`max_context=262144`、`loaded=true`。若 DSH 需要更稳的 SSE，可在 8091 放一层 OpenAI 兼容代理，把流式响应转发给 8090。

### 步骤 2：完整脱敏 `config-router.json` 与关键参数说明

下面即现役生产配置的脱敏版本：IQ3_S 为默认主力，DQ6 按需加载。控制向量相关键是**可选项**——本机实测时启用过一个社区控制向量，复现速度与准确率并非硬依赖它；不需要时请不要加入这些键。

```json
{
  "version": 2,
  "models": [
    {
      "model": "<MODELS_DIR>/models/Qwen3.8-FN-GSQ-RCO-IQ3_S.basalt",
      "alias": "basalt-iq3s",
      "gpu": "0",
      "kv": "int8",
      "vision": "dynamic",
      "expert-profile-save": "<MODELS_DIR>/profiles/basalt-iq3s.prof",
      "conversation-cache-dir": "<MODELS_DIR>/conv-cache/iq3s",
      "route-tail-skip": 9,
      "adapt-swaps": 192
    },
    {
      "model": "<MODELS_DIR>/models/Qwen3.8-FN-NVFP4-DQ6_K.basalt",
      "alias": "basalt-nvfp4",
      "gpu": "0",
      "kv": "int8",
      "vision": "dynamic",
      "expert-profile-save": "<MODELS_DIR>/profiles/basalt-nvfp4.prof",
      "conversation-cache-dir": "<MODELS_DIR>/conv-cache/nvfp4"
    }
  ],
  "engine": {
    "resident-experts": true,
    "max-context": 262144,
    "kv-resident": 0,
    "prefill": "auto:8192",
    "suffix-draft": 3,
    "spec": 8,
    "adapt-every": 1,
    "adapt-swaps": 96,
    "prompt-cache": 16,
    "prompt-cache-every": 8192,
    "conversation-cache-mib": 32768,
    "conversation-cache-slots": 16,
    "conversation-cache-disk-mib": 65536,
    "answer-room": 16384,
    "reasoning-budget-tokens": 65536,
    "fit-max-tokens": true,
    "vram-reserve-mib": 512,
    "prefill-cpu-share": 0.5,
    "route-tail-skip": 7,
    "route-prior": 1.5,
    "relaxed-drafting": 0.5
  },
  "server": {
    "port": 8090
  }
}
```

可选控制向量（按需追加到 `engine`）：

```json
"control-vector-scaled": "<MODELS_DIR>/optional/your-control-vector.gguf:0.8",
"control-vector-layer-range": [4, 44],
"cvec-mode": "project",
"cvec-dir": "per-layer"
```

调优要点：

- IQ3_S 日常主力请保持模型块里的 `route-tail-skip: 9` 与 `adapt-swaps: 192`，不要只改引擎默认却忘了模型级覆盖。
- 想逼近本文 208.9 / 256.3 tok/s 与 95.9% 命中率，优先用 `route-prior: 1.5` + `prefill-cpu-share: 0.5`。若跑的是 122.6 GB 的 DQ6，先从 `prefill-cpu-share: 0.2`、`route-prior: 1.0` 起测，再按带宽与命中率微调。
- 会话缓存不要按「内存有多大就开多大」来设。现役 32 GB 缓存已经够用；把缓存加到与 122.6 GB 模型抢物理内存，只会把冷专家挤到磁盘。

### 步骤 3：DeepSeek Harness 接入本地模型与压缩阈值

在 DSH 桌面配置的 `cordis.patch.yml` 里，至少需要：本地模型提供方、默认模型，以及**不要压得太狠**的自动压缩。`configs/cordis.patch.example.yml` 是脱敏最小片段（不要把本机其他 MCP、翻译或个人工具路径一并公开）：

```yaml
- id: agent-default-model
  name: "@deepseek-ai/dsh-agent-default-model"
  config:
    provider: local-basalt
    model: basalt-iq3s
    reasoningEffort: high

- id: llm-pi-ai
  name: "@deepseek-ai/dsh-llm-pi-ai"
  config:
    providers:
      local-basalt:
        displayName: Local Basalt
        apiKeyEnv: LOCAL_BASALT_API_KEY
        api: openai-completions
        baseURL: http://127.0.0.1:8091/v1
        streamIdleTimeoutMs: 600000
        retryPolicy:
          mode: normal
          maxRetries: 4
          retryableCodes:
            [
              PI_AI_ERROR,
              MALFORMED_RESPONSE,
              STREAM_CLOSED,
              EMPTY_RESPONSE,
              RATE_LIMIT,
              SERVER,
              TIMEOUT,
              TRANSPORT
            ]
        models:
          - id: basalt-iq3s
            name: basalt-iq3s (Qwen3.8 IQ3_S)
            contextWindow: 262144
            maxTokens: 65536
            input: [text, image]
            reasoningEfforts:
              off:
              low: low
              medium: medium
              high: high
          - id: basalt-nvfp4
            name: basalt-nvfp4 (Qwen3.8 NVFP4)
            contextWindow: 262144
            maxTokens: 65536
            input: [text, image]
            reasoningEfforts:
              off:
              low: low
              medium: medium
              high: high

- id: compaction-basic
  name: "@deepseek-ai/dsh-compaction-basic"
  disabled: false
  config:
    thresholdRatio: 0.6
    retainRatio: 0.2
```

压缩阈值建议：**使用 `thresholdRatio: 0.6` / `retainRatio: 0.2`**（约在 262K 窗口下 131K token 附近触发，压完保留约 20% 近端上下文）。不要为了「省上下文」把阈值打到 `0.12`（约 31.5K 就触发）——系统提示词与工具表本身就可能占十多 K，几轮带长工具输出的对话会频繁压缩，得不偿失。本地端点若客户端强制要求 API Key，给环境变量 `LOCAL_BASALT_API_KEY` 填一个占位字符串即可，不要把真实密钥写进仓库。

修改后必须完全退出 DSH（包括托盘图标）再打开，配置才会生效。

### 步骤 4：挂载 `dsh-knowledge-boost` 并做 4 步自测

1. 把插件放到 `<DSH_HOME>\plugins\dsh-knowledge-boost`，在 DSH 的 bundle / 插件列表中启用，知识库文件放在 `<DSH_HOME>\knowledge-boost\knowledge.db`。
2. 插件内部如需网搜，必须先 `ctx.inject(['web'])`，再绑定 `ctx.web.search`（见第 7 节坑 3）。
3. 完全重启 DSH，确认五个工具都已注册：`knowledge_boost_analyze` / `learn` / `lookup` / `stats` / `verify`。
4. 新开对话，直接发送下面这条自测 Prompt：

```text
请顺次完成这 4 步自测并给我结果：
1. 调用 knowledge_boost_stats 看下本地知识库现在存了多少条；
2. 查一下 Node.js 24 内置 node:sqlite 模块的用法（先走 knowledge_boost_analyze，缺的用 knowledge_boost_learn 搜索沉淀，再查 knowledge_boost_lookup 确认已入库）；
3. 算一下 2026 的 3 次方除以 97 的余数，先自己推一遍，再调用 knowledge_boost_verify 走一遍阴阳推校验；
4. 用 pwsh 执行 Get-Date 输出当前时间，确认 shell 工具正常。
```

四步都返回成功，即说明：知识库统计、搜索沉淀、本地检索、阴阳校验与 `pwsh` 全部打通。第 3 步的余数应为 27（可先用 Python 验算：`pow(2026, 3, 97)`）。

---

## 7. 真实踩坑与避坑指南

### 坑 1：工具返回体含 `undefined` / SQLite `BigInt`，触发 DSH `value is not lossless JSON`

现象：模型已经正确调用了 `knowledge_boost_learn`，但工具层报 `value is not lossless JSON`，搜索沉淀看起来「没做」。根因是返回对象里出现了 `undefined` 字段，或 SQLite 把整数以 `BigInt` 交出来，而 DSH 对工具结果做严格 JSON 校验。

处理：在插件**统一出口**做无损 JSON 清洗，再交给框架。示意：

```js
function toLosslessJSON(value) {
  return JSON.parse(
    JSON.stringify(value, (_key, v) => {
      if (typeof v === "bigint") {
        return v <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(v) : v.toString();
      }
      if (typeof v === "undefined") return null;
      return v;
    })
  );
}

// 每个工具 handler 在 return 前：
return toLosslessJSON(result);
```

修好后应跑一遍单元测试，并重启 DSH 再做第 6 节的 4 步自测。

### 坑 2：不要盲目上工具白名单裁剪，也不要把自动压缩阈值压得过低

工具表越大，首轮提示词越贵，于是很容易想用白名单插件把「暂时用不到」的工具藏起来。本机踩过的真实问题是：这类插件若在 DSH 内置的 `pwsh` / `read` / `write` 尚未注册完成时就锁死白名单，会出现**新会话里根本没有 shell 和读写工具**，而且事后按需加载也救不回来。这是注册竞态，不是模型「不会用工具」。

同样地，不要把 `compaction-basic` 的 `thresholdRatio` 打到 `0.12`（约 31.5K token 就压缩）。本地 200+ tok/s 的栈并不需要这么激进；过早压缩会丢掉还在用的上下文，体感反而不稳。推荐维持 **0.6 / 0.2**。

### 坑 3：Cordis 插件必须先 `ctx.inject(['web'])`，再绑定 `ctx.web.search`

若在依赖注入完成前直接读 `ctx.web`，插件可能在启动阶段静默失败：表面上看 bundle 已启用，但五个知识库工具并未注册，网搜自然也不会发生。正确顺序是先 `inject`，拿到 `ctx.web.search` 再挂到 `learn` 流程上，并在启动日志里确认工具列表。

### 坑 4：Windows 下的编码陷阱

- Python `subprocess` 在中文 Windows 上默认常常是 GBK。与本地模型、日志、网页抓取交互时，应显式使用 UTF-8（`PYTHONUTF8=1`、`PYTHONIOENCODING=utf-8`，或在 `Popen` 里指定 `encoding="utf-8"`），否则会把知识卡或配置写成乱码。
- 所有要入库或开源的文本文件（`config-router.json`、`cordis.patch.yml`、本文、启动脚本）请用 **UTF-8 无 BOM** 写入。PowerShell 推荐：

```powershell
[System.IO.File]::WriteAllText(
  $path,
  $text,
  [System.Text.UTF8Encoding]::new($false)
)
```

`Set-Content -Encoding UTF8` 在 Windows PowerShell 5.x 会写出带 BOM 的文件，部分 JSON / YAML 解析器会因此报错。

---

## 8. 开源仓库结构、License 与复现声明

### 8.1 建议仓库结构

```text
repo/
  README.md                      # 本文
  LICENSE                        # MIT
  configs/
    config-router.example.json
    start-basalt.example.cmd
    cordis.patch.example.yml     # 仅含模型接入与压缩阈值
  plugins/
    dsh-knowledge-boost/         # 插件源码、单元测试、README（若一并开源）
  benches/
    README.md                    # 如何复跑 96 题 / 阴阳 / Track B（不要夹带私人数据）
  .gitignore                     # 忽略 knowledge.db、会话缓存、API 密钥、日志、个人记忆
```

请务必不要把下列内容推进公开仓库：真实用户名与主机名、家目录路径、个人项目名、本地知识库数据库、记忆文件、API 密钥、控制向量的私人拷贝路径，以及任何对话日志。

### 8.2 License

本仓库中由作者撰写的文档、脱敏配置与示例脚本采用 **MIT License**（见 `LICENSE`）。第三方模型权重、Basalt 引擎、DSH 以及参考文献中的方法，遵循各自原许可。若公开控制向量或量化模型，请单独标注来源与许可，不要默认它们与本文使用同一 License。

### 8.3 复现声明

- **硬件**：Acer Shadow SH18-71，NVIDIA RTX 5080 Laptop 16 GB（约 150 W），192 GB DDR5-4000（4×48 GB Micron），Intel Core Ultra 9 275HX（24 核，AVX-2）。换一台内存明显更小、或显存 / CPU 带宽更弱的机器，数值不会原样复现，但第 3 节的配平原则仍然适用。
- **软件**：Basalt 0.5.6（`1e205ae87c`），Windows x64，DSH + `dsh-knowledge-boost`。
- **现役数据**：2026-12-03 23:49:37 至 2026-12-04 00:05:16（Asia/Shanghai，UTC+8），对当时已在线的 `basalt-iq3s` 原位实测，未重启、未改配置。标题中的 **208.9 / 256.3 tok/s** 与 **95/96 = 99.0%** 均来自这次跑分。
- **横评数据**：2026-12-03 上午，三款量化在相同 `e9-p10` 引擎参数下的对照；DQ6 未跑短文本 / 代码 / 14.6K 速度套件。受控横评里 IQ3_S 全栈曾到 96/96，与现役 95/96 的差异已在第 4.1 节说明。
- **未声明的因素**：桌面后台负载、显驱动态、引擎是否已经预热、控制向量是否启用，都会引入小幅抖动。本文报告的是单次完整实测，不是多次平均。欢迎补充不同硬件上的复跑结果。

---

## 9. 商业合作与本地大模型定制部署 / Technical Consulting & Local LLM Deployment

本文证明：在消费级 16 GB 显存笔记本上，只要把内存层次、专家驻留与校验门控当成系统问题来做，125B 级 MoE 可以同时达到可交互的吞吐和可验证的准确度。若你希望把同样的方法落到自己的机器、机房或业务里，作者提供以下定制与咨询服务：

- **本地超大模型部署与极致提速**：面向消费级显卡、笔记本与工作站，完成 MoE / 量化 / 混合内存（显存 + 大容量主机内存）的驻留式部署，按机器配平路由、缓存与预填充参数，把「能跑」做成稳定的高吞吐服务。
- **Basalt 与 Agent 工具链定制**：接入本地 OpenAI 兼容接口、对话前端、工具调用与自动压缩策略，避开注册竞态、SSE 断流和上下文过压等工程陷阱。
- **私有知识库（零显存 SQLite + CRAG）**：在不占用 GPU 显存的前提下，为企业或个人构建可沉淀、带出处与 TTL 的本地知识复利库，并与现有 Agent 工作流对接。
- **私有化 AI 算力方案落地**：从单机笔记本到工作站的端到端方案设计、验收跑分与运维交接，数据默认留在客户本地。

**联系方式 / Contact**

| 渠道 | 账号 | 说明 |
|---|---|---|
| 邮箱（Email） | `330814121@qq.com` | 来信请简要说明机器配置（GPU 显存、主机内存、目标模型）与需求 |
| 微信（WeChat） | `shuai16` | 添加时请备注「本地模型部署」或「开源合作」 |

欢迎就开源复现中的问题、私有化部署或合作意向来信、加微信。普通的配置咨询与深度定制都可以谈，先把约束（硬件、模型、时延与隐私要求）说清楚，会更好评估。

---

## 10. 参考文献

1. Yan et al., *Corrective Retrieval Augmented Generation (CRAG)*, arXiv:2401.15884，https://arxiv.org/abs/2401.15884
2. Gutiérrez et al., *HippoRAG 2: From RAG to Memory*, arXiv:2502.14802，https://arxiv.org/abs/2502.14802
3. Rasmussen et al., *Zep: A Temporal Knowledge Graph Architecture for Agent Memory*, arXiv:2501.13956，https://arxiv.org/abs/2501.13956
4. Chhikara et al., *Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory*, arXiv:2504.19413，https://arxiv.org/abs/2504.19413
5. *A-RAG: Scaling Agentic Retrieval-Augmented Generation*, arXiv:2602.03442，https://arxiv.org/abs/2602.03442
