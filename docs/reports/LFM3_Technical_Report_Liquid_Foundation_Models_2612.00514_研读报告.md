---
title: "LFM3 Technical Report: Liquid Foundation Models, 3rd Generation"
date: 2026-12
tags: [LNN, NR-05, Foundation-Model, Hardware-in-the-Loop, Gated-Short-Conv, Mamba, Negative-Result-Evidence, Preprint]
---

# 研读报告：LFM3 —— 连续时间液态算子**连续两代缺席**的第三方一手证据（"Liquid" 是公司名，不是架构）

> **本篇是当日 digest 候选池中最新的一篇强关键词论文**（`2612.00514`，2026-11-30 提交，距今 3 天），但它**不在 selector top-3**（selector 把它排在候选外，top-3 被 `2611.33919` DiCALM / `2611.23615` LFM2-VL 权重修复 / `2612.01265` 占满）—— **本仓零覆盖**（`2612.00514` 在 195 篇报告中零命中；"LFM3" 关键词同样零命中）。
> 🔴 **本篇对本仓的意义不在"液态又一次赢了"，恰恰相反 —— 它是"液态又一次没进最终架构"的第三份一手证据**，且是**液态路线最有分量的对手方（LiquidAI 自己）**给出的。
> 🔴 **本篇必须同时承担两条完全相反的用途，缺一不可**：(a) 它**正面否证**"LFM2.5 是纯液态模型"（NR-05）——**LFM3 的 24 层里零层是 ODE/LTC/CfC**，比 LFM2 的证据更强（多一代、更大规模、更完整的技术报告）；(b) 它**不能**被引为"LNN 无用"或"液态在所有形态下都无效"——本篇**根本没测液态算子**，它只是**没选**它。

## 1. 元数据

- **论文标题**：LFM3 Technical Report
- **作者**：Liquid AI Team（署名 "Liquid AI (2026)"，含 Mayank Agarwal / Ramin Hasani / Maxime Labonne / Mathias Lechner 等 61 位；通讯 mathias@liquid.ai）
- **机构**：Liquid AI（剑桥 / 旧金山）
- **发表时间**：2026-11-30 (v1)（arXiv:2612.00514v1 [cs.LG, cs.AI]）
- **发表渠道**：**Technical Report**（自发布，非同行评审）⇒ **未评审**
- **代码/权重**：https://huggingface.co/collections/LiquidAI/lfm3 （**开源权重**；报告未给训练代码仓库）
- **本地 PDF**：[papers/2612.00514/2612.00514.pdf](../../papers/2612.00514/2612.00514.pdf) ｜ 文本 [papers/2612.00514/2612.00514.txt](../../papers/2612.00514/2612.00514.txt)（**88 页 / 279,934 字符**）
- **本仓已有相关研读**：[[docs/reports/LFM2_Technical_Report_2511.23404_研读报告.md|LFM2 Technical Report (2511.23404)]]（**NR-05 的一级 grounding**）、[[docs/reports/LiquidAI_LFM2.5_Encoder_Family_350M_研读报告.md|LiquidAI LFM2.5 Encoder Family (350M)]]
- **关联概念**：NR-05 / 硬件在环架构搜索 / gated short convolution / sliding-window attention / KV cache / 边缘部署 / 液态算子缺席

## 2. 核心问题

LFM2（2025-11-28）用自动化**硬件在环（hardware-in-the-loop）架构搜索**为"手机 / 笔记本上的小型语言模型"选出了"gated short convolution + 少量 GQA"的极简混合主干，并在 LiquidAI 自己的搜索空间里**显式实测并否决**了 CfC / Liquid-S4 / S4 / S5 / Mamba / Mamba2 / 线性注意力（这是本仓 NR-05 的一级 grounding）。

LFM3 要回答的是同一个问题的**下一代形态**，且难度显著提高：目标工作负载从"中短长度助手对话"迁移到**Agent**（需要在被工具输出、检索文档、多轮轨迹填满的长上下文里"每参数换更多能力 + 快速推理"），并且**多模态组件全部要上设备**（视觉编码器、音频编码器、语音输出通路）。

于是 LFM3 必须回答两个问题：

1. **在更难的负载和更广的硬件矩阵（14 种设备/后端组合，含 Qualcomm Hexagon NPU）下，主干算子的选择是否改变？**
2. **液态（连续时间 / ODE / LTC / CfC）算子有没有在这个更宽的搜索空间里重新获得胜出的机会？**

本篇对这两个问题给出的答案是**同一个**，而且是**本仓至今最强的一份一手证据**：

> **LFM3 的最终架构里，液态算子不仅没有胜出 —— 它连"被搜索空间列出"这一步都没有出现。**

这不是"LiquidAI 换了赛道"的软性说法，而是可以逐字节核对的：全文 88 页 / 279,934 字符中，`CfC` 出现 **0 次**、`LTC` 出现 **0 次**、`closed-form` **0 次**、`continuous-time` / `continuous time` **0 次**、`neural ODE` / `ODE` **0 次**、`differential equation` **0 次**、`time-constant` **0 次**、`Liquid Neural` **0 次**。（全文 "continuous" 仅 7 次，**全部**是"连续动作维度 / 连续控制"之类的控制学用法，与连续时间动力学无关；唯一一次 `state-space` 出现在 Related Work 里讨论 **Samba** 时。）

## 3. 方法论与核心思路

### 3.1 硬件在环搜索（§2）

流程（LFM3 扩展自 LFM2）：

1. **编译**：每个候选架构先编译到实际部署用的运行时（llama.cpp 等）。
2. **预算筛除**：测速度与峰值内存，**超预算的候选直接淘汰**。
3. **代理规模训练**：剩余候选在 proxy scale 上训练，在下游任务上评测。
4. **三角权衡**：在 *质量 × 速度 × 内存* 三元权衡上比较，本轮最优者进入下一轮，逐轮迭代。

**硬件覆盖（LFM3 相对 LFM2 的关键扩展）**：14 种设备/后端组合 = 两部手机（Samsung Galaxy S26 Ultra、OnePlus 15）、Raspberry Pi 5、两台笔记本（Apple M4 Max、AMD Ryzen AI）、Arm 与 x86 云 CPU、GPU、**Qualcomm Hexagon NPU**。报告明确指出：**在某个后端快但在另一个后端支持差的算子会被惩罚**。

**四个搜索目标与最终选型（Table 2）**：

| 搜索目标 | 使用者 | 选中的设计 |
|---|---|---|
| 语言主干（§3） | 全部模型 | 24 层：**13 层 gated short conv（k=7）** + 5 层 sliding-window GQA（W=256）+ 6 层 global GQA（partial RoPE）、head-wise 输出门、sandwich normalization |
| 视觉编码器（§4.1） | VL / Omni / d1 | 14 层：8 层 gated depthwise 2D conv（3×3）+ 6 层双向 GQA（2D RoPE）、帧对联合嵌入、**164M 参数** |
| 音频编码器（§4.2） | Audio / Omni / d1-Omni | stride-8 卷积降采样 + 17 层：10 层 gated short conv（k=3）+ 7 层因果注意力（2.56 s 窗口） |
| 语音输出（§4.3–4.4） | Audio / Omni | **LiquidCodec**：对称因果编解码器，各 8 层 LFM3 层（5 conv + 3 注意力）、**12 个 grouped-FSQ 码本 @ 12.5 Hz、74M 参数**；并行深度解码器 3 层双向，3 遍填满一帧的 12 个码 |

🔴 **报告自己写的搜索空间描述里没有液态算子**。§3 只说："我们在比较的**次二次序列算子**中，SWA 给出了质量与速度的最佳权衡（Fichtl et al., 2026）"。**这是与 LFM2 报告最重要的口径差别 —— 见 §6.2。**

### 3.2 Tri-Hybrid 主干（§3.1）

24 层，每层 = 一个序列算子 + SwiGLU FFN。三种算子：

**Gated short convolution**（13 层，继承 LFM2 block，核长从 k=3 增到 k=7）：

$$
(B, C, \tilde h) = \mathrm{Linear}_{in}(h),\quad z = \mathrm{Conv}_k(B \odot \tilde h),\quad o = \mathrm{Linear}_{out}(C \odot z)
\tag{1}
$$

`Conv_k` 是因果深度卷积；解码时每层只缓存最近 $k-1 = 6$ 个输入。

**注意力**（11 层）：统一 GQA，$H=16$ query 头 / $G=4$ KV 头 / 头维 $d_h=128$，QK-Norm，5 层 sliding-window（full RoPE，base 104）+ 6 层 global（partial RoPE）。**布局规则**：卷积占前两位，之后每隔一个占一位 ⇒ **任意两个注意力层不相邻**；注意力层在 global / sliding-window 之间交替。

**KV cache**（关键指标）：只有 6 个 global 层保留随上下文增长的 cache，16-bit 下 **12 KiB/token** ⇒ **128K token 上下文 = 1.6 GB**。对比 Qwen3.5-2B（18/24 层线性注意力）、Qwen3.5-4B、MiniCPM5-2B，均低 2.1–2.2 KiB/token。

**sandwich normalization**：每个算子与每个 FFN 的输入输出都归一化 ⇒ 每个残差更新的大小被限制。

### 3.3 多模态组件（§4）

- **Liquid 视觉编码器（164M）**：以 gated 2D 卷积替换大部分注意力层，与 Qwen3.5-2B 视觉编码器**精度相当、FLOPs 低 2.2×**；采用 Qwen2-VL 的"两帧拼一起做 patch"做法。
- **因果音频编码器**：让主干在用户说话时并行 prefill。
- **LiquidCodec（74M）**：**361× 编码 / 87× 解码实时**（单 CPU 线程），12 个 grouped-FSQ 码本 @ 12.5 Hz；在与 Mimi / NanoCodec / X-Codec 2 的受控 TTS 对比中，UTMOSv2 最高（全部 8 个测试集）。
- **并行深度解码器**：3 层双向，3 遍并行预测一帧的 12 个码（MaskGIT 式）。

### 3.4 与 LTC / CfC 的关系（本篇最关键的一节）

**没有关系 —— 而这正是要点。**

LiquidAI 的"液态"在 LFM3 里只剩下两个残留痕迹，且**都不是连续时间动力学**：

1. **公司名 / 产品线命名**："Liquid AI" / "Liquid Foundation Models" / "Liquid vision encoder" / "LiquidCodec" —— 这些是**品牌词**，与 LNN 机制无关。
2. **gated short convolution 块**（LFM2 block）：一个**离散**的因果深度卷积 + 门控，**没有 $\tau$、没有向量场、没有 ODE 积分**。它与 LTC/CfC 的共同点只是"用循环/卷积结构处理序列"这一层泛泛的相似性。

🔴 **引用纪律（本篇最重要的一条）**：
> **"Liquid" 在 LFM3 报告里是公司名与卷积块的继承名，不是连续时间动力学。**任何把 LFM3 的性能数字（LFM3-1.7B 文本 49.4 / Qwen3.5-9B 47.2 等）当作"液态模型能力"的引用都是**类别错误**。它恰恰是**液态算子在最前沿工程场景中缺席**的证据。

## 4. 核心公式提取

| 编号 | 公式 | 含义 |
|---|---|---|
| Eq. (1) | $(B,C,\tilde h)=\mathrm{Linear}_{in}(h),\ z=\mathrm{Conv}_k(B\odot\tilde h),\ o=\mathrm{Linear}_{out}(C\odot z)$ | LFM3 的**离散** gated short conv 算子 —— **本篇没有任何 ODE/$\tau$/向量场** |
| §3.1 | 三算子布局：13×Conv(k=7) + 5×SWA(W=256) + 6×Global-GQA(partial RoPE) | **液态算子缺席的结构性证据**：24 层零层是 ODE/LTC/CfC |
| §3.1 | KV cache $= 12\ \mathrm{KiB/token}$（16-bit，仅 6 个 global 层）⇒ 128K ctx $= 1.6$ GB | 边缘部署的核心指标；卷积层只缓存 $k-1=6$ 个输入 |
| §2 | 搜索目标：$\max(\text{quality}, \text{speed}, \text{memory})$ 三元权衡 + 14 种设备/后端 | 硬件在环搜索的判据（质量轴与延迟轴同时惩罚） |
| §15.1 | $\mathrm{AA\text{-}Omniscience}$：低准确率 + 高非幻觉率 ⇒ "不知道时倾向拒答" | 作者自陈的能力边界（1.7B 对知识密集任务的真实上限） |

## 5. 关键成果与贡献

### 5.1 主结果（报告原文数字）

| 项 | LFM3 | 对比 |
|---|---|---|
| 文本模型（LFM3-1.7B） | **49.4**（29 个分数平均，覆盖 agent / tool-use / coding / instruction-following / knowledge / long-context） | Qwen3.5-9B **47.2** |
| 视觉语言（LFM3-VL-2B） | **71.4**（62 个视觉基准平均） | Gemini 3.5 Flash Lite 70.0 / GPT-5.6 Luna 73.4 |
| 音频（LFM3-Audio-2B） | 18 语种；多语错误率 **6.03**（九语平均）；UTMOSv2 自然度 **3.83** | 在"评测覆盖全部九语"与"语音合成"两个维度上为最高 |
| 全模态（LFM3-Omni-2B） | Daily-Omni 音频-视觉基准 **+8.8** | Qwen2.5-Omni-7B（**参数更少**） |
| 视觉编码器 | 与 Qwen3.5-2B 视觉编码器精度相当 | **FLOPs 低 2.2×** |
| LiquidCodec | 编码 **361×** 实时 / 解码 **87×** 实时 | 单 CPU 线程 |
| 预训练 | 22T tokens；上下文扩展至 **256K** | — |
| 推理 | LFM3-1.7B 归一化后与 LFM2-1.2B 短提示同速，8K 上下文下约快 **25%** | 7 个 CPU / 端侧 GPU 目标（llama.cpp, Q4_0, batch=1） |

### 5.2 机制分析：搜索结果本身就是"液态被筛掉"的证据

**四个独立搜索目标（主干 / 视觉 / 音频 / 语音输出）全部收敛到同一个模式**：**大部分层用 gated short convolution，少量层用注意力**。报告原话：*"the searches for the backbone, the two encoders, and the codec arrived at the same pattern: gated short convolutions in most layers, with a smaller number of attention layers for longer-range context."*

这不是单个模型的一次选择，而是**四个硬件约束完全不同的搜索空间独立收敛到同一结论** —— 对"离散卷积 + 稀疏注意力"这一组合构成**收敛性证据**。

### 5.3 贡献清单

1. **液态算子在第三代 Liquid 模型中彻底缺席**（零 CfC / LTC / ODE / closed-form / continuous-time 提及）—— NR-05 的**加强版一级 grounding**。
2. **硬件在环搜索从主干扩展到全栈**（视觉 / 音频 / 语音输出），硬件覆盖从"1 手机 + 1 笔记本"扩到 **14 种设备/后端**（含 NPU）。
3. **KV cache 工程**：仅 6/24 层保留增长型 cache，128K 上下文 1.6 GB。
4. **多模态组件的边缘化设计**：164M 视觉编码器（2.2× 少 FLOPs）、74M LiquidCodec（87× 实时解码）。
5. **作者自陈的能力边界**（§15.1）：1.7B 在 GPQA Diamond / HLE（无工具）/ SWE-bench / Terminal-Bench / RULER@128K 上**落后于更大模型**；明确"**不推荐**用于 agentic coding 或复杂多步推理"。

## 6. 局限性与未来展望

### 6.1 作者自陈局限（§15.1，原文摘要）

- **容量**：1.7B 在知识密集评测（GPQA Diamond、HLE 无工具）、agentic coding（SWE-bench、Terminal-Bench）、RULER@128K 上落后于更大模型。建议知识密集任务用检索/搜索，**不推荐**用于 agentic coding 或复杂多步推理。
- **多模态范围**：LFM3-VL-2B 不推荐用于 coding / 复杂推理；最大差距在长视频理解与多模态 agentic 工具使用。LFM3-Audio-2B 的交错语音对话与实时转写**仅英语**。LiquidCodec 在 PESQ 与字符错误率上**不如 NanoCodec**。LFM3-Omni-2B **回答前不推理**，32K 上下文限制带声视频长度。d1-2B 在状态长度超约 64K token 后可靠性下降。

### 6.2 隐含局限（本仓视角，🔴 关键）

🔴 **LFM3 ≠ LFM2 的证据形态，两者不可混用**：

| | LFM2 (2511.23404) | LFM3 (2612.00514) |
|---|---|---|
| 液态算子是否进入搜索空间 | **明确列出** CfC / Liquid-S4 / S4 / S5 / Mamba / Mamba2 / 线性注意力 | **完全未提及** |
| 结论强度 | **"实测并否决"**（正面比较，输在质量轴） | **"未列入 / 未提及"**（缺席，**不是**比较结论） |
| 可支持的 claim | "液态算子在边缘预算下被实测否决" | "第三代架构零液态层" |

⇒ **必须写成两句话，不能合成一句**：
1. ✅ 可写：**"LFM3 的 24 层里零层是 ODE/LTC/CfC"**（可逐字节核对）。
2. ✅ 可写：**"LFM2 的硬件在环搜索里显式实测并否决了液态算子"**（有 LFM2 报告原文引用）。
3. ❌ **不可写**：**"LFM3 也测了液态算子并否决了"** —— **本篇没有这个实验**。把 LFM2 的结论外推到 LFM3 属于**无证据外推**。

🔴 **NR-05 的引用纪律需随之扩展**：NR-05 原文说的是"LFM2.5 是纯液态模型 → 事实错误"。本篇把这条**从"LFM2.5 零液态层"升级到"整个 LFM3 家族零液态层"**，但**判定的基础（"显式实测否决"）仍只有 LFM2 一份**。⇒ 本篇只能作**佐证**，不能替换 NR-05 的一级 grounding。

🔴 **本篇不能被引为任何"LNN 无用"的证据**：LFM3 的主对照是"次二次序列算子之间的比较"，液态算子**不在候选集内**；一个从未被测试的方案，无法支持"被测试并落败"的命题。

🔴 **性能数字的口径**：全部是**自发布技术报告**、无同行评审、无第三方复现；"49.4 vs 47.2"这类比较**未说明评测 harness 版本与是否同源**；⚠️ 报告里的对比模型（Qwen3.5、Gemini 3.5 Flash Lite、GPT-5.6 Luna、Qwen2.5-Omni-7B）含**多个未在本仓任何研读中出现过的型号** ⇒ 本仓**无法独立核对**这些基线的真实性与版本。

🔴 **"Liquid vision encoder" 的命名有歧义风险**：它叫 "Liquid"，但内部是 **gated 2D 卷积 + 双向注意力**（14 层）—— 与液态动力学**无关**。本仓索引中若按 "Liquid" 关键词机械匹配，会把它误当成液态模型 ⇒ **必须按机制而非命名归类**。

### 6.3 未来方向（报告给出的）

- 更大的容量与更强的 agentic coding / 知识任务（作者承认当前不推荐）→ 需检索/搜索外挂。
- 长视频理解、多模态 agentic 工具使用、跨语言语音（当前仅英语）。
- d1（typed-answer）模型在 64K token 以上状态的可靠性。

## 7. 对本仓的意义

**（一）NR-05 的 grounding 升级（本篇的直接价值）。** 本仓 `analysis/negative_results/README.md` 的 NR-05 目前以 `docs/reports/LFM2_Technical_Report_2511.23404_研读报告.md` 为唯一 grounding。本篇提供了**第二份、且是更近一代的**上游一手证据。两份并置后，NR-05 的表述可以从"LFM2.5 是 Liquid + X 混合"进一步收紧为：**"LiquidAI 自己的产品线连续两代（LFM2.5 → LFM3）在主干层面零液态层"**。建议在 NR-05 条目里**追加 LFM3 的 grounding 路径**（不改判词、不动 §0），并保留"LFM2 报告明确列出液态算子被实测否决；LFM3 报告未列出液态算子"这一区分。

**（二）一条新的消融轴 —— "液态算子缺席检查"（成本极低，本仓至今零测量）。** 本仓 `analysis/coverage_check/` 只统计"本仓研读了什么"，从没有统计"**别人在同类任务上选了什么**"。建议加一个轻量脚本，对每篇"液态路线 vs 离散路线"的对比论文，抽取一个结构化字段：

```
opponent_family: {conv | ssm | attention | rnn | liquid}   # 对照组到底是什么
liquid_measured: true | false | absent                       # 液态是否真的进了对照
liquid_outcome: win | tie | lose | n_a
```

本篇就是这条轴的**第一个强反例**：`opponent_family = {conv, attention}`，`liquid_measured = absent`。⇒ **本仓过去多轮"液态 vs X"的结论，实际上"液态"往往没有真被测过，只是 X 换了名字。**

**（三）一条新的引用/归档纪律（🔴 命名 vs 机制）。** 本仓索引按论文标题关键词归类，而本篇标题含 "Liquid"、报告里组件名含 "Liquid vision encoder" / "LiquidCodec" ⇒ **机械匹配会把它归档成液态模型**。建议在归档规则里加一条**机制优先于命名**的硬规则，并在本仓索引的 "Liquid" 系列条目上补一条机制标注。

**（四）对本仓实验路线的直接影响 —— 负向但有边界。** LFM3 是一份来自最强实践者的**"离散卷积 + 稀疏注意力在边缘设备上足够好"**的工程证据。它**不构成对液态路线的否证**（液态没被测），但它**抬高了液态路线必须跨过的门槛**：任何液态变体若要在边缘场景竞争，需要在**同一硬件矩阵（手机 CPU / NPU / 云 CPU）**上给出**质量轴**的胜负，而不只是**延迟轴**或**参数量轴**的胜负。⇒ 本仓现有的"液态 vs GRU/LSTM" bench（本仓多数变体对比）**恰好只测了延迟轴** ⇒ 这条纪律对 bench 设计是直接的。

**Verdict**：
- **"LFM3 主干零液态层 / 液态算子未进入搜索空间" → TARGET-NEGATIVE（对"液态在边缘大模型主干中会被选中"这一命题）** —— 这是本篇最硬、最可核对的结论。
- **"LFM3 证明液态无用" → TARGET-NEGATIVE-WITH-NUANCE —— 但本篇不支持这条**（液态未被测），**引用即造假**。
- **"LFM3 的性能数字证明液态架构能力不足" → 类别错误，不成立**（LFM3 是离散架构，其数字与液态无关）。
- **对本仓液态路线 → 适用为"门槛升级"而非"路线否证"**：本篇要求本仓的液态变体必须在**质量轴 + 真实设备矩阵**上竞争，不能只报延迟。
