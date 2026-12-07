---
title: "Continuous-Time Acoustic Modelling with Neural Controlled Differential Equations"
date: 2026-12
tags: [LNN, Neural-CDE, TTS, Duration-Modulation, Step-Size, Emotion-Tracking, Preprint]
---

# 研读报告：把时长从"重复几帧"变成"驱动状态演化" —— Neural CDE 在 TTS 上的第一份实证，以及它给本仓的一条**反直觉**结论：**步长越小不一定越好**

> **本篇来自本仓覆盖度自检捞出的"连续时间机制层"覆盖盲区**（AGENTS.md 约束 7），**不在当日 digest 候选池**。`2609.11725` 在本仓 200 篇研读报告中**零命中**（**但曾作为候选被列入 11-25 / 12-04 的覆盖度自检 backlog 清单**，即"知道存在、一直没读"）。
> 🔴 **本轮自查抓到的一个真 bug（值得记）**：首版覆盖度脚本把**全局索引里的任何 id 出现**都当作"已研读"，而**全局索引同时会列出"backlog 候选"** ⇒ `2609.11725` / `2611.30577` 被误判为"已覆盖"而从候选池消失。**正确判据是"存在独立研读报告文件"**，索引散文提及不算。修正后零覆盖论文数从 **102 → 117**。
> 🔴 **本篇对本仓的意义**：本仓 12-04 刚确立"**连续时间至少有三个互不等价的极**"（A · 动力学连续 / B · 注意力内连续 / C · 时间特征连续）。**本篇是 B 极（注意力内连续 / CDE）的第一个真实落地证据，且给出一条本仓至今没有的轴 —— "求解步长 $h$ 是建模选择，不是数值参数"**。更关键的是它的**反直觉结果**：**步长减半（$h=0.5$）在客观指标上更好，但主观风格跟踪更差** ⇒ **"更高的连续时间分辨率"≠"更好的连续时间模型"**。
> 🔴 **边界（必须先说）**：本篇**与液态（LNN/LTC/CfC）零关系**，对照对象是 LSTM / StyleTTS2 / F5-TTS / Matcha-TTS，**零液态基线** ⇒ **只能当方法论用，不得作"液态更优"的证据**。

## 1. 元数据

- **论文标题**：Continuous-Time Acoustic Modelling with Neural Controlled Differential Equations
- **作者**：Mattias Cross、Minghui Zhao、Anton Ragni（均属 Speech and Hearing Group, University of Sheffield）
- **机构**：University of Sheffield（UKRI AI Centre for Doctoral Training in Speech and Language Technologies 资助）
- **发表时间**：2026-09-10 (v1)（arXiv:2609.11725v1 [cs.SD]）
- **发表渠道**：arXiv 预印本（IEEE 会议/期刊格式排版），**未见同行评审标注**
- **代码**：**有** —— `https://github.com/Mattias421/CDE_StyleTTS.git`（正文脚注 1 给出，格式为 `Mattias421/CDE StyleTTS.git`）
- **本地 PDF**：[papers/2609.11725/2609.11725.pdf](../../papers/2609.11725/2609.11725.pdf) ｜ 文本 [papers/2609.11725/2609.11725.txt](../../papers/2609.11725/2609.11725.txt)（**7 页 / 42,274 字符**）
- **本仓已有相关研读**：[[docs/reports/Efficient_Neural_CDE_Attentive_Kernel_Smoothing_2602.02157_研读报告.md|Efficient Neural CDE（2602.02157）]]（**CDE 的高效化**）、[[docs/reports/Faithful_Embeddings_Irregular_Asynchronous_Log_NCDE_2605.30213_研读报告.md|Faithful Embeddings Log-NCDE（2605.30213）]]、[[docs/reports/Continuous_Time_Set_Transformer_WiFi_IMU_Localization_2611.13057_研读报告.md|连续时间 Set-Transformer（2611.13057）]]（**C 极**）
- **关联概念**：Neural CDE / Riemann–Stieltjes 积分 / 控制路径 / 步长 $h$ / 风格跟踪 / 校准 / CDE 层堆叠 / U-Net 参数化向量场

## 2. 核心问题

TTS（文本转语音）的核心难点之一是**对齐**：一个音素对应多个声学帧，且**所有音素的时长都不相等**（irregular）。主流 encoder–decoder 架构的处理方式是**长度调节（length regulation）**：把音素级隐状态按预测时长**重复**若干帧，再喂给解码器。

论文指出这条路的**隐含假设是错的**：

> 长度调节**只改变隐状态"出现在哪里、出现多少次"，不改变隐状态"本身的值"**。

后果是：两个数值相近的帧，可能来自**时长不同的音素**或**同一音素内的不同位置** ⇒ 解码器拿不到**依赖位置的时序演化信息**（局部语速、到音素边界的距离、话语内的时间推进）。

**本篇的核心问题**：能否用**连续时间机制**让时长**驱动状态值本身演化**，而不只是决定重复次数？

论文同时明确划清了一条**与"连续深度"（continuous-depth）的界线**（这点对本仓的口径很重要）：

> 本方法**不是** Grad-TTS / Matcha-TTS 那类"连续深度"模型 —— 后者把连续性放在**生成过程**（扩散/流的深度），而本方法建模的是**一条连续参数化的音素轨迹**，用它来**显式中介文本–时间对齐**。**两者不是一回事。**

## 3. 方法论与核心思路

### 3.1 核心改造：给音素表示加一条"时间通道"

设音素标签序列 $w\in\mathbb{Z}^L$，文本编码器给出 $H_{\text{txt}}=E_\theta(w)\in\mathbb{R}^{C\times L}$。关键一步是**把帧时间戳塞进控制序列**：

$$
X_i=\begin{bmatrix}H_{\text{txt},i}\\ t_i\end{bmatrix}\in\mathbb{R}^{C+1},\qquad i=1,\dots,L
$$

其中 $t=(t_1,\dots,t_L)$ 是由**累积音素时长**导出的帧时间戳。离散序列 $\{X_i\}$ 经插值（**本文用线性插值**）成为连续控制路径 $X$。

论文点出一个很实用的细节：**CDE 对"时间的变化"敏感，而非"绝对时间"** ⇒ 插值节点可以放在规则的计算间隔上，**时间信息通过时间通道的值本身保留**。这让"物理时间轴"与"求解网格"解耦。

### 3.2 隐藏状态 = CDE 的解

$$
Z_t=Z_0+\int_0^t F_\theta(Z_s)\,dX_s
$$

$F_\theta:\mathbb{R}^d\to\mathbb{R}^{d\times(C+1)}$ 是神经向量场，$Z_0$ 由**反向读取控制序列的 LSTM** 预测（$Z_0=\mathrm{LSTM}(X_L,\dots,X_0)$，把完整上下文压进初态）。

**🔴 一处必须点明的技术细节（论文自己写明）**：式 (3) 是 **Riemann–Stieltjes 积分**，**与黑盒 ODE 求解器不兼容**，必须改写成式 (4) 的形式：

$$
Z_t=Z_0+\int_0^t F_\theta(Z_s)\,\frac{dX}{ds}(s)\,ds
$$

即**向量场与控制导数 $dX/ds$ 的矩阵–向量乘积**。Euler 离散为 $Z_{i+1}=Z_i+F_\theta(Z_i)\,dX_i h$。

### 3.3 步长 $h$ = 建模选择（🔴 本篇最重要的概念）

- $h=1$ ⇒ **每个音素一次求解器求值**，控制导数 $dX_i h = X_{i+1}-X_i$。
- $h=0.5$ ⇒ **每个音素区间内插入一次中间求值**（时间分辨率更高，求解次数更多）。
- 由于时间信息已在控制路径里，**$F_\theta$ 能对不规则的时间变化作出响应，即使求值本身是规则的**。

⇒ **步长不是数值精度参数，而是"在音素轨迹上采样多密"的建模决策**。论文明确说这是"本工作首次把 CDE 引入 TTS"，并把它当作一个**自由度**而非实现细节。

### 3.4 CDE 层的高效堆叠（无需显式中间轨迹）

两层 CDE（第一层的隐路径 $Z_t$ 驱动第二层）由链式法则直接合并为**单次增广求解**：

$$
dU_t=G_\phi(U_t)\,dZ_t,\quad dZ_t=F_\theta(Z_t)\,dX_t
\quad\Longrightarrow\quad
dU_t=G_\phi(U_t)F_\theta(Z_t)\,dX_t
$$

$$
dV_t=H_{\theta,\phi}(V_t)\,dX_t,\qquad
V_t=\begin{bmatrix}U_t\\ Z_t\end{bmatrix},\qquad
H_{\theta,\phi}(V_t)=\begin{bmatrix}G_\phi(U_t)F_\theta(Z_t)\\ F_\theta(Z_t)\end{bmatrix}
$$

**这避免了**：单独的第一层求解器 + 中间状态 $Z$ 的插值 + 第二个求解器。**实际限制**：堆叠层**必须共享同一求解器与积分网格**；需要不同求解器/容差/输出分辨率时仍须两阶段插值。

### 3.5 工程实现（本仓关心的部分）

- **向量场参数化不用 MLP**：因为控制通道 $C=512$、隐维 $d=128$ 时，末层线性层要产出 65,536 维（$128\times512$）⇒ **改用 1 次下采样的 U-Net**（256 middle / 512 upsampling），沿**隐维 $d$ 方向**跨步产生 CDE 所需的矩阵。
- **求解器**：**固定步长 4 阶 Runge–Kutta**。
- **与预训练模型融合**：门控残差 $H_{\text{cde}}=H_{\text{txt}}+\gamma Z$（$\gamma$ 可训练）⇒ 在 finetuning 期间平滑地把 CDE 模块接进 StyleTTS 2。
- **时序分辨率与内存**：CDE 用**伴随状态法**反传，内存复杂度 $O\!\left(\frac{1}{h}L+d(C+1)\right)$。
- **归一化**：时间通道按该话语**总音素时长归一化**（控方差）。

## 4. 核心公式提取

### 4.1 控制路径与增广表示

$$
H_{\text{aco}}=H_{\text{txt}}A\in\mathbb{R}^{C\times T},\qquad A\in\{0,1\}^{L\times T}
$$

$$
X_i=\begin{bmatrix}H_{\text{txt},i}\\ t_i\end{bmatrix},\qquad Z_t=Z_0+\int_0^tF_\theta(Z_s)\,dX_s
$$

### 4.2 求解器友好的等价改写与离散

$$
Z_t=Z_0+\int_0^tF_\theta(Z_s)\tfrac{dX}{ds}(s)\,ds,
\qquad
Z_{i+1}=Z_i+F_\theta(Z_i)\,dX_i\,h
$$

### 4.3 堆叠 CDE 的增广向量场

$$
H_{\theta,\phi}(V_t)=\begin{bmatrix}G_\phi(U_t)F_\theta(Z_t)\\F_\theta(Z_t)\end{bmatrix},
\qquad dV_t=H_{\theta,\phi}(V_t)\,dX_t
$$

### 4.4 风格跟踪与校准的度量（🔴 本仓必须记住的一对区分）

论文把"好"拆成两个正交量（用 valence–arousal 模型构造主观评测）：

- **风格跟踪（tracking）**：与参考音频**情绪强度评分的 Spearman 秩相关** ⇒ 越高越好（**秩一致**）。
- **校准（calibration）**：系统强度评分与参考的**平均绝对误差 MAE** ⇒ 越低越好（**绝对对齐**）。
- ⚠️ **论文明确警告**：*"maximising emotion intensity does not indicate a better model"* ⇒ **"情绪更强烈"不是更好的模型**（可控合成要的是**忠实于参考风格**）。

## 5. 关键成果与贡献

### 5.1 客观指标（LJSpeech，作为已训练模型的桥接模块；Table I）

| System | ODE Steps | MCD ↓ | log F0 RMSE ↓ |
|---|---|---|---|
| Matcha-TTS | 10 | 5.36 ± 0.52 | 0.30 ± 0.08 |
| +CDE | 10 | 5.35 ± 0.49 | 0.30 ± 0.08 |
| Matcha-TTS | 5 | 5.30 ± 0.52 | 0.30 ± 0.07 |
| +CDE | 5 | 5.29 ± 0.48 | 0.29 ± 0.08 |

⇒ **"CDE 不破坏 encoder–decoder 映射"**，但**客观上基本打平**（差异在 ±0.01–0.02 量级，远小于 ±0.5 的种子标准差）。**论文自己的表述是"comparable objective scores"（相当），不是"更好"**。

### 5.2 客观指标（ESD 情感语音，不同步长与堆叠层数；Table II）

短上下文（175 帧）：

| System | MCD ↓ | log-F0 RMSE ↓ |
|---|---|---|
| Baseline | 5.30 ± 0.99 | 0.40 ± 0.13 |
| LSTM baseline | 5.28 ± 0.98 | 0.41 ± 0.15 |
| h=0.50, 1 layer | **5.20 ± 0.95** | 0.40 ± 0.13 |
| h=0.50, 2 layers | 5.22 ± 1.01 | 0.40 ± 0.14 |
| **h=1.00, 1 layer** | **5.17 ± 0.97** | 0.42 ± 0.14 |
| h=1.00, 2 layers | 5.35 ± 0.96 | 0.42 ± 0.14 |
| h=1.00, 4 layers | 5.50 ± 1.03 | 0.41 ± 0.15 |

长上下文（800 帧）：

| System | MCD ↓ | log-F0 RMSE ↓ |
|---|---|---|
| Baseline | 5.18 ± 0.93 | 0.40 ± 0.13 |
| F5 baseline | 6.24 ± 1.46 | 0.47 ± 0.18 |
| LibriTTS baseline | 5.57 ± 0.89 | 0.41 ± 0.16 |
| **h=1.00, 1 layer** | **5.04 ± 0.94** | 0.41 ± 0.14 |
| h=0.50, 2 layers | 5.15 ± 0.97 | 0.40 ± 0.13 |

**🔴 三条读数**：
1. **CDE 与 LSTM baseline 客观上基本打平**（MCD 5.17 vs 5.28，log-F0 反而 LSTM 更好 0.41 vs 0.42）⇒ 论文自己说"**CDE 并非离散循环基线的直接替代品**"。
2. **层数越多越差**（$h=1$ 时 1 层 5.17 → 2 层 5.35 → 4 层 5.50）⇒ **堆叠 CDE 不是单调改进**。
3. **F5 baseline 长上下文显著更差**（6.24 ± 1.46 vs 5.04–5.18）⇒ F5 在该数据上节奏不准。

### 5.3 主观指标（Table III：MUSHRA 式风格跟踪 / 校准；每样本平均 10 位听者）

与参考情绪强度的 Spearman 秩相关（越高越好）：

| System | Neu. | Ang. | Hap. | Sad | Sur. | **Macro** |
|---|---|---|---|---|---|---|
| style reference | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| ground truth | 0.29 | −0.15 | 0.33 | 0.29 | 0.14 | 0.18 |
| F5 | 0.66 | 0.16 | 0.26 | 0.15 | −0.02 | 0.26 |
| LibriTTS | 0.05 | 0.12 | 0.05 | 0.48 | 0.16 | 0.18 |
| ESD finetune | 0.35 | −0.20 | 0.15 | −0.30 | 0.39 | 0.08 |
| **h=1.0, 1 layer** | 0.13 | 0.64 | 0.77 | 0.70 | 0.19 | **0.53** |
| h=1.0, 2 layers | −0.16 | −0.07 | 0.62 | 0.30 | 0.83 | 0.38 |
| h=0.5, 1 layer | 0.15 | 0.14 | 0.25 | 0.55 | 0.35 | 0.30 |
| h=0.5, 2 layers | 0.64 | 0.20 | 0.64 | 0.18 | 0.40 | 0.43 |

MAE（相对参考，越低越好）：$h{=}1{,}1$ 层 **0.341**（最好），$h{=}0.5{,}2$ 层 0.376，ESD finetune 0.373，F5 0.451，ground truth 0.347。

**🔴 本篇最重要的结果（也是最反直觉的）**：
- **$h=1.0$、1 层的宏观相关 0.53 最高**（ESD finetune 仅 0.08）⇒ **每个音素一次求值**（**最低**的时间分辨率）赢了。
- **$h=0.5$（更高分辨率）的宏观相关只有 0.30 / 0.43** ⇒ **时间分辨率更高反而风格跟踪更差**。论文的解释：*"This setting offers a less correlated yet more accurate emotion intensity"*（更低相关但更准的强度）⇒ **$h$ 改变的是"风格跟踪 vs 绝对校准"的权衡**。
- **层数与步长的效应是非单调的**（论文原话：*"the dynamics of adjusting time step and stacking layers is non-monotonic"*）—— 这说明 $h$ 与层数**不能独立扫**，必须联合扫。
- **所有系统都相对参考"欠表达"情绪**（MOS-EI 普遍低于参考 3.53）。

### 5.4 主观指标（Table IV：CMOS-EQ，$h=1$、1 层；+3/−3）

| Baseline | Neutral | Angry | Happy | Sad | Surprise | Overall |
|---|---|---|---|---|---|---|
| ESD finetune | +0.03 | +0.37 | +0.11 | +0.37 | −0.28 | +0.12 |
| Ground truth | −0.50 | −0.90 | −1.34 | −0.93 | −2.01 | −1.14 |

⇒ **按样本平均：两系统无统计显著差异**（Wilcoxon 符号秩检验）；**按听者平均：显著偏好 CDE**（$p<0.05$）⇒ 论文措辞是"**一致但温和的偏好**"。**相对 ground truth 显著更差（−1.14）⇒ 仍有明显差距**。

### 5.5 主观指标（Table V：人类情绪分类准确率）

| System | Neu. | Ang. | Hap. | Sad | Sur. | Macro |
|---|---|---|---|---|---|---|
| style reference | 0.602 | 0.639 | 0.620 | 0.662 | 0.858 | 0.676 |
| ground truth | 0.636 | 0.780 | 0.591 | 0.796 | 0.653 | 0.691 |
| LibriTTS | 0.606 | 0.437 | 0.238 | 0.398 | 0.087 | 0.353 |
| ESD finetune | 0.537 | 0.399 | 0.304 | 0.479 | 0.209 | 0.386 |
| h=1.0, 1 layer | 0.478 | 0.492 | 0.245 | 0.469 | 0.175 | 0.372 |
| h=0.5, 2 layers | 0.422 | 0.318 | 0.294 | 0.558 | 0.255 | 0.369 |

⇒ **CDE 的情绪分类准确率（0.372）与 ESD finetune（0.386）持平**，**远低于 ground truth（0.691）**。

### 5.6 论文自陈的贡献

1. **首次把 TTS 形式化为"神经声学向量场驱动的连续时间音素潜表示"**（作者称 *"To our knowledge, this work is the first to formulate TTS as a neural acoustic vector-field driven by a continuous-time phonetic latent representation"*）。
2. **暴露"时间分辨率是建模选择"**（音素边界 vs 中间点）。
3. **实证**：CDE 在情感 TTS 上改善参考风格跟踪（macro 0.53 vs 0.08），同时维持相当的情绪表达质量。

## 6. 局限性与未来展望

### 6.1 论文自陈的局限

- **LJSpeech 上收益很小**（论文结论原话：*"CDEs provide a small benefit on neutral audiobook-style speech"*）⇒ **中性朗读语料上 CDE 几乎无用**。
- **对照不完整**：自回归模型**被明确留作未来工作**（*"Studies with autoregressive models are left as future work"*）。
- **插值方案只做了线性**（*"this work uses linear and leaves other schemes for future work"*）⇒ 论文自己指出 CDE 对控制路径的表示敏感。
- **堆叠层共享求解器与积分网格**（*"the stacked layers share the same numerical solver and integration grid"*）⇒ 不同容差/分辨率需求下仍须两阶段插值。
- **未回答的问题（作者原话）**：*"whether a CDE operating one frame per step rather than one phone per step provides a richer temporal progression at the cost of more ODE solver steps"* ⇒ **帧级步长未测**。
- **未来工作**：替代插值方案、求解器选择、帧级控制路径、跨更多说话人/风格/数据的更大规模评测。

### 6.2 本仓独立指出的证据缺口（必须带）

- 🔴 **客观指标差异远小于种子标准差**：Table I 的 MCD 差异是 5.35 vs 5.36（差 0.01），而 ± 是 0.49–0.52 ⇒ **差异完全落在单种子方差内**。论文用"comparable / small numerical differences in favour of the CDE conditions"表述是诚实的，但**索引引用时不得写成"CDE 在客观指标上更好"**。
- 🔴 **主观评测的样本量与混淆**：每样本平均 10 位听者、25 位参与者、测试集缩到 50 样本（每情绪、每说话人等分）⇒ **统计功效有限**。论文自己也提到 Table IV 的**两种平均方式给出相反结论**（按样本不显著、按听者显著）⇒ **这是"聚合方式决定结论"的典型**，引用时必须同时给出两种口径。
- 🔴 **无显著性检验标记**（除 CMOS 的 Wilcoxon 外）：Table III 的 Spearman 相关虽标注了 $p<0.05$ 的加粗项，但**没有给出多重比较校正**（5 个情绪 × 8 个系统 × 多个配置），**加粗的显著性未校正 ⇒ 存在假阳性风险**。
- 🔴 **关键消融缺失**：论文把"每音素一次求值"（$h=1$）与"每帧一次求值"（帧级）**明确留作未答问题**，但**这恰恰是本篇最核心的主张（时间分辨率是建模选择）的直接检验**。⇒ **本篇的主张被自己的实验设计限制在未验证状态**。
- 🔴 **"duration-aware" 的因果链未闭合**：论文声称 CDE 让时长**影响状态值**（而不仅影响重复次数），但**没有做"把时间通道 $t_i$ 置零 / 打乱"的消融** ⇒ **无法排除"CDE 的收益其实来自时间通道这个额外输入维度，而非连续时间机制本身"**。**这与本仓 12-04 刚确立的"$\Delta t$ 显式编码轴"完全同型**（见 §7.3）。
- 🔴 **与液态零关系**：CDE 属于 12-04 分类里的 **B 极（注意力内连续 / CDE）**；本仓的 CfC 属 **A 极（动力学连续）**，**两者不是同一族**。**零液态基线 ⇒ 不得用作液态证据。**
- ⚠️ **主观评测平台为 MTurk 众包**；论文未报告听者筛选/训练细节。

## 7. 对本仓的意义

### 7.1 🔴 12-04 "连续时间三极"框架的第一次真实落地检验 —— 且它推翻了"分辨率越高越好"的默认直觉

12-04 由 2611.13057（连续时间 Set-Transformer）确立的分类：

| 极 | 定义 | 代表 | 本篇归属 |
|---|---|---|---|
| **A · 动力学连续** | 状态转移方程 + 时间常数 $\tau$ + ODE/闭式 | LTC / CfC | ❌ 非本篇 |
| **B · 注意力内连续** | 注意力/条件权重由 ODE 驱动，**每 token 都要解 ODE** | ContiFormer / **NCDE** | ✅ **本篇** |
| **C · 时间特征连续** | $\Delta t$ 编码成向量喂 token，**无状态、无求解器、无 $\tau$** | 2611.13057 | ❌ 非本篇 |

**本篇是 B 极迄今最完整的一份真实任务实证**（TTS + 情感风格控制 + 公开代码 + 客观 + 主观三重评测）。它给 12-04 的三极框架补上了**第一份 B 极的证据**，而 12-04 只举证过 C 极。

**🔴 本篇最有价值的输出不是"CDE 更好"，而是这条反直觉结论**：

> **时间分辨率 $h$ 提高 ⇒ 客观指标（校准精度）略好，但主观风格跟踪（秩相关）变差；且 $h$ 与堆叠层数的效应非单调。**
> ⇒ **"更细的连续时间采样"不是单调收益，"连续时间"不是越多越好。**

### 7.2 对本仓 CfC 的一句直接警告（🔴）

本仓 CfC 是**闭式一步更新**——**没有求解器、因此也没有"步长 $h$"这个自由度**。本篇的全部结论都建立在"可以调 $h$"之上 ⇒

> **本仓 CfC 天然处在"固定 $h=1$"的位置。** 本篇显示 $h=1$ 在风格跟踪上**最好**、$h=0.5$ 更差 ⇒ **对本仓是一次间接的好消息**（闭式一步更新不是"分辨率最差"的选项），**但同时说明 CfC 少了一个本可利用的建模自由度**（无法在"音素粒度"与"帧粒度"之间选择）。

⇒ 这给本仓一条**新的变体轴**：**在闭式 CfC 上人为引入"多步展开 + 子步采样"**（把一步闭式更新细分成 $m$ 个子步），模拟 $h=1/m$ 的自由度，**并检验"子步数"对不同指标的影响是否也非单调**。本仓至今**所有 CfC 变体都是单步闭式**。

### 7.3 三条新消融轴（与 12-04 的轴合并后，本仓轴表已积累 10 条）

① **"时间通道消融"轴**（🔴 承接 12-04 的"$\Delta t$ 显式编码轴"，本篇把它升级为**双对照**）：对比 (a) 只用 $\Delta t$ 乘 decay（**本仓现状**）、(b) 额外拼接 $\phi(\Delta t)$ 编码、(c) **打乱 $\Delta t$**、(d) **置零 $\Delta t$**。本篇缺 (c)(d)，本仓补上 ⇒ **这是本仓可以做出、本篇不能的贡献**。
② **"子步数 / 分辨率"轴**（本篇直接启发）：在闭式 CfC 上做 $m\in\{1,2,4,8\}$ 的子步展开，**报两个指标**（如"秩相关"式的能力指标 + "MAE"式的校准指标），**验证非单调性是否在闭式路线复现**。🔴 **关键纪律**：**必须同时报"跟踪"与"校准"两个正交量**，否则会像本篇一样把二者混成一句"CDE 更好"。
③ **"堆叠深度"轴**（本篇实测 $h{=}1$ 时 1 层 > 2 层 > 4 层）：本仓所有变体**都是单层**（`cfc.py` / `variants.py` 无多层 CfC 堆叠）⇒ 若要堆叠，需先回答本篇给出的约束：**堆叠层共享求解器与积分网格**。

### 7.4 两条新变体候选

- **`MultiStepCfCCell`**（闭式 CfC 的子步展开版）：把一步闭式更新细分为 $m$ 个子步，**可控地引入"时间分辨率"自由度**，检验 §7.3② 的非单调性。
- **`TimeChannelCfCCell`**：把 $\Delta t$ 的显式编码（而非仅乘 decay）接入输入侧 ⇒ 承接 12-04 的 `DeltaTEmbeddingCfCCell` 候选，**本篇提供了独立第三方证据**（其"时间通道"设计在真实任务上确实带来了可测的跟踪提升）。

### 7.5 一条必须写进索引的纪律

> **"连续时间"家族内部不可互相代替引用**。本篇（B 极 / CDE）与本仓 CfC（A 极 / 闭式动力学）在**求解器、内存复杂度、步长自由度**上根本不同；且本篇**零液态基线**。⇒ **本篇只能作为"连续时间机制层的方法论证据"与"$\Delta t$ 显式编码轴的第三方佐证"，不得写入"液态优势"的证据链。**

## 8. 复现建议

- **代码公开**：`https://github.com/Mattias421/CDE_StyleTTS.git`（本仓首次遇到**带 URL 的可复现 CDE 工作**）。
- **可复现门槛**：需要 LJSpeech + ESD（英文子集 10 h / 10 说话人 / 5 情绪）、Matcha-TTS / StyleTTS 2 预训练权重、MTurk 主观评测（**主观部分本仓无法复现**）。
- **本仓可做的低成本近似复现**：在现有 CfC bench 上实现 §7.3② 的子步扫描 + §7.3① 的 $\Delta t$ 消融（c）（d）⇒ **这两条本篇自己没做，是本仓可贡献的实验**。
- **成本提醒**：本篇 CDE 用伴随法反传，内存 $O(\frac{1}{h}L+d(C+1))$ ⇒ **$h$ 减半则内存近似翻倍**；本仓闭式 CfC 无此问题，但若实现多步展开需注意同样的线性放大。

---

**相关研读**：[[docs/reports/Efficient_Neural_CDE_Attentive_Kernel_Smoothing_2602.02157_研读报告.md|Efficient Neural CDE（2602.02157）]] ｜ [[docs/reports/Continuous_Time_Set_Transformer_WiFi_IMU_Localization_2611.13057_研读报告.md|连续时间 Set-Transformer（2611.13057，C 极）]] ｜ [[docs/reports/SSM_Gating_Memorization_vs_InContext_Learning_2609.16540_研读报告.md|SSM 门控（2609.16540）]]
