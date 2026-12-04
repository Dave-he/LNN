---
title: "Continuous-Time Set-Transformers for Asynchronous WiFi-IMU Indoor Localization"
date: 2026-12
tags: [LNN, Continuous-Time, Set-Transformer, Asynchronous-Sensors, Missing-Stale-Observations, Delta-t-Encoding, Indoor-Localization, Preprint]
---

# 研读报告：连续时间 Set-Transformer —— **不重采样、不解 ODE、也不建模 ODE**，却拿到了跨会话鲁棒性（本仓"连续时间必须建模动力学"这条前提的第一个反例）

> **本篇来自本仓覆盖度自检捞出的"机制层"覆盖盲区**（AGENTS.md 约束 7），**不在当日 digest 候选池**。`2611.13057` 在本仓 197 篇研读报告中**零命中**。
> 🔴 **本篇对本仓的意义**：本仓至今所有"连续时间"叙事都默认"连续时间 = 要建模动力学 = 要 ODE 求解器 / 要闭式解 / 要时间常数"。本篇给出**第三种形态**：**把 $\Delta t$ 当成一个连续的、可学习的特征编码进 token，然后交给一个置换不变的注意力** —— **没有 ODE 求解器、没有状态转移、没有 $\tau$**，跨会话 MAE 仍从 28.31 m 降到 10.90 m。**这条路径本仓完全没有对应物**。
> ⚠️ **边界先行**：本篇是**工业界应用论文**（CESI，法国），**不是液态神经网络论文**；它**与 CfC / LTC 无关**；但它对"什么才算连续时间建模"提出了一个本仓必须回答的问题。

## 1. 元数据

- **论文标题**：Continuous-Time Set-Transformers for Asynchronous WiFi-IMU Indoor Localization
- **作者**：Mohamed Bachar（ORCID 0000-0001-6222-3096）、Ilyass Abouelaziz（0000-0001-7208-2509）、Yuehua Ding（0000-0003-3100-2204）
- **机构**：CESI / CESI LINEACT / Université de Rouen（UR 7527），法国
- **发表时间**：2026-11-09 (v1)（arXiv:2611.13057v1 [cs.LG]）
- **发表渠道**：arXiv 预印本（会议模板排版）⇒ **未见同行评审标注**
- **代码**：论文未给出仓库链接
- **本地 PDF**：[papers/2611.13057/2611.13057.pdf](../../papers/2611.13057/2611.13057.pdf) ｜ 文本 [papers/2611.13057/2611.13057.txt](../../papers/2611.13057/2611.13057.txt)（**12 页 / 39,327 字符**）
- **本仓已有相关研读**：[[docs/reports/Observable_Neural_ODEs_Causal_Forecasting_2604.26070_研读报告.md|Observable Neural ODEs (2604.26070)]]（可观测标准形强制可识别性）、[[docs/reports/Conservative_Latent_Neural_ODE_Plasma_2611.27027_研读报告.md|Conservative Latent Neural ODE (2611.27027)]]
- **关联概念**：连续时间编码 / 集合 Transformer / 置换不变性 / 异步多速率传感器 / 模态 dropout / 陈旧观测 / 跨会话漂移 / 对照 ContiFormer

## 2. 核心问题

室内定位通常把 **WiFi RSSI 指纹**（稀疏、绝对参考）与 **IMU 惯性量测**（稠密、相对运动）融合。问题在于：

> **这两路数据以不同的速率异步采样，几乎从不在同一时刻对齐，而且可能缺失或陈旧。**

主流做法的两个通病：

1. **重采样到公共时钟**（resample onto a common grid）—— 但 IMU 采样率远高于 WiFi，公共网格要么丢掉快流、要么给慢流补零；
2. **每模态一个分支**，用经典滤波器（EKF）或后期拼接合并 —— 于是"某个传感器缺失时怎么办"要么手工设定、要么靠滤波器兜。

而 Transformer 的位置编码**假设等距位置**，对多速率传感器天然不适；集合模型（Set Transformer）则对无序输入置换不变 —— 这两样凑在一起，指向一个自然的问题：

> **能不能不做重采样、不建 ODE、不用分支，就用一个模型同时吃掉两路异步观测，并且在"某个模态整个缺失"或"某个观测陈旧"时优雅退化？**

论文把要求拆成三条可检验的属性（Table 1）：

- **P1**：连续时间 token —— 不重采样、**不引入 ODE 求解器**；
- **P2**：**单个**置换不变的集合 Transformer，在**一个自注意力块**里同时完成跨模态与跨时间融合；
- **P3**：对缺失/陈旧传感器的**学习到的**鲁棒性，且**跨会话验证**。

论文逐条对照现有方法后指出：**没有任何一个现有方法同时满足这三条**（ContiFormer 满足部分 P1 但**把 ODE 求解器塞进注意力**、成本高；AFT-VO 是纯相机且对时间分桶；SeFT/STraTS 是临床域且不做模态 dropout；WIO-EKF 是分支式）。

## 3. 方法论与核心思路

### 3.1 问题形式化

每个观测是四元组：

$$
(s_i, m_i, t_i, a_i), \qquad a_i \in \{0,1\}
$$

$s_i \in \mathbb{R}^{n_{ap}}$（WiFi RSSI 向量）或 $s_i \in \mathbb{R}^{T\times F}$（IMU 窗口）；$m_i$ 是模态；$t_i$ 是采集时刻；$a_i$ 是可用性标志。

在查询时刻 $t_q$，取最近 $N$ 个观测构成集合 $\mathcal{O}'$，目标是最小化位置误差：

$$
\min_f \|(\hat x, \hat y) - (x,y)\|_2^2 \quad \text{s.t.} \quad (\hat x, \hat y) = f(\mathcal{O}', t_q)
$$

**关键改写（§4.1）**：把绝对时刻换成**有符号流逝时间** $\Delta t_i = t_i - t_q$（对过去观测为负），于是 $t_q$ 从输入中消去：

$$
\mathcal{O} = \{(s_i, m_i, \Delta t_i, a_i)\}_{i=1}^{N}
$$

由于位置估计依赖**样本值**而非**样本顺序**，映射对任意置换 $\pi$ 不变：

$$
f(\pi \cdot \mathcal{O}) = f(\mathcal{O})
$$

于是分解为编码 $g$ + 集合级融合 $h$：

$$
f = h \circ g, \qquad g : (s_i, m_i, \Delta t_i) \mapsto z_i \in \mathbb{R}^D, \qquad h : \{z_i\} \mapsto (\hat x, \hat y)
$$

### 3.2 通用 token 化（§4.2）

每个观测变成一个 $D$ 维 token：

$$
z_i = \mathrm{enc}_{m_i}(s_i) + e_{m_i} + \phi(\Delta t_i)
$$

三项分别是**模态编码器输出**、**可学习的模态嵌入**（加性 ⇒ 置换不变下仍存活）、**连续时间编码**。

### 3.3 连续时间编码 $\phi$（本篇的"连续时间"落点）

$$
\phi(\Delta t) = W_\phi\Big[\sin(\omega \Delta t) \,\|\, \cos(\omega \Delta t)\Big]
$$

其中角频率 $\omega = 2\pi/\tau$，周期 $\tau$ **几何等距**分布在 $[\tau_{\min}, \tau_{\max}]$ 上，$n=32$ 个正弦量给出 $2n$ 维特征再由 $W_\phi \in \mathbb{R}^{D\times 2n}$ 投影。

**周期范围 0.05 s – 120 s**。几何等距意味着"时间相近的观测拿到相近编码、远的时间保持可分"。

> 🔴 **这是全文最关键、也最容易被误读的一步**：**"连续时间"在这里的全部含义就是"把实数 $\Delta t$ 用一组正弦基函数编码成一个向量"**。**没有任何状态方程、没有微分方程、没有 ODE 求解器、没有时间常数 $\tau$（这里的 $\tau$ 是正弦周期，不是衰减时间常数）。** 论文自己在 Table 1 里把这条列为属性 P1 并注明"**without resampling or an ODE solver**"，在 §2 也明确对比 ContiFormer"puts an ODE solver inside attention at high cost"。
>
> **对连续时间建模的谱系而言，这是一个重要的第三极**：
> - **LTC / CfC 路线**：连续时间 = **建模状态转移**（ODE / 闭式解 / 时间常数）；
> - **ContiFormer / NCDE 路线**：连续时间 = **在注意力里解 ODE**（有求解器）；
> - **本篇路线**：连续时间 = **把时间当成一个连续特征**（无求解器、无动力学）。
>
> 本仓的索引与大量研读把"连续时间"默认等同于前两者。**本篇说明"第三极"是可行的、且在跨会话场景下拿到了硬数字。**（§7.2 展开这对本仓意味着什么。）

### 3.4 两个模态编码器

**WiFi-Net**：把一次 RSSI 扫描当作对一组**可学习参考点**的查询：

$$
w = \mathrm{softmax}\!\left(\frac{A s}{\gamma}\right) \in \Delta^{N_a-1}
$$

$$
\mathrm{enc}_{\text{wifi}}(s) = t + \mathrm{MLP}(t), \qquad t = \sum_{j=1}^{N_a} w_j E_j = w^\top E
$$

参考点 $N_a = 64$ 个，**是学出来的、不绑定物理 AP**，作者解释为"编码器把它们放在最能区分位置的地方"。**这里有个关键口径**：$w$ 是**对参考点的软分配** ⇒ 编码器输出是参考点嵌入的**凸组合**。

**IMU-CNN**：三层 1D 卷积（$F \to C_1 \to C_2 \to C_3$，通道 32/64/128），GELU + BatchNorm + Dropout，时间维全局平均池化：

$$
\bar{u} = \frac{1}{T'}\sum_{t=1}^{T'} U_{:,t} \in \mathbb{R}^{C_3}
$$

$$
\mathrm{enc}_{\text{imu}}(X) = \mathrm{LN}(W_o \bar{u})
$$

**关键结构性质**：卷积沿时间共享权重 ⇒ **位移等变**；全局平均池化把等变**转成位移不变** ⇒ "一个加速/转弯模式落在窗口的哪个位置不影响它的贡献"。窗口 $T=32$ 步、$F=9$ 个惯性特征（三轴加速度 + 三轴角速度 + roll/pitch/yaw）。**IMU-CNN 约 0.05 M 参数**。

### 3.5 集合融合与读出（§4.3）

$L=6$ 层 pre-norm Transformer，$H=4$ 头，FFN 宽度 $4D$，GELU：

$$
\hat Z = Z + \mathrm{MHSA}(\mathrm{LN}(Z), B), \qquad Z' = \hat Z + \mathrm{FFN}(\mathrm{LN}(\hat Z))
$$

**padding 偏置 $B$ 给缺失 token 赋 $-\infty$**（$a_i=0$ 或被 drop 的），使其不获得任何注意力质量 ⇒ **"缺失"是用注意力掩码实现的，不是靠架构改动**。一个**永不被 mask 的 CLS token** 被前置，保证每行注意力至少有一个活 key。

读出用**可学习位置查询** $q$ 做交叉注意力：

$$
\hat p = \mathrm{MLP}\Big(\mathrm{CrossAttn}\big(q + \phi(\tau), [c_k \, Z'], B\big)\Big)
$$

其中 $\phi(\tau)$ 是查询偏移 $\tau$ 的连续时间编码（让位置可在指定时刻被读出）。**用置换等变的集合坍缩成单输出 ⇒ 整体 $f$ 置换不变**。

### 3.6 训练目标

Huber 代理（$\delta = 0.5$）：

$$
\mathcal{L} = \frac{1}{N_s}\sum_{i=1}^{N_s} H_\delta(\hat p_i - p_i), \qquad H_\delta(r) = \begin{cases} \tfrac{1}{2}\|r\|^2 & \|r\| \le \delta \\ \delta(\|r\| - \tfrac{1}{2}\delta) & \text{otherwise} \end{cases}
$$

训练时随机做**模态 dropout**（整个模态消失）与**瞬时 dropout**（单个观测消失）⇒ **鲁棒性是训练程序的性质，不是架构的性质**。

**参数量：全模型约 1.5 M**（每编码器约 0.05 M）；AdamW、lr 1.3e-3、wd 1e-4、OneCycleLR、40 epochs、batch 128、$K=4$、seed 42、单卡 Quadro P4000。

## 4. 核心公式提取

| 编号 | 公式 | 含义 |
|---|---|---|
| Eq.(4) | $\mathcal{O} = \{(s_i, m_i, \Delta t_i, a_i)\}_{i=1}^{N}$，$\Delta t_i = t_i - t_q$ | **用流逝时间替换绝对时刻** ⇒ 消去 $t_q$ |
| Eq.(5) | $f(\pi \cdot \mathcal{O}) = f(\mathcal{O})$ | 置换不变性（位置估计与顺序无关） |
| Eq.(6) | $f = h \circ g$ | 编码器 / 集合融合的功能分解 |
| Eq.(7) | $z_i = \mathrm{enc}_{m_i}(s_i) + e_{m_i} + \phi(\Delta t_i)$ | **通用 token**：测量 + 模态 + 时间 |
| Eq.(8) | $\phi(\Delta t) = W_\phi[\sin(\omega\Delta t)\|\cos(\omega\Delta t)]$ | **连续时间编码**（几何等距周期 0.05–120 s，$n=32$） |
| Eq.(9) | $w = \mathrm{softmax}(As/\gamma)$ | WiFi 参考点的**软分配** |
| Eq.(10) | $\mathrm{enc}_{\text{wifi}}(s) = t + \mathrm{MLP}(t),\ t = w^\top E$ | WiFi-Net 残差精炼 |
| Eq.(11)(12) | $U^{(\ell)} = \sigma(\mathrm{BN}(W^{(\ell)} * U^{(\ell-1)})),\ \bar u = \frac{1}{T'}\sum_t U_{:,t}$ | IMU-CNN：位移等变 + 池化成不变 |
| Eq.(15) | $\mathrm{head}_h = \mathrm{softmax}\big(\tfrac{Q_h K_h^\top}{\sqrt{d_h}} + B\big) V_h$ | **padding 偏置 $B$** 实现缺失掩码 |
| Eq.(16) | $\hat p = \mathrm{MLP}(\mathrm{CrossAttn}(q + \phi(\tau), [c_k Z'], B))$ | 位置查询读出 |
| Eq.(17) | $\mathcal{L} = \frac{1}{N_s}\sum_i H_\delta(\hat p_i - p_i)$ | Huber 损失 |

## 5. 关键成果与贡献

### 5.1 单模态编码器各自对标本领域标准基准（Table 3）

| Benchmark | Metric | Reference | Ours | Rel. Δ |
|---|---|---|---|---|
| UJIIndoorLoc (val) | MAE | 15.17（wlan_localization, k-NN） | **8.69** | **−42.7%** |
| RoNIN canonical | raw ATE | 5.14（ResNet1D, 4.6 M 参数） | 9.72 | **+89.2%** |

**诚实读法**：WiFi 侧**赢了 42.7%**；IMU 侧**输了 89.2%**，但参数量只有对方的 **1/95**（0.05 M vs 4.6 M）。论文自己给了更细的分解：**在 32 条留出序列里，IMU-CNN 最好的 5 条中有 4 条优于 ResNet1D 的均值 5.14 m** ⇒ 89.2% 的差距**来自少数难序列，而非普遍落后**。对齐口径下差距收窄到 **+48.2%**（7.62 m vs 5.14 m，Umeyama 对齐后）。

### 5.2 端到端融合（Table 4，位置 MAE，单位 m）

| Dataset (split) | wlan_localization | PDR-from-start | IMUWiFine (LSTM) | **Ours** |
|---|---|---|---|---|
| Webots sim (test) | n/a | n/a | n/a | **0.61** |
| MSILN site1/B1 (val) | 21.26 | 16.88 | 65.15 | **16.67** |
| MSILN site1/B1 (test) | **28.31** | 12.49 | 52.69 | **10.90** |

**必须带的三条限定（论文自己给）**：

1. **Webots 0.61 m 是仿真**（WiFi 场是合成的），**作者明确说"低于一米的准确率相对真实部署是乐观的"，不能与真实数字直接比较**。
2. **61.5% 的降幅只是 sanity check** —— 击败"没有运动模型的距离加权 WiFi k-NN"是任何跟踪运动的方法都能做到的；**真正有分量的对比是对 PDR-from-start 与 IMUWiFine LSTM**。
3. **MSILN test split 被一条路径主导** —— 786 个样本的 WiFi dense path 占测试集的 **约 28%**，因此**test 数字必须与 val 数字并读**（val 上 16.67 vs 16.88 仅微弱领先）。

**一条有价值的负结果**：**IMUWiFine（同样是学出来的 WiFi–IMU 融合 LSTM）在两个 split 上都 >52 m** —— 论文称之为"fingerprint drift 下 learned fusion 的有信息量的负结果"：**学习式融合在指纹漂移下会崩**。

### 5.3 鲁棒性与消融（§6.4，Webots 仿真）

**模态 dropout**（测试时屏蔽一路）：仅 WiFi **0.86 m**；仅 IMU **3.50 m**；两者都有 **0.61 m**。
⇒ **WiFi 提供绝对参考，去掉 IMU 代价很小；只有 IMU 会漂移。**（即"绝对参考 + 稠密相对运动"的经典结论。）

**陈旧度（staleness）**：把 WiFi token 逐步老化、IMU 保持新鲜，test MAE 演化 **0.61 → 1.13 → 1.48 → 1.84 → 2.05 m**，只有在参考**完全**陈旧时才达到 IMU-only 的 3.50 m。
⇒ **是斜坡而不是悬崖** —— 这是"优雅退化"的具体含义。

**延迟**：Quadro P4000 上 batch=1 时 **4.77 ms/样本**，batch=32 时 **0.146 ms/样本**。

### 5.4 贡献清单

1. **提出一个同时满足 P1/P2/P3 的架构**：连续时间 token + 单个置换不变集合 Transformer + 学习到的缺失/陈旧鲁棒性。
2. **证明了"不重采样、不解 ODE"的融合路径在真实跨会话数据上可行**：MSILN test 10.90 m vs k-NN 28.31 m。
3. **给出两条有信息量的负结果**：学习式融合 LSTM（IMUWiFine）在漂移下 >52 m；轻量 IMU 编码器在跨主体轨迹上落后大模型 89.2%。

## 6. 局限性与未来展望

### 6.1 作者自陈局限

- 仿真 WiFi 环境是合成的，**亚米级准确率偏乐观**。
- 惯性编码器在**跨主体轨迹**上仍落后于显著更大的参考模型。
- **跨会话优势部分受测试集组成影响**。
- 未来工作：引入更多传感模态；把**物理约束**引入融合机制与训练过程。

### 6.2 隐含局限（本仓视角）

- 🔴 **"连续时间"的强度远低于本仓语境**：$\phi(\Delta t)$ 是**一组固定正弦基的线性投影**（$W_\phi$ 是学出来的，但**基频率 $\omega$ 的几何分布与 $n=32$ 是固定超参**）。**没有任何状态、没有任何转移、没有任何 $\tau$**。**若把它归入"连续时间建模"，就必须承认"连续时间 = 连续特征编码"这条弱定义。**
- 🔴 **$W_\phi$ 只有 $D\times 2n = 128\times 64 = 8192$ 个参数，且 $\phi$ 是 $\Delta t$ 的**单射性未验证**（0.05 s – 120 s 范围内 32 个对数等距周期 ⇒ 近端分辨率 $\sim 0.05$ s 量级，远端周期 120 s）。**"几何等距保证近端相似、远端可分"是设计声明，不是实验结论** —— 论文**没有做 $\phi$ 的可分性/碰撞消融**。
- 🔴 **置换不变性是用集合注意力换来的，而集合注意力丢掉了顺序**：论文声称"位置估计依赖样本值而非顺序"，但 **IMU 窗口 $X \in \mathbb{R}^{T\times F}$ 的时间顺序是在编码器内部用卷积保留的** —— 所以并非真的"丢掉全部顺序"，而是"丢掉**集合层面**的顺序，保留**窗口内部**的顺序"。这个区别很重要，论文表述上容易读成前者。
- ⚠️ **WiFi 软分配 $w = \mathrm{softmax}(As/\gamma)$ 的后果**：输出是 $N_a=64$ 个参考点嵌入的凸组合 ⇒ **输出被限制在一个 64 维线性流形上**。论文没有讨论这个秩的上限，也没有与"不限制输出流形"的编码器对照。
- ⚠️ **超参极少、报告不完整**：$K=4$、$N_a=64$、$n=32$、$L=6$、$H=4$、$D=128$ 都给了，但**没有消融 $K$（保留多少个最近时刻）与 $n$（时间基数量）**，而这两个恰好是"连续时间"成分的核心超参。
- ⚠️ **单 seed（42）**，无方差报告。
- ⚠️ **与 ContiFormer（最直接的对标）没有实验对比** —— 只在 Table 1 里做了**属性打分**（✓/–），**没有数值对照**。这是本文最大的证据缺口：**"ContiFormer 把 ODE 求解器塞进注意力、成本高"这句话，没有被本文的实验验证。**
- ⚠️ **IMU-CNN 的卷积位移等变性在理论上正确，但作者没有做"窗口内时间扰动"的消融**（例如把窗口内样本打乱，看误差如何变），来实证等变/不变的设计意图。

### 6.3 未来方向

- 引入更多传感模态提升鲁棒性。
- **把物理约束引入融合机制与训练过程**（这条与本仓"物理信息 LTC / PDNA pulse"路线同向）。

## 7. 对本仓的意义

### 7.1 最直接的可迁移点：**本仓的"$\Delta t$ 处理"全部是隐式的，本篇给了一个显式的、可测的方案**

本仓现状：
- `CfCCell.forward`：`decay = torch.sigmoid(-f * self.time_scale * dt)` —— $\Delta t$ 进来，但**只作为衰减的乘子**，信息量被压成一个标量衰减因子；
- `LTCNetwork.forward` 走 ODE 求解器，$\Delta t$ 是积分步长；
- **没有任何一个变体让模型"看见" $\Delta t$ 本身**（作为特征，而不是作为衰减系数）。

本篇的 $\phi(\Delta t)$ 提供了一条**第三条路**：**把 $\Delta t$ 编码成一个可学习的向量，喂给模型**。⇒ **新变体候选 `DeltaTEmbeddingCfCCell`**：在 CfC 的输入里拼接一个 $\phi(\Delta t)$ 编码（而不是只用 $\Delta t$ 乘 decay），让模型显式感知"这一跳跨了多久"。

### 7.2 最重要的口径问题：**"连续时间"到底指什么**

本仓的索引、大量研读报告、以及 `AGENTS.md` 的约束表，都隐含一个二分："连续时间（有动力学、需 ODE/闭式解）vs 离散时间（GRU/Transformer）"。本篇说明这个二分**不完整**，至少有三个极：

| 极 | 代表 | "连续"体现在 | 代价 |
|---|---|---|---|
| **A · 动力学连续** | LTC / CfC | 状态转移方程、时间常数 $\tau$、ODE 或闭式解 | 求解器成本 / 闭式近似误差 / $\tau$ 的调参 |
| **B · 注意力内连续** | ContiFormer / NCDE | 注意力权重由 ODE 驱动 | 每个 token 都要解 ODE，成本高 |
| **C · 时间特征连续** | **本篇** | $\Delta t$ 编码进 token | **无状态、无求解器、无 $\tau$** |

⇒ **对本仓的两条直接影响**：

1. **凡本仓引用"连续时间带来收益"的地方，必须先说明是哪个极。** 本仓已有的证据（11-23 记录的 2602.11738 U-Former ODE、11-22 的 NOGI 等）几乎全在 A 极（神经 ODE 求解器路线）。**如果 C 极在跨会话异步场景下用 1.5 M 参数、无求解器就拿到了 10.90 m，那么"A 极的收益"就更需要被限定在"确实需要动力学建模"的场景上** —— 而不是一个可以笼统宣称的优势。
2. **C 极对本仓是一个被忽视的低成本选项**：它**不需要改本仓的核心机制**，只需在输入侧加一个 $\Delta t$ 编码。**本仓至今没有测过"显式 $\Delta t$ 编码"这一项** —— 这是一个几乎零成本的消融轴，且能直接检验"本仓的收益到底来自连续时间本身，还是来自 $\Delta t$ 的隐式使用"。

### 7.3 两条新消融轴（本日新增）

1. **"$\Delta t$ 编码"轴（最便宜、最高优先级）**：在 CfC / LTC 上对比 (a) 只用 $\Delta t$ 乘 decay（现状）、(b) 额外拼接 $\phi(\Delta t)$ 编码、(c) 打乱 $\Delta t$（**本仓至今没有这条对照** —— 与 11-13 记录的 CT-GRU"打乱 $\Delta t$"轴同族，但本仓的 CfC 至今没做）。**如果 (c) 与 (a) 打平，说明本仓全部变体里 $\Delta t$ 的贡献被高估了。**
2. **"缺失/陈旧鲁棒性"轴**：本篇用**注意力掩码 + dropout** 实现"缺失"，而本仓用 `CfCNetwork.forward` 的 `mask` 参数（`select_step_mask`）实现 —— **机制完全不同**。⇒ 值得对照：**本仓的 mask 机制在"整个模态缺失"时是否等价于"该通道不再更新"**？这直接影响本仓多模态/多任务变体的结论有效性。

### 7.4 结论性判断

**Verdict**：

- **对"连续时间机制带来收益"**：**TARGET-NEGATIVE-WITH-NUANCE（对本仓现有叙事构成压力，但非否证）** —— 本篇说明**"不用动力学模型、只把 $\Delta t$ 当连续特征"也能在强异步/跨会话场景下拿到硬结果**（28.31 → 10.90 m，跨会话真实数据）。这**不能证明**本仓的 CfC/LTC 路线无用（场景、任务、规模都不同），但它**把"连续时间"这个卖点的门槛抬高了**：既然 C 极这么便宜就能拿到跨会话鲁棒性，那么 A 极的收益必须**在"确实需要建模动力学"的场景上单独证明**，不能笼统归因给"连续时间"。
- **对"本仓应该引入 $\Delta t$ 显式编码"**：**TARGET-POSITIVE** —— 一条几乎零成本、本仓完全没测过的消融轴，且直接检验本仓既有结论的稳健性。
- **对"液态相对 Transformer 的优劣"**：**TARGET-DEPENDENT-WITH-NUANCE** —— 本篇的对照对象是 EKF / k-NN / 死算 / LSTM，**没有任何液态基线**；它证明的是"单模型融合异步多模态可行"，**不是"液态更优"**。

**三条新消融轴汇总（本日三篇合计）**：见 §7.4 的三条 + 门控初始化强度轴 + 证书兑现率轴（见 2609.16540 / 2607.05718 两篇的 §7.4）。

**两条新变体候选**：

- `DeltaTEmbeddingCfCCell`：把 $\Delta t$ 编码进输入侧（§7.1）。
- `MaskedSetFusionCfCCell`：把本篇的"注意力掩码式缺失处理"移植到 CfC 的模态/通道缺失场景，与本仓现有的 `select_step_mask` 机制做对照。
