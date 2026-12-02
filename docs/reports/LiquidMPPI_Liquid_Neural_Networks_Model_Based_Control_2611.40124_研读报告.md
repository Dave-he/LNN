---
title: "LiquidMPPI: Liquid Neural Networks for Model-Based Control of Aerial Robots"
date: 2026-12
tags: [LNN, LTC, CfC, Model-Predictive-Control, MPPI, Quadrotor, Hardware-Deployment, Preprint]
---

# 研读报告：LiquidMPPI — 把 LTC/CfC 当作 MPPI 的**rollout 模型**（而不是控制器），并把"开环预测准"与"闭环跟踪好"拆成两个独立的评测轴

> **本篇不在当日 digest 候选池里** —— 当日 `export.arxiv.org/api/query` 对本出口 IP 返回 **403**（8 个词组全灭，`papers/daily/2026-12-02_lnn_research.json` 的 `errors` 有 10 条），arXiv RSS 兜底也返回 0 篇（见 §7 故障报告）。本篇是通过 `arxiv.org/list/<cat>/new` 公告列表 + `arxiv.org/search/` HTML 路径**独立重建候选池**后捞出来的。
> ⚠️ **本篇是本轮三篇里唯一"新鲜"的一篇**（2026-11-29 提交，距今 3 天），且 **本仓零覆盖**（`2611.40124` 在 184 篇报告中零命中）。
> 🔴 **本篇对本仓的意义不在"液态又一次赢了"**，而在于它**提供了一个本仓至今完全缺失的评测纪律的实证样本**：**开环预测误差的排序与闭环跟踪代价的排序在本文的四个维度上系统性不一致**。这与本仓 11-13 记录的"证据结构本身不支持该命题"、11-22 记录的"收益归因到间隔/传播尺度比、成本归因到硬件调度"是同一条线索的第三次独立印证，但**本次是在真实硬件 + 共享控制器下测出来的**，不是 toy benchmark。

## 1. 元数据

- **论文标题**：LiquidMPPI: Liquid Neural Networks for Model-Based Control of Aerial Robots
- **作者**：Amaras Nazarians, Aren Karapetyan, Astghik Hakobyan
- **机构**：Center for Scientific Innovation and Education, American University of Armenia（亚美尼亚埃里温）；Belimo Automation AG（苏黎世）
- **发表时间**：2026-11-29 (v1)（arXiv:2611.40124v1 [cs.RO]）
- **发表渠道**：**Preprint**（IEEE 会议/期刊格式排版，但无期刊页眉、无投稿信息）⇒ **未评审**
- **代码**：**论文未给出仓库链接**（正文只引用了 `CrazySim` 仿真器 [26] 和 L-SHADE 调参 [29]）⇒ **不可复现**
- **本地 PDF**：[papers/2611.40124/2611.40124.pdf](../../papers/2611.40124/2611.40124.pdf) ｜ 文本 [papers/2611.40124/2611.40124.txt](../../papers/2611.40124/2611.40124.txt)（8 页，41497 字符）
- **资助**：Higher Education and Science Committee of the RA, Grant 24FP-C017（⚠️ 亚美尼亚国家科研基金，硬件实验规模与可信度需自行折算）
- **关联概念**：LTC / CfC 作为 rollout 模型 / MPPI / 模型预测控制 / 四旋翼 / 开环 vs 闭环评测 / CrazySim SITL / 硬件部署

## 2. 核心问题

采样型四旋翼控制（MPPI）每个控制周期要评估成千上万条候选轨迹，**这要求 rollout 模型在"预测精度 / 计算开销 / 跟踪性能"三者之间取舍**。手工解析模型（reduced-order 四旋翼动力学 + 一阶姿态响应）虽然快，但在真实平台上会因气动阻力、姿态闭环细节、负载等而失配；纯数据驱动的黑盒模型又难以在嵌入式算力下跑满 MPPI 的采样预算。

液态网络（LTC / CfC）恰好落在"小隐状态 + 连续时间归纳偏置"这个卖点上，天然适合做紧凑 rollout 模型。**但论文自己把问题收得很准，它不是"液态能不能做控制"，而是**：

> 在**同一个 MPPI 框架、同一个控制器配置**下，LTC / CfC 与 LSTM、recurrent NODE、解析基线相比，**(i) 作为 rollout 模型的预测精度如何**，**(ii) 作为 rollout 模型支撑的闭环跟踪性能如何**——而且这两件事必须**分别**测量。

这一区分是本文真正的学术贡献所在。论文在 §II 开头就点明：*"lower prediction error need not yield better control"* [24]。这不是一句客套话，而是贯穿全文评测设计的原则——**五个评测维度（开环预测 / 解析环境闭环 / SITL 标称 / SITL 激进 / 硬件）分别独立报告，且每个维度内部允许不同架构胜出**。

问题因此被重新表述为：**"液态网络在 MPPI 这个具体的位置（rollout 模型，而非控制器）上，值不值得用？"** 答案需要同时给出**精度**和**控制代价**两个证据，且必须在**不针对每种架构单独调参**的前提下成立（这是本文相对"液态机器人"既有工作的主要方法论增量）。

## 3. 方法论与核心思路

### 3.1 总体架构

```
[数据生成]  PRBS 激励 ∪ MPPI 跟踪数据  →  D(0)
                    ↓
[训练]  历史窗口 H_t → recurrent 模型 → 预测增量 Δs
                    ↓
[聚合]  用 F_θ(k) 做 MPPI → 执行扰动后的命令 → 环境产生真实转移 → D(k+1)
                    ↓
[冻结]  predictor + 缩放变换冻结（无在线适应、无再聚合）
                    ↓
[部署]  解析环境 / CrazySim SITL / 真机 Crazyflie
```

四个 recurrent 架构（LSTM / NODE / LTC / CfC）**共享同一个 rollout 接口**：预测速度与姿态增量，位置用已知运动学外推。

$$\hat p_{t+1} = p_t + \Delta t\, v_t, \qquad \hat s_{t+1} = s_t + \hat{\Delta s}_{t+1} \tag{Eq.A}$$

其中 $s_t=[v_t^\top, \eta_t^\top]^\top \in \mathbb{R}^6$（世界系速度 + 欧拉角），$z_t=[s_t^\top, u_t^\top]^\top\in\mathbb{R}^{10}$。所有架构用同一线性读出：

$$\hat{\Delta s}_{t+1} = W_{\text{out}} h(L) + b_{\text{out}}, \qquad W_{\text{out}}\in\mathbb{R}^{6\times n_h} \tag{Eq.B}$$

**关键设计选择**：绝对位置 **不进网络输入也不进输出**（用运动学外推）。这既保证了"不同架构共享同一 rollout 接口"的可比性，也意味着**这篇论文实际考察的是"紧凑 recurrent 的速度/姿态增量预测能力"，不是"通用系统辨识"**。

### 3.2 四种 recurrent 架构（同接口对比）

**(a) LSTM**（离散基线）：
$$(h(j), c(j)) = f^{\text{LSTM}}_\theta(h(j-1), c(j-1), z_{t-L+j}), \quad j=1,\dots,L$$

**(b) recurrent NODE**（ODE 基线）：
$$\frac{dh(\xi)}{d\xi} = f^{\text{NODE}}_\theta(h(\xi), z_{t-L+j})$$
每个区间内输入保持不变、隐状态自由演化；向量场为**仿射变换 + tanh**，用**固定步长四阶 Runge–Kutta** 积分 ⇒ **每个区间需多次向量场求值**。

**(c) LTC**（Hasani 2021）：
$$\frac{dh}{d\xi} = -\left[\tau^{-1} + f^{\text{LTC}}_\theta(h,z)\right]\odot h + f^{\text{LTC}}_\theta(h,z)\odot A \tag{Eq.C}$$
$\tau\in\mathbb{R}^{n_h}_{>0}$ 为基准时间常数，$A\in\mathbb{R}^{n_h}$ 可学，$f^{\text{LTC}}_\theta$ 非负调制函数，运算逐元素。**有效时间常数**为
$$\tau_{\text{eff}} = \left(\tau^{-1} + f^{\text{LTC}}_\theta(h,z)\right)^{-1}$$
⇒ 隐状态各分量以**状态依赖 + 输入依赖**的速率响应。实现上用**电导式（conductance-based）**形式，每个 recurrent 区间跑**固定数量的数值求解子步**。

**(d) CfC**（Hasani 2022）：
$$\alpha(j) = \sigma\left(a_\theta(h(j-1), z_{t-L+j})\delta + b_\theta(h(j-1), z_{t-L+j})\right) \tag{Eq.D1}$$
$$h(j) = (1-\alpha(j))\odot g_\theta(h(j-1), z_{t-L+j}) + \alpha(j)\odot p_\theta(h(j-1), z_{t-L+j}) \tag{Eq.D2}$$
$\delta$ 为 recurrent 区间步长。🔴 **与 NODE、LTC 实现的关键差异：CfC 不需要任何数值求解子步**。

> ⚠️ 脚注 1 明确：本文用**均匀采样数据**且**归一化 CfC 区间 $\delta=1$**，**与物理采样周期 $\Delta t$ 无关**。⇒ **本篇的 CfC 实际上是"归一化区间上的离散 gated 递归"**，**没有用到 $\Delta t$**。这与本仓 11-13 记录的 CT-GRU（`1710.04110`）的"连 $\Delta t$ 时间戳本身都没被用上"是**同一类问题**——只是本篇是**有意为之**（数据均匀采样）而非疏漏。**对本仓的含义：不能把本篇的 CfC 结果当作"连续时间机制在真实不等间隔输入上的证据"。**

### 3.3 MPPI 与 rollout 集成

代价函数（标准二次型）：
$$J(X_t, U_t) = \sum_{i=0}^{H-1}\left[\|\hat x_{t+i+1}-r_{t,i}\|_Q^2 + \|u_{t+i}\|_R^2\right] + \|\hat x_{t+H}-r_{t,H}\|_{Q_f}^2 \tag{Eq.1}$$

采样打分与权重更新：
$$S^n = \tfrac{1}{2}J(X_t^n, V_t^n) + \lambda\sum_{i=0}^{H-1} u_{t+i}^\top \Sigma^{-1}\delta u_{t+i} \tag{Eq.E1}$$
$$w^n = \frac{\exp[-(S^n-\rho)/\lambda]}{\sum_{j=1}^N \exp[-(S^j-\rho)/\lambda]}, \qquad u^*_{t+i} = u_{t+i} + \sum_{n=1}^N w^n \delta u^n_{t+i} \tag{Eq.E2}$$
$\rho=\min_n S^n$ 提升数值稳定性，$\lambda>0$ 为温度。**只执行第一个更新后的命令**，序列随后移位扩展。

🔴 **MPPI 天然规避了"连续时间"最吃紧的场景**：MPPI 在**短预测时域 $H$**上评估候选、并**每个控制周期从实测状态重新规划**。这意味着 rollout 误差在闭环里被**反复重置**。**短时域 + 高频重规划 = 连续时间机制的误差积累窗口被压到极小**。这与本仓 11-22 记录的 NOGI 结论（"连续时间优势只在观测间隔 ≫ 影响传播尺度时出现"）形成有趣的对偶：**液态网络的优势恰恰出现在"窗口短"的一侧**，因为长时域自回归漂移才是连续时间的主要失败模式。

### 3.4 控制器在环数据聚合（本文的训练机制核心）

初始数据集：
$$D^{(0)} = D^{\text{PRBS}} \cup D^{\text{MPPI}}$$

**(a) PRBS 结构化激励**：伪随机二进制序列（系统辨识标准激励 [28]），姿态指令在预设档位间切换，推力激励相对悬停基准表达。**用途：覆盖标称跟踪中罕见的指令变化。**

**(b) MPPI 跟踪数据**：解析模型 $F_{\text{math}}$ 选出的命令**可选加扰动**后执行：
$$\tilde u_t = u^*_t + \nu_t, \qquad \nu_t \sim N(0, \Sigma_{\text{aug}}) \tag{Eq.2}$$
🔴 **关键细节**：训练历史里记录的每个 $u_t$ 是**环境中实际执行的命令（含扰动）**，**不一定是优化器输出的 $u^*_t$**。

**(c) 聚合迭代**：在第 $k$ 轮聚合中，MPPI 用**学习到的** $F_{\theta^{(k)}}$ 做预测，但环境仍用 $F_{\text{math}}$ 产生真实转移：
$$u^*_t = \text{MPPI}(F_{\theta^{(k)}}, x_t, H^-_t, \{r_{t,i}\}_{i=0}^H), \qquad x_{t+1} = F_{\text{math}}(x_t, \tilde u_t) \tag{Eq.F}$$

$H^-_t = (z_{t-L+1},\dots,z_{t-1})$ 是前 $L-1$ 个已记录的状态-命令对（当前状态与候选命令由每个候选自己补齐窗口）。数据集扩张为 $D^{(k+1)} = D^{(k)} \cup D^{(k)}_{\text{agg}}$，在累积数据上继续训练。

**训练后 predictor 与缩放变换全部冻结**：评测阶段**无在线模型适应、无额外数据聚合**。

### 3.5 与 LTC / CfC / GRU / NODE 的关系

| 维度 | 本篇做法 | 与经典架构的关系 |
|---|---|---|
| 连续时间实现 | LTC 用电导式 + 固定子步数；**CfC 零子步** | 与 Hasani 2021/2022 原版形式一致（Eq.C/Eq.D 与原文同构） |
| 时间步 | **CfC 归一化 $\delta=1$，不使用物理 $\Delta t$** | 🔴 与"真正用连续时间"有距离（见 §6.2） |
| 状态空间 | 纯欧氏 $\mathbb{R}^{n_h}$，无 Lie group / 无 Hamiltonian 结构 | 与本仓 11-22 提出的 `PortHamiltonianCfCCell` 候选**正好互补**（那篇要求结构保证，本文要求工程简单） |
| 读出 | 所有架构共用线性读出 $W_{\text{out}}h(L)+b_{\text{out}}$ | 可比性设计的关键 |
| 位置 | **不进网络**，用运动学 $\hat p_{t+1}=p_t+\Delta t v_t$ | 把"平移不变性"硬编码进接口 |

## 4. 核心公式提取

| 编号 | 公式 | 含义 |
|---|---|---|
| Eq.A | $\hat p_{t+1}=p_t+\Delta t\,v_t$，$\hat s_{t+1}=s_t+\hat{\Delta s}_{t+1}$ | 位置用已知运动学外推，网络只预测速度/姿态增量 |
| Eq.B | $\hat{\Delta s}_{t+1}=W_{\text{out}}h(L)+b_{\text{out}}$ | 四架构共用的线性读出 |
| Eq.C | $\frac{dh}{d\xi}=-[\tau^{-1}+f^\text{LTC}_\theta(h,z)]\odot h+f^\text{LTC}_\theta(h,z)\odot A$ | LTC：状态/输入依赖的有效时间常数 $\tau_{\text{eff}}=(\tau^{-1}+f)^{-1}$ |
| Eq.D1 | $\alpha(j)=\sigma(a_\theta(h(j-1),z)\delta+b_\theta(h(j-1),z))$ | CfC 门控（隐式连续时间解的离散闭式） |
| Eq.D2 | $h(j)=(1-\alpha(j))\odot g_\theta(h(j-1),z)+\alpha(j)\odot p_\theta(h(j-1),z)$ | CfC 闭式递归更新，**零数值子步** |
| Eq.1 | $J(X_t,U_t)=\sum_{i=0}^{H-1}[\|\hat x_{t+i+1}-r_{t,i}\|_Q^2+\|u_{t+i}\|_R^2]+\|\hat x_{t+H}-r_{t,H}\|_{Q_f}^2$ | MPPI 跟踪 + 控制代价 |
| Eq.E1 | $S^n=\tfrac12 J(X^n,V^n)+\lambda\sum_i u_{t+i}^\top\Sigma^{-1}\delta u^n_{t+i}$ | MPPI 采样打分 |
| Eq.E2 | $w^n=\frac{e^{-(S^n-\rho)/\lambda}}{\sum_j e^{-(S^j-\rho)/\lambda}}$，$u^*_{t+i}=u_{t+i}+\sum_n w^n\delta u^n_{t+i}$ | 权重归一化 + 命令更新 |
| Eq.2 | $\tilde u_t=u^*_t+\nu_t$，$\nu_t\sim N(0,\Sigma_{\text{aug}})$ | 采集噪声扰动（与 MPPI 采样协方差 $\Sigma$ **不同**） |
| Eq.F | $u^*_t=\text{MPPI}(F_{\theta^{(k)}},x_t,H^-_t,\{r_{t,i}\})$，$x_{t+1}=F_{\text{math}}(x_t,\tilde u_t)$ | 控制器在环：学习模型决策、环境供监督 |

## 5. 关键成果与贡献

### 5.1 主结果

**(1) 开环预测（Fig. 3，标称 + 激进正弦，1000 步 rollout，每轨迹 100 次试验，10 个 checkpoint）**

- $n_h=8$ 时 CfC 的标称**位置 / 速度 / 姿态**误差分别比 LSTM **低约 37% / 58% / 73%**。
- **激进正弦**输入下，CfC 在**所有三个状态组、全部三个维度**上取得**最低平均误差**。
- ⚠️ 但在**标称轨迹**上，$n_h\ge32$ 时 **NODE 和 LSTM 变得有竞争力甚至领先**。

**(2) 增量 PRBS 激励（Fig. 4，姿态指令上限 15°→50°，训练时 PRBS 上限是 15°）**

- 紧凑 CfC / LTC 随指令幅度上升保持较低误差，**LSTM 出现明显误差增长**。
- $n_h=64$ 时各曲线**聚拢**，CfC 仅在最大幅度保持微弱优势。

**(3) 解析环境标称跟踪（Table I，5 个 checkpoint × 100 试验 × 5 轨迹）**

| Dim | Model | Tracking Cost | Control Cost |
|---|---|---|---|
| 8 | LSTM | 917.30 ± 76.82 | 2.9496 ± 0.5302 |
| 8 | NODE | 1007.27 ± 67.14 | 2.7516 ± 0.0275 |
| 8 | **CfC** | 887.08 ± 18.93 | **2.7093 ± 0.0240** |
| 8 | **LTC** | **872.49 ± 8.40** | 2.7222 ± 0.0090 |
| 32 | LSTM | 868.61 ± 4.99 | 2.7256 ± 0.0179 |
| 32 | NODE | 868.48 ± 7.63 | 2.7231 ± 0.0216 |
| 32 | **CfC** | 865.94 ± 5.32 | **2.7191 ± 0.0132** |
| 32 | LTC | 868.78 ± 2.11 | 2.7269 ± 0.0145 |
| 64 | LSTM | 978.54 ± 172.50 | 2.7311 ± 0.0184 |
| 64 | NODE | 916.28 ± 81.98 | 2.7204 ± 0.0238 |
| 64 | **CfC** | **865.40 ± 7.09** | **2.7144 ± 0.0119** |
| 64 | LTC | 868.54 ± 2.74 | 2.7258 ± 0.0130 |

🔴 **Table I 的 checkpoint 间标准差是本文最重要的数字之一**：LSTM 在 $n_h=64$ 的 tracking cost 标准差 **±172.50**，NODE 在 $n_h=32$ 是 **±67.14**，而 CfC/LTC 全程 **≤±18.93 / ±8.40 / ±2.11 / ±7.09 / ±2.74**。**液态网络的优势不是"均值更低"，而是"跨独立训练的 checkpoint 方差小得多"。**

**(4) CrazySim SITL 标称跟踪（Fig. 5 + Table II，$L=4$，命令率 50 Hz，100 试验/轨迹）**

- **失败率**：CfC 在**所有维度、所有 5 条轨迹**上 **0%** 失败；LTC 在 $n_h=8$ 也 0%。**NODE 在 $n_h=64$ 只完成 500 次试验中的 20 次**（且水平方形轨迹全败）。LSTM 失败率 0–10%。
- 成功飞行的代价：$n_h=32$ 时 CfC tracking cost **50.42 ± 19.06**（×10³）、control cost **16.46 ± 5.42**，均最低；$n_h=64$ 时 CfC control cost **16.49 ± 4.68** 最低。

**(5) SITL 激进正弦（Table III，共享控制器 $H=10, N=2000, L=4, \lambda=6.3$）**

| Dim | Model | Total Cost (×10³) | Position RMSE (m) |
|---|---|---|---|
| – | **Analytical** | **3.933 ± 0.154** | **0.167 ± 0.007** |
| 8 | LSTM | 31.419 | 0.819 |
| 8 | NODE | 4.701 ± 0.227 | 0.204 ± 0.008 |
| 8 | **CfC** | 4.434 ± 0.285 | 0.185 ± 0.010 |
| 8 | **LTC** | 4.405 ± 0.309 | 0.189 ± 0.012 |
| 32 | LSTM | 4.573 ± 0.371 | 0.200 ± 0.015 |
| 32 | **NODE** | **4.286 ± 0.432** | **0.169 ± 0.011** |
| 32 | CfC | 4.362 ± 0.261 | 0.185 ± 0.008 |
| 32 | LTC | 4.980 ± 1.449 | 0.197 ± 0.040 |
| 64 | LSTM | 12.122 ± 6.690 | 0.401 ± 0.172 |
| 64 | NODE | 5.046 ± 0.923 | 0.188 ± 0.022 |
| 64 | **CfC** | **4.510 ± 0.249** | 0.191 ± 0.008 |
| 64 | LTC | 4.963 ± 0.297 | 0.206 ± 0.009 |

- $n_h=8$：CfC/LTC/NODE 全部 100 次飞行完成，**LSTM 失败 99 次**。
- ⚠️ **解析基线以显著优势胜出**（3.933 vs 最优学习模型 4.286，position RMSE 0.167 vs 0.169）⇒ **在激进机动下，学习到的 rollout 模型没有超过解析模型**。

**(6) 硬件（真机 Crazyflie + Vicon，$n_h=8$，$L=4$，不重训）**

- **标称**：CfC 完成全部 5 条标称轨迹；**LSTM 只在倾斜方形一条上成功**。
- **激进正弦**：CfC position RMSE **0.207 m**，LSTM **0.256 m** ⇒ CfC 低 **约 19%**。
- ⚠️ 作者自陈：*"These results demonstrate deployment feasibility and favorable CfC tracking, rather than establishing statistical reliability."*

### 5.2 机制分析（本文最有价值的部分）

**(a) 预测排序 ≠ 控制排序 —— 论文自己给出的直接反例**

论文在 §IV-B-2 明确写：*"LSTM's leading nominal open-loop performance at $n_h=64$ does not translate into the lowest tracking cost."*（Table I：$n_h=64$ 时 LSTM 的 tracking cost 是 **978.54**，而 CfC 是 **865.40**。）并给出机制解释：*"Unlike long autoregressive prediction, MPPI evaluates candidate controls over a short horizon and repeatedly replans from observed states providing closed-loop control."*

**(b) 代价必须与完成率一起读**：Table III 只汇总成功完成的飞行。NODE 在 $n_h=64$ 的 tracking cost $3563.25\pm4863.47$ 反映的是**完全不同的轨迹混合**（只完成 20/500），不是"NODE 很差"。

**(c) 解析基线的存在本身是一条结论**：学习模型在激进机动下**打不过解析模型** ⇒ 本篇真正支持的主张是"**液态网络是比 LSTM/NODE 更好的紧凑 rollout 模型**"，**不是**"液态网络比解析模型更好"。

### 5.3 贡献清单

1. **把 LTC/CfC 首次系统地作为 MPPI rollout 模型评估**，跨三个隐维度、与 LSTM / recurrent NODE / 解析基线在**同一控制器配置**下对比。
2. **提出"控制器在环数据聚合"训练机制**：让学习模型参与控制决策、由环境供监督，闭环修补"初始激励 + 标称跟踪数据覆盖不到模型自己引导的状态"这一分布偏移。
3. **硬件级证据**：$n_h=8$ 的 CfC 在真机上完成全部 5 条标称轨迹，激进正弦 position RMSE 比 LSTM 低约 19%，**且不重训、不在线适应**。
4. **方法论贡献（本篇对本仓最重要）**：**"开环预测精度"与"闭环跟踪代价"必须作为两个独立评测轴报告**，且必须**同时报告 checkpoint 间方差与失败率**。

## 6. 局限性与未来展望

### 6.1 作者自陈局限

- **"Rather than establishing statistical reliability"**（硬件结果）—— 真机只有 1 次 CfC vs LSTM 对比、5 条标称轨迹，**无统计效力**。
- **"cross-dimension comparisons do not isolate model capacity from training-data volume and coverage"**（§IV-A-a）—— 🔴 **这是本文最严重的方法论缺陷**：$n_h=8$ 用 2,000 样本，$n_h\in\{32,64\}$ 用 20,000 样本**且来自更广的轨迹集**。⇒ **"液态网络在 $n_h=8$ 更好"这个结论，与"液态网络参数效率更高"这个结论在本文里不可分离**。作者自己在两处重复了这条限定（§IV-B-1a、§IV-B-1b 都说"the larger settings combine increased capacity with more extensive training data"）。
- 未来工作：从飞行数据学习、系统性硬件对比、**匹配计算预算**下的评测、外部扰动下的评测。

### 6.2 隐含局限（与本仓视角）

🔴 **(1) CfC 未使用物理 $\Delta t$**：脚注 1 明确 $\delta=1$ 且与 $\Delta t$ 无关。⇒ **本文的 CfC 结果不能被引用为"连续时间机制在不等间隔/物理时间尺度下的证据"**。这与本仓 11-13 记录的 CT-GRU（`1710.04110`）"连 $\Delta t$ 时间戳都没被用上"是**同一类结构性局限**，但本篇是**数据均匀采样下的合理简化**。

🔴 **(2) 没有不等间隔输入评测**：所有输入窗口均匀采样。⇒ **本篇完全不触碰本仓最关心的"连续时间在不等间隔/缺失观测上的优势"这条线**（11-22 NOGI、11-23 U-Former 都是在这条线上）。

🔴 **(3) "连续时间"的机制贡献与"小模型"的贡献不可分离**：$n_h=8$ 的 CfC 胜出，本篇提供了强证据说明**小隐状态下 CfC 更好**，但**没有**说明这个优势来自"连续时间归纳偏置"而非"闭式更新的门控结构"。**这恰好是本仓 11-19 记录的 2607.05280 结论（"闭式解与连续时间无绑定"）的同一个洞，但这次是在 MPPI 场景下重现。**

🔴 **(4) 训练分布是解析模型生成的**：所有训练数据由 $F_{\text{math}}$ 产生，环境也是 $F_{\text{math}}$（解析）/ CrazySim（SITL）。**真实飞行数据的学习被明确列为未来工作** ⇒ 本篇的"闭环鲁棒性"主张仅限于"解析模型 → 真实物理"这一层错配，不涉及"数据 → 物理"。

🔴 **(5) MPPI 短时域会系统性压低连续时间机制的可观测差异**：$H=10$、50 Hz 命令率 ⇒ 每次 rollout 只有 ~0.2 s。**任何"连续时间建模误差"的长期累积特性在这套配置下几乎无法被观测到。** ⇒ **本篇的"液态更好"结论只在"短时域 MPPI"这一特定使用场景下成立，不能外推为"液态网络在长时序建模上更好"。**

🔴 **(6) 缺少重复实验的统计检验**：Table III 中 $n_h=32$ 的 NODE（4.286 ± 0.432）优于 CfC（4.362 ± 0.261），但**无显著性检验**，且 $n_h=64$ 时 LSTM 的 ±6.690 与 CfC 的 ±0.249 差异巨大却仍只报均值±标准差。

### 6.3 未来方向（作者）

从飞行数据学习、系统性硬件对比、**匹配计算预算**下的评测、外部扰动下的评测。

### 6.4 本仓可用的方向

- 🔴 **"匹配计算预算"这一条作者自己提了，但本篇没做** ⇒ 本仓可以直接补：**在同等 wall-clock / 同等 NFE 下对比 CfC / LTC / NODE / LSTM**（本仓 11-22 已把"批量化 vs 串行化"列为待办，本篇提供了第二个独立场景）。
- **不等间隔输入**：把本篇的 rollout 接口改成不等间隔喂入，检验"连续时间归纳偏置"是否在 MPPI 场景下真的开始起作用（当前是均匀采样，机制贡献被掩盖）。

## 7. 对本仓的意义

**(a) 可作 `lnn/core/variants.py` 的什么变体**：本篇本身**不提供新变体**，但它给出了一个**本仓至今没有的评测范式**——见 (c)。⚠️ 11-22 提出的 `PortHamiltonianCfCCell` 候选**不受本篇影响**（本篇用纯欧氏状态空间、结构上更简单），**两者互补**：本篇提供"工程简单但无结构保证"的极简基线，`PortHamiltonianCfCCell` 提供"耗散性由结构保证"的严格路线。

**(b) 可嫁接到哪个 bench 脚本**：本篇的四架构同接口对比（共享读出、共享 rollout 接口、共享控制器）**可以直接映射到本仓的 bench 框架**：把 `variants.py` 里现有的 LTC/CfC 变体与 LSTM/GRU 基线放进**同一个 rollout 接口**下比较，**并强制同时报"开环多步 rollout 误差"与"闭环任务代价"两个轴**。

**(c) 提供哪个新 ablation axis（🔴 本轮最重要的一条）**：

> **"开环预测误差排名 vs 闭环任务代价排名"的一致性轴** —— 对每个变体同时报这两个排名，**并报告排名是否翻转**。

论文在 $n_h=64$ 给出了直接翻转的实例（LSTM 开环领先 → 跟踪代价最差）。**本仓至今所有 bench 只报"精度"**（11-22 记录的"本仓 bench 至今只有精度"已升级为"精度/时间/显存三元对照"，但**仍然没有"开环 vs 闭环"这个正交轴**）。本篇证明这个轴能独立地翻转结论，**因此本仓现有的所有单轴结论都应被视为"只在一个轴上成立"**。

**附带的两条可执行纪律**：
1. **checkpoint 间标准差必须与均值同权报告**（Table I 里 LSTM ±172.50 vs LTC ±2.74，差 60 倍）——本仓 bench 多为单 seed 报告，**这条的优先级应高于继续加新变体**。
2. **失败率 / 完成率必须与代价同表报告**（NODE $n_h=64$ 只完成 20/500 却被写成 cost 3563）。

**Verdict**:
- **对"液态网络作为紧凑 rollout 模型"** → **TARGET-POSITIVE**（在 $n_h=8$、短时域 MPPI、共享控制器条件下，CfC/LTC 在开环精度、跨 checkpoint 方差、SITL 完成率、真机部署四个轴上同时占优，且真机 RMSE 低 19%）。
- **对"连续时间机制本身带来收益"** → **TARGET-DEPENDENT-WITH-NUANCE**：本篇**无法支撑**该主张，因为 (i) CfC 未使用物理 $\Delta t$、(ii) 输入均匀采样、(iii) 解析基线在激进机动下仍优于全部学习模型、(iv) $n_h$ 与训练数据量不可分离。**"液态更好"在本篇里最可能是"小隐状态 + 闭式门控更新 + 训练分布匹配"的结果，而非"连续时间归纳偏置"的结果。**
- **对"本仓既有结论"** → **TARGET-NEGATIVE-WITH-NUANCE**：本篇的方法论要求（开环/闭环双轴、跨 checkpoint 方差、完成率同表）**反向收紧了本仓的结论口径**——本仓所有只报单轴精度的 bench 结论都应降级为"仅在该轴上成立"。
