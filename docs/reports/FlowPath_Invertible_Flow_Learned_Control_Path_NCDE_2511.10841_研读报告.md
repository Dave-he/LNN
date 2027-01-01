---
title: FlowPath: Learning Data-Driven Manifolds with Invertible Flows for Robust Irregularly-sampled Time Series Classification
date: 2025-11
tags: [LNN, Neural-CDE, 连续时间, 不规则采样, 可逆流, 路径几何, 消融纪律]
---

# 研读报告：FlowPath — 用可逆流学习 Neural CDE 的控制路径几何

## 1. 元数据

- **论文标题**：FlowPath: Learning Data-Driven Manifolds with Invertible Flows for Robust Irregularly-sampled Time Series Classification
- **作者**：YongKyung Oh（UCLA, Medical & Imaging Informatics Group）, Dong-Young Lim（UNIST, 工业工程系 + AI 研究生院, 通讯）, Sungil Kim（UNIST, 工业工程系 + AI 研究生院, 通讯）
- **机构**：University of California, Los Angeles（UCLA）；Ulsan National Institute of Science and Technology（UNIST，韩国）
- **发表时间**：AAAI 2026（版权页 "Copyright © 2026, AAAI"）；arXiv:2511.10841，**v1 2025-11，v3 2026-06-30**（cs.LG）
- **代码**：https://github.com/yongkyung-oh/FlowPath （主体）；可逆流组件复用 https://github.com/mbilos/neural-flows-experiments
- **本地 PDF**：[papers/2511.10841/2511.10841.pdf](../../papers/2511.10841/2511.10841.pdf) ／ 纯文本 [papers/2511.10841/2511.10841.txt](../../papers/2511.10841/2511.10841.txt)（2173 行，含正文 + 完整补充材料）
- **arXiv**：https://arxiv.org/abs/2511.10841
- **关联概念**：Neural CDE（Kidger 2020, NeurIPS）/ Neural Flow（Bilos 2021, NeurIPS）/ Normalizing Flow（RealNVP, FFJORD）/ Coupling Flow / 谱归一化可逆残差 / 分裂路径积分（rough path, Morrill 2021）/ Adjoint 敏感方法 / Liouville 方程 / Rademacher 复杂度泛化界 / Wilcoxon 符号秩检验 + Holm-Bonferroni 校正
- **本仓定位**：**一篇"家族外"论文——它既不含 LTC/CfC 基线，也不属于液态谱系**。它对本仓的价值**不在于"液态网络更好"的证据**（那条链它一条都不提供），而在于**提供了一条本仓至今空白的建模维度：控制路径（控制信号的几何）本身是可学习对象**。它同时是本仓**"关键词命中 ≠ 液态证据"纪律的高质量教学样本**：标题里的 "Flow" 是归一化流（可逆流），**不是** Liquid Flow。

---

## 2. 核心问题

不规则采样时间序列（ISTS）的连续时间建模，长期被一个未被言明的前提绑住：**输入序列必须先被"连成一条路"，才能驱动动力学**。Neural ODE（Chen 2018）从初值 $z(0)$ 出发积分，其连续性只解决"时间点不等距"，并不解决"新观测到达后如何续接"；Neural CDE（Kidger 2020）把输入时间序列表示成一条连续控制路径 $X(t)$，令隐藏状态以 Riemann–Stieltjes 积分沿这条路径演化 $z(t)=z(0)+\int_0^t f(\tau,z(\tau))\,dX(\tau)$，从而能对"整条输入流"连续响应。**但路径 $X(t)$ 怎么来？** 通行做法是固定插值——线性或三次样条（Morrill et al. 2021）。论文引用 Morrill et al. (2022)《On the Choice of Interpolation Scheme for Neural CDEs》指出：插值方案是一个**敏感的超参**，没有任何单一方法在所有任务上最优。这构成一个**结构性缺陷**：无论插值细节怎么调，你始终在**预设**"缺失点之间的数据流应该长什么样"这一几何假设，而这个假设恰恰在**高缺失率下最不可能成立**——缺失本身破坏了时间序列的连续结构（原文：raw observation "includes how missing values create discontinuities and distortions"）。

第二个缺口在**已学路径的合法性**。已有工作用无约束网络替换固定插值：EXIT（Jhin 2022, WWW）与 LEAP（Jhin 2023, AAAI）用编码器–解码器学路径，ANCDE（Jhin 2024）用注意力重加权时间贡献。论文承认这些方法"enhance flexibility"，但指出"**may introduce instability when the learned path lacks structural constraints**"——一个自由的 MLP 路径可以任意拟合稀疏观测点，从而**过拟合观测点本身**而不是底层流形结构。作者由此提出一个反直觉立场：**在稀疏观测下的鲁棒分类任务里，"保持输入数据拓扑不被任意改变"这个约束，比"允许轨迹相交/打结"这种灵活性更有价值**（补充材料《Perspectives on NDEs' Robustness and Manifold Learning》明确把这写成一种建模取舍，与追求最大灵活性的 Characteristic Neural ODE（Xu 2023）形成对照）。

第三个缺口是**机制与证据的错配**。Neural Flow（Bilos 2021）证明可以**直接参数化** ODE 解的微分同胚 $F(t,x(0);\theta_F)$，从而绕开数值求解器；但它定位是端到端连续归一化流（生成建模），不是时序判别模型。FlowPath 的核心想法就是**把这两件互补的事拼起来**：不把 Neural Flow 当最终模型，而把它当作**控制路径的构造器**——用可逆流学出 $\Phi(t)=F(t,x(0);\theta_F)$，再让标准 Neural CDE 动力学在这条学出来的路径上演化。

---

## 3. 方法论与核心思路

### 3.1 总体架构

```
 不规则观测 (t_j, x_j), t_j 不等距, 部分缺失
        │
        ├─ x(0) 最早可用观测
        ▼
 ┌──────────────────────────────────────────────┐
 │  可逆神经流 F(t, ·; θ_F)  (ResNet / GRU / Coupling)  │
 │  Φ(t) = F(t, x(0); θ_F)  ← 学出来的控制路径 (manifold) │
 │  约束: F 对第二参数是 C¹-微分同胚 (diffeomorphism)     │
 └──────────────────────────────────────────────┘
        │  Φ̇(t)  (数值求解器视为已知函数)
        ▼
 ┌──────────────────────────────────────────────┐
 │  隐藏状态 z(t) ∈ R^{d_z}                      │
 │  ż(t) = f(t, z(t); θ_f) · Φ̇(t),  z(0)=h(x(0))  │
 │  (Euler / Euler–Maruyama; adjoint 反向积分求梯度)    │
 └──────────────────────────────────────────────┘
        │  z(T)
        ▼
   MLP 分类头  ŷ = MLP(z(T); θ_MLP)  →  交叉熵损失
```

**关键设计点**：$\dot\Phi(t)$ 在实现中被当成**已知函数**（神经网络的输出），因此状态积分退化为标准 ODE 前向求解；路径的"学习"通过 $\theta_F$ 与 $\theta_f$ 一起经 adjoint 反向传播完成（补充材料 Algorithm 1：$a(t)$ 反向积分，$\partial L/\partial\theta=\int_0^T a(t)^\top\partial_\theta[f(t,z(t);\theta_f)\dot\Phi(t;\theta_F)]\,dt$）。

### 3.2 核心模块：可逆流构造控制路径 $\Phi(t)=F(t,x(0);\theta_F)$（Eq. 1）

论文给定 $F:[0,T]\times\mathbb{R}^{d_x}\to\mathbb{R}^{d_x}$ 为神经网络参数化，**要求 $F$ 关于第二个参数是微分同胚**（依 Bilos 2021）。控制路径定义为

$$\Phi(t)=F\bigl(t,\ x(0);\ \theta_F\bigr) \tag{1}$$

其中 $x(0)\in\mathbb{R}^{d_x}$ 是该条不规则序列**最早可用观测**。三种实现（补充材料《Design of Flow Model》），全部继承自 Bilos 2021 / Brouwer 2019 / RealNVP：

- **ResNet Flow**：$F(t,z)=z+\varphi(t)f(t,z)$，可逆性由**谱归一化**保证（Behrmann 2019）。
- **GRU Flow**：$F(t,z)=z+\varphi(t)\bigl(1-f_1(t,z)\bigr)\odot\bigl(f_2(t,z)-z\bigr)$，通过细心的门控约束保可逆。
- **Coupling Flow**：把 $z$ 拆成 $d_1\cup d_2$，$F(t)_{d_1}=z_{d_1}\exp\!\bigl(u(t,z_{d_2})\varphi_u(t)\bigr)+v(t,z_{d_2})\varphi_v(t)$，Jacobian 可高效计算。

实现上用 **Hutchinson 迹估计器**（Hutchinson 1989）做 Jacobian 相关计算以降开销。

### 3.3 核心模块：Riemann–Stieltjes 积分动力学（Eq. 2–3）

$$\boxed{\ z(t)=z(0)+\int_0^t f\bigl(\tau, z(\tau);\theta_f\bigr)\, d\Phi(\tau)\ } \tag{2}$$

其等价的 ODE 形式为

$$\dot z(t)=f\bigl(t, z(t);\theta_f\bigr)\,\dot\Phi(t), \qquad z(0)=h\bigl(x(0)\bigr) \tag{3}$$

其中 $h:\mathbb{R}^{d_x}\to\mathbb{R}^{d_z}$ 为嵌入层，$\dot\Phi$ 表示 $d\Phi/dt$。论文指出：**$\Phi$ 的光滑性假设保证时间上的 Lipschitz 连续性，可逆性则保证分布保持变换**；由于 $\Phi$ 是微分同胚，$t\mapsto\Phi(t)$ 存在良定义的逆与 Jacobian，从而支撑存在唯一性与万能逼近等理论保证。

### 3.4 三条理论性质（正文 Thm 1–3，补充材料给出完整证明）

**Theorem 1（概率密度保持）**：设 $\Phi(t)$ 是 $C^1$-微分同胚，$f$ 关于 $z$ Lipschitz，则隐状态的对数密度演化满足

$$\frac{d}{dt}\log p\bigl(z(t)\bigr)=-\operatorname{div}_z\Bigl(f\bigl(t,z(t)\bigr)\dot\Phi(t)\Bigr) \tag{4}$$

即"瞬时对数密度的变化**完全由受控动力学的散度驱动**"，因此 $\Phi$ 既不塌缩也不任意扩张概率质量。证明走 Liouville 方程连续性 $\partial_t p+\nabla_z\cdot(pv)=0$（$v=f\dot\Phi$）；由于 $v$ 在紧域 $[0,T]\times\mathbb{R}^{d_z}$ 上对 $z$ 是 $C^1$，其散度有界，故密度在有限时间内既不趋于 0 也不趋于 $\infty$。

**Theorem 2（解的存在唯一性）**：固定 $\theta_f$，$f(t,\cdot;\theta_f)$ 对 $t$ 连续、对 $z$ Lipschitz，$\Phi(t)$ 在 $[0,T]$ 上连续可微，则对任意 $z(0)$ 存在唯一连续解。证明：令 $M_\Phi=\sup_{t}\|\dot\Phi(t)\|<\infty$，则 $\|v(t,z_1)-v(t,z_2)\|\le L_fM_\Phi\|z_1-z_2\|$，套 Picard–Lindelöf。

**万能逼近（正文非定理形式）**：在 $\Phi$ 为 $C^1$-微分同胚、$f$ Lipschitz 下，可选 $f$ 使 $\sup_t\|f(t,z(t))-\dot\Phi(t)^{-1}\dot u(t)\|<\varepsilon'$，代入动力学积分得 $\sup_t\|z(t)-u(t)\|\le\varepsilon'\bigl(\sup_s\|\dot\Phi(s)\|\bigr)T$。由于 $\sup\|\dot\Phi\|$ 与 $T$ 有限，FlowPath 可在任意容差内逼近任意光滑轨迹。

**Theorem 3（泛化界）**：设 $\Phi(\cdot;\theta_F)$ 是微分同胚且 $\sup_t\|\dot\Phi(t)\|\le M_\Phi$，$f$ 对隐状态 $L_f$-Lipschitz，$\mathcal{F}_\Theta$ 为所有此类 FlowPath 预测器组成的类。若 $\hat f=\arg\min_{f\in\mathcal{F}_\Theta}R_{\mathrm{emp}}(f)$，则对任意 $\delta>0$，以至少 $1-\delta$ 的概率

$$\bigl|R_{\mathrm{true}}(\hat f)-R_{\mathrm{emp}}(\hat f)\bigr|\le \frac{\alpha}{\sqrt n}+\sqrt{\frac{\ln(1/\delta)}{2n}}$$

$\alpha$ 依赖 $\ell$（损失 Lipschitz）、$L_f$、$M_\Phi$。证明链：$\Delta z$ 分裂 → Grönwall 得 $\|\Delta z(T)\|\le A\|\Delta\theta\|$ → $\mathcal{F}_\Theta$ 对 $\theta$ 是 $L$-Lipschitz → 覆盖数 $\le(1+LD/\eta)^d$ → Dudley 熵积分 → $\mathrm{Rad}(\mathcal{F}_\Theta)=O(LD\sqrt{d/n})=:\kappa/\sqrt n$ → 对称化 + McDiarmid，$\alpha=2\kappa$。

### 3.5 与 LTC / CfC / 传统 Neural ODE / GRU-D 的关系（**家族区分，必须写清**）

> 🔴 **本节是本仓引用纪律的核心。FlowPath 与本仓主线的 LTC/CfC 不是同一族，两者不能互相当证据。**

| 模型 | 状态动力学形式 | "动态"来源 | 求解器 | 是否有"路径几何"自由度 |
|---|---|---|---|---|
| **GRU-D**（Che 2018） | $h_{k+1}=\Psi(h_k,x_{k+1},\Delta t_k)$，离散更新 + 衰减/插补 | **不是**时间演化，只是离散近似 | 无 | ❌ |
| **Neural ODE**（Chen 2018） | $\dot z=f(t,z),\ z(0)=h(x(0))$ | 连续时间积分 | 有 | ❌（无控制路径） |
| **LTC**（Hasani 2021） | $\dot z=-z/\tau+f(x)W_x$，**输入依赖可变时间常数 $\tau(x)$** | 时间常数由输入决定 | 闭式/半闭式递推（离散步 + $\Delta t$ 缩放） | ❌ |
| **CfC**（Hasani 2022） | LTC 的闭式连续深度解，无求解器 | 同上 | 无（闭式一步） | ❌ |
| **NCP**（Lechner 2020） | 固定 $\tau$ + 稀疏接线 | 稀疏拓扑 | ODE 数值解 | ❌ |
| **Neural CDE**（Kidger 2020） | $z(t)=z(0)+\int_0^t f(\tau,z(\tau))\,dX(\tau)$，$X$ 由固定插值构造 | 沿路径的连续积分 | 有 | ✅（但**路径固定**） |
| **Neural RDE**（Morrill 2021） | 粗糙路径 + signature 变换 | 路径的迭代积分特征 | 有 | ✅（路径固定，特征增强） |
| **FlowPath**（本文） | 同 Neural CDE，但 $X\to\Phi=F(t,x(0);\theta_F)$ 由**可逆流学出** | 同上 + **路径本身可学** | 有 | ✅ **且可学** |

**结论**：FlowPath 的"连续时间"是 **Riemann–Stieltjes 路径积分**（Neural CDE 路线）；**不是** LTC/CfC 的"输入依赖可变时间常数 $\tau$ 的 ODE 闭式解"路线。论文**全文零 LTC/CfC 基线**，因此：① 本篇**不能**作为"液态网络在 ISTS 上更好"的任何形式证据；② 本篇**不能**与本仓任何 CfC bench 结果并列比较；③ 本篇**能**提供的是"**在连续时间动力学之上，控制路径的几何是一个独立的、可学习、可加约束的建模维度**"这一**方法论**及该维度上的**消融范式**。

另需注明：FlowPath 与 Neural Flow（Bilos 2021）**互补而非等价**。Neural Flow 端到端参数化解映射、**不需要求解器**；FlowPath 把 Neural Flow 降格为路径构造器，**仍需数值求解 Eq. 2/3**（原文："In practice, numerical solvers treat $\dot\Phi(t)$ as a known function ... and integrate $\dot z(t)$ forward in time"）。这在实测数字上留痕——把 Neural Flow 当端到端模型在 18 数据集上只有 **0.533 平均准确率**，远低于 Neural CDE 的 0.667。

---

## 4. 核心公式提取

| 编号 | 公式 | 含义 |
|---|---|---|
| Eq. (1) | $\Phi(t)=F\bigl(t,\ x(0);\ \theta_F\bigr)$ | **可逆流构造控制路径**：$F$ 关于 $x$ 是 $C^1$-微分同胚；$x(0)$ 为最早可用观测；替代固定样条插值 |
| Eq. (2) | $z(t)=z(0)+\displaystyle\int_0^t f\bigl(\tau, z(\tau);\theta_f\bigr)\,d\Phi(\tau)$ | **Riemann–Stieltjes 积分动力学**：隐状态沿学出来的路径演化（Neural CDE 骨架） |
| Eq. (3) | $\dot z(t)=f\bigl(t,z(t);\theta_f\bigr)\,\dot\Phi(t),\quad z(0)=h(x(0))$ | **等价的 ODE 形式**：$\dot\Phi$ 视为已知函数，数值求解器前向积分 |
| Eq. (4) | $\dfrac{d}{dt}\log p\bigl(z(t)\bigr)=-\operatorname{div}_z\Bigl(f\bigl(t,z(t)\bigr)\dot\Phi(t)\Bigr)$ | **Thm 1 概率密度保持**：对数密度变化由受控动力学散度驱动，$\Phi$ 不塌缩/不任意扩张概率质量 |
| Thm 2 | $\exists!\ z(t)=z(0)+\int_0^t f(s,z(s);\theta_f)\,d\Phi(s)$ | **存在唯一性**：$f$ 对 $t$ 连续、对 $z$ Lipschitz + $\Phi\in C^1$ ⇒ Picard–Lindelöf |
| 万能逼近 | $\sup_t\|z(t)-u(t)\|\le\varepsilon'\bigl(\sup_s\|\dot\Phi(s)\|\bigr)T$ | 任意光滑目标轨迹可在任意容差内逼近（依赖 $\Phi$ 为 $C^1$-微分同胚 + $f$ Lipschitz） |
| Thm 3 | $\bigl|R_{\mathrm{true}}(\hat f)-R_{\mathrm{emp}}(\hat f)\bigr|\le \dfrac{\alpha}{\sqrt n}+\sqrt{\dfrac{\ln(1/\delta)}{2n}}$ | **泛化界**：$\alpha$ 依赖 $\ell$、$L_f$、$M_\Phi=\sup_t\|\dot\Phi(t)\|$；经 Rademacher 复杂度 + McDiarmid 集中不等式 |
| 流架构 A | $F(t,z)=z+\varphi(t)f(t,z)$ | ResNet Flow；可逆性由**谱归一化**保证 |
| 流架构 B | $F(t,z)=z+\varphi(t)(1-f_1(t,z))\odot(f_2(t,z)-z)$ | GRU Flow；门控约束保可逆 |
| 流架构 C | $F(t)_{d_1}=z_{d_1}\exp\bigl(u(t,z_{d_2})\varphi_u(t)\bigr)+v(t,z_{d_2})\varphi_v(t)$ | Coupling Flow；Jacobian 可高效计算 |
| Adjoint | $\dot a(t)=-a(t)^\top\dfrac{\partial}{\partial z}\Bigl[f(t,z(t);\theta_f)\dot\Phi(t;\theta_F)\Bigr]$，$\partial L/\partial\theta=\int_0^T a(t)^\top\partial_\theta[f\dot\Phi]\,dt$ | 反向伴随状态，降低显存（补充材料 Algorithm 1） |

---

## 5. 关键成果与贡献

### 5.1 主结果（18 个 UEA&UCR 数据集 × 4 种缺失率，5 次迭代平均）

**实验口径（引用时必须一起带上）**：18 个 UEA&UCR 数据集（sktime 库），三域各 6 个（Motion & HAR / ECG & EEG / Sensor）；人为注入 30%/50%/70% 随机缺失得到三个派生集，加原始数据共 4 种设定；序列长度统一缩放到最长序列长度；**70/15/15** 训练/验证/测试切分；指标跨 **5 次迭代**平均；超参在**原始数据集**上调好后**固定套用到缺失场景**（不按缺失率重调）。硬件：Ubuntu 22.04 + Xeon Gold 6242 + A100 40GB。

**Table 1（18 数据集平均准确率，括号内为跨数据集/场景标准差）**：

| 方法 | Regular | 30% Missing | 50% Missing | 70% Missing | Average | Avg Rank |
|---|---|---|---|---|---|---|
| **FlowPath** | **0.731 (0.083)** | **0.743 (0.091)** | **0.726 (0.084)** | **0.718 (0.090)** | **0.730 (0.087)** | **3.5** |
| DualDynamics | 0.724 (0.090) | 0.720 (0.088) | 0.691 (0.091) | 0.697 (0.098) | 0.708 (0.092) | 4.8 |
| Neural CDE | 0.681 (0.073) | 0.672 (0.068) | 0.661 (0.070) | 0.652 (0.091) | 0.667 (0.075) | 7.1 |
| ANCDE | 0.662 (0.083) | 0.661 (0.083) | 0.639 (0.080) | 0.631 (0.073) | 0.649 (0.080) | 7.2 |
| GRU-ODE | 0.663 (0.072) | 0.661 (0.069) | 0.664 (0.069) | 0.659 (0.081) | 0.662 (0.073) | 6.7 |
| Neural RDE | 0.649 (0.082) | 0.648 (0.071) | 0.633 (0.078) | 0.607 (0.079) | 0.634 (0.078) | 7.7 |
| GRU | 0.674 (0.080) | 0.639 (0.065) | 0.611 (0.076) | 0.606 (0.088) | 0.633 (0.077) | 7.8 |
| GRU-Δt | 0.629 (0.065) | 0.636 (0.069) | 0.651 (0.068) | 0.649 (0.074) | 0.641 (0.069) | 7.7 |
| ODE-RNN | 0.652 (0.085) | 0.632 (0.076) | 0.626 (0.086) | 0.653 (0.059) | 0.641 (0.076) | 6.8 |
| GRU-D | 0.593 (0.088) | 0.579 (0.087) | 0.580 (0.075) | 0.599 (0.062) | 0.588 (0.078) | 9.7 |
| EXIT | 0.595 (0.087) | 0.580 (0.088) | 0.578 (0.086) | 0.564 (0.072) | 0.579 (0.083) | 9.7 |
| ODE-LSTM | 0.566 (0.074) | 0.518 (0.069) | 0.501 (0.068) | 0.474 (0.068) | 0.515 (0.070) | 11.5 |
| LSTM | 0.588 (0.067) | 0.552 (0.075) | 0.516 (0.073) | 0.505 (0.067) | 0.540 (0.071) | 10.1 |
| Neural Flow | 0.530 (0.069) | 0.531 (0.072) | 0.537 (0.073) | 0.535 (0.082) | 0.533 (0.074) | 10.2 |
| LEAP | 0.490 (0.062) | 0.459 (0.070) | 0.466 (0.074) | 0.451 (0.074) | 0.466 (0.070) | 13.0 |
| RNN | 0.560 (0.072) | 0.484 (0.075) | 0.471 (0.082) | 0.453 (0.068) | 0.492 (0.074) | 12.6 |

**读表要点（务必带口径）**：

- FlowPath 在**四种设定下均为最高平均准确率**（0.731 / 0.743 / 0.726 / 0.718），四设定平均 0.730，平均秩 3.5。
- 相对最强基线 DualDynamics（同课题组 AAAI-25 前作）：四设定平均 **+2.2 pt**（0.730 vs 0.708）。**逐设定并不一致**：Regular 0.731 vs 0.724（+0.7pt）、30% 0.743 vs 0.720（+2.3pt）、50% 0.726 vs 0.691（+3.5pt）、70% 0.718 vs 0.697（+2.1pt）——**收益确实随缺失率放大，符合"连续时间机制收益归因于不规则/缺失输入"这条本仓纪律**。
- 相对 Neural CDE（同族、固定样条路径）：四设定平均 **+6.3 pt**（0.730 vs 0.667），逐设定 +5.0 / +7.1 / +6.5 / +6.6 pt。
- **Table 2（对 DualDynamics 的逐数据集配对比较，18 数据集）** Wins/Ties/Losses = Regular 8/2/8，30% 11/1/6，50% 11/2/5，70% 10/1/7，全设定合计 40/6/26。原文措辞："Performance is similar in the regular setting, but our model gains more wins as the missing rate increases."
- **"统计显著"的检验方式（Table 13）**：FlowPath 与每个基线在 4 个缺失档 + 1 个汇总档上做**单侧 Wilcoxon 符号秩检验**（Demšar 2006），**Holm-Bonferroni 多重比较校正**，在**校正后 $p<0.05$** 判显著（Benavoli 2016）。表中格式 "Wins/Ties/Losses(\*)"，带 \* 为校正后显著。
  - 🔴 **对 DualDynamics：Regular 8/2/8、30% 11/1/6、50% 11/2/5、70% 10/1/7 —— 四个单档位均无 \*（未达校正后显著）**，只有**全设定汇总 40/6/26(\*)** 显著。
  - 对 Neural CDE：Regular 12/1/5（**无 \***）、30% 16/1/1(\*)、50% 13/1/4(\*)、70% 16/0/2(\*)、汇总 57/3/12(\*)。
  - 对 GRU / GRU-Δt / ODE-RNN / GRU-ODE 也存在单档位不显著（如 GRU Regular 12/0/6 无 \*、70% 14/0/4 无 \*）。
  - ⇒ **引用"统计显著"必须区分"单档位显著"与"汇总档显著"：对最强基线 DualDynamics，摘要里的 "statistically significant improvements" 只在跨全部设定的汇总口径下成立。**

**Table 3（消融：Neural CDE / +MLP 非可逆学路径 / FlowPath）**：

| 设置 | Regular | 30% | 50% | 70% | Average |
|---|---|---|---|---|---|
| Neural CDE（固定样条路径） | 0.681 (0.073) | 0.672 (0.068) | 0.661 (0.070) | 0.652 (0.091) | 0.667 (0.075) |
| + MLP（非可逆学路径） | 0.705 (0.077) | 0.700 (0.084) | 0.695 (0.091) | 0.655 (0.084) | 0.689 (0.084) |
| **FlowPath（可逆流路径）** | **0.731 (0.083)** | **0.743 (0.091)** | **0.726 (0.084)** | **0.718 (0.090)** | **0.730 (0.087)** |

补充材料 Table 9 给出三种流架构单独结果：**ResNet Flow** 0.705/0.724/0.697/0.693（平均 0.705）、**GRU Flow** 0.715/0.713/0.701/0.681（平均 0.702）、**Coupling Flow** 0.713/0.720/0.708/0.691（平均 0.708）。

> 🔴 **一个必须写明的口径**：Table 1 的 "FlowPath" 行是**每个数据集在三种流架构中择优后的结果**（补充材料："we optimize the best flow model for each dataset"），而 "with ResNet/GRU/Coupling Flow" 三行是**固定单一架构**的平均。⇒ **头条数字 0.730 含一个"每数据集模型选择"的 oracle 增益**；单一架构的诚实数字是 0.702–0.708（与 DualDynamics 的 0.708 已基本持平）。引用 0.730 时必须标注这一点。

**Table 10/11/12（分域）——三域中 FlowPath 并非全域领先**：

| 域 | FlowPath 平均 | Neural CDE 平均 | +MLP 平均 | DualDynamics 平均 | FlowPath 平均秩 |
|---|---|---|---|---|---|
| Motion & HAR（Table 10） | **0.781** | 0.733 | 0.734 | 0.706 | 2.6（最佳） |
| ECG & EEG（Table 11） | 0.701 | 0.624 | 0.654 | **0.710** | 3.4（DualDynamics 5.2） |
| Sensor（Table 12） | 0.707 | 0.643 | 0.677 | **0.708** | 4.4（DualDynamics 4.3） |

⇒ **ECG & EEG 域 FlowPath 略低于 DualDynamics（0.701 vs 0.710）；Sensor 域几乎持平（0.707 vs 0.708，秩也略逊 4.4 vs 4.3）。FlowPath 的优势集中在 Motion & HAR 域。** 正文"consistently ranks among the top-performing models"的措辞比"全面最优"更准确。

**真实世界数据集一：PAMAP2（HAR，传感器 dropout）**

预处理沿用 Zhang et al. (2022) / Raindrop：9 人取前 8 人，600 秒窗口 50% 重叠切段，得 **5333 段、8 类活动、17 个传感器模态、100 Hz**；每段**随机删掉 60% 数据点**（掩码跨实验固定）→ 再按 10%–50% 随机移除部分传感器（测试样本中被移除传感器的观测全部置零）。

**Table 4（F1，与 Neural CDE 及四种路径方案对比）**：

| 传感器 dropout | Neural CDE (Spline) | + MLP | FlowPath ResNet | FlowPath GRU | FlowPath Coupling |
|---|---|---|---|---|---|
| 0% | 95.0 ±0.4 | 93.9 ±0.4 | 94.6 ±0.5 | **95.6 ±0.2** | 94.8 ±0.2 |
| 10% | 87.3 ±1.3 | 86.4 ±1.0 | 87.2 ±0.3 | **88.3 ±0.4** | 87.4 ±0.3 |
| 20% | 76.8 ±0.6 | 75.1 ±0.8 | **79.3 ±1.0** | 79.1 ±1.9 | 77.8 ±0.6 |
| 30% | 67.1 ±1.9 | 68.2 ±0.8 | **71.4 ±0.7** | 70.0 ±0.7 | 70.2 ±1.0 |
| 40% | 57.7 ±1.6 | 58.8 ±2.8 | **65.9 ±1.9** | 59.6 ±1.0 | 60.8 ±1.1 |
| 50% | 51.6 ±1.0 | 50.7 ±2.0 | **57.9 ±0.2** | 54.1 ±1.0 | 54.2 ±3.1 |

- 规律：**缺失越重，可逆流方案优势越大**（50% dropout：ResNet 57.9 vs Spline 51.6，**+6.3 F1**）；而在 0%/10% 轻度缺失时 **MLP 方案反而低于固定样条**（93.9 vs 95.0），说明"无约束学路径"在低缺失下是**净负担**——与本仓"连续时间机制收益归因于不规则/缺失输入"的纪律完全一致。
- **Table 5（全传感器、原始不规则采样）**：FlowPath **Accuracy 94.8±0.2 / Precision 95.8±0.4 / Recall 95.5±0.2 / F1 95.6±0.2**；Neural CDE 94.2/95.2/94.8/95.0；CoFormer 91.2；TITD 90.7；Raindrop 88.5；DGM2-O 82.4；Transformer 83.5；GRU-D 83.3；mTAND 74.6；SeFT 67.1。
- **Table 6 / 15（传感器 dropout 10%–50%）**：Accuracy FlowPath 86.6 / 77.0 / 67.3 / 58.1 / 52.0 vs Neural CDE 85.8 / 74.4 / 65.5 / 55.8 / 49.9；F1 FlowPath 88.3 / 79.1 / 70.0 / 59.6 / 54.1 vs Neural CDE 87.3 / 76.8 / 67.1 / 57.7 / 51.6。**缺口随 dropout 率单调扩大**（Accuracy 差 +0.8 → +2.6 → +1.8 → +2.3 → +2.1 pt；F1 差 +1.0 → +2.3 → +2.9 → +1.9 → +2.5 pt）。
- ⚠️ **一处表间不自洽（复算时发现）**：补充材料 Table 15 中 Raindrop 在 0% 缺失档记为 **74.3±3.8 / 75.6±2.1 / 77.9±2.8 / 76.6±2.8**，而正文 Table 5 中 Raindrop 同一指标记为 **88.5±1.5 / 89.9±1.5 / 89.9±0.6 / 89.8±1.0**；Table 15 这组数字与 Table 5 中 **IP-Net 行**（74.3±3.8 / 75.6±2.1 / 77.9±2.8 / 76.6±2.8）**逐位相同** ⇒ 高度疑似补充材料 Table 15 的 Raindrop 0% 单元格被 **IP-Net 行覆盖（copy-paste 错误）**。不影响 FlowPath 自身数字（两表一致），但说明 **补充材料 Table 15 的基线 0% 列不可直接引用**。

**真实世界数据集二：PhysioNet Sepsis（补充材料，AUROC）**

数据集：40,335 名患者、34 个时序变量；遵循 Kidger et al. (2020) 协议，分别在**有/无 observation intensity (OI)** 两种设定下报 AUROC。

| 方法 | With OI | Without OI |
|---|---|---|
| Neural CDE | 0.880 ±0.006 | 0.776 ±0.009 |
| ANCDE | 0.900 ±0.002 | 0.823 ±0.003 |
| EXIT | 0.913 ±0.002 | 0.836 ±0.003 |
| DualDynamics | 0.918 ±0.003 | 0.873 ±0.004 |
| Neural SDE | 0.799 ±0.007 | 0.796 ±0.006 |
| Neural LSDE | 0.909 ±0.004 | 0.879 ±0.008 |
| Neural LNSDE | 0.911 ±0.002 | 0.881 ±0.002 |
| Neural GSDE | 0.909 ±0.001 | **0.884 ±0.002** |
| **FlowPath – ResNet** | **0.919 ±0.005** | 0.869 ±0.006 |
| **FlowPath – GRU** | 0.918 ±0.005 | 0.870 ±0.005 |
| **FlowPath – Coupling** | 0.916 ±0.006 | 0.866 ±0.002 |

> 🔴 **口径警告**：正文写 "FlowPath variants achieve the highest or near-highest AUROC among all baselines"，但**这只在 With OI 设定下成立**。**Without OI（更难、更贴近部署）设定下，FlowPath 三个变体（0.866–0.870）全部低于 Neural GSDE（0.884）、LNSDE（0.881）、LSDE（0.879）和 DualDynamics（0.873）**，仅排第 5–7 位。引用"最高/接近最高 AUROC"必须带上 OI 条件。

### 5.2 机制分析

**Fig. 1 / Fig. 2（BasicMotions 定性收敛）** 'BasicMotions'（80 样本 / 4 类 / 6 维 / 长度 100），比较 RNN、GRU-Δt、GRU-D、ODE-LSTM、Neural CDE、ANCDE、Neural Flow、FlowPath。**Regular 与 50% Missing 两种设定下，FlowPath 一致取得最低损失、最高准确率，收敛更快更稳**。原文挂钩理论：Thm 2 的适定性贡献训练稳定性，Thm 3 的泛化能力说明强经验性能可迁移到未见测试数据。（Fig. 1/2 只给曲线，**未给具体数值**；BasicMotions 每 0.1 秒采样、持续 10 秒，与 Table 8 记录的长度 100 一致。）

**Fig. 3（三种路径构造定性对比，BasicMotions + 50% 缺失）**：(a) 原始稀疏观测；(b) **非可逆 MLP 路径**——"exhibiting a biased curve toward the observed points"，过拟合稀疏点、路径无序；(c) **FlowPath 可逆路径**——更结构化、更稳定的流形。**作者明确声明目标不是重建真实路径**："Our goal is not to reconstruct the exact path but to learn a meaningful continuous representation $\Phi(t)$ for classification."

**Fig. 4（相空间投影）**：非对角为相空间轨迹、对角为边缘直方图。稀疏观测（灰）因缺失失去时间连续性；MLP 路径（红）不稳定且偏离原始几何（黑），疑似过拟合观测点；FlowPath（蓝）保持更平滑连贯的轨迹。

**Fig. 5 / Fig. 6 / Fig. 12 / Fig. 13（KDE 分布对齐）**：Fig. 5 为 1D/2D 核密度估计，FlowPath（蓝）在边缘空间与联合空间都比 MLP（红）更贴近原始分布（黑）；Fig. 6 给出 Dim1–Dim2 的 2D KDE 四联图（原始 / 稀疏观测 / MLP / Flow）；Fig. 12/13 为补充材料中 BasicMotions + 50% 缺失的 6 维完整版。⚠️ Fig. 13 原文自陈很克制："**While this does not imply full recovery of the underlying distribution, it indicates that FlowPath better approximates its underlying structure under sparse sampling.**" ⇒ **这是"更好逼近"，不是"恢复"，引用时不要拔高。**

**Fig. 7（性能–计算量权衡）**：横轴 $\log_{10}$(参数量) 约 3.5–5.5（约 $3\times10^3$–$3\times10^5$ 参数），纵轴准确率；对比 Neural CDE、Neural CDE + MLP、FlowPath(ResNet/GRU/Coupling)。结论："FlowPath variants consistently outperform the Neural CDE baseline **at matched parameter counts**, with performance gaps widening under higher missingness." ⚠️ **具体参数量与准确率数值未给表格（只有图），不可引用具体数字**；论文亦未报告训练时间 / 显存占用。

### 5.3 贡献清单

1. **把"控制路径几何"从固定先验提升为可学习对象**，并用**可逆性（微分同胚）作为结构约束**——这是核心方法论贡献，也是与 EXIT/LEAP/ANCDE 等"无约束学路径"路线的分界线。
2. **给出三条配套理论**：概率密度保持（Thm 1，Liouville 展开 + 散度有界性）、解的存在唯一性（Thm 2，Picard–Lindelöf）、以及带 Rademacher 复杂度推导的**泛化界**（Thm 3），并论证 FlowPath 具备万能逼近性。
3. **一套干净的"路径构造方式"消融范式**：固定样条 → 非可逆 MLP 学路径 → 可逆流学路径（Table 3），并给出**同参数量下的性能–计算量权衡**（Fig. 7）与三种流架构横向对照。
4. **在 18 个基准数据集 + PAMAP2 + PhysioNet Sepsis 上给出带 Wilcoxon 符号秩 + Holm-Bonferroni 校正的统计证据**，并展示**收益随缺失率单调放大**（18 数据集：+0.7 → +2.3 → +3.5 → +2.1 pt vs DualDynamics；PAMAP2 F1：+6.3 pt @50% 传感器 dropout）。

---

## 6. 局限性与未来展望

### 6.1 作者自陈局限

论文**未设独立的 Limitations 章节**；自陈局限集中于 **Conclusion 段最后一段**（原文两句话）：

1. **额外参数开销**："its use of invertible flows introduces additional parameters. Exploring more efficient architectures could reduce this overhead."
2. **任务范围仅限分类**："our evaluation also focuses on classification, and the performance of FlowPath on tasks such as **forecasting and generative modeling remains an important area for future investigation**."

（补充材料《Perspectives on NDEs' Robustness and Manifold Learning》另有**方法论层面的自我定位**：FlowPath **不约束**向量场 $f$，而是通过约束控制路径 $\Phi$ 获得鲁棒性——"regularizes the system by ensuring the data manifold that drives the dynamics is well-behaved, rather than by limiting the flexibility of the dynamics that evolve upon it"；并明确与 Neural Manifold ODE（Lou 2020）、Riemannian Flow（Mathieu & Nickel 2020）、Metric Flow Matching（Chen & Lipman 2024 / Kapuśniak 2024）的区别是"**更模块化**：学出来的流形只用来定义控制路径，动力学本身仍在 NDE 的环境空间里演化"。）

### 6.2 隐含局限（本仓视角，非论文主张）

1. 🔴 **头条 FlowPath 数字含"每数据集流架构择优"**（§5.1）：Table 1 的 0.730 是三种流在每个数据集上择优后的结果；单一架构诚实区间 0.702（GRU）–0.708（Coupling）。
2. 🔴 **对最强基线 DualDynamics 的统计显著性只在汇总口径成立**（Table 13）：四个单缺失档位均未过 Holm-Bonferroni 校正后的 $p<0.05$。
3. 🔴 **并非全域领先**：ECG & EEG 域平均准确率略低于 DualDynamics（0.701 vs 0.710），Sensor 域基本持平（0.707 vs 0.708）。
4. 🔴 **PhysioNet Sepsis 的"最高 AUROC"只在 With OI 设定成立**；Without OI 下 FlowPath 三个变体全部低于 GSDE / LNSDE / LSDE / DualDynamics。
5. **"Regular" ≠ "等间隔规则采样"**：论文的 Regular 指"**未人为注入缺失**的原始 UEA&UCR 数据"，这些数据集本身时间戳并非严格等距，且全部序列被**统一缩放到最长长度**。⇒ 论文并未提供"等间隔规则输入"这一本仓最关心的对照档位，**无法据此判断"连续时间在规则输入上收益≈0"这一命题**。
6. **超参固定协议的双刃**：超参只在原始数据上调好后套用到缺失场景（论文明确说明），保证口径一致，但意味着**缺失场景数字不是各档位最优**；每个数据集各方法各调一遍超参（用 Ray），**总计算预算很大**，但论文**未报告总训练时长 / 显存 / 碳耗**。
7. **路径学习的信用分配未被分离**：FlowPath 同时训练 $\theta_f$ 与 $\theta_F$，但**没有做"冻结路径 / 冻结动力学"的正交消融**——Table 3 只对比路径的三种来源，无法回答"是路径学得更好，还是联合训练带来额外自由度/正则化效应"。这是本仓做该方向实验时**必须补上的对照**。
8. **机制论证停留在定性可视化**：Fig. 3–6 / 12–13 全是图，**没有量化指标**（如 Wasserstein 距离、JSD、相空间 Hausdorff 距离、路径曲率/总变差的统计检验）。"可逆路径几何更接近真实流形"这一核心主张**在本文中没有定量证据**。
9. **零液态基线**（再次强调）：全文无 LTC / CfC / NCP 对照 ⇒ 本篇**不能**用于任何"LNN 家族优势"的论证。
10. **补充材料 Table 15 的 Raindrop 0% 单元格疑似 copy-paste 自 IP-Net 行**（§5.1），补充材料表格整体可靠性需打折。
11. **数据集规模小、部分极小**：StandWalkJump 仅 **27 个样本 / 3 类 / 长度 2500**，ToeSegmentation1 268 样本 —— 如此小的数据集上做 70/15/15 切分 + 5 次迭代，**单次样本抖动量级不可忽略**，这也正是必须用逐数据集 Wilcoxon 检验的原因。

### 6.3 未来方向

- 作者明示：**更高效的可逆流架构**（降参数开销）；**预测与生成建模任务上的 FlowPath**（本文只做分类）。
- 本文点出但未做的：**"路径冻结/动力学冻结"正交消融**、**路径几何的定量评价指标**、**等间隔规则输入上的对照档位**。
- 本仓视角的补充方向：**把"路径几何"维度移植到 CfC/LTC 路线**（闭式、可变 $\tau$）——即"不仅 $\tau$ 可学，**驱动信号的几何也可学**"，这是本仓 §0 三角区里尚未被占用的第三个正交维度。

---

## 7. 对本仓的意义

### 7.1 (a) 可作为 `lnn/core/variants.py` 的什么变体？

**先说不能做的**：不能把 FlowPath 直接当"LNN 变体"引入本仓变体库——它是 Neural CDE + Neural Flow 的组合，与本仓 CfC/LTC 谱系**不同族**（§3.5）。若在 `variants.py` 里放一个 `FlowPathCDE` 类并计入"液态变体"目录，会直接违反本仓"家族区分"纪律。

**真正可做的、有价值的两条**：

1. **`LearnablePathCfCCell`（方法论移植，🔴 本仓至今空白的维度）**：本仓 `lnn/core/variants.py` 全部 14 个变体（`StrictCfC*` / `HybridCfC*` / `CTLTCCell` / `LiquidS4*` / `LRCCell` / `CfCDT*` / `EulerLTCDT*`）**至今全部是逐元素（element-wise）指数形式**：$\text{decay}=\exp(-\Delta t\cdot\text{gate}\cdot\text{softplus}(\tau))$，**没有通道耦合维度、没有矩阵指数、没有可逆流**（610 行 `variants.py` 中可逆/矩阵类操作缺席）。FlowPath 提示的正是：**除"时间常数 $\tau$ 可学"（LTC/CfC 路线）和"$\Delta t$ 可学"（$\Delta t$ 变体路线）之外，还有第三个正交维度——"驱动信号的几何"可学**。在 CfC 上对应的具体形式是：**用可逆流（或其简化版，如逐通道仿射耦合 Coupling）替换"线性插值出的隐状态轨迹"，让插值器本身被学习**，并加"Jacobian 可逆"结构约束。工程上可先用 **Coupling Flow 最小形态**（两段拆分 + 一段可逆仿射）起步，参数增量小、Jacobian 有闭式。
2. **`PathGeometryAblation` 消融骨架（非变体，是 bench 侧资产）**：见 7.3。

⚠️ **但必须先记账**：本仓主生产路线是**闭式 CfC**（`lnn/core/cfc.py`，§0 路线 A "Parallel-CfC 边缘推理化"），**闭式一步更新没有求解器**；而 FlowPath 的机制**必须有求解器**（本仓 `variants.py` 里 `CTLTCCell` / `LRCCell` 已用 `torchdiffeq.odeint`，求解器路线在本仓有先例）。⇒ **solver-based 的 FlowPath 式变体技术上可行，但与本仓边缘部署主线（闭式、无求解器、状态小）方向相反**，必须作为"研究对照分支"而非"生产变体"落地，并明确标注。

### 7.2 (b) 可嫁接到哪个 bench 脚本？

| 目标脚本（相对路径） | 嫁接方式 | 对应论文证据 |
|---|---|---|
| `scripts/bench_cfc_temporal_dropout.py` | **首选**。已实现 `temporal_dropout`（随机缺失输入观测）+ 固定评测网格，最贴近论文"缺失率扫描"主轴。可新增 `--path_geometry {spline,mlp,flow}` 开关，把"插值器"变成可切换的实验因子 | 18 数据集四档缺失率 + BasicMotions 50% 缺失收敛曲线（Fig. 1–2） |
| `scripts/bench_cfc_input_dropout.py` | 传感器/通道级 dropout，**与论文 PAMAP2 的 sensor-dropout 设定同构**（论文：随机移除部分传感器、其观测全部置零） | PAMAP2 Table 4/6/15：FlowPath 优势随 dropout 率单调扩大（50% 时 F1 +6.3 pt） |
| `scripts/bench_cfc_temporal_smoothness.py` | **路径几何轴的最佳落点**：论文核心变量就是"路径的形状/平滑性"，该脚本已在做时间平滑性度量 | 论文 Fig. 3–6 的定性主张（可逆路径更平滑、更贴真实几何）——但论文**无定量指标**，本仓必须自己补 |
| `scripts/bench_cfc_vs_ssm.py` | 作为**基线纪律**参照：论文基线矩阵（RNN/LSTM/GRU/GRU-Δt/GRU-D/GRU-ODE/ODE-RNN/ODE-LSTM/Neural CDE/Neural RDE/ANCDE/EXIT/LEAP/DualDynamics/Neural Flow）说明"只对一条强基线"不够用 | 论文 Table 1 + Table 13 的逐基线 Wilcoxon 检验 |
| `scripts/bench_cfc_effective_rank.py` | 可作**路径几何是否改动了表征结构**的探针：可逆流是通道耦合的，理论上会改变潜表征的有效秩/谱结构 | 本仓该脚本已有的秩诊断能力；论文完全未涉及此类诊断 |
| （新建）`scripts/bench_cfc_path_geometry.py` | 若改动过大则新建专用脚本：把"路径来源"抽成唯一自变量，其余全固定 | 论文 Table 3 的三档消融 |

🔴 **一条必须遵守的协议纪律**：本仓 bench 脚本**至今主要只报精度，没有"精度/时间/显存"三元对照**。论文 Figure 7 恰恰做的是**"精度 vs $\log_{10}$(参数量)"** 的权衡（强调 "at matched parameter counts"），且论文**未报告任何时间/显存数字**。⇒ 本仓做这条轴时**应主动补上三元对照**（精度 / 单步耗时 / 峰值显存），因为**可逆流的额外参数与 Jacobian 相关计算正是它的主要代价**（论文自陈 "introduces additional parameters"），而本仓是边缘部署取向，这个代价必须被量化。

### 7.3 (c) 提供哪个新 ablation axis？

**🔴 核心贡献：本篇给了本仓一条名为"路径几何（path geometry）"的、至今完全空白的消融轴。**

本仓现状：**只做过"打乱 $\Delta t$"，从未做过"打乱控制路径几何"**。本篇直接提供了这条轴的**完整四档设计**：

| 档位 | 路径来源 | 论文对应 | 检验的问题 |
|---|---|---|---|
| **P0** | 固定线性插值 | Neural CDE（spline）基线 | 基准 |
| **P1** | 固定三次样条 | Neural CDE（spline）主基线 | 插值方案本身的影响（Morrill 2022） |
| **P2** | **非可逆**学路径（MLP） | Table 3 "+ MLP" | "学路径"本身有用吗？结构约束是必须的吗？ |
| **P3** | **可逆**学路径（ResNet / GRU / Coupling Flow） | Table 3 "FlowPath" | 可逆性这一条结构约束值多少 |
| **P4（本仓新增）** | **打乱路径几何**：保持时间戳、保持观测值集合，但对控制路径做随机可逆变换 / 相空间随机旋转 / 路径重参数化 | 论文**没有这一档** | "收益来自路径几何本身，还是仅仅来自'多了一个可训练模块'？"——**这是本仓可以做出、论文不能做的贡献** |

**P4 为什么必须本仓自己补**：论文 Table 3 把"学路径"与"可逆路径"绑在一起，**没有排除"联合训练多了一个参数模块"这一竞争解释**（论文自己也未分离"路径学得好"与"动力学受益于额外自由度"）。**P4 是把 FlowPath 的主张拆到可证伪粒度的关键对照。**

**第二条从本篇衍生的轴（论文完全没有）**：**"可逆性 vs 通道耦合"的分离轴**。Coupling Flow 的可逆性**同时**带来 (i) 双射约束与 (ii) **通道间耦合**。本仓所有 CfC 变体是**逐元素**的 ⇒ 需要第三个对照：**保持通道解耦但引入可逆约束**（如逐通道仿射可逆变换 $z\mapsto a\odot z+b$，$a>0$），用以分离"可逆/双射"与"通道耦合"两个效应。论文 Fig. 7 的变体对照（ResNet / GRU / Coupling）**没有做这个分离**。

### 7.4 一条必须写进本仓索引的引用纪律

> **"Flow" 一词在 LNN 语境下高度歧义。** FlowPath 的 "Flow" = **归一化流 / 可逆流**（Papamakarios / RealNVP / FFJORD 谱系），**不是** Liquid Flow、不是 CfC、不是 LTC 的任何产物。**关键词命中 "Flow" ≠ 液态证据。** 同理，本篇的 "continuous-time" = **Riemann–Stieltjes 路径积分（Neural CDE 路线）**，**不是** LTC/CfC 的"输入依赖可变时间常数 $\tau$ 的 ODE 闭式解"路线。⇒ **本篇只能作为"连续时间机制层的方法论证据"与"路径几何消融轴的第三方范式"，不得写入"液态优势"的证据链。**

### 7.5 Verdict

- **作为"路径几何是独立可学习维度、且应加可逆性结构约束"的方法论与消融范式 → TARGET-POSITIVE**：给出 P0–P3 四档设计、跨 18 数据集 + PAMAP2 + Sepsis 三处证据、并明确指出"收益随缺失率放大"这一与本仓 §0 完全同向的规律；本仓可直接落地为 `variants.py` 的一个新维度与一条新消融轴（且论文没有 P4，本仓可做出论文做不出的对照）。
- **作为"可逆流 / 微分同胚是更好的归纳偏置"的一般性结论 → TARGET-DEPENDENT-WITH-NUANCE**：Table 3 显示可逆流全面优于非可逆 MLP 路径，但**头条 0.730 含每数据集流架构择优的 oracle 增益（单一架构诚实区间 0.702–0.708）**、**对最强基线 DualDynamics 的逐档位显著性未过 Holm-Bonferroni 校正**、且 **ECG & EEG / Sensor 两域平均准确率与 DualDynamics 持平或略低** ⇒ 引用"FlowPath 0.730 全场最优"必须带这三条限定。
- **作为"LNN / LTC / CfC 在不规则采样上更好"的证据 → TARGET-NEGATIVE-WITH-NUANCE**：**全文零液态基线**，无法支持本仓任何液态主张；且论文自己的 Table 1 显示 GRU 平均 0.633 与 Neural CDE 0.667 差距仅 3.4 pt，**离散基线并不弱** ⇒ 不得用于任何"连续时间 >> 离散"的表述。
- **作为"可学习路径在低缺失下也更好"的证据 → TARGET-NEGATIVE**：论文 PAMAP2 Table 4 自己在 0%/10% 传感器 dropout 下显示**非可逆 MLP 路径（93.9 / 86.4 F1）低于固定样条 Neural CDE（95.0 / 87.3）** ⇒ "学路径"在轻度缺失下是净负担，**收益明确归因于不规则/缺失强度**，恰好是本仓 §0 纪律的一个正面印证样本。
- **作为"物理/几何可解释性证据" → TARGET-DEPENDENT-WITH-NUANCE**：Fig. 3–6 / 12–13 的流形对齐结论**全部是定性图，无任何定量指标**，且原文自陈"does not imply full recovery of the underlying distribution" ⇒ 引用须带"仅定性 + 作者自陈未恢复真实分布"两条限定。
