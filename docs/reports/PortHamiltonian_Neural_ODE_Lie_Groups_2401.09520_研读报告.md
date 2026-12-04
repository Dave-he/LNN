---
title: "Port-Hamiltonian Neural ODE Networks on Lie Groups For Robot Dynamics Learning and Control"
date: 2026-12
tags: [LNN, Neural-ODE, Port-Hamiltonian, Structure-Preserving, Lie-Group, SE3, Energy-Shaping, Constructive-Guarantee, Variants]
---

# 研读报告：Port-Hamiltonian Neural ODE on Lie Groups —— "耗散性由结构保证"的**最完整工业级样本**（但**只适用于 ODE 路线，CfC 不成立**）

> **本篇不在当日 digest 候选池里** —— 标题不含 LNN/LTC/CfC/NCP 任一强关键词，是 **2026-12-02 那次会话遗留下载**（`papers/2401.09520/` 已下载但未研读），本轮**补完**；同时它也是 AGENTS.md 约束 7 **机制层覆盖度自检（第九天）**捞出的零覆盖论文之一。
> **本仓零覆盖**（`2401.09520` 在 195 篇报告中零命中）。
> 🔴 **本篇对本仓的意义极其具体**：它是本仓 **11-22 提出、11-24 降级警告**的那个变体候选 `PortHamiltonianCfCCell` / `PortHamiltonianLTCCell` 的**最权威原始来源**。本篇提供了该候选的**完整数学形式**，同时**用结构论证了为什么这个候选在 CfC 路线上必然失败** —— 这一点与本仓 `2404.12554`（SHND）研读中已经确立的纪律**完全一致**，本篇是该纪律的**第二个独立来源**，且是**在真实机器人硬件上**。

## 1. 元数据

- **论文标题**：Port-Hamiltonian Neural ODE Networks on Lie Groups For Robot Dynamics Learning and Control
- **作者**：Thai Duong, Abdullah Altawaitan, Jason Stanley, Nikolay Atanasov
- **机构**：UC San Diego（电气与计算机工程系，NSF CCF-2112665 TILOS 资助；Altawaitan 另有 Kuwait University 奖学金）
- **发表时间**：2024-01-17 (v1)（arXiv:2401.09520v1 [cs.RO, eess.SY]）
- **发表渠道**：**IEEE Transactions on Robotics** 模板（页眉 "IEEE TRANSACTIONS ON ROBOTICS"，含 "SUPPLEMENTARY MATERIAL" 与 18 页 13 图的说明）⇒ **期刊投稿版本，非会议**；⚠️ arXiv 上**未见 journal_ref / DOI**，最终发表状态**未能核实**
- **代码/视频**：https://thaipduong.github.io/LieGroupHamDL/ （论文正文给出；本仓**未克隆、未实测**）
- **本地 PDF**：[papers/2401.09520/2401.09520.pdf](../../papers/2401.09520/2401.09520.pdf) ｜ 文本 [papers/2401.09520/2401.09520.txt](../../papers/2401.09520/2401.09520.txt)（**18 页 / 100.6 KB 文本**）
- **本仓已有相关研读**：[[docs/reports/Stable_Hamiltonian_Neural_Dynamics_2404.12554_研读报告.md|SHND（2404.12554）—— 同属"耗散性由结构保证"的 A 级构造性保证]]、[[docs/reports/Structure_Preserving_Neural_ODEs_NSFD_2607.10858_研读报告.md|结构保持 Neural ODE / NSFD（2607.10858）]]、[[docs/reports/Benchmarking_Energy_Conserving_Neural_Networks_2012.02334_研读报告.md|能量守恒 Neural Net 基准（2012.02334）]]
- **关联概念**：port-Hamiltonian 系统 / Lie 群 SE(3)、SO(3)、SE(2) / 能量整形 / 阻尼注入 / IDA-PBC / 零阶保持 / 结构保持 Neural ODE

## 2. 核心问题

机器人动力学模型是运动规划与最优控制的输入。**手工模型**（降阶刚体动力学 + 一阶姿态响应）即使仔细调参也可能不足以刻画真实平台 —— 气动阻力、姿态闭环细节、负载变化都会造成失配。**数据驱动模型**有表达力，但需要大量数据与算力，在移动机器人上不现实。

**混合路线**（把物理先验嵌进模型结构）是自然选择。已有先验谱系：运动学约束结构、对称性、Lagrangian 力学、Hamiltonian 力学 —— 它们**由构造保证物理定律成立，与训练数据无关**。

但纯 Hamiltonian 结构有**一个硬缺口**：**它不描述耗散**。真实机器人被摩擦、空气阻力持续抽走能量，Hamiltonian 形式（无耗散项）无法表达 ⇒ 学出来的模型在长时程 rollout 上会漂移。本文的作者此前的工作（[32]）已把 Hamiltonian 结构做到 SE(3)，但**明确留了一个口子**：

> *"our preliminary work [32] is developed specifically for the SE(3) manifold and **does not model dissipation elements that drain energy from the system, such as friction or drag forces**"*

本篇解决的正是这个缺口，并且把问题扩成三个层面：

1. **动力学学习**：如何在 neural ODE 的结构里嵌入 **port-Hamiltonian** 形式（能量交换：守恒 + 耗散 + 注入）**且保持在矩阵 Lie 群上**（状态是 $q \in G$，速度是 $\xi \in \mathfrak g$）？
2. **控制**：如何在**不知道系统参数**（质量、惯量、势能都是学出来的）的前提下，对**可能是欠驱动的**系统做统一稳定化与轨迹跟踪？
3. **几何**：如何在数值积分 Lie 群 ODE 时**不破坏群约束**（$R^\top R = I$、$\det R = 1$）？

🔴 **这三条与本仓的关系**：本仓关心的是"连续时间机制能否给时序预测带来收益"，而本篇关心的是"连续时间机制能否**在结构上保证物理正确性**"。这是**连续时间路线的另一条价值轴**（A 级构造性保证，11-24 已建立的分级），与"精度轴"完全正交。

## 3. 方法论与核心思路

### 3.1 Lie 群上的动力学

状态 $x = [q; \xi]$，$q \in G$（矩阵 Lie 群，如 SE(3)、SO(3)、SE(2)），$\xi \in \mathfrak g$（Lie 代数上的广义速度）。基本运算：

$$
\dot q = T_e^{L_q}(\xi) = q\xi, \qquad
\mathrm{Ad}_q(\psi) = q\psi q^{-1}, \qquad
\mathrm{ad}_\xi(\psi) = \left.\frac{d}{dt}\mathrm{Ad}_{\exp(t\xi)}(\psi)\right|_{t=0} = [\xi,\psi]
\tag{5, 7, 8}
$$

配对 $\langle\xi,\psi\rangle = \mathrm{tr}(\xi^\top\psi)$。SE(3) 的具体坐标：位置 $p = [x,y,z]^\top$，$R\in\mathbb{R}^{3\times3}$ 满足 $R^\top R = I,\ \det R = 1$，扭转 $\zeta = [v^\top, \omega^\top]^\top \in \mathbb{R}^6$，$\xi = \hat\zeta \in \mathfrak{se}(3)$。

### 3.2 Hamiltonian 形式与能量守恒的**推导性**保证

Hamiltonian 形式（Eq. 18）：$\xi = \partial H/\partial p$，$\eta = \partial H/\partial q$。**关键在于守恒不是被"惩罚"出来的，而是恒等式**：

$$
\frac{dH(q,p)}{dt} = \langle\eta, \dot q\rangle + \langle\xi, \dot p\rangle
= \langle\eta, T_e^{L_q}(\xi)\rangle - \langle\xi, T_e^{*L_q}(\eta)\rangle + \langle\xi, \mathrm{ad}^*_\xi(p)\rangle = 0
\tag{20}
$$

最后一步用 $\langle\xi, \mathrm{ad}^*_\xi(p)\rangle = \langle \mathrm{ad}_\xi(\xi), p\rangle = \langle[\xi,\xi],p\rangle = 0$（**反对称性 ⇒ $[\xi,\xi]=0$**）。

### 3.3 Port-Hamiltonian 一般化（**本篇的核心公式**）

$$
\begin{bmatrix}\dot q\\ \dot p\end{bmatrix} = \Big(J(q,p) - R(q,p)\Big)\begin{bmatrix}\partial H/\partial q\\ \partial H/\partial p\end{bmatrix} + G(q,p)\,u
\tag{22}
$$

- $J(q,p)$：**反对称**互联矩阵（能量储存元件）
- $R(q,p)\succeq 0$：**半正定**耗散矩阵（能量耗散元件）
- $G(q,p)$：输入矩阵（外部能量源）

🔴 **耗散通常只作用在动量上**，故 $R(q,p) = \begin{bmatrix}0&0\\0&D(q,p)\end{bmatrix}$，$D(q,p)\succeq 0$（Eq. 23）。**纯 Hamiltonian 是 $D=0$ 的特例。**

### 3.4 四个可训练神经网络的结构化参数化（§V-B）

用 $\theta = (\theta_T,\theta_V,\theta_D,\theta_B)$ 四个网络分别学**动能** $T_\theta(q,\xi)$、**势能** $V_\theta(q)$、**耗散矩阵** $D_\theta(q,p)$、**输入矩阵** $B_\theta(q)$。$H_\theta(q,p) = p\cdot\xi - \mathcal{L}_\theta(q,\xi)$，$\mathcal{L}_\theta = T_\theta - V_\theta$。

神经网络 ODE 的右端项（Eq. 33a–c）：

$$
\dot q = T_e^{L_q}\!\left(\frac{\partial H_\theta(q,p)}{\partial p}\right)
\tag{33a}
$$

$$
\dot p = \mathrm{ad}^*_\xi(p) - D_\theta(q,p)\frac{\partial H_\theta(q,p)}{\partial p} - T_e^{*L_q}\!\left(\frac{\partial H_\theta(q,p)}{\partial q}\right) + B_\theta(q)u
\tag{33b}
$$

$$
\dot\xi = \frac{d}{dt}\frac{\partial H_\theta(q,p)}{\partial p} \quad\text{（用自动微分计算）}
\tag{33c}
$$

🔴 **关键点**：网络**不直接输出向量场**，只输出**能量与耗散**；向量场由结构决定。**这就是"耗散性由结构保证"的实现方式。**

### 3.5 训练与控制

**训练**：数据 $D = \{t_0:N, x_0:N, u\}^D_{i=1}$，$x = [q^\top,\xi^\top]^\top$；用零阶保持（ZOH）离散化为 neural ODE：

$$
\begin{bmatrix}\dot x\\ \dot u\end{bmatrix} = \begin{bmatrix}\bar f_\theta(x,u)\\ 0\end{bmatrix}
\tag{32}
$$

**控制（energy shaping + damping injection，§VI）**：为欠驱动系统设计统一控制律（Eq. 57），配套**匹配条件**（Eq. 58）与期望 Hamiltonian $H_d(q_e,p_e)$（Eq. 59）。Theorem 1 给出闭环保证。

### 3.6 与 LTC / CfC 的关系（**本篇对本仓最关键的一节**）

🔴 **本篇是 ODE 路线，不是闭式路线**：

| | 本篇 port-Hamiltonian Neural ODE | LTC | CfC |
|---|---|---|---|
| 状态转移 | $\dot x = \bar f_\theta(x,u)$，**数值 ODE 求解器积分** | 同（`odeint`） | **闭式一步映射，无求解器** |
| 是否有"流" | ✅ 有 | ✅ 有 | ❌ **不是 ODE 流** |
| $J,R,H$ 结构能否套上去 | ✅ 成立（Theorem 1） | ✅ 成立 | ❌ **完全不成立** |

🔴 **为什么 CfC 上不成立（必须写清楚的机制）**：Theorem 1 与式 (20) 的守恒性都是关于**沿向量场积分**的陈述 —— $\frac{dH}{dt} = \nabla H^\top \bar f_\theta$ 这一恒等式依赖"$\dot x = \bar f_\theta$"。CfC 的更新是

$$
h_{t+1} = \sigma(-f\cdot t)\odot g + \big[1-\sigma(-f\cdot t)\big]\odot h
$$

**它不是任何向量场的精确积分**，也没有 $t$ 轴 ⇒ **"$\nabla H^\top \dot x = 0$"这个恒等式在 CfC 上根本没有对应物**。⇒ 本仓 11-22 提出的 `PortHamiltonianCfCCell` 候选**必须降级或改名**（与 11-22/11-24 已记录的 CfC 投影警告一致），**本篇为该警告提供了独立于 SHND 的第二个论证来源**。

🔴 **另一个必须说清的边界**：本篇的 $J$ / $R$ / $H$ 是**作用于 Lie 群状态 $q\in G$ 与动量 $p$** 的**力学**对象（SE(3) 位姿、动量、能量）。本仓的液态模型处理的是**时序张量序列**（$x_t \in \mathbb{R}^d$）⇒ **"能量"这个物理量在时序预测任务里没有自然对应物**。强行套用需要一个"时序能量"的定义（例如 $E_t = \|x_t\|^2$ 或某个学习到的标量势），而**任何这样的定义都会破坏"由构造保证"这一性质**（因为它依赖学到的量）。⇒ **本篇的结构不能直接移植到本仓的时序 bench 上；它移植的是"方法论与纪律"，不是"公式"。**

## 4. 核心公式提取

| 编号 | 公式 | 含义 |
|---|---|---|
| Eq. (20) | $\frac{dH}{dt}=\langle\eta,T_e^{L_q}(\xi)\rangle-\langle\xi,T_e^{*L_q}(\eta)\rangle+\langle\xi,\mathrm{ad}^*_\xi(p)\rangle=0$ | **能量守恒是恒等式**（用 $[\xi,\xi]=0$），不是正则项 |
| Eq. (22) | $\begin{bmatrix}\dot q\\\dot p\end{bmatrix}=(J-R)\begin{bmatrix}\partial H/\partial q\\\partial H/\partial p\end{bmatrix}+G u$ | **port-Hamiltonian 形式**：$J$ 反对称、$R\succeq0$、$G$ 输入 |
| Eq. (23) | $R(q,p)=\begin{bmatrix}0&0\\0&D(q,p)\end{bmatrix},\ D\succeq0$ | 耗散只作用在动量上 |
| Eq. (33b) | $\dot p=\mathrm{ad}^*_\xi(p)-D_\theta\frac{\partial H_\theta}{\partial p}-T_e^{*L_q}\frac{\partial H_\theta}{\partial q}+B_\theta u$ | **网络只输出能量/耗散，向量场由结构决定** |
| Eq. (66) | $\begin{bmatrix}\dot q_e\\\dot p_e\end{bmatrix}=\begin{bmatrix}0&J_1\\-J_1^\top&J_2-K_d\end{bmatrix}\begin{bmatrix}\partial H_d/\partial q_e\\\partial H_d/\partial p_e\end{bmatrix}$ | 闭环误差动力学 |
| Eq. (67) | $\dot H_d(q_e,p_e) = -p_e^\top M^{-1}(q)K_dM^{-1}(q)p_e \le 0$ | **Lyapunov 下降由正定性保证**（$K_d, M$ 正定）⇒ LaSalle 不变性原理 ⇒ 渐近收敛 |

## 5. 关键成果与贡献

### 5.1 与黑盒 / 非结构化 Hamiltonian 的三方对照（§VI-D）

三种模型：**black-box**（$\bar f$ 直接由 MLP 表示）、**unstructured Hamiltonian**（Hamiltonian 由 MLP 表示，不用 Eq. 27 的动能+势能结构）、**structured Hamiltonian**（本篇）。

- **摆系统**（SO(3)，**无耗散**）：从 512 条 0.2 s 状态-控制轨迹训练 5000 iter，**rollout 到 50 s**（远长于训练时域）。
  - structured Hamiltonian：**收敛更快、loss 更低**（Fig. 9a + Table I）
  - **保持相图**（Fig. 9b）
  - **SO(3) 约束保持**：$|\det R - 1|$ 与 $\|RR^\top - I\|$ 沿预测轨迹保持小（Fig. 9c）
  - **总能量（Hamiltonian）沿轨迹恒定**（Fig. 9d，标准差最低，Table I）⇒ **在无控制输入、无耗散时高精度满足能量守恒**；black-box 模型的 Hamiltonian 沿轨迹**上升**
  - 四旋翼：structured Hamiltonian 达到**最低角度预测误差**（Table I），且能量守恒优于另两者
- **地面机器人（SE(2)）**：横向 lemniscate 与折线轨迹跟踪成功；控制增益 $K_p = 0.72I,\ K_v = 0.8I,\ K_R = 9.1I,\ K_\omega = 3.6$

### 5.2 控制保证（Theorem 1）

在 SE(3) 上，满足**匹配条件**（Eq. 58）、$\dot p^\star$ 有界、$K_p,K_R,K_d$ 正定 ⇒ 控制律（Eq. 57）使闭环误差 $(q_e,p_e)$ **渐近收敛到 $((0,I),0)$**，Lyapunov 函数为期望 Hamiltonian $H_d$。证明用 LaSalle 不变性原理。**无需系统先验参数**（质量、惯量都是学出来的），且**在系统欠驱动程度允许的前提下**统一成立。

### 5.3 贡献清单

1. **在矩阵 Lie 群上提出 port-Hamiltonian 形式的 neural ODE**，把能量守恒 + 能量耗散 + 能量注入统一进可学习模型。
2. **网络只参数化能量与耗散（$T_\theta,V_\theta,D_\theta,B_\theta$），向量场由结构生成** ⇒ **耗散性由代数结构保证**（$R\succeq0$），与训练数据无关。
3. **统一的能量整形 + 阻尼注入控制律**，在**未知系统参数**下对**可能欠驱动**的系统给出渐近稳定保证（Theorem 1，Lyapunov = 期望 Hamiltonian）。
4. **在仿真（摆 / Crazyflie / PyBullet）与真实四旋翼平台上验证**，含 50 s 长时程 rollout 下的能量守恒与群约束保持。

## 6. 局限性与未来展望

### 6.1 作者自陈局限

- **Lie 群 ODE 积分软件缺失**：*"While it is possible to train our Hamiltonian dynamics model using a Lie group neural ODE network, **we leave this investigation for future work due to the lack of suitable open-source software** for Lie group ODE integration."* ⇒ **本篇的群约束保证是"训练时用 Lie 群神经 ODE 网络"实现的，但其 Lie 群积分的可行性被明确推迟**。
- 覆盖的平台有限（摆 / Crazyflie / 几款真实四旋翼 / 地面车）；欠驱动下的能力受匹配条件限制。
- 训练需状态估计（里程计 / 动捕）提供 $q,\xi$ ⇒ **依赖外部状态估计质量**。

### 6.2 隐含局限（🔴 本仓视角）

🔴 **本篇是"结构保证"路线的最强样本，但它恰恰证明了该路线在时序预测上的不可迁移性**（§3.6 已述）。三点补充：

1. **保证的覆盖对象是"学到的模型"，不是"真实对象"**。与 11-24 对 `2608.09404`（AS-NDE）的评级一致：即使有结构保证，**它保证的是 $\bar f_\theta$ 满足 port-Hamiltonian 形式，不保证 $\bar f_\theta$ 逼近了真实机器人**（后者仍由数据拟合质量决定）。⇒ **"A 级保证"必须标注覆盖对象**。
2. **耗散矩阵 $D_\theta$ 是学出来的**，只有**半正定约束**是结构保证的 ⇒ **"耗散量的大小"仍取决于训练**。这与 SHND 中 $R = L^\top L + \epsilon I$ 的"一致正定"（$\epsilon$ 固定 ⇒ 耗散有下界）**不同** ⇒ **本篇的耗散是"非负"而非"一致正定"**，对渐近收敛的强度有影响（Theorem 1 的 $K_d$ 才是提供一致耗散的那个项）。
3. **本篇完全未与 CfC / LTC 家族做任何对比**（全文零 CfC / LTC）⇒ **不能引用为"port-Hamiltonian 比液态路线更好"**。
4. **对连续时间路线的一个隐含警告**：本篇的 $\dot\xi = \frac{d}{dt}\frac{\partial H_\theta}{\partial p}$ 用**自动微分**算时间导数，且**四旋翼的角度预测误差是主要指标** —— 这类**长时程 rollout 的稳定性/守恒性**，恰好是本仓时序 bench **至今完全不测**的维度（本仓只测 MSE）。

### 6.3 未来方向

- Lie 群 ODE 积分的开源实现（作者明确留作 future work）。
- 更多平台与更强的欠驱动处理。
- 能量整形在更一般的 port-Hamiltonian 系统（含时变 / 非自治）上的推广。

## 7. 对本仓的意义

**（一）`PortHamiltonianCfCCell` 候选的最终处置：🔴 降级并改名 —— 本篇是第二个独立论证来源。** 本仓 11-22 提出该候选，11-24 因 SHND 而记录"必须降级或改名"，**本篇从另一条完全不同的技术路径（Lie 群 port-Hamiltonian）得出同一结论**：

> **port-Hamiltonian 的 $J/R/H$ 结构只对"沿向量场积分"的系统成立 ⇒ 只适用于 ODE 路线（`ltc.py`），不适用于闭式 CfC（`cfc.py`）。**

⇒ **建议的最终处置**：
- `PortHamiltonianLTCCell` —— **保留**（ODE 路线，Theorem 1 类保证成立），但**必须标注**：本仓的时序状态 $x_t\in\mathbb{R}^d$ **没有力学意义的能量**，$H$ 需另行定义 ⇒ **落地时只能得到"形式上的反对称-半正定分解"，而非"物理能量守恒"**。
- `PortHamiltonianCfCCell` —— **取消或改为 `SkewDissipativeCfCCell`**（11-24 已记录的 `SkewDissipativeCell` 的 CfC 对偶形式，$A = S - D$，$S$ 反对称、$D$ 半正定 ⇒ $\mathrm{Re}(\lambda)\le 0$ 成为代数恒等式）。**这是唯一在 CfC 上真正成立的"结构性耗散"形式**，且它把目标从"能量守恒"改为"稳定性"——这两件事在本仓语境下**不是一回事**，本篇是二者区隔的又一提醒。

**（二）🔴 一条本仓至今零测量的物理正确性指标轴（承接 11-25 / 11-27）："长时程 rollout 的守恒性 / 群约束"轴。** 本篇的核心证据不是"loss 更低"，而是**在 50 s（远长于训练时域）的 rollout 上，结构化模型的 Hamiltonian 标准差最低、群约束 $|det R - 1|$ 与 $\|RR^\top - I\|$ 保持小**。⇒ 本仓建议在时序 bench 中增加一个同构指标：

$$
\text{漂移指标} := \frac{1}{T-1}\sum_{k}\big\|\bar x_{k+1} - \bar x_k\big\| - \text{（训练时域内的同量）}
$$

或更直接地：在**训练时域之外的 rollout** 上报误差曲线（extrapolation stress test）。本仓现有的所有 bench 都是**同分布同期**评测 ⇒ **"结构保证"的价值恰好只在分布外才体现，而本仓从不测分布外**。⇒ **这是一个与"多 $\tau$ 变体"完全正交的新轴**。

**（三）一条 bench 元数据纪律：区分"训练目标"与"保证级别"，并标注覆盖对象。** 本篇的保证是 A 级（构造性恒等式），但覆盖对象是 $\bar f_\theta$ 而非真实系统；11-24 对 AS-NDE 的评级是 B 级（采样残差经验正则），11-25 对 SHND 的评级是 A 级但**仅 ODE 路线**。⇒ 建议本仓 bench 表格固定两列：**「保证级别」**（A/B/C + 覆盖对象 + 适用路线 ODE/CfC/其他）。**本篇与 SHND 合起来把这一列的取值空间定义清楚了。**

**（四）一条引用纪律（本篇必须带的三条限定）。** ① **不是 CfC/LTC 的对比**（全文零 CfC/LTC）⇒ 不得引为"port-Hamiltonian 优于液态"；② **保证对象是学到的模型**，不是真实对象 ⇒ 不得写成"学到了真实机器人的物理"；③ **只覆盖 ODE 路线** ⇒ 不得把 Theorem 1 移到 CfC 上。

**（五）与本仓已有 `2012.02334`（能量守恒 Neural Net 基准）的交叉。** 本仓已研读的 `2012.02334` 是**能量守恒**（无耗散）；本篇是 **port-Hamiltonian**（守恒 + 耗散 + 注入）⇒ **本篇是 `2012.02334` 的严格推广**，且给出了 `2012.02334` 没有的**耗散项 $D_\theta$ 与能量注入 $B_\theta u$**。⇒ 引用"能量守恒"类结论时，**必须注明该文只有守恒、没有耗散模型**（真实机器人需要耗散，这是本篇的动机本身）。

**Verdict**：
- **"port-Hamiltonian 结构能给出 A 级构造性保证（守恒 + 耗散 + 注入），并在真实机器人上验证" → TARGET-POSITIVE**（Theorem 1 + 50 s rollout 的守恒/群约束证据均可核对）。
- **"该保证可移植到 CfC" → TARGET-NEGATIVE（本篇是 ODE 路线）** —— 与 11-24 的 SHND 结论一致，本篇为第二个独立来源 ⇒ **`PortHamiltonianCfCCell` 应取消/改名，`PortHamiltonianLTCCell` 应加"形式化分解而非物理能量"的限定**。
- **"对本仓时序预测路线 → 适用为"方法论与纪律"，不适用的公式"**（时序状态无力学能量；`$J/R/H$` 的移植会退化为"给向量场加约束"，与本仓现有全部变体同族，**不带来新的保证等级**）。
