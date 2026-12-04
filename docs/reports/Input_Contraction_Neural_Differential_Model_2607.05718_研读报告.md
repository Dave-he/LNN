---
title: "Learning Stable Controlled Dynamical Systems via Input-Contraction Neural Differential Models"
date: 2026-12
tags: [LNN, Neural-ODE, Contraction-Theory, Input-to-State-Contraction, Metric-Network, Stability-Certificate, PMSM, Preprint]
---

# 研读报告：ICNDM —— 把"稳定性"从**软约束**改成**带可验证条件的结构保证**（本仓 `LyapunovStableCfCCell` / `ISSStableCfCCell` 缺的那一半）

> **本篇来自本仓覆盖度自检捞出的"机制层"覆盖盲区**（AGENTS.md 约束 7），**不在当日 digest 候选池**。`2607.05718` 在本仓 197 篇研读报告中**零命中**。
> 🔴 **本篇对本仓的意义**：本仓已有 `lyapunov_stable_cfc.py`（round 240）与 `iss_stable_cfc.py`（round 242），但**两者都是"给已学好的向量场加一个软惩罚"**。ICNDM 的关键增量是**"度量本身是学出来的 + 收缩条件写成谱屏障 + 给出了显式可验证的充分条件"** —— 这正是本仓索引里反复出现的"**构造性保证 vs 约束式保证**"缺口的另一半。
> ⚠️ **但必须先说清楚边界**：本篇是 **Neural ODE 路线**（用 ODE 求解器），**不是 CfC 路线**；且**未评审**（4 页会议格式短文，作者单位为 Khalifa University）。

## 1. 元数据

- **论文标题**：Learning Stable Controlled Dynamical Systems via Input-Contraction Neural Differential Models
- **作者**：Syed Pouladi（单作者）
- **机构**：College of Engineering and Physical Sciences, Khalifa University, Abu Dhabi, UAE
- **发表时间**：2026-07-07 (v1)（arXiv:2607.05718v1 [eess.SY]）
- **发表渠道**：arXiv 预印本（IEEE 会议/期刊格式排版，4 页正文 + 31 条参考文献）⇒ **未见同行评审标注**
- **代码**：论文未给出仓库链接
- **本地 PDF**：[papers/2607.05718/2607.05718.pdf](../../papers/2607.05718/2607.05718.pdf) ｜ 文本 [papers/2607.05718/2607.05718.txt](../../papers/2607.05718/2607.05718.txt)（**5 页 / 25,533 字符**）
- **本仓已有相关研读**：[[docs/reports/PortHamiltonian_Neural_ODE_Lie_Groups_2401.09520_研读报告.md|Port-Hamiltonian Neural ODE (2401.09520)]]（**"耗散性由结构保证"**，同日研读的另一条连续时间路线）、[[docs/reports/LFM3_Technical_Report_Liquid_Foundation_Models_2612.00514_研读报告.md|LFM3 Technical Report (2612.00514)]]
- **关联概念**：收缩理论 / 输入到状态收缩 (ISC) / 学习度量 / 谱屏障 / 非自治向量场 / PMSM / 与本仓 Lyapunov/ISS 证书的对照

## 2. 核心问题

Neural ODE 把系统辨识重写成"参数化的连续时间向量场"，优雅地处理不规则采样。但工程系统（机械臂、自动驾驶、电力电子）**本质上是非自治的** —— 它们在**时变外部控制输入** $u(t)$ 下演化。

已有的扩展（Neural CDE / UDE / ICODE）把外部输入建模进来了，但**稳定性保证没跟上**：

1. **要么没有保证**：把控制输入"启发式地"当普通特征处理，没有严格结构保证；
2. **要么保证太弱**：收缩分析（contraction analysis）的既有做法在施加到 Neural ODE 时，**假设输入是常数或消失的**（$u$ 常数或 $u \to 0$），或者干脆**在收缩度量里把输入依赖丢掉**。

论文点出的根本瓶颈：

> **数据驱动的近似不可避免地带有插值与外推误差；而把一个无约束的神经向量场递归积分到长时域，会导致误差累积、状态发散、以及对外部扰动的极端敏感。**

于是问题被重新表述为：

> **能否构造一个同时（a）显式建模时变控制输入、（b）给出增量指数收敛的严格保证、（c）在有界外部扰动下给出输入到状态（input-to-state）保证的连续时间模型？**

而如果做不到，"稳定"就只是一句自我宣称 —— 因为**收缩条件本身是一个可以检查的量**（一个矩阵不等式），而不是一句形容词。

## 3. 方法论与核心思路

### 3.1 系统设定

受控非自治系统：

$$
\dot{x}(t) = f(x(t), u(t)), \qquad x(0) = x_0, \qquad u(t) \in \mathcal{U} \subset \mathbb{R}^m
$$

假设 $f$ 对 $u$ **全局 Lipschitz**、对 $x$ 连续可微。学习目标 $f_\theta(x,u)$，数据 $\mathcal{D}=\{\{x_i(t), u_i(t)\}_{t=0}^{T_i}\}_{i=1}^{N}$。

论文明确列出三条"基础性质"要求：**轨迹保真度**、**长时域稳定性**、**输入鲁棒性** —— 这三条恰好对应后面三个实验。

### 3.2 收缩理论基础

Riemann 度量张量 $M(x) \in \mathbb{R}^{n\times n}$ 满足

$$
\alpha_1 I \preceq M(x) \preceq \alpha_2 I, \qquad \alpha_2 \ge \alpha_1 > 0
$$

广义微分状态方程：

$$
\frac{d}{dt}(\delta x) = \frac{\partial f(x,u)}{\partial x}\,\delta x
$$

### 3.3 模型架构：输入编码器 + 学习度量

**输入编码器**（把原始控制信号解耦到隐空间，避免刚性 ODE 积分步中的梯度震荡）：

$$
\dot{x} = f_\theta\big(x, E_\phi(u)\big), \qquad E_\phi : \mathbb{R}^m \to \mathbb{R}^k
$$

**度量网络**（用**局部化 Cholesky 分解**保证正定）：

$$
M_\omega(x) = L_\omega(x) L_\omega(x)^\top + \epsilon I
$$

**非自治收缩矩阵**（本篇的核心构造）：

$$
\Psi(x,u) = A_\theta(x,u)^\top M_\omega(x) + M_\omega(x) A_\theta(x,u) + \dot{M}_\omega(x)
$$

其中 $A_\theta(x,u) = \partial f_\theta(x, E_\phi(u))/\partial x$ 是状态 Jacobian，$\dot{M}_\omega$ 是沿轨迹的全时间导数：

$$
\dot{M}_\omega(x) = \sum_{j=1}^{n} \frac{\partial M_\omega(x)}{\partial x_j}\big[f_\theta(x, E_\phi(u))\big]_j
$$

> **注意 $\dot{M}_\omega$ 这一项**：它是"学习出来的度量"与"收缩判据"之间必须接上的那根线 —— **若度量是常数矩阵（黎曼度量退化为欧氏度量），这一项为零，收缩判据就退化为熟悉的 $A^\top M + MA \prec 0$**。本仓目前的 Lyapunov / ISS 实现走的正是**后者**（固定 $P$，见 §7.2）。

### 3.4 正则化目标：谱屏障

数据跟踪损失：

$$
\mathcal{L}_{\text{pred}} = \frac{1}{N}\sum_{i=1}^{N}\int_0^{T_i}\|x_i(t) - \hat{x}_i(t)\|^2 dt
$$

**软谱屏障**（把矩阵不等式 $\Psi(x,u) \preceq -\beta M_\omega(x)$ 变成可微惩罚）：

$$
\mathcal{L}_c = \mathbb{E}_{x\sim\mathcal{X}, u\sim\mathcal{U}}\Big[\max\big(0, \lambda_{\max}(\Psi(x,u) + \beta M_\omega(x))\big)^2\Big]
$$

**输入 Jacobian 的 Frobenius 正则**（抑制对高频输入扰动的敏感度）：

$$
\mathcal{L}_u = \mathbb{E}_{x\sim\mathcal{X}, u\sim\mathcal{U}}\left[\Big\|\frac{\partial f_\theta(x, E_\phi(u))}{\partial u}\Big\|_F^2\right]
$$

总损失：

$$
\mathcal{L}(\theta,\phi,\omega) = \mathcal{L}_{\text{pred}} + \lambda_c \mathcal{L}_c + \lambda_u \mathcal{L}_u
$$

### 3.5 理论保证（Theorem 1 / 2）

**Assumption 1**：$M_\omega$ 一致有界（$\alpha_1 I \preceq M_\omega(x) \preceq \alpha_2 I$）。

**Theorem 1**：若存在 $\beta > 0$ 使 $\Psi(x,u) \preceq -\beta M_\omega(x)$ 对所有 $x \in \mathcal{X}, u \in \mathcal{U}$ 成立，则对**同一控制输入序列**下的任意两条轨迹：

$$
\|x_1(t) - x_2(t)\| \le \sqrt{\frac{\alpha_2}{\alpha_1}}\, e^{-\frac{\beta}{2} t}\,\|x_1(0) - x_2(0)\|
$$

证明用黎曼 Lyapunov 候选 $V(\delta x, x) = \delta x^\top M_\omega(x)\delta x$，沿轨迹求导得 $\dot V = \delta x^\top \Psi(x,u) \delta x \le -\beta V$。

**Theorem 2（输入到状态收缩）**：若 $f_\theta$ 对输入满足一致 Lipschitz $\|f_\theta(x,u_1)-f_\theta(x,u_2)\| \le L_u \|u_1-u_2\|$，则对**不同**输入下的两条轨迹：

$$
\|x_1(t) - x_2(t)\| \le \kappa e^{-\frac{\beta}{2}t}\|x_1(0)-x_2(0)\| + \frac{2\alpha_2 L_u}{\alpha_1 \beta}\sup_{0\le\tau\le t}\|u_1(\tau)-u_2(\tau)\|
$$

其中 $\kappa = \sqrt{\alpha_2/\alpha_1}$。

> **这是本篇最值得本仓吸收的一句**：它把"输入噪声影响多大"从一个形容词变成了一个**显式的两项上界** —— 指数衰减项（初始误差）+ 稳态项（输入差异，经 $L_u/\beta$ 放大）。**第二项是超参 $\beta$ 的直接代价**：想让系统收缩得快（$\beta$ 大），就必须让模型对输入更不敏感（$L_u$ 小），而 $L_u$ 小恰好是 $\mathcal{L}_u$ 项在压的东西。**这是一个显式的、可被 bench 测量的权衡。**

## 4. 核心公式提取

| 编号 | 公式 | 含义 |
|---|---|---|
| Eq.(1) | $\dot{x} = f(x(t),u(t))$ | 受控非自治系统 |
| Eq.(4) | $\dot{x} = f_\theta(x, E_\phi(u))$ | 输入编码器 + 状态 MLP 的向量场 |
| Eq.(5) | $M_\omega(x) = L_\omega(x)L_\omega(x)^\top + \epsilon I$ | Cholesky 参数化 ⇒ 度量**恒正定** |
| Eq.(6) | $\Psi(x,u) = A_\theta^\top M_\omega + M_\omega A_\theta + \dot M_\omega$ | **非自治收缩矩阵**（核心构造） |
| Eq.(7) | $\dot M_\omega(x) = \sum_j \frac{\partial M_\omega}{\partial x_j}[f_\theta(x,E_\phi(u))]_j$ | 沿轨迹的度量导数 |
| Eq.(9) | $\mathcal{L}_c = \mathbb{E}[\max(0, \lambda_{\max}(\Psi + \beta M_\omega))^2]$ | **软谱屏障**（收缩条件的可微惩罚） |
| Eq.(10) | $\mathcal{L}_u = \mathbb{E}[\|\partial f_\theta/\partial u\|_F^2]$ | 输入敏感度正则 |
| Eq.(11) | $\mathcal{L} = \mathcal{L}_{\text{pred}} + \lambda_c\mathcal{L}_c + \lambda_u\mathcal{L}_u$ | 总损失 |
| Thm.1 | $\|x_1(t)-x_2(t)\| \le \sqrt{\alpha_2/\alpha_1}\,e^{-\beta t/2}\|x_1(0)-x_2(0)\|$ | **增量指数收敛**（同输入） |
| Thm.2 | $\|x_1(t)-x_2(t)\| \le \kappa e^{-\beta t/2}\|\Delta x(0)\| + \frac{2\alpha_2 L_u}{\alpha_1\beta}\sup_\tau\|u_1-u_2\|$ | **输入到状态收缩**（异输入） |

## 5. 关键成果与贡献

### 5.1 主结果：轨迹预测精度（MSE）

| Model | Duffing 1-step | Duffing 200-step | Van der Pol 1-step | Van der Pol 200-step |
|---|---|---|---|---|
| Standard NODE | 3.42e-4 | **1.89e-1** | 5.12e-4 | **3.45e-1** |
| Controlled NODE | 1.25e-4 | 6.72e-2 | 2.18e-4 | 1.12e-1 |
| ICODE | 8.91e-5 | 2.15e-2 | 1.05e-4 | 4.38e-2 |
| ControlSynth | 9.54e-5 | 3.10e-2 | 1.41e-4 | 5.92e-2 |
| **ICNDM (Ours)** | **4.12e-5** | **1.02e-3** | **5.67e-5** | **1.89e-3** |

**读法（必须带限定）**：单步 MSE 的差距只有 1.5–9 倍，**真正拉开差距的是长时域 rollout** —— Duffing 200-step 上 ICNDM 比最好的基线（ICODE 2.15e-2）**好约 21 倍**，Van der Pol 上好约 **23 倍**。论文自己的论点是"长时域稳定性"，数字支持这个论点。

### 5.2 主结果：PMSM 物理系统

在永磁同步电机（PMSM）驱动系统上，状态为 $d/q$ 轴电流 $(i_d, i_q)$，输入为相端电压 $(v_d, v_q)$ 与转子电角速度 $\omega_e$。**500 步长时域 rollout**：vanilla Neural ODE 显著漂移，ICNDM 紧贴真值（Fig. 1）。

### 5.3 主结果：输入噪声鲁棒性

测试时向输入通道注入零均值高斯噪声（标准差 $\sigma_u$ 从 0 扫到 0.2）：标准配置跟踪误差随噪声快速上升，**ICNDM 优雅退化**（Fig. 2）。

### 5.4 贡献清单

1. **框架**：输入编码器 + 学习度量的联合优化，同时学非自治向量场与广义黎曼收缩度量。
2. **理论**：给出输入相关收缩的**显式可验证充分条件**，并证明输入到状态收缩界（Theorem 2）。
3. **实证**：在 Duffing / Van der Pol 混沌振子与 PMSM 物理数据上，长时域 rollout 误差比基线低 1–2 个数量级，且抗输入扰动更鲁棒。

## 6. 局限性与未来展望

### 6.1 作者自陈局限

- 未来工作：把框架用到**闭环 MPC** 与复杂机器人应用中的鲁棒自适应控制。
- 论文承认"把时变外生信号直接纳入收缩度量而不导致过度保守的界，仍是一个开放挑战"。

### 6.2 隐含局限（本仓视角）

- 🔴 **单作者 + 4 页 + 未评审 + 无代码 + 无多种子方差**：全文对 "seed / standard deviation / variance / error bar" 的提及仅 **2 次**（且都在参考文献/其他语境）。Table I 的所有数字**都是单次运行**，**没有误差棒**。1.5e-5 vs 8.9e-5 这种量级的差距**在无方差的情况下不可判定**。
- 🔴 **"Lorenz" 只出现 2 次**：一次在引言里"switching Lorenz systems"的贡献列表，一次在参考文献 [24]（Ruelle & Eckmann）。**Table I 与 §VI-B 实际只报告了 Duffing 与 Van der Pol** —— 贡献声明里的 "switching Lorenz" **在正文没有对应实验**（这与 11-23 记录的 2611.27027 "switching Lorenz 数字在正文找不到" 是**同型问题**）。
- 🔴 **Theorem 1 的条件是"假设存在 $\beta$ 使 $\Psi \preceq -\beta M$"** —— 而训练只能**最小化软屏障 $\mathcal{L}_c$**，**不保证它真的降到 0**。论文**没有报告训练后 $\mathcal{L}_c$ 的实际取值**，因此**定理的前提在实验中是否成立并未被验证**。这是"理论保证"与"实现"之间最关键的一环缺失。
- ⚠️ **PMSM 实验无基线数字**：Fig. 1 只画了轨迹曲线，**没有把 ICODE / ControlSynth 的 PMSM rollout 误差列成表**，无法判断 PMSM 上的优势是否与混沌振子同量级。
- ⚠️ **Fig. 2 只有曲线没有表**：鲁棒性结论是目视的，**没有给出"某噪声水平下的 MSE 数字"**。
- ⚠️ **$\dot M_\omega$ 的计算代价**：度量网络的梯度 + 沿轨迹的链式导数，**训练成本显著高于普通 Neural ODE**；论文**未报告训练时间 / 步数成本**（对比：PMSM 训练用 `torchdiffeq` + AdamW + cosine，**1000 epochs**，但无 wall-clock）。
- ⚠️ **只报告了 5 个基线**（Standard NODE / Controlled NODE / ICODE / ControlSynth / DNN），**没有与 ContiFormer / Neural CDE 的近期变体对比**。

### 6.3 未来方向

- 闭环 MPC 与鲁棒自适应控制。
- "在收缩度量里纳入时变输入而不产生过度保守的界"。

## 7. 对本仓的意义

### 7.1 最直接的对照：本仓的 Lyapunov / ISS 实现是"约束式保证"，ICNDM 是"构造性保证"

本仓 `lnn/core/lyapunov_stable_cfc.py`（round 240）与 `lnn/core/iss_stable_cfc.py`（round 242）都在做同一件事：**给一个已经存在的 CfC 更新加一个二次型证书**：

```python
# lyapunov_stable_cfc.py
V(h) = h^T P h                       # P 是可学习的（make_lyapunov_matrix: scale * I 起步）
lyapunov_decay_loss = relu( V(h_next) - (1-alpha) * V(h) + margin )
positive_definite_loss = relu( -lambda_min(P) + eps )

# iss_stable_cfc.py
iss_decay_loss = relu( V(h_next) - (1-alpha)*V(h) - beta*||x_t||^2 + margin )
```

**三个与 ICNDM 的结构差异**：

| 维度 | 本仓现状 (Lyapunov/ISS CfC) | ICNDM |
|---|---|---|
| 度量 | **固定二次型** $V = h^\top P h$（$P$ 可学习但**始终是同一个二次型**） | **学习出来的黎曼度量** $M_\omega(x)$，**随状态变化** |
| 判据 | 离散时间一步不等式（对 CfC 闭式步） | 连续时间增量收缩（对 ODE 轨迹） |
| 收缩条件 | `relu` 惩罚（**软**，不保证为 0） | 软谱屏障 + **显式可验证充分条件**（但论文未验证训练后是否成立） |
| 输入依赖 | ISS 有 $\beta\|x\|^2$ 项（**加性的输入容忍**） | **收缩矩阵本身含输入**（$\Psi(x,u)$），输入进入判据而非只进入容差 |

⇒ **本仓索引里"所有现有多 τ / 加性 τ / 门控 / SnCP 变体都是'给已学好的向量场加约束'，无一具备构造性保证"这一条（11-22 记录）在今天得到了补全**：ICNDM 是**"度量 + 判据一起学"**的路线，而本仓停留在**"判据固定、只学 P"**。

### 7.2 最有价值的两条迁移

**迁移 A —— 把度量从二次型升级为"状态依赖的黎曼度量"**（对应本仓 `variants.py` / `cfc.py` 的新变体候选）：

本仓的 $V(h) = h^\top P h$ 对所有状态用**同一个** $P$，这意味着"某些方向上允许快速收缩、另一些方向上不允许"的能力**完全用不上**。ICNDM 的 $M_\omega(x) = L_\omega(x)L_\omega(x)^\top + \epsilon I$ 提供了这条升级路径。⇒ **新变体候选 `RiemannMetricCfCCell`**：在 CfC 闭式步上实现状态依赖度量，并用**离散**版本的重收缩条件

$$
V(h_{t+1}) - V(h_t) \le -\beta\, V(h_t), \qquad V(h) = \delta x^\top M_\omega(h)\,\delta x
$$

（注意：**CfC 是闭式一步更新，没有 ODE 求解器，所以 ICNDM 的连续时间 $\Psi$ 必须重新离散化，不能直接抄** —— 这正是 11-23 记录的"闭式路线无求解器误差但仍可检查'向量场本身是否可信'"这条线索的具体化）。

**迁移 B —— 把"输入依赖"从 ISS 的加性容忍改成"判据内生"**：

本仓 ISS 的 $\beta\|x_t\|^2$ 是**加性容差**：输入大 ⇒ 允许 $V$ 增长。ICNDM 的 $\Psi(x,u)$ 是**乘性/内生**的：输入进入收缩矩阵本身。⇒ **这条差异给出一个可证伪的 bench 假设**：在"输入分布漂移"场景下，**内生依赖应比加性容差更鲁棒**。本仓 `bench_iss_stable_cfc.py` 已经构造了"random vs zero 输入"的对照，**可以直接扩展成两族证书的对照 bench**。

### 7.3 一条必须写进 bench 的新报告列

Theorem 2 的第二项 $\dfrac{2\alpha_2 L_u}{\alpha_1\beta}\sup_t\|u_1(t)-u_2(t)\|$ 把"输入噪声下的稳态误差"写成了**可计算的预测值**。

⇒ **建议**：本仓所有涉及输入扰动的 bench，除了报告"加噪后的 MSE"，还应报告**理论预测的稳态误差上界**，看实测是否落在这个界内。**落界内 ⇒ 证书有效；超界 ⇒ 证书在 CfC 闭式离散下失效**（这是一个干净的证伪实验）。本仓 `bench_iss_stable_cfc.py` 已有 `bound_ratio`（$V_{next}/\text{bound}$）这一列的雏形，**只需把 bound 换成 Theorem 2 的两项形式**。

### 7.4 结论性判断

**Verdict**：

- **对"连续时间系统的结构化稳定性保证"**：**TARGET-POSITIVE** —— 本篇给出了一个本仓没有的范式（**度量与判据联合学习**），并给出 Theorem 2 这样的**可直接实现为 bench 判据的显式上界**。本仓的 Lyapunov/ISS 路线可以沿这条思路升级为"状态依赖度量"版本。
- **对"本仓的闭式 CfC 路线"**：**TARGET-DEPENDENT-WITH-NUANCE** —— 本篇**不能**证明闭式 CfC 可以获得同样的保证，因为 **ICNDM 用的是 ODE 求解器、连续时间判据**，而本仓是闭式一步更新。**把 $\Psi(x,u) \preceq -\beta M(x)$ 离散化到闭式步上是否还能成立，是一个真正的开放问题** —— 这正是本仓应该自己测的，而不是引用本篇的主张。
- **对"液态优于传统模型"**：**TARGET-NEGATIVE-WITH-NUANCE** —— 本篇全部证据是**连续时间 Neural ODE 相对其他 Neural ODE 变体**的对比，**没有任何与 CfC / LTC / 离散 RNN 的对照**。不得用它支持"液态更好"。

**三条新消融轴（本日新增）**：

1. **度量形状轴**：固定二次型 $P$ vs 状态依赖黎曼度量 $M_\omega(x)$ vs 常数度量 —— 三者直接对照。
2. **判据内生性轴**：加性输入容差（ISS 风格 $\beta\|x\|^2$）vs 判据内生输入依赖（ICNDM 风格 $\Psi(x,u)$）—— 在**输入漂移**场景下对照（迁移 B）。
3. **证书兑现率轴**（**本篇暴露的、本仓至今缺的**）：报告**训练后收缩残差是否真的降到 0**（$\max(0,\lambda_{\max}(\Psi+\beta M))$ 的实测值），以及**实测误差是否落在理论界内**。本仓现有 Lyapunov/ISS bench **只报最终 $V$ 均值下降与 `bound_ratio`，从不报"证书前提是否成立"** —— 这是一个审计缺口。

**两条新变体候选**：

- `RiemannMetricCfCCell`（迁移 A）：状态依赖度量的离散收缩版 CfC。
- `InducedInputCfCCell`（迁移 B）：把输入依赖内生到收缩判据里的 CfC 证书。
