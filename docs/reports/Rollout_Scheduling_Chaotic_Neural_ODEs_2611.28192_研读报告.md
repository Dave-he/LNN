---
title: "Rollout Scheduling for Chaotic Neural ODEs: Coverage Gains, Computational Cost, and Predictive Accuracy"
date: 2026-12-20
tags: [LNN, Neural-ODE, Chaos, Finite-Time-Lyapunov-Exponent, Rollout-Scheduling, Write-Complexity, Coverage-Versus-Accuracy, Preprint]
---

# 研读报告：混沌系统上的 Neural ODE 训练 —— **"看得更多"不等于"学得更好"**（一条被严格量化的负结果）

> **本篇来自本仓覆盖度自检捞出的"机制层"覆盖盲区**（AGENTS.md 约束 7），**不在当日 digest 候选池**。`2611.28192` 在本仓 206 篇研读报告中**零命中**。
> 🔴 **本篇对本仓的意义**：本仓有**大量**"加长上下文 / 加长 rollout / 多 $\tau$ 分支"的实验，但**从未把"用了多少数据"与"精度提升"这两个量分开度量**。本篇用 305 次训练运行 + 三个混沌系统给出一个**可复制的量纲纪律**：**覆盖率 (coverage)、计算成本、预测精度必须三者分开报**，且**覆盖率提升与精度提升之间没有一致关系**。
> ⚠️ **边界先行**：本篇是 **arXiv 预印本**（[stat.ML] 分类，无同行评审标注）；**全部结论限定在混沌系统（Lorenz-63 / Lorenz-96 / Kuramoto–Sivashinsky）**；**不涉及 CfC/LTC/闭式解路线**。

## 1. 元数据

- **论文标题**：Rollout Scheduling for Chaotic Neural ODEs: Coverage Gains, Computational Cost, and Predictive Accuracy
- **作者**：Ajith Nayanananda、Xuping Xie（\* 通讯），Department of Mathematics and Statistics, Old Dominion University, Norfolk, VA
- **发表时间**：2026-11-20 (v1)（arXiv:2611.28192v1 [stat.ML]）
- **发表渠道**：**arXiv 预印本**（数学系格式）⇒ 未见同行评审标注
- **代码**：**https://github.com/xupingxie/node-rollout**（论文 Reproducibility 段给出，含数据集生成、训练、后处理脚本与配置文件；**数据集由脚本生成**）
- **本地 PDF**：[papers/2611.28192/2611.28192.pdf](../../papers/2611.28192/2611.28192.pdf) ｜ 文本 [papers/2611.28192/2611.28192.txt](../../papers/2611.28192/2611.28192.txt)（**27 页 / 86,100 字符**）
- **本仓已有相关研读**：[[docs/reports/Neural_ODE_Concurrent_Learning_Lyapunov_Guarantees_2609.32289_研读报告.md|Neural ODE 并发学习 Lyapunov 保证 (2609.32289)]]、[[docs/reports/Stiff_Neural_Differential_Equations_2508.01519_研读报告.md|Stiff NDE 可学性下界 (2508.01519)]]（11-24 研读）、[[docs/reports/Nested_Learning_Clocked_Neural_ODE_2612.14959_研读报告.md|Nested Learning as a Clocked Neural ODE (2612.14959)]]（**本日同批研读**）
- **关联概念**：有限时间 Lyapunov 指数 (FTLE) / 不稳定性预算 / 覆盖率最优分配 / 写复杂度 / 梯度敏感度界 / 轨道 vs 轨道 / 长期行为 / MP-NODE 基线

## 2. 核心问题

训练 Neural ODE 时，**每个训练步要向未来预测多远**（rollout 长度 / window length）是一个**必须选、但很少被认真论证**的超参：

- 长窗口 ⇒ 每次训练看到**更多轨迹数据**，但**计算更贵**，且**预测对参数扰动更敏感**（混沌系统的指数分离）；
- 短窗口 ⇒ 计算便宜、梯度"干净"，但**数据量少**。

既有工作（MP-NODE、WP-NODE、Mikhaeil et al. 2022 等）都用**单一的全局 Lyapunov 时间** $T_\lambda = 1/\lambda_1$ 决定窗口长度。作者指出这**忽略了局部不稳定性的差异** —— 有限时间 Lyapunov 指数 $\lambda_{\text{FTLE}}(x_0,\tau) = \frac{1}{\tau}\log\sigma_{\max}(D\varphi_\tau(x_0))$ **在吸引子上逐状态变化**。

于是本文问三个层次分明的问题：

1. **（理论）** 在一个**共同的不稳定性预算** $\beta$（每条 rollout 允许累积的积分局部增长率上限）下，**每个状态各自分配窗口长度**能覆盖多少总轨迹？最优分配是什么？
2. **（鲁棒）** 若不稳定性是**估计出来的**（有误差），会损失多少覆盖、还满足预算吗？
3. **（实证）** **覆盖率提升真的换来预测精度提升吗？** 在同样预算、同样 horizon cap、同样 FTLE 口径下，adaptive vs constant 到底差多少？

> **作者最重要的立场（也是本篇最值得本仓记住的一句）**：
> **"coverage, prediction accuracy, and long-time behavior need separate evaluation."**
> **覆盖率 ≠ 精度 ≠ 长期行为 —— 三者必须分开评估。**

## 3. 方法论与核心思路

### 3.1 设定与 rollout 损失

Neural ODE $\dot x = f_\theta(x)$，学到的流 $x_\theta(t;x_0)$。单 rollout 损失：

$$
\mathcal{L}_{\text{roll}}(\theta;W) = \sum_{j=0}^{m}\omega_j\,\ell\big(x_\theta(t_j;x_0), x_\star(t_j;x_0)\big)
$$

其中 $0=t_0<\cdots<t_m\le W$，$\omega_j\ge 0$ 为求积权重，$x_\star$ 为参考轨迹。**本文只研究"每个采样状态一条连续 rollout"**（不是多段带惩罚耦合的方案 —— 后者的可行集与定理不符）。

### 3.2 敏感度界（Lemma 1）：为什么限制"累积不稳定性"

参数敏感度矩阵 $S_i(t) := \partial_\theta x_\theta(t;x_\star(s_i))$ 满足变分方程

$$
\dot S_i(t) = \partial_x f_\theta(x_\theta(t))\,S_i(t) + \partial_\theta f_\theta(x_\theta(t)), \qquad S_i(0)=0
$$

且 $S_i(t) = \int_0^t \Phi_i(t,s)\,\partial_\theta f_\theta(x_\theta(s))\,ds$。

**Assumption 1**（局部增长代理 + Lipschitz 常数）：$\|\Phi_i(t,s)\|\le C_\Phi\exp\big(\int_s^t\mu_i(r)dr\big)$，$\|\partial_\theta f_\theta\|\le B_\theta$，$\|\partial_x\ell\|\le B_\ell$。

**Lemma 1（敏感度界）**：

$$
\|\nabla_\theta \mathcal{L}^{(i)}_{\text{roll}}\| \;\le\; C_\Phi B_\theta B_\ell \sum_{j=0}^{m_i}\omega_{i,j}\int_0^{t_{i,j}}\exp\Big(\int_s^{t_{i,j}}\mu_i(r)dr\Big)ds
$$

若积分不稳定度 $\Lambda_i(W_i) := \int_0^{W_i}\mu_i(r)dr \le \beta$，则

$$
\|\nabla_\theta \mathcal{L}^{(i)}_{\text{roll}}\| \;\le\; C_\Phi B_\theta B_\ell\Big(\sum_j \omega_{i,j} t_{i,j}\Big)e^{\beta}
$$

> ⚠️ **重要限定（作者反复强调）**：**这个界本身并不决定 adaptive 窗口是否改善预测**（"The bound alone does not determine whether adaptive windows improve prediction"）。它只说明"为什么要限制累积不稳定性"。

**Remark 1**：若 $\mu_i(t)\equiv\bar\lambda$ 为常数，$\Lambda_i(W_i)=\bar\lambda W_i$，预算规则退化为经典的 $W_i\le\beta/\bar\lambda$ ⇒ **"窗口正比于 Lyapunov 时间"这一全局启发式只是常数 $\mu$ 的特例**。

### 3.3 覆盖率最优分配（Theorem 2）

批内 $B$ 个采样段的累积不稳定度剖面 $\Lambda_i(W)=\int_0^W\mu_i(r)dr$（非减、连续）。

**定义**：覆盖率 $C(W) := \sum_{i=1}^B W_i$（总积分轨迹长度，**含重叠段，不衡量独立信息或模型质量**）；最坏积分不稳定度 $G(W) := \max_i\Lambda_i(W_i)$；预算可行集 $\mathcal{F}(\beta) := \{W\in[W_{\min},W_{\max}]^B: G(W)\le\beta\}$；**饱和视界** $W_i^\star(\beta) := \max\{W\in[W_{\min},W_{\max}]:\Lambda_i(W)\le\beta\}$。

**Theorem 2（预算下的覆盖率最优性）**：

1. $W^\star(\beta)\in\mathcal{F}(\beta)$；
2. $W^\star(\beta)$ 是 $C$ 在 $\mathcal{F}(\beta)$ 上的**唯一**最大化者；
3. 对任意全局调度 $W_g=(W_g,\dots,W_g)\in\mathcal{F}(\beta)$，$W_g\le W^\star_{\min}(\beta):=\min_i W_i^\star(\beta)$，且

$$
C(W^\star)-C(W_g) = \sum_{i=1}^{B}\big(W_i^\star(\beta)-W_g\big) \;\ge\; 0
$$

**等号当且仅当每个 $W_i^\star(\beta)=W_g$。**

⇒ **"让每段窗口尽可能长（直到耗尽预算或撞到上限）"就是最优的**；adaptive 相对最大可行常数窗口的增益**恰好等于"最长允许窗口之差"**。

### 3.4 异质性差距（Corollary 3）

令 $W^{\max}_g := \min_i W_i^\star(\beta)$，则 adaptive 相对常数调度的**相对覆盖率增益**

$$
R(\beta) := \frac{C(W^\star)-C(W^{\max}_g\mathbf{1})}{C(W^{\max}_g\mathbf{1})} = \frac{\bar W^\star - W^{\max}_g}{W^{\max}_g}, \qquad \bar W^\star := \frac1B\sum_i W_i^\star(\beta)
$$

**$R(\beta)\ge 0$，且当且仅当所有饱和视界一致时为零。**

若剖面在相关区间线性（$\Lambda_i(W)=\mu_i W$，有效率 $\mu_i>0$）且无窗口被 $[W_{\min},W_{\max}]$ 裁剪（$W_i^\star(\beta)=\beta/\mu_i$），则

$$
R(\beta) \;\ge\; C_V^2\,\text{CV}_{\text{eff}}, \qquad \text{CV}_{\text{eff}} := \frac{\operatorname{std}_i(\mu_i)}{\operatorname{mean}_i(\mu_i)}
$$

**该界是单边的**：CV 大保证差距大，但 CV 小**不能**反推差距小。作者给出恒等式 $R+1 = \max_i\mu_i\cdot\overline{1/\mu}$ ⇒ **差距取决于极端率，而非均值**。

**FTLE 情形**：$\mu_i = \max\{\hat\lambda_{\text{FTLE},i,L}\}$（给估计 FTLE 加正下界 $L$）⇒ 该下界等价于一个上限 $W_{\max}=\beta/L$；**报告的是有效率（floored-rate）的 CV，不是原始 FTLE 的 CV**。

### 3.5 估计误差下的鲁棒性（Proposition 4）

设 $\hat\Lambda_i$ 是 $\Lambda_i$ 的非减连续估计，满足**一致误差界**

$$
|\hat\Lambda_i(W)-\Lambda_i(W)| \;\le\; \epsilon \quad \forall W\in[W_{\min},W_{\max}],\ \forall i
$$

定义**收缩估计调度** $\tilde W_i(\beta;\epsilon) := \max\{W\in[W_{\min},W_{\max}]: \hat\Lambda_i(W)\le\beta-\epsilon\}$，要求 $\beta\ge\epsilon+\hat\Lambda_i(W_{\min})$。则：

**(i)（真实预算下的可行性）** $\tilde W(\beta;\epsilon)\in\mathcal{F}(\beta)$，即 $\Lambda_i(\tilde W_i)\le\beta$ 对所有 $i$ 成立。

**(ii)（覆盖率差距）** 若每个剖面在 $[W_{\min},W_{\max}]$ 上 $L_i$-强增（$\mu_i(t)\ge L_i>0$ a.e.），则对每个 $i$，要么 $\tilde W_i=W_{\max}$（此时差距为零），要么

$$
0 \;\le\; W_i^\star(\beta)-\tilde W_i(\beta;\epsilon) \;\le\; \frac{2\epsilon}{L_i}
$$

从而

$$
C(W^\star(\beta)) - C(\tilde W(\beta;\epsilon)) \;\le\; 2\epsilon\sum_{i=1}^B \frac{1}{L_i}
$$

> ⚠️ **作者强调**：应用该命题需要**一致误差界 + 预算收缩 + 可行性条件**；**"用真实系统的估计"或"渐进升温的预算"本身并不提供这些条件**。

### 3.6 实践中的调度（Algorithm 1）

$$
W_i = \max\Big\{W\in[W_{\min},W_{\max}]: \int_0^W\hat\mu_i(r)dr \le \beta_k\Big\}
$$

**预算升温（warm-up）**按优化步 $k$ 渐进抬高预算。窗口长度**取整到整模型步**，并**按长度分组**（同长度窗口一起 rollout）。

> **关键限定（作者自陈）**：这里的预算是**"真实系统 FTLE"给出的名义预算**，**不是学到的模型敏感度的认证界**。比较用**同样的名义预算与 cap**，而不是"精确的学到的模型敏感度"或"固定算力下的精度"。

## 4. 核心公式（LaTeX 汇总）

$$
\text{(L1)}\quad \|\nabla_\theta\mathcal{L}^{(i)}_{\text{roll}}\|\le C_\Phi B_\theta B_\ell\sum_j\omega_{i,j}\int_0^{t_{i,j}}e^{\int_s^{t_{i,j}}\mu_i(r)dr}ds \;\le\; C_\Phi B_\theta B_\ell\Big(\sum_j\omega_{i,j}t_{i,j}\Big)e^{\beta}
$$

$$
\text{(Thm 2)}\quad W^\star(\beta)=\big(W_i^\star(\beta)\big),\quad W_i^\star(\beta)=\max\{W:\Lambda_i(W)\le\beta\};\qquad C(W^\star)-C(W_g)=\sum_i\big(W_i^\star-W_g\big)\ge0
$$

$$
\text{(Cor 3)}\quad R(\beta)=\frac{\bar W^\star-W^{\max}_g}{W^{\max}_g}\ge C_V^2\,\text{CV}_{\text{eff}},\qquad R+1=\max_i\mu_i\cdot\overline{1/\mu}
$$

$$
\text{(Prop 4)}\quad |\hat\Lambda_i-\Lambda_i|\le\epsilon\ \Rightarrow\ \tilde W_i=\max\{W:\hat\Lambda_i(W)\le\beta-\epsilon\},\quad 0\le W_i^\star-\tilde W_i\le\frac{2\epsilon}{L_i},\quad C(W^\star)-C(\tilde W)\le2\epsilon\sum_i\frac1{L_i}
$$

$$
\text{(实用调度)}\quad W_i=\max\Big\{W\in[W_{\min},W_{\max}]:\int_0^W\hat\mu_i(r)dr\le\beta_k\Big\}\quad(\text{预算随 }k\text{ 升温})
$$

$$
\text{(诊断)}\quad \lambda_{\text{FTLE}}(x_0,\tau)=\frac1\tau\log\sigma_{\max}(D\varphi_\tau(x_0)),\qquad T_\lambda=\frac1{\lambda_1}
$$

## 5. 关键成果与贡献

### 5.1 理论

1. **Theorem 2**：给出**唯一**最优的预算内覆盖率分配（逐段饱和视界），并给出与最大可行常数窗口的**精确差距公式**（差距 = 各段最长窗口与该常数之差的和）；
2. **Corollary 3**：把覆盖率增益下界到**有效率变异系数** $C_V^2\cdot\text{CV}_{\text{eff}}$（单边界，依赖极端率）；
3. **Proposition 4**：估计误差下的**可行收缩规则**（用 $\beta-\epsilon$）+ **覆盖率损失界** $2\epsilon\sum_i 1/L_i$；
4. **Lemma 1**：把"限制累积不稳定性"与**梯度敏感度**挂钩（但**明确声明这不决定精度**）。

### 5.2 🔴 实证（**本篇的核心贡献是这条负结果**）

**规模**：**305 次训练运行 / 3 个系统 / 每配置 5 个种子**；对比 adaptive vs constant（**同名义预算、同 FTLE 口径、同 horizon cap**），外加固定窗口与 penalty-coupled（MP-NODE）基线。评估指标：有效预测时间 $t_{\text{valid}}/T_\lambda$（NRMSE 阈值 0.3）、长 rollout 行为、学习到的 Lyapunov 指数、边缘 MMD、功率谱误差。

**（a）覆盖率增益确实很大**（$W_{\max}=\tau=T_\lambda/2$ 时，seed 平均 final-batch horizon 的 adaptive/constant 比）：

| 系统 | $\beta=0.5$ | $\beta=1$ | $\beta=2$ |
|---|---|---|---|
| Lorenz-63 | **4.3×** | **3.3×** | **2.1×** |
| Kuramoto–Sivashinsky | ~1.3× | ~1.3× | ~1.3× |
| Lorenz-96 | ~1.1–1.2× | ~1.1–1.2× | ~1.1–1.2× |

**代价**：每次优化更新需要 **2.3–3.9 倍**模型步（L63）、**1.2–1.3 倍**（L96/KS）；**墙钟每次更新涨 3.6–4.7 倍**（L63/KS）与 **2–4 倍**（L96）—— 因为**不等长度窗口必须分组单独 rollout**。

**（b）🔴 但精度没有一致改善**：$W_{\max}=\tau$ 时 adaptive-minus-constant 的有效时间差（L63）为 $-0.10$、$+0.13$、$+0.54\,T_\lambda$（$\beta=0.5,1,2$），配对 95% CI 为 $[-0.69,0.49]$、$[-0.52,0.78]$、$[-0.05,1.13]$；KS 差为 $+0.09,+0.14,-0.04\,T_\lambda$（半宽 0.2–0.35）；L96 各对相差多在 $0.01T_\lambda$ 内。

**作者的解释**：区间**包含零但也允许实质增益**（L63 最多 1.13 $T_\lambda$、KS 最多 0.46 $T_\lambda$）⇒ **不能断言等效**（等效性需要预先规定的实际边际与足够精度）⇒ **"排程方式重要"这一结论也没有被否定**。

**（c）🔴 把 cap 从 $\tau$ 放大到 $2T_\lambda$ ⇒ 精度显著变差**：L63 上 $\beta=1$ 差 $-1.74T_\lambda$ $[-2.00,-1.48]$、$\beta=2$ 差 $-2.40T_\lambda$ $[-2.68,-2.11]$，**每个种子都退化**；最终梯度范数 0.07 与 1.0，对比常数调度的 $4\times10^{-4}$ 与 $10^{-3}$（**尽管名义实现的预算只有 0.97 与 1.96 nats**）。

**作者给出的机制线索（诚实标注为"可能解释"）**：在 4000 个采样状态的 FTLE 表中，$\tau=T_\lambda/2$ 上的段增长率与 $2T_\lambda$ 上的相关系数在 L63 只有 **0.26**（L96 0.356、KS 0.042）；L63 上 $T_\lambda/2$ 最低增长率十分位（均值 0.29）在 $2T_\lambda$ 上是 1.05 ⇒ 这类状态的 $2T_\lambda$ 窗口**真实端点拉伸均值 2.41 nats，而短率代理只给 0.66 nats**。而 **adaptive 规则恰恰把最长窗口派给了这些状态**。更严格的诊断（覆盖实际指派窗口的最小保存视界）给出 95 分位 **2.71 / 3.30 nats**、最大值 >8 nats。

**作者同时声明**：这只**支持**"小 cap 对本设置更好"，**并未隔离**"剖面外推"这一原因（因为同时改变了窗口长度、损失权重、算力与采样起点）。

**（d）长期行为与短期预测解耦**：

| 系统 | 到达 200$T_\lambda$ 的 rollout | 首次失败时间 | $\|hat\lambda_1-\lambda_1\|$ | 边缘 MMD (×10⁻³) | 功率谱误差 |
|---|---|---|---|---|---|
| Lorenz-63（有效时间 >1$T_\lambda$） | 全部 110 个 | 无失败 | 0.011–0.023 | 0.5–2.9 | 0.16–0.25 |
| Lorenz-63（1Tλ、2Tλ 常数窗） | 全部 10 个 | 无失败（**但落到不同的吸引子**） | **1.24–1.62** | **196–376** | **0.72–0.99** |
| Lorenz-96 (N=40) | 全部 120 个 | 无失败 | 0.068–0.222 | 1.7–2.5 | 0.08–0.12 |
| Kuramoto–Sivashinsky | **65 个 rollout 无一到达 200$T_\lambda$** | 13–28 $T_\lambda$（均值 19，中位 16） | 0.006–0.021 | 1.3–11.3 | 0.20–0.66 |

⇒ **KS 上"有用的短期预测"与"长期全部失败"并存**（195 个独立积分的 rollout **全部**最终跨过失败判据）。

## 6. 局限性与未来展望

### 6.1 作者自陈的局限（§5.2，逐条引用）

- 每个系统只测**一个模型**、**一个 FTLE 视界**（$\tau=T_\lambda/2$）、**一种预算升温**、**5 个种子**、名义预算最高 2 nats；
- **没有**测试"用每个指派窗口自身长度的剖面"训练的方案，也**没有**测试沿学习流的运行切积分；
- **用真实系统的 FTLE 作为代理 + 最小窗口例外 ⇒ 实现出的预算不能被解读为"认证的学习模型敏感度界"**；
- **L96 的早期 checkpoint 选择**与 **L63 撞到更新上限的运行**限制了关于"充分发展预算"与"更长训练"的推断；
- **MP-NODE 基线用的是自实现的固定惩罚**，而非参考代码或对该已发表方法的最优性能搜索；
- **成本按停止协议计 ⇒ 不做"固定算力下的精度排序"**；
- **内存限制排除了 KS 超过 $1T_\lambda$ 的窗口与大 cap adaptive 规则**；KS 失败前算出的统计只代表"有足够可用数据的子集"；
- **等算力 + 更少数据的比较**（用来检验"额外覆盖何时更有价值"）**没有做**；
- 沿学习流评估剖面可评估"真实系统代理 vs 学到的模型"的差距；L63 的 MP-NODE 结果支持扩展分配框架；
- KS 的长期稳定性、**基于模型的代理**、噪声、部分观测、统计目标**仍是开放问题**。

### 6.2 本仓视角的额外限定

1. **本篇是 Neural ODE + 数值积分器路线**（$\dot x = f_\theta(x)$，rollout 是积分轨迹）⇒ **与本仓 CfC 闭式解路线不同构**：CfC 的每步是**闭式推进**，其"窗口长度"与求解器步数是解耦的。⇒ **不可把本篇的"窗口"直接映射到本仓的"上下文长度"**；
2. **本篇的一切结论都限定在混沌系统**（指数分离是前提）⇒ **不可外推到常规时序任务**（本仓的主战场）；
3. **"覆盖率"是含重叠的总积分长度**，作者明确说它**不衡量独立信息或模型质量** ⇒ 本仓若引入该指标，必须照抄这个限定；
4. **未做等算力比较** ⇒ **不能推出"adaptive 无用"**，只能推出"**同等名义预算下，adaptive 的精度优势不稳定**"；
5. **作者自己在 §5.1 声明**：区间包含零但也允许实质增益 ⇒ **既不能宣布等效，也不能宣布无效**。引用时**必须**带上这句话。

### 6.3 对本仓的直接可执行项

**四条新消融轴（建议进 bench）**：

1. **"覆盖率 vs 精度"分离轴**（**第一优先级**）：本仓所有"加长上下文/加长窗口"的实验（如 `bench_long_sequence_*`、`bench_cfc_temporal_smoothness.py`、多 $\tau$ 分支族）都**只报精度**。新协议：**每次实验必须同时报三个数** —— (a) 覆盖率（累计序列长度/累计模型步，含重叠）、(b) 算力（墙钟 / 模型步数）、(c) 精度。**三者的关系单独画图**。这是本仓目前**最缺的一条元数据纪律**。
2. **"固定算力对照"轴**：本篇明确指出它**没做**等算力比较 ⇒ 本仓可以做：**固定总模型步数**，比较"长窗口少更新" vs "短窗口多更新" ⇒ 直接回答"额外覆盖何时更有价值"。
3. **"代理外推"轴**：本篇的核心机制线索是"**短视界的率不能外推到长视界**"（L63 相关系数仅 0.26）。本仓可做一个更小的对应实验：**用短窗口估计的增长率去预测长窗口的端点拉伸**，看偏差随窗口比值的增长曲线 ⇒ 这是一条**可诊断**的通用曲线。
4. **"短期精度 vs 长期行为"轴**：本仓 bench **几乎只报短窗 MSE**。新增一条：**长 rollout 的失败判据**（发散 / 落到不同吸引子 / 功率谱误差 / Lyapunov 指数误差 / 分布距离）⇒ 直接对应 KS 的"短期可用但长期全失败"。

**两条新变体/协议候选**：

- **`InstabilityBudgetedWindowSampler`（训练侧）**：把本篇的"按累积不稳定度分配窗口"落成 CfC 版的**采样器**（不是模型变体）⇒ 由于 CfC 是闭式推进，窗口长度对算力的影响远小于 ODE 积分器，**这恰恰是检验"覆盖率增益是否在低算力代价下出现"的干净平台**（本篇在 ODE 路线上被算力代价掩盖了）；
- **`ProxyExtrapolationDiagnostic`（诊断侧）**：短视界率 → 长视界端点拉伸的偏差曲线，作为**所有基于局部率/局部 $\tau$ 的方法的通用体检项**（本仓的 `adaptive_time_constant_cfc.py`、`clockwork_cfc.py`、`adaptive_gated_multitau_cfc.py` 都隐含"局部率可外推"的假设）。

## 7. 与本仓既有结论的关系（避免重复踩坑）

- **本仓 NR-01/NR-02（toy benchmark 上的负结果）**：本篇是**方法论级**的负结果 —— 它**不重复任何具体 claim**，但它给本仓所有负结果增加了一条**元纪律**：**"我们看到的数据更多"必须与"我们学得更好"分开报**。
- **本仓 12-08 的"液态慢 = 实现路径问题"与"连续时间收益/成本分离"**：本篇是同向的独立证据 —— **收益侧（精度）与成本侧（算力）必须分开测量**，且**成本侧的分离比收益侧更容易做对**（本篇的覆盖率提升伴随 3.6–4.7× 墙钟）。
- **本仓 11-13 的 CT-GRU 悬案（多 $\tau$ 分支是否是一回事）**：本篇给出一个**新的候选解释** —— 多分支/多窗口之间如果**累积不稳定度不同**，那它们的差别可能是**"覆盖量"而非"机制"**。⇒ 与本日同批研读的 [[docs/reports/Nested_Learning_Clocked_Neural_ODE_2612.14959_研读报告.md|Nested Learning (2612.14959)]] 合起来看：**本仓多 $\tau$ 变体的 bench，必须先报"每分支累积时钟"与"每分支累积不稳定度"两个量，才能解释 MSE 差异。**
- **本仓 11-24 的"保证必须分层（A/B/C）"**：本篇的 Lemma 1 是 **B 级偏下**（敏感度界是**条件于 Assumption 1 的**上界，且作者明确说它**不决定精度**）⇒ 不得写成"限制不稳定度可改善训练"。

## 8. 一句话总结

> **它证明了一件事并量化了另一件事：预算内"让每段窗口尽可能长"是覆盖率最优的（差距有精确公式，且可用有效率 CV 单边下界），但把覆盖率放大 2–4× 只换来 3.6–4.7× 的墙钟代价和**没有一致统计支持的精度提升**；更狠的是把窗口外推到超出率估计视界时精度**显著变差**（L63 每个种子都退化），因为**短视界的不稳定性率根本不能外推到长视界**（相关系数只有 0.26）—— 于是本篇给出本仓最该固化的一条纪律：**覆盖率、算力、精度、长期行为，四个量必须分开报。**
