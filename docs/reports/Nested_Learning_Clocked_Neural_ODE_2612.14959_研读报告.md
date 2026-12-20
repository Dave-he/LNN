---
title: "Nested Learning as a Clocked Neural ODE: Convergence and Sparse Updates"
date: 2026-12-20
tags: [LNN, Nested-Learning, Neural-ODE, Multi-Clock, Sparse-Updates, Write-Complexity, AAAI-27, Preprint]
---

# 研读报告：Nested Learning 的**时钟**就是语义 —— 把"多速率/稀疏更新"变成一个**可判定的 ODE 等价类**

> **本篇来自本仓覆盖度自检捞出的"机制层"覆盖盲区**（AGENTS.md 约束 7），**不在当日 digest 候选池**。`2612.14959` 在本仓 206 篇研读报告中**零命中**。
> 🔴 **本篇对本仓的意义**：本仓所有 CfC/LTC 变体（`cfc.py` 60+ 个变体）都在做**同一个固定时间常数 $\tau$ 的变体**，但**从未处理"不同分支 / 不同层用不同更新频率"这件事**。本篇给出**唯一一条能同时回答"多 $\tau$ 变体是不是一回事"和"多分支稀疏写要不要付代价"的判据**：**比较的不是每次更新的量，而是每个块累积的时钟**。
> ⚠️ **边界先行**：本篇是 **Neural ODE 路线**（连续时间极限），**不是 CfC 闭式解路线**；给出的是**连续时间语义 + 写复杂度下界**，**不提供任何架构或任务精度改进的实证**（作者自陈）。

## 1. 元数据

- **论文标题**：Nested Learning as a Clocked Neural ODE: Convergence and Sparse Updates
- **作者**：Junwei Su（\* 通讯，中国科学技术大学，合肥）、Shan Wu（\* 通讯，合肥工业大学）
- **发表时间**：2026-12-09 (v1)（arXiv:2612.14959v1 [cs.LG]）
- **发表渠道**：**Accepted for publication in the proceedings of the 41st AAAI Conference on Artificial Intelligence (AAAI-27)** ⇒ **已录用（但非已出版）**
- **代码**：论文未给出仓库链接（正文有 "Proofs and secondary extensions are in the extended version on arxiv" ⇒ 有 extended version）
- **本地 PDF**：[papers/2612.14959/2612.14959.pdf](../../papers/2612.14959/2612.14959.pdf) ｜ 文本 [papers/2612.14959/2612.14959.txt](../../papers/2612.14959/2612.14959.txt)（**16 页 / 74,526 字符**）
- **本仓已有相关研读**：[[docs/reports/Nested_Learning_HOPE_CMS_2026_研读报告.md|无（0 篇）]] ⇒ 本仓对 Nested Learning / HOPE / CMS **零覆盖**；与 [[docs/reports/Continuous_Depth_Transformers_Learned_Control_Dynamics_2601.10007_研读报告.md|Continuous Depth Transformers (2601.10007)]] 同属"连续深度/连续时间"族
- **关联概念**：增广 Neural ODE / 多速率异步学习 / 累积时钟判据 / 稀疏周期实现 / 写复杂度 / 偏差-方差准则 / 逆向概率门控去偏

## 2. 核心问题

Google 2025 年提出的 **Nested Learning (NL)** 把一个神经网络看成**一组以不同频率更新的持久状态**（快记忆每个 token 写、慢记忆每块写一次、还有门控触发的偶发写）。随之而来的问题非常具体：

> **NL 系统什么时候具有良定义的连续时间动力学？两个更新频率不同的实现，什么时候具有相同的极限行为？稀疏的周期性调度最多能稀疏到什么程度，才不会改变这个行为？**

三个"容易混为一谈"的问题必须分开：

1. **是否存在一条光滑的联合轨迹**（连续模型存在性）；
2. **换了调度是否只是"以不同速度走同一条轨道"**（物理时间保持 vs 轨道保持）；
3. **需要多少次写才能逼近这条轨迹**（写成本）。

已有的经典异步学习理论（Borkar 1998）要求**每个分量保留非零份额的更新**——这与"稀疏 NL"直接冲突。数值分析侧（Gear & Wells 1984; Lew et al. 2004; Eisenmann & Stillfjord 2024）已经证明了**已知**系统的多速率/异步离散化收敛，但那是**先有 ODE 再问离散化**；NL 的问题是**反方向**：从一个可能带噪的实现出发，**在不解那条 ODE 的前提下**比较两个时钟。

论文的核心立场（也是本篇最值得本仓记住的一句）：

> **更新频率不只是一个算力预算，它本身就是模型语义的一部分。**
> **一个时钟的有用摘要不是"它在某一个微步上是否触发"，而是"到每个物理时刻它累积了多少内部时间"。**

## 3. 方法论与核心思路

### 3.1 建模：把所有持久量堆成一个增广状态

把**表示、记忆、参数、优化器变量**全部收集成一个增广状态 $\theta = (\theta^{(1)},\dots,\theta^{(L)})$，第 $\ell$ 块有漂移 $g_\ell(\theta)$、频率系数 $c_\ell$，并受一个 0-1 门 $a_{\ell,k}$ 控制。目标 ODE 为

$$
\dot{\theta} = \sum_{\ell=1}^{L} c_\ell g_\ell(\theta).
$$

基步长 $h$，$t_k := kh$，$n_h := \lfloor T/h \rfloor$，$\bar\theta_h(t) := \theta_k$ 为分段常数插值。

### 3.2 三项误差分解（Theorem 4.1）

**误差不是"离散步长误差"，而是三项各自独立的量**：

- $h$：基础离散化误差；
- $\eta_h(T)$：**时钟误差** —— "在实际更新时刻而非 ODE 平均规定时刻更新所累积的运动"；
- $N_h(T)$：**噪声项** —— 累积的采样误差。

$$
\sup_{t\in[0,T]} \|\bar\theta_h(t) - \theta(t)\| \;\le\; C_T\Big(h + \eta_h(T) + N_h(T)\Big)
$$

其中 $C_T$ 只依赖 $T, L_g, M_g, \sum_\ell c_\ell$。

> **本仓视角**：这给出一个**新的 bench 报告维度** —— 本仓所有多 $\tau$ 变体 bench 报的是"最终 MSE / NRMSE"，**从不报"时钟累积量"**。如果两个变体的 $\eta_h$ 不同，那它们的 MSE 差异**可能纯粹来自时钟语义不同**，而不是机制更优。

### 3.3 学习时钟的反例（Proposition 4.2）：**边际无偏 ≠ 联合无偏**

存在单块 NL 过程满足 $\mathbb{E}[a_k\mid\mathcal{F}_k]=1$ 且 $\mathbb{E}[G(\theta_k, X_{k+1})\mid\mathcal{F}_k]=0$，但其插值收敛到 $\dot\theta = 1$ 而**不是**候选 ODE 的 $\dot\theta = 0$。

**白话**：门可以**优先在会推动状态的输入上打开** —— 门和更新各自看都是无偏的，但**它们的乘积有非零均值**，轨迹因此改变。

因此论文要求对**门-更新乘积**做联合控制。定义联合漂移误差及其可预测偏差/中心化波动：

$$
U^{(\ell)}_{k+1} := a_{\ell,k}(h) G_\ell(\theta_k, X_{k+1}) - c_\ell g_\ell(\theta_k), \quad
b_k := \mathbb{E}[U_{k+1}\mid\mathcal{F}_k], \quad Z_{k+1} := U_{k+1} - b_k
$$

$$
B_h(T) := \left(\mathbb{E}\Big[\max_{m\le n_h}\Big\|\sum_{k=0}^{m-1} h\, b_k\Big\|^2\Big]\right)^{1/2}
$$

**Theorem 4.3（学习时钟的偏差-方差准则）**：

$$
\Big(\mathbb{E}\sup_{t\le T}\|\bar\theta_h(t)-\theta(t)\|^2\Big)^{1/2} \;\le\; C^{\text{joint}}_T\Big(h + B_h(T) + \sqrt{T h\, V_h(T)}\Big)
$$

其中 $V_h(T)$ 是条件方差界。**$B_h(T)\to 0$ 且 $h V_h(T)\to 0$ ⇒ 依 $L^2$ 与依概率一致收敛。**

### 3.4 构造性修复：逆向概率门控（Corollary 4.4）

观测上下文后按开启概率 $p_{\ell,k+1} \ge p_h > 0$ 抽门 $\Gamma_{\ell,k+1}$，令 $a_{\ell,k} = c_\ell \Gamma_{\ell,k+1}/p_{\ell,k+1}$，则条件偏差为零，且

$$
\Big(\mathbb{E}\sup_{t\le T}\|\bar\theta_h(t)-\theta(t)\|^2\Big)^{1/2} \;\le\; C^{\text{gate}}_T\Big(h + \sqrt{T h\, p_h}\Big)
$$

**代价被显式暴露而非隐藏**：逆向加权去偏 ⇒ **稀有写变得更稀有但更大**（噪声被放大）。

### 3.5 随机时钟的极小极大下界（Corollary 4.4 的第二半）

设标量单位流，$p_k := \Pr(a_k > 0\mid\mathcal{F}_k)$，$J_h := \sum_{k<T/h}\mathbb{E}[p_k]$，则

$$
\mathbb{E}\,|\bar z_h(T)-T|^2 \;\ge\; T^2 J_h - T h
$$

**等号由恒定概率 $p_h = J_h h/T$ 的逆向加权 Bernoulli 时钟达到。** 于是：

- 稀疏区 $J_h = o(T/h)$：**极小极大 RMSE $=\Theta(T/\sqrt{J_h})$**；
- $p_h = h^\beta$ 时为 $\Theta(h^{(1-\beta)/2})$。

**白话**：随机时钟每把 RMSE 减半，**期望写次数要乘 4**；规则间隔只需乘 2。

### 3.6 确定性时钟：三个**精确**判据（无需解 ODE）

**Theorem 4.5（普适物理时间判据）**：设各漂移全局 $K$-Lipschitz，则

$$
\sup_{t\in[0,T]}\|\bar\theta_h(t)-\theta(t)\| \;\le\; C^{\text{raw}}_T (h + D_h(T))
$$

其中 $D_h(T)$ 汇总**每个块最大的累积超前/滞后**。**必要且充分**：一个调度族对**每个**全局 Lipschitz 漂移集合与初值都收敛到其宣称的 ODE，**当且仅当 $D_h(T)\to 0$**。

> **关键区分**："时钟可以有正确的总写次数与总权重，但在中途先超前后滞后" —— $D_h$ 抓的正是这种**中间误差**。作者强调这重要，因为"输出与耦合记忆会在后来的抵消发生之前就做出反应"。

**Theorem 4.6（共同时间与轨道判据）**：令 $\tau:[0,T]\to[0,\infty)$ 连续非减、$\tau(0)=0$，定义累积时钟路径与其偏差

$$
A_{\ell,h}(t_m) := \sum_{k=0}^{m-1} h\,a_{\ell,k}(h), \quad
D^\tau_h(T) := \sum_{\ell=1}^{L}\sup_{m\le n_h}\big|A_{\ell,h}(t_m) - c_\ell \tau(t_m)\big|, \quad
\omega_\tau(h) := \sup_{|s-t|\le h}|\tau(s)-\tau(t)|
$$

则

$$
\sup_{t\in[0,T]}\|\bar\theta_h(t) - y(\tau(t))\| \;\le\; C^\tau_T\big(D^\tau_h(T) + \omega_\tau(h)\big)
$$

**三种语义被精确分开**：

| 情况 | 判据 | 语义 |
|---|---|---|
| $\tau(t)=t$ | $D^\tau_h(T)\to 0$ | **物理时间保持** |
| 共享非恒等 $\tau$ | $D^\tau_h(T)\to 0$ | **轨道保持**（同一曲线不同速度） |
| 块间**相对**滞后 | 见 (16) 式 | **语义漂移**（连轨道都变了） |

对两个标量单位漂移块（$c_1=c_2=1$、零初值），轨道 $\mathcal{O} = \{(s,s): s\ge 0\}$：

$$
\sup_{m\le n_h}\mathrm{dist}\big|(A_{1,h}(t_m), A_{2,h}(t_m)), \mathcal{O}\big| = \frac{1}{\sqrt 2}\sup_{m\le n_h}|A_{1,h}(t_m)-A_{2,h}(t_m)|
$$

⇒ **块间持续相对滞后会改变状态空间轨道本身，无法用任何共同时间重参数化解释。**

### 3.7 稀疏周期实现的锐律（Theorem 4.7）

第 $\ell$ 块每 $q_\ell(h)$ 个微步写一次，写被乘以 $q_\ell(h)$ 以保持平均漂移：

$$
a_{\ell,k}(h) = q_\ell(h)\, c_\ell\, \mathbb{1}\{k \equiv r_\ell(h) \ (\mathrm{mod}\ q_\ell(h))\}
$$

**关键量不是跳过的微步数，而是两次写之间的物理时长** $\rho_h := h\max_\ell q_\ell(h)$。

1. 若 $\rho_h \le 1$：$\sup_t\|\bar\theta_h(t)-\theta(t)\| \le C^{\text{per}}_T (h + \rho_h)$；
2. **构造性逆命题**：对**任意**全局 Lipschitz 增广 Neural ODE $\dot z^{(\ell)} = f_\ell(z)$ 与任意周期/余数，若 $\rho_h\to 0$，其插值满足 $\sup_t\|\bar z_h(t)-z(t)\| \le C'_T(h+\rho_h)$；
3. **必要性**：若每块为常单位漂移，则 $\sup_t\|\bar z_h(t)-z(t)\| \ge \frac{T\rho_h}{2(T+2\rho_h)}$；
   ⇒ **周期时钟族实现每个全局 Lipschitz 增广 Neural ODE，当且仅当其最长物理间隙消失。**
4. 取公共周期 $q(h)=\lceil h^{-\beta}\rceil$，$\beta\in(0,1)$：活跃比例 $\Theta(h^\beta)$，最坏误差 $O(h^{1-\beta})$，且常漂移例给出匹配的 $\Omega(h^{1-\beta})$ ⇒ **密度-精度指数是渐近锐的。**

> **本仓视角**：$\rho_h \to 0$（**物理间隙**消失）而非 $q \to \infty$（**跳过步数**发散）是判据 —— 这与本仓 `clockwork_cfc.py`（时钟滴答机制）**恰好是同一族问题的连续时间版本**，但本仓至今没有对应的判据。

### 3.8 绝对写复杂度（Corollary 4.8）

固定 $T$，周期实现用 $O(T/\epsilon)$ 次写达到一致误差 $\le \epsilon$；反之，任何最多 $J$ 次写的分段常数标量轨迹满足

$$
\sup_{t\in[0,T]}|\bar z(t)-t| \;\ge\; \frac{T^2}{J+1}
$$

⇒ **极小极大 held-state 写复杂度 $=\Theta(1/\epsilon)$**（固定 $T$）。

### 3.9 对 CMS / HOPE 的特化

- **CMS（Continuum Memory Systems）**：chunk 大小 = **时钟周期**；增长中的 chunk 仅在"其连续时间时长与累积 chunk 残差**都**消失"时有效；
- **HOPE**：6 个可写记忆 = 增广状态分量；缩放其生成的 learning rate 与 retention rate 会把写放入**小增量区间**；而**固定的非平凡 retention 阻止了即使"仅 retention"的动力学也逼近同一初值的连续轨迹**。

## 4. 核心公式（LaTeX 汇总）

$$
\text{(T4.1)}\quad \sup_{t\in[0,T]}\|\bar\theta_h(t)-\theta(t)\| \le C_T\big(h + \eta_h(T) + N_h(T)\big)
$$

$$
\text{(Prop 4.2)}\quad \mathbb{E}[a_k\mid\mathcal{F}_k]=1,\ \mathbb{E}[G\mid\mathcal{F}_k]=0 \ \nRightarrow\ \dot\theta=0
$$

$$
\text{(T4.3)}\quad \Big(\mathbb{E}\sup_{t\le T}\|\bar\theta_h(t)-\theta(t)\|^2\Big)^{1/2} \le C^{\text{joint}}_T\big(h + B_h(T) + \sqrt{Th\,V_h(T)}\big)
$$

$$
\text{(Cor 4.4)}\quad a_{\ell,k} = \frac{c_\ell\,\Gamma_{\ell,k+1}}{p_{\ell,k+1}} \;\Longrightarrow\; \text{条件偏差}=0,\quad \text{RMSE}\ge\Theta(T/\sqrt{J_h})
$$

$$
\text{(T4.6)}\quad \sup_t\|\bar\theta_h(t)-y(\tau(t))\| \le C^\tau_T\big(D^\tau_h(T)+\omega_\tau(h)\big),\qquad
\sup_m\mathrm{dist}\big|(A_{1,h},A_{2,h}),\mathcal{O}\big| = \frac{1}{\sqrt2}\sup_m|A_{1,h}-A_{2,h}|
$$

$$
\text{(T4.7)}\quad \rho_h := h\max_\ell q_\ell(h),\qquad
\sup_t\|\bar z_h(t)-z(t)\| \le C'_T(h+\rho_h)\ \text{若}\ \rho_h\to 0;\qquad
\sup_t\|\bar z_h(t)-z(t)\| \ge \frac{T\rho_h}{2(T+2\rho_h)}
$$

$$
\text{(Cor 4.8)}\quad \text{周期写复杂度}=O(T/\epsilon),\qquad \sup_t|\bar z(t)-t| \ge \frac{T^2}{J+1}
$$

$$
\text{(密度-精度)}\quad q(h)=\lceil h^{-\beta}\rceil \;\Rightarrow\; \text{活跃比例}=\Theta(h^\beta),\quad \text{误差}=O(h^{1-\beta})\ (\text{且}\ \Omega(h^{1-\beta})\ \text{常漂移下锐})
$$

## 5. 关键成果与贡献

1. **前向一致性定理（Thm 4.1）**：NL 离散轨迹在固定时域上一致逼近**唯一**的增广 Neural ODE，误差分解为**离散化 / 时钟失配 / 更新噪声**三项可分离量。
2. **学习时钟的必要性**：给出**反例**（Prop 4.2）证明"边际速率匹配"不足，并给出**可判定的联合判据**（Thm 4.3：$B_h(T)$ 与 $hV_h(T)$）。
3. **构造性去偏**（Cor 4.4）：逆向概率门控把条件偏差置零，**同时把方差代价显式化**（不隐藏）。
4. **随机 vs 规则时钟的分离**（Cor 4.4 + Cor 4.8）：随机 $1/\sqrt J$、规则 $1/J$ ⇒ **随机时钟要写 4 倍才能减半误差**。
5. **三个精确的确定性判据**（Thm 4.5 / 4.6）：**物理时间保持 / 轨道保持 / 语义漂移** 三者被严格区分，且**不需要解 ODE**（只查累积时钟）。
6. **稀疏周期实现的锐律**（Thm 4.7）：**构造性逆命题**证明"任何全局 Lipschitz 增广 Neural ODE 都可由周期 NL 实现"，配上必要性 ⇒ **连续模型描述的是一类实现（等价类），而不是唯一调度**。
7. **对 CMS / HOPE 的具体诊断**：CMS 的 chunk 增长条件、HOPE 的 retention 固定化为何破坏连续轨迹 —— 两条都是**可操作**的工程结论。

## 6. 局限性与未来展望

### 6.1 作者自陈的边界（逐条引用，不得省略）

- **提供的是连续时间语义，不是新架构，也不是任务精度改进的实证**；
- 只处理**小的、光滑的**更新与**固定时域内稳定**的轨迹；
- **稀有放大写可能违反稳定性**；
- 逆向概率去偏**要求正的、已知的**开启概率；
- **突变事件、扩散尺度涨落、有限步优化**需要别的工具；
- **更新密度消失是渐近陈述，本身不证明墙钟节省**；
- 因此**不建立**语言模型精度、持续学习增益或生产效率。

### 6.2 本仓视角的额外限定

- 本篇是 **Neural ODE 路线**，**未涉及 CfC 闭式解**；把它直接套到本仓 `cfc.py` 的闭式族上**需要额外论证**（闭式解本身已经是"每步解析推进"，其"时钟"语义与本篇的离散写语义**不同构**）；
- 定理假设**全局 Lipschitz** 与**确定性均值场**；本仓的 CfC 变体大多带**输入依赖**的 $\tau$（$\tau_{\text{eff}}$），落在"学习时钟"那一侧 ⇒ **Prop 4.2 的反例恰好是本仓多 $\tau$ 变体的风险面**；
- 论文**没有**任何真实数据/任务结果 ⇒ **不能引用任何"改进"数字**。

### 6.3 对本仓的直接可执行项

**四条新消融轴（建议进 bench）**：

1. **"累积时钟等价性"轴**：对本仓两个变体（如同一个 CfC 的两支 $\tau$），比较其**每步更新量累积和**在每个物理时刻的偏差 —— 直接对应 $D_h(T)$；若两变体的累积时钟不同，则**它们的 MSE 差异不可解释为机制优劣**。
2. **"门-更新乘积偏差"轴**：对带门控/脉冲/EMA 的变体（`binary_gated_pulse_cfc.py` / `pulse_gated_cfc.py` / `ema_gated_pulse_cfc.py` / `ema_h_cfc.py` / `ema_x_cfc.py`），计算 $b_k = \mathbb{E}[a_k G_k \mid \mathcal{F}_k]$ 的量级 ⇒ 直接对应 Prop 4.2 的反例风险面（**这是本仓门控族第一次有可判定的失败判据**）。
3. **"物理间隙 vs 跳过步数"轴**：本仓 `clockwork_cfc.py` 的 tick 间隔如果**以步数**定义而 $\Delta t$ 不规则，则"跳过 $q$ 步"≠"物理间隙 $hq$ 消失" ⇒ 按本篇判据，该实现**在 $\Delta t$ 抖动下不等价**。这是一个**可立即验证**的假设。
4. **"写复杂度 vs 精度"轴**：若本仓要做多分支稀疏写（按分支/按步激活），必须同时报**写次数**与**$1/J$ vs $1/\sqrt J$ 的量级**。

**两条新变体候选**：

- **`ClockEquivalentCfCCell`**：带**累积时钟记账**的 CfC 单元（记录每分支累计内部时间），使本仓多 $\tau$ 变体**可被 T4.5/T4.6 判据检验**；
- **`InverseProbGatedCfCCell`**：把 Cor 4.4 的逆向概率门控（$a \propto \Gamma/p$）实现为 CfC 的**输入依赖时间常数**修正 —— 注意这会**放大稀有写**，与本仓已有的 `adaptive_time_constant_cfc.py` 思路相容，但**必须同时报方差代价**。

## 7. 与本仓既有结论的关系（避免重复踩坑）

- **本仓 NR-06（"LNN 在标准主基准上 SOTA 横扫"不可重复）**：本篇**没有**任何主基准结果，**不构成对 NR-06 的支持或反驳**；
- **本仓 2026-11-13 的 CT-GRU 悬案（"$\ln\tau$ 空间 softmax 软路由 vs 硬分组多分支"）**：本篇给了一个**独立的第三种可能** —— 若两个分支的**累积时钟**不同，则"多分支"未必是"多 $\tau$"，也可能是"同一 $\tau$ 的不同速率实现"。⇒ **在回答"多 $\tau$ 变体是不是一回事"之前，必须先做消融轴 1（累积时钟等价性）**；
- **本仓 2026-12-08 的"液态慢"口径修正（慢的是单一隐状态 + 全序列单次连续积分这条实现路径）**：本篇提供同向证据 —— **"写次数"与"轨迹等价"是两个独立量**，调度稀疏化只有在**物理间隙消失**时才保持语义。

## 8. 一句话总结

> **它把"多速率/稀疏更新"从工程直觉变成了一组可判定的充要条件：连续模型描述的是一类实现（等价类）；等价性由累积时钟决定（不需要解 ODE）；随机时钟的误差地板是 $1/\sqrt J$，规则时钟是 $1/J$；而"平均无偏"完全不足以保证轨迹正确 —— 必须联合控制门与更新的乘积偏置。**
