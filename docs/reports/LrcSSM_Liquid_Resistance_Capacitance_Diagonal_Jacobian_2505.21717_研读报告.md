---
title: "Parallelization of Non-linear State-Space Models: Scaling Up Liquid-Resistance Liquid-Capacitance Networks for Efficient Sequence Modeling"
date: 2027-01-02
tags: [LNN, LTC, LRC, State-Space-Model, 对角Jacobian, 并行scan, 梯度稳定性, 消融纪律, 复算]
arxiv_id: 2505.21717v6
---

# 研读报告：LrcSSM — 把液态电阻/液态电容网络的 Jacobian 从模型结构上做成对角阵，让并行化变成**精确**而非近似

> **本报告定位**：对 arXiv:2505.21717v6 的独立研读。全文数字**全部**来自 `papers/2505.21717/2505.21717.txt`（1068 行，由本地 PDF 提取）与 `2505.21717.pdf` 的二次核对；凡标注「复算」的结论由本人独立重算，**不引用论文自述数字**。文末 §9 给出**证据行号索引**，供抽查。
>
> **诚实约束前置（四条，读者请先读）**：
> 1. **对比对象是线性 SSM，不是 CfC/LTC**。论文全文**没有任何 LTC / CfC / NCP 基线**，也没有 CfC 对照。它的对照组是 LRU / S5 / S6 / Mamba / LinOSS / Transformer / RFormer / NRDE / NCDE / Log-NCDE ⇒ **本篇不得被读作"液态网络更好"的证据**，也不得用于任何"LNN 优于 Transformer"的表述（本仓 `AGENTS.md` NR-06）。
> 2. **统计口径**：主表报 5 个随机切分的均值 ± 误差与 6 个数据集的聚合。**论文未做任何显著性检验，未报置信区间，未报方差分解**（§6.2）。
> 3. **基线数字大量转引**：Table 1 中 † 标记的 9 个模型来自 [37]（LinOSS 论文），‡ 标记的 2 个来自 [29]（RFormer 论文）；**只有 LrcSSM 一行是作者自己跑的**。
> 4. **采样**：全部实验用**固定步长 Δt = 1**、等间隔序列。**论文未做任何不等间隔/不规则采样对照**，⇒ **无法用于回答本仓最关心的"连续时间在不等间隔采样下的收益"命题**。
>
> **硬件边界**：本文为纯文献研读与代数/算术复算，不涉及任何真实硬件控制动作（沿用本仓 2026-06-09 用户偏好 critical 级）。

---

## 1. 元数据

- **论文标题**：Parallelization of Non-linear State-Space Models: Scaling Up Liquid-Resistance Liquid-Capacitance Networks for Efficient Sequence Modeling
- **作者**：Mónika Farsang（TU Wien，通讯作者 monika.farsang@tuwien.ac.at）, Ramin Hasani（MIT CSAIL + Liquid AI）, Daniela Rus（MIT CSAIL + Liquid AI）, Radu Grosu（TU Wien）
- **机构**：Technische Universität Wien (TU Wien)；MIT CSAIL；Liquid AI
- **发表时间**：arXiv:2505.21717，**v1 2025-05-27，v6 2025-12-14**（cs.LG/cs.AI/cs.NE）；论文致谢中提到"anonymous NeurIPS reviewers"，即 **NeurIPS 2025**
- **代码**：https://github.com/MoniFarsang/LrcSSM （论文 §2 末行自述）
- **本地 PDF**：[papers/2505.21717/2505.21717.pdf](../../papers/2505.21717/2505.21717.pdf) ／ 纯文本 [papers/2505.21717/2505.21717.txt](../../papers/2505.21717/2505.21717.txt)（1068 行）
- **arXiv**：https://arxiv.org/abs/2505.21717
- **关联概念**：LTC（Hasani 2021）→ STC（Farsang 2024, ICRA）→ **LRC**（Farsang 2024, NeuroAI@NeurIPS 2024）→ **LrcSSM**（本文）；DEER / quasi-DEER / ELK 并行化路线（Lim 2024 / Gonzalez 2024）；Liquid-S4（Hasani 2023）；LinOSS（ICLR 2025）；Mamba / S6；SSD 框架（Dao & Gu 2024）；UEA-MTSCA 分类基准；收缩映射与梯度稳定性（ρ-Lipschitz）
- **与本仓已有的 RLC 研读的关系**：本仓已研读过 **arXiv:2403.08791**（Liquid Resistance Liquid Capacitance Networks，NeuroAI@NeurIPS 2024），见 [RLC_Networks_Liquid_Resistance_Capacitance_2403.08791_研读报告.md](RLC_Networks_Liquid_Resistance_Capacitance_2403.08791_研读报告.md)。**本文是同一作者线（LRC）的"可并行化 / 可规模化"版本**，两篇的关系见 §3.5 与 §7.1。
- **本仓定位**：🔴 **本篇不是"液态网络更有效"的证据**（零液态基线）；它的价值在**三条工程/方法论层面**：① 对角 Jacobian 的**结构性**并行化路线（精确 vs 近似）；② 一条**可调的 ρ 幂界形式化稳定性保证**的写法；③ **τ 的因子分解（液态电阻 × 液态电容）**这条本仓尚未系统占用的消融轴。

---

## 2. 核心问题

**第一个问题：非线性 RNN 的"表达力优势"与"可并行化"互斥。** 线性结构化 SSM（S4/S5/S6/Mamba）之所以统治长序列，靠的是状态转移矩阵 $A$ 在时间维上**不随状态与输入变化**，因而可以把整条序列的递推写成一次卷积或一次并行 scan。但非线性 RNN 天然更擅长刻画"输入相关性"——作者在 §1 明确说这"should arguably capture input correlations in a more refined way through their state"。问题在于非线性模型的 $A$ 依赖当前状态，逐时刻线性化后的 Jacobian 是**稠密方阵**，塞不进并行 scan。这条张力的后果在 §2.2 被写得很直白：DEER 用并行版牛顿法线性化非线性 RNN，但**稠密 Jacobian 无法扩展到长序列**，且未阻尼牛顿法缺乏全局收敛保证、实践中经常发散。

**第二个问题：已有的"取对角"路线是"事后近似"。** Gonzalez 等（[8]）的 quasi-DEER / quasi-ELK 走的是：先算稠密 Jacobian，**再把非对角元扔掉只留对角**（Algorithm 1 第 8 行 `Js ← DIAG(Js)`），并用 Levenberg–Marquardt 与 Kalman 平滑的等价性 + 信赖域来稳住牛顿迭代。作者指出这条路有两个硬伤：其一，**被丢弃的非对角元可能恰好编码了神经元之间沿反馈回路的多步耦合信息**；其二，quasi 近似即使在 DEER 内部也是**近似**而非精确解。本文要问的是：**能不能不靠事后取对角，而靠模型结构本身让 Jacobian 天生就是对角阵？** 若能，则并行更新的第 8 行整个可以删掉，得到的不是近似而是**精确**解。

**第三个问题：输入依赖的状态矩阵有没有稳定性保证？** 线性 S4/S6 用 $\operatorname{Re}(A)<0$ + 卷积核，前向激活有界且反向根本不出现 Jacobian 链。但一旦引入**输入依赖甚至状态依赖**的 $A$（Liquid-S4、Mamba、LrcSSM 都属于此类），反向传播就要穿过真实的递推步，梯度会不会炸？作者把这个问题列成一条独立的技术主张，并在附录 A.1 给出一条**可调 ρ 的幂界**定理，同时逐一点名其他模型在这件事上的状态（S4/S6 / Mamba / LinOSS / Liquid-S4，详见 §3.4 与 §5.4）。

**第四个问题（作者自陈的落差）：非线性动力学到底能不能打过线性 SSM？** 作者在 §4 的 Related Work 里直接引用 LRU 的立场"linear recurrence is sufficient"，并说"in this work we show that incorporating non-linearity in the transition dynamics can offer significant advantages"。但他们的实验口径是：**6 个 UEA-MTSCA 分类数据集、5 个随机切分、平均精度**，且**除 LinOSS-IM 外没有真正超越的对象**（§6 讨论段自陈）。

**问题被重新表述为什么形式**：**能否通过修改液态电阻-液态电容网络（LRC）的突触结构，使状态转移矩阵天然对角，从而在保留非线性状态依赖（液态性）的同时，获得线性 SSM 级别的并行化（精确更新、$O(TD)$ 复杂度、$O(\log T)$ 顺序深度），并附带一条可证明的梯度稳定性保证？**

---

## 3. 方法论与核心思路

### 3.1 总体架构

```
 输入序列 (p × T)
        │
        ▼
 ┌─────────────────────────────────────────────────────────┐
 │  Input encoder (维度 64)  →  Pre-Normalization           │
 └─────────────────────────────────────────────────────────┘
        │
        ▼
 ┌─────────────────────────────────────────────────────────┐
 │  LrcSSM block  × #blocks (实验用 2 / 4 / 6)                │
 │  ┌───────────────────────────────────────────────────┐  │
 │  │ 非线性、状态与输入依赖的 LRC  (D × T)               │  │
 │  │  ẋ = A(x,u) x + b(x,u)，A 为对角阵 (Eq.13)          │  │
 │  │  ⇒ Jacobian 天然对角 ⇒ 并行 Newton/ELK 精确更新     │  │
 │  └───────────────────────────────────────────────────┘  │
 │  Post-Normalization → MLP → skip connection               │
 └─────────────────────────────────────────────────────────┘
        │
        ▼
   Decoder → 输出
```

**角色分工**：*LRC 动力学块*承载表达力；*对角化设计*承载可并行性（这是本文唯一的结构性创新）；*block 化堆叠*承载深度（论文 §3.3 明确：原版 LRC 是**单计算层**，LrcSSM 改成类似 LRU/S5 的 block 式设计）；*MLP + skip connection* 承载读出。

**上下文关系**：本文把 LrcSSM 定位为 **SSD（Structured State-Space Duality）框架**下的模型——"its main focus is on designing an RNN that behaves almost like an SSM (diagonalizable and parallelizable)"（§4）。它同时指出并行无状态推理（state-free inference, [33]）可以与 LrcSSM 组合以进一步提效。

### 3.2 核心模块 1：LRC 动力学本体（Eq. 1–7）

LRC 是 LTC 谱系的下一环：**STC 引入饱和，LRC 再引入非常数膜电容（elastance 是电容的倒数）**。

遗忘电导与更新电导（LTC 的两块基石，Eq. 1–2）：

$$\begin{aligned}
f_i(x,u) &= \sum_{j=1}^{m+n} g^{\max}_{ji}\,\sigma\!\left(a_{ji} y_j + b_{ji}\right) + g^{\text{leak}}_i \tag{1}\\[2pt]
z_i(x,u) &= \sum_{j=1}^{m+n} k^{\max}_{ji}\,\sigma\!\left(a_{ji} y_j + b_{ji}\right) + g^{\text{leak}}_i \tag{2}
\end{aligned}$$

其中 $y=[x,u]$ 拼接了所有神经元的膜电位与外部输入；$g^{\max}_{ji}$ 是最大突触通道电导，$a_{ji},b_{ji}$ 参数化通道开合的 sigmoid，$g^{\text{leak}}_i$ 是漏电导；$k^{\max}_{ji}=g^{\max}_{ji} e^{e^{\text{rev}}_{ji}/e^{\text{leak}}_i}$，$e^{\text{rev}}_{ji}$ 是突触反转电位。

**elastance（电容的倒数）**（Eq. 3）：

$$\sigma\!\left(\epsilon_i(x,u)\right)=\sigma\!\left(\sum_{j=1}^{m+n} w_{ji} y_j + v_j\right) \tag{3}$$

生物动机（LTC/STC 假设电容恒为 1，真实神经元并非如此）：电容对前突触膜电位与外部输入有非线性依赖，因为两者都会引起神经元形变。

**三代液态网络的动力学**（Eq. 4–6）：

$$\begin{aligned}
\text{LTC}:&\quad \dot x_i = -f_i(x,u)\,x_i + z_i(x,u)\,e^{\text{leak}}_i \tag{4}\\[2pt]
\text{STC}:&\quad \dot x_i = -\sigma\!\left(f_i(x,u)\right)x_i + \tau\!\left(z_i(x,u)\right)e^{\text{leak}}_i \tag{5}\\[2pt]
\text{LRC}:&\quad \dot x_i = \left(-\sigma\!\left(f_i(x,u)\right)x_i + \tau\!\left(z_i(x,u)\right)e^{\text{leak}}_i\right)\sigma\!\left(\epsilon_i(x,u)\right) \tag{6}
\end{aligned}$$

**关键的时间常数分解（本文的物理核心，§2.1 末段）**：

$$\frac{1}{RC} = \sigma\!\left(f(x,u)\right)\cdot\sigma\!\left(\epsilon(x,u)\right),\qquad R=\frac{1}{\sigma(f(x,u))},\quad C=\frac{1}{\sigma(\epsilon(x,u))} \tag{6b}$$

> ⚠️ **口径校正（据 PDF 二次核对）**：任务交办时把 $1/RC$ 写成 $\sigma(f)/\sigma(\epsilon)$，**但论文原文是乘积**（txt 第 171–174 行与 PDF 第 88 行的抽取文本一致：`1/RC =σ(f(x,u))·σ(ϵ(x,u))`）。这一点很要紧——只有**乘积**形式才与随后的分解 $R=1/\sigma(f)$、$C=1/\sigma(\epsilon)$ 自洽（$1/(RC)=\sigma(f)\sigma(\epsilon)$）。**若写成商，则 $R,C$ 的定义推不出该式**。本报告按论文原文（乘积）书写。
>
> 另一个必须读清的结构细节：**电阻 $\sigma(f)$ 只作用在漏电项（$-\sigma(f)x$）上，电容 $\sigma(\epsilon)$ 作用在两项上**。展开 Eq. 6：$\dot x_i=-\sigma(f)\sigma(\epsilon)x_i+\tau(z)\sigma(\epsilon)e^{\text{leak}}_i$ —— 这正是 Eq. 11 的写法，也是本仓 RLC 研读报告 §8.1 判定"**电阻只衰减漏电、电容衰减全体**"的独立佐证（见 §3.5）。

状态推进用**显式 Euler**（Eq. 7）：

$$\text{LRC}:\quad x_t = x_{t-1} + \Delta t\,\dot x_{t-1} \tag{7}$$

### 3.3 核心模块 2：对角化设计——让 Jacobian 天然对角（Eq. 8–14）

**动机的精确表述**（§3）：状态连接子矩阵 $a^x$、$w^x$、$g^{\max,x}$ 都是**常数参数矩阵，本身可对角化**；因此在 LRC 中把交叉项全部对角化归零，**直接学复数对角（向量）**即可。于是非对角元对动力学的贡献被"折叠进对角阵的复特征值里"，而不是被丢弃。

**做法**：把 Eq. 1–3 的求和项拆成**状态依赖组**与**输入依赖组**。状态依赖组**只保留自环突触**（cross-state 项全部置零）；输入依赖组**保留全部外部输入 $u$ 的交叉项**（因为这部分在 Jacobian 里本来就会被置零，留着不损失信息）。上标 $x$ 标记状态依赖部分的可学习参数，上标 $u$ 标记输入依赖部分。

$$\begin{aligned}
f^*_i(x_i,u) &= \underbrace{g^{\max,x}_i\,\sigma\!\left(a^x_i x_i + b^x_i\right)}_{\text{$x_i$ 状态依赖}} + \underbrace{g^{\max,u}_i\,\sigma\!\left(\sum_{j=1}^{n} a^u_{ji} u_j + b^u_j\right)}_{\text{$u$ 输入依赖}} + g^{\text{leak}}_i \tag{8}\\[3pt]
z^*_i(x_i,u) &= \underbrace{k^{\max,x}_i\,\sigma\!\left(a^x_i x_i + b^x_i\right)}_{\text{$x_i$ 状态依赖}} + \underbrace{k^{\max,u}_i\,\sigma\!\left(\sum_{j=1}^{n} a^u_{ji} u_j + b^u_j\right)}_{\text{$u$ 输入依赖}} + g^{\text{leak}}_i \tag{9}\\[3pt]
\epsilon^*_i(x_i,u) &= \underbrace{w^x_i x_i + v^x_i}_{\text{$x_i$ 状态依赖}} + \underbrace{\sum_{j=1}^{n} w^u_{ji} u_j + v^u_j}_{\text{$u$ 输入依赖}} \tag{10}
\end{aligned}$$

**最终模型（Eq. 11）与 SSM 形式（Eq. 12–14）**：

$$\dot x_i = -\sigma\!\left(f^*_i(x_i,u)\right)\sigma\!\left(\epsilon^*_i(x_i,u)\right)x_i + \tau\!\left(z^*_i(x_i,u)\right)\sigma\!\left(\epsilon^*_i(x_i,u)\right)e^{\text{leak}}_i \tag{11}$$

$$\dot x = A(x,u)\,x + b(x,u) \tag{12}$$

$$A(x,u)=\operatorname{diag}\!\Big(-\sigma\!\left(f^*_1(x_1,u)\right)\sigma\!\left(\epsilon^*_1(x_1,u)\right),\ \ldots,\ -\sigma\!\left(f^*_i(x_i,u)\right)\sigma\!\left(\epsilon^*_i(x_i,u)\right),\ \ldots,\ -\sigma\!\left(f^*_m(x_m,u)\right)\sigma\!\left(\epsilon^*_m(x_m,u)\right)\Big) \tag{13}$$

$$b(x,u)=\Big[\tau\!\left(z^*_1(x_1,u)\right)\sigma\!\left(\epsilon^*_1(x_1,u)\right)e^{\text{leak}}_1,\ \ldots,\ \tau\!\left(z^*_i(x_i,u)\right)\sigma\!\left(\epsilon^*_i(x_i,u)\right)e^{\text{leak}}_i,\ \ldots,\ \tau\!\left(z^*_m(x_m,u)\right)\sigma\!\left(\epsilon^*_m(x_m,u)\right)e^{\text{leak}}_m\Big] \tag{14}$$

**这就是全部秘密**：$A(x,u)$ 是**对角阵** ⇒ 状态更新的 Jacobian 就是 $\partial(Ax+b)/\partial x = A$（$A$ 不含其它维度状态）⇒ **Algorithm 1 第 8 行 `Js ← DIAG(Js)` 整个不需要了**，并行更新从"quasi 近似"变成"**精确**"。

> 🔴 **一条必须点破的耦合结构细节**：Eq. 11 里**电阻 $\sigma(f^*)$ 只乘在漏电项上，电容 $\sigma(\epsilon^*)$ 乘在两项上**。展开后
> $\dot x_i = \sigma(\epsilon^*_i)\big[-\sigma(f^*_i)x_i + \tau(z^*_i)e^{\text{leak}}_i\big]$，
> 于是**衰减系数** $=\sigma(f)\sigma(\epsilon)=1/(RC)$，而**驱动项系数** $=\sigma(\epsilon)$（**不含 $\sigma(f)$**）。这一结构与本仓 `LRCCell` 的实现不同，详见 §3.5。

### 3.4 核心模块 3：并行化与形式化稳定性（附录 A.1–A.2）

**并行化的算法位置**：LrcSSM 直接复用 ELK/DEER 的迭代框架（Algorithm 1，第 196–211 行），但**跳过第 8 行**。代价是每步仍需**牛顿迭代**直到相邻两次状态更新的无穷范数差低于阈值——论文 §6 的 Limitations 段明确承认："LRCs need multiple Newton steps to converge at each iteration, which linear SSMs do not require"，并用 Figure 2 给出每个数据集的平均迭代次数（**论文未给出具体数值，只有图**）。

**Theorem 1（梯度稳定性）**——先看它依赖的离散递推（Eq. 17）：

$$x_{t+1} = \lambda_t x_t + b_t,\qquad 0<\lambda_t\le\rho<1 \tag{17}$$

$\rho$ 是**用户选择的半径**（典型 0.9–0.99），由 **tanh-clamp** 或 **negative–softplus–exponential** 参数化强制。

**Lemma 1（ρ-收缩）**：对任意 $x,y\in\mathbb{R}^D$，$\|x_{t+1}-y_{t+1}\|_2=\|\lambda_t(x-y)\|_2\le\rho\|x-y\|_2$。

**前向有界（Eq. 18）**：迭代 Lemma 1 得

$$\|x_t\|_2 \le \rho^t\|x_0\|_2 + \frac{1-\rho^t}{1-\rho}\,B,\qquad B:=\max_{s\le t}\|b_s\|_2 \tag{18}$$

**⇒ 隐状态无论序列多长都不会爆炸。**

**Theorem 1（梯度稳定性）**：设损失 $L$ **只依赖末态** $x_T$。则对任意 $0\le\tau<T$，

$$\bigl\|\nabla_{x_\tau}L\bigr\|_2 \le \rho^{\,T-\tau}\,\bigl\|\nabla_{x_T}L\bigr\|_2$$

**⇒ Jacobian 链的范数 ≤ 1，不会爆炸。** 证明：单步 Jacobian 为 $J_t=\lambda_t$，故 $\|J_t\|_2\le\rho$；反向传播要连乘 $T-\tau$ 个 Jacobian，$\nabla_{x_\tau}L = J_\tau^\top\cdots J_{T-1}^\top\nabla_{x_T}L$，由谱范数的次乘性立得。

**"受控消失"与深层堆叠**：因为 $\rho$ 可调，梯度**至多**几何衰减——取 $\rho\approx0.99$ 可保住长程信号，更小的 $\rho$ 相当于加正则。对 $L$ 层堆叠（各层半径 $\rho_\ell$），界变为

$$\bigl\|\nabla^{(\text{layer}\,L)}_{x_\tau}L\bigr\|_2 \le \left(\prod_{\ell=1}^{L}\rho_\ell^{\,T-\tau}\right)\bigl\|\nabla_{x_T}L\bigr\|_2$$

**复杂度与算力最优（附录 A.2 + Table 3）**：

| 架构 | F/B FLOPs | 显存 | 并行深度 |
|---|---|---|---|
| Mamba [10] | $O(TD)$ | $O(D)$ | $O(\log T)$ |
| LinOSS [37] | $O(TD)$ | $O(D)$ | $O(\log T)$ |
| **Liquid-S4 [15]** | $O(TD)$ | $O(D)$ | 🔴 **$O(T)$（无法并行）** |
| S4 / Hyena [13, 34] | $O(T\log T\,D)$ | $O(T)$ | $O(\log T)$ |
| Transformer [21] | $O(T^2D)$ | $O(T^2+TD)$ | $O(1)$ |
| **LrcSSM (ours)** | $O(TD)$ | 🔴 **$O(TD)$** | $O(\log T)$ |

（Table 3，txt 第 760–767 行。**注意 LrcSSM 的显存 $O(TD)$ 是 Mamba/LinOSS/Liquid-S4 的 $O(D)$ 的 T 倍**——这是它相对线性 SSM 的**结构性劣势**，对本仓边缘部署取向尤其重要。）

**算力最优缩放律（Eq. 19）**：$\operatorname{Loss}(C)=A\,C^{-\beta}+E$，$C$ 为 FLOPs。论文给的参照带：稠密注意力 $\beta\approx0.48$–0.50；线性时间 RNN/SSM（Mamba、Hyena）$\beta\approx0.42$–0.45；混合模型可到 0.41。作者说 $\beta\approx0.42$ 对 LrcSSM 是"a defensible prior"，并**明确用了 "expect" / "prior" 这类措辞**——⚠️ **这是外推的先验，不是实测**；论文**没有做 LrcSSM 的缩放律实验**。

### 3.5 与 LTC / CfC / GRU / LRC 的关系（家族区分，必须写清）

| 模型 | 状态动力学 | 时间常数 τ 的处理 | 求解方式 | Jacobian |
|---|---|---|---|---|
| **LTC**（Hasani 2021, Eq. 4） | $\dot x=-f(x,u)x+z(x,u)e^{\text{leak}}$ | $f$ 隐含一个输入依赖的衰减率（"液态"） | 数值 ODE 求解器 / 闭式近似 | 稠密 |
| **STC**（Farsang 2024, Eq. 5） | LTC + sigmoid/tanh 饱和 | 同上 + 饱和门 | 同上 | 稠密 |
| **LRC**（Farsang 2024 NeuroAI, Eq. 6） | STC + 非常数电容 elastance | **$1/RC=\sigma(f)\sigma(\epsilon)$，电阻与电容解耦** | 显式 Euler 一步展开 | 稠密 |
| **LrcSSM（本文）** | LRC + **自环化 + 复对角** | 同 LRC，但 $A,b$ 的系数**只依赖自身状态 $x_i$**（输入依赖保留全量） | **并行 scan + 牛顿/ELK 迭代（精确）** | ✅ **天然对角** |
| **CfC**（Hasani 2022） | LTC 的**闭式**解 $\sigma(-f t)\odot g + [1-\sigma(-f t)]\odot h$ | 闭式展开，**无需求解器** | 无求解器 | 逐元素（非矩阵形式） |
| **GRU**（本文 §D.1 的改写） | $\dot x=-z x + z c$ | 门 $z$ 即衰减率 | 显式 Euler（$\Delta t=1$） | ✅ 对角（改写后） |

**与 LTC 的关系**：LrcSSM 的 Eq. 8–11 是 LTC 电导公式（Eq. 1–2）的**自环化版本**，"液态"性质（输入依赖 + 状态依赖的衰减）完整保留。

**与 CfC 的关系**：**本文零 CfC 对照**。方法论上二者是**互补的两条并行化路线**：CfC 通过**闭式解**绕开求解器（一次前向，无迭代），LrcSSM 通过**对角化**让迭代式并行化变成精确（多次迭代，可并行）。**本仓不应把二者混为一谈**：闭式 ≈ 便宜但近似的常数步；LrcSSM ≈ 贵但精确的可变步。二者甚至可以叠加（对角化的 CfC），论文**未做**。

**与 GRU 的关系**（附录 D.1 给出了完整的推广配方）：任何非线性 RNN $x_t=q_t(x_{t-1},u_t)x_{t-1}+s_t(x_{t-1},u_t)$ 都可以写成 $\dot x=A(x,u)x+b(x,u)$，其中 $A=q-1$、$b=s$；再把 $A$ 强制为对角即得一个"SSM 化的门控 RNN"。GRU 的具体写法：$\dot x=z(-x+c)$ ⇒ $A(x,u)=-z$（对角）、$b(x,u)=z c$。论文据此构造了 MguSSM / GruSSM / LstmSSM（Table 2）。

**与本仓 `LRCCell` 的关系（🔴 必须点破，本仓是"被本文修正的对象"）**：
本仓 `lnn/core/variants.py:346` 有 `LRCCell` / `LRCNetwork`，其 docstring 自己写着"**This is NOT the LRC of arXiv:2403.08791** … 电阻因子只作用在漏电项上（本文 LRCU 的解耦形式）… 此处是**耦合**形式"。核对源码（`variants.py:389-396`）：

```
R = softplus(R_base) + f_resistance(combined)
C = softplus(C_base) + f_capacitance(combined)
tau = R * C
dhdt = (-h + input_term) / tau        # ⇒ (1/(RC))·(-h + drive)
```

⇒ 本仓的衰减系数 $=1/(RC)$（与论文一致），但**驱动项也被 $1/(RC)$ 缩放**，即**本仓的电阻 $R$ 衰减了驱动项**；而论文 Eq. 6/11 的驱动项只被电容 $\sigma(\epsilon)$ 缩放、**不含 $\sigma(f)$**。⇒ **本仓 `LRCCell` 与本文 LRC 动力学不是同一个模型**（结论与本仓 RLC 研读报告 §8.1 一致，本文提供第二个独立佐证）。此外本仓 `LRCCell` 还差三样：(i) 走 `torchdiffeq.odeint(method='rk4')` 的**顺序**路径、无并行 scan；(ii) 无自环化 ⇒ **Jacobian 不是对角**；(iii) 无 $\rho$ 钳制 ⇒ **拿不到 Theorem 1**。

### 3.6 与线性 SSM 的差异（论文 §3.2 的四条对照）

1. 线性 SSM 的状态更新与输入更新**没有非线性**（$A$、$B$ 都是常数），所以能沿时间维并行；本文**两条都做成非线性**。
2. 线性 SSM 的 $A$ 一般时不变；近期工作引入 $A(u)$（Liquid-S4、Mamba）；**本文的 $A$ 同时依赖状态与输入，$A(x,u)$**。且本文**不用传统的 $B$ 矩阵**乘输入，改用 $b(x,u)$，让输入对状态更新有更"嵌入"的影响。
3. 线性 SSM 需要专门初始化（HiPPO 或特定的纯对角参数化）；**本文的 $A,b$ 元素由生物学方程（Eq. 13/14）直接算出**。
4. 线性 SSM 形式为 $\dot x=Ax+Bu$、$y=Cx+Du$（Eq. 15–16）；本文是 $\dot x=A(x,u)x+b(x,u)$，**没有输出方程 $y=Cx$**（读出由 block 尾部的 MLP 承担）。

---

## 4. 核心公式提取

| 编号 | 公式 | 含义 |
|---|---|---|
| Eq. 1 | $\displaystyle f_i(x,u)=\sum_{j=1}^{m+n} g^{\max}_{ji}\,\sigma(a_{ji}y_j+b_{ji})+g^{\text{leak}}_i$ | LTC 遗忘电导；$y=[x,u]$；$g^{\max}$ 最大通道电导，$g^{\text{leak}}$ 漏电导 |
| Eq. 2 | $\displaystyle z_i(x,u)=\sum_{j=1}^{m+n} k^{\max}_{ji}\,\sigma(a_{ji}y_j+b_{ji})+g^{\text{leak}}_i$，$k^{\max}_{ji}=g^{\max}_{ji}e^{e^{\text{rev}}_{ji}/e^{\text{leak}}_i}$ | LTC 更新电导；$e^{\text{rev}}$ 突触反转电位决定符号 |
| Eq. 3 | $\displaystyle \sigma(\epsilon_i(x,u))=\sigma\!\Big(\sum_{j=1}^{m+n} w_{ji}y_j+v_j\Big)$ | **elastance（电容的倒数）**：膜电容随前突触电位/输入非线性变化 |
| Eq. 4 | $\dot x_i=-f_i(x,u)x_i+z_i(x,u)e^{\text{leak}}_i$ | **LTC**：漏电 + 更新电流 |
| Eq. 5 | $\dot x_i=-\sigma(f_i(x,u))x_i+\tau(z_i(x,u))e^{\text{leak}}_i$ | **STC**：在 LTC 上加饱和（$f$ 用 sigmoid、$z$ 用 tanh），**电容恒为 1** |
| Eq. 6 | $\dot x_i=\big(-\sigma(f_i(x,u))x_i+\tau(z_i(x,u))e^{\text{leak}}_i\big)\sigma(\epsilon_i(x,u))$ | **LRC**：再乘一个非常数电容因子 |
| Eq. 6b（正文 §2.1，非编号） | $\displaystyle \tfrac{1}{RC}=\sigma(f(x,u))\cdot\sigma(\epsilon(x,u))$，$R=1/\sigma(f)$，$C=1/\sigma(\epsilon)$ | 🔴 **时间常数的因子分解**：液态电阻 × 液态电容（**乘积，不是商**） |
| Eq. 7 | $x_t=x_{t-1}+\Delta t\,\dot x_{t-1}$ | 状态推进用**显式 Euler**（实验固定 $\Delta t=1$） |
| Eq. 8 | $\displaystyle f^*_i(x_i,u)=\underbrace{g^{\max,x}_i\sigma(a^x_i x_i+b^x_i)}_{x\text{ 依赖}}+\underbrace{g^{\max,u}_i\sigma(\sum_{j=1}^{n}a^u_{ji}u_j+b^u_j)}_{u\text{ 依赖}}+g^{\text{leak}}_i$ | **自环化的遗忘电导**（cross-state 置零，cross-input 全留） |
| Eq. 9 | $\displaystyle z^*_i(x_i,u)=\underbrace{k^{\max,x}_i\sigma(a^x_i x_i+b^x_i)}_{x\text{ 依赖}}+\underbrace{k^{\max,u}_i\sigma(\sum_{j=1}^{n}a^u_{ji}u_j+b^u_j)}_{u\text{ 依赖}}+g^{\text{leak}}_i$ | 自环化的更新电导 |
| Eq. 10 | $\displaystyle \epsilon^*_i(x_i,u)=\underbrace{w^x_i x_i+v^x_i}_{x\text{ 依赖}}+\underbrace{\sum_{j=1}^{n}w^u_{ji}u_j+v^u_j}_{u\text{ 依赖}}$ | 自环化的 elastance |
| Eq. 11 | $\dot x_i=-\sigma(f^*_i)\sigma(\epsilon^*_i)x_i+\tau(z^*_i)\sigma(\epsilon^*_i)e^{\text{leak}}_i$ | **LrcSSM 动力学**；电阻只作用于漏电项，电容作用于两项 |
| Eq. 12 | $\dot x=A(x,u)x+b(x,u)$ | 转成 SSM 形式 |
| Eq. 13 | $\displaystyle A(x,u)=\operatorname{diag}\big(-\sigma(f^*_1)\sigma(\epsilon^*_1),\ldots,-\sigma(f^*_i)\sigma(\epsilon^*_i),\ldots,-\sigma(f^*_m)\sigma(\epsilon^*_m)\big)$ | 🔴 **对角状态转移矩阵** ⇒ Jacobian 天然对角 |
| Eq. 14 | $\displaystyle b(x,u)=\big[\tau(z^*__1)\sigma(\epsilon^*_1)e^{\text{leak}}_1,\ldots,\tau(z^*_i)\sigma(\epsilon^*_i)e^{\text{leak}}_i,\ldots,\tau(z^*_m)\sigma(\epsilon^*_m)e^{\text{leak}}_m\big]$ | 输入-状态依赖的驱动向量 |
| Eq. 15 | $\dot x=Ax+Bu$ | 线性时不变 SSM（对照） |
| Eq. 16 | $y=Cx+Du$ | 线性 SSM 输出方程（**LrcSSM 无此式**，读出走 MLP） |
| Eq. 17 | $x_{t+1}=\lambda_t x_t+b_t,\quad 0<\lambda_t\le\rho<1$ | 稳定性分析的离散递推；$\rho$ 用户可选（典型 0.9–0.99），由 tanh-clamp 或 negative-softplus-exponential 强制 |
| Eq. 18 | $\displaystyle \|x_t\|_2\le\rho^t\|x_0\|_2+\frac{1-\rho^t}{1-\rho}B,\ B:=\max_{s\le t}\|b_s\|_2$ | 前向状态有界（无论序列多长） |
| Eq. 19 | $\operatorname{Loss}(C)=A\,C^{-\beta}+E,\ C=\text{compute (FLOPs)},\ \beta>0$ | 缩放律定义；$\beta\approx0.42$ 对 LrcSSM 是**外推先验，非实测** |
| Lemma 1 | $\|x_{t+1}-y_{t+1}\|_2=\|\lambda_t(x-y)\|_2\le\rho\|x-y\|_2$ | ρ-收缩（单步） |
| **Theorem 1** | $\displaystyle \bigl\|\nabla_{x_\tau}L\bigr\|_2\le\rho^{\,T-\tau}\bigl\|\nabla_{x_T}L\bigr\|_2,\ 0\le\tau<T$ | 🔴 **梯度稳定性**（**前提：损失只依赖末态 $x_T$**）⇒ Jacobian 链范数 ≤ 1，不会爆炸 |
| 深层堆叠界 | $\displaystyle \bigl\|\nabla^{(\text{layer}\,L)}_{x_\tau}L\bigr\|_2\le\Big(\prod_{\ell=1}^{L}\rho_\ell^{\,T-\tau}\Big)\bigl\|\nabla_{x_T}L\bigr\|_2$ | 深度方向的稳定性（每层 $\rho_\ell$ 接近 1） |
| 附录 D 通用配方 | $\displaystyle A(x,u)=\operatorname{diag}\big[\sigma(f^q_1)-1,\ldots,\sigma(f^q_i)-1,\ldots,\sigma(f^q_m)-1\big]$，$b(x,u)=[\sigma(f^s_1),\ldots,\sigma(f^s_i),\ldots,\sigma(f^s_m)]$ | 任意非线性 RNN → 对角 SSM 的通用改写（$q_t=\sigma(f^q)$、$s_t=\sigma(f^s)$） |
| 附录 D.1 GRU 改写 | $\dot x=z(-x+c)=-zx+zc$ ⇒ $A(x,u)=\operatorname{diag}[-\sigma(f^z_1),\ldots,-\sigma(f^z_i),\ldots,-\sigma(f^z_m)]$，$b(x,u)=[\sigma(f^z_1)\tau(f^p_1),\ldots]$ | GRU 的对角 SSM 化（GruSSM 的来源） |

---

## 5. 关键成果与贡献

### 5.1 主结果（Table 1：6 个 UEA-MTSCA 数据集，5 个随机切分）

**实验口径（引用时必须一起带上）**：数据集 Heartbeat(Heart)、SelfRegulationSCP1(SCP1)、SelfRegulationSCP2(SCP2)、EthanolConcentration(Ethanol)、MotorImagery(Motor)、EigenWorms(Worms)；序列长度 405 / 896 / 1,152 / 1,751 / 3,000 / 17,984；超参网格与 [37] 完全一致（Table 4：lr ∈ {1e-5,1e-4,1e-3}、hidden ∈ {16,64,128}、state-space dim ∈ {16,64,256}、#blocks ∈ {2,4,6}）；**基线切分种子与 [37] 相同**；† 来自 [37]、‡ 来自 [29]。

| 模型 | Heart | SCP1 | SCP2 | Ethanol | Motor | Worms | **Average** |
|---|---|---|---|---|---|---|---|
| NRDE† | 73.9±2.6 | 76.7±5.6 | 48.1±11.4 | 31.4±4.5 | 54.0±7.8 | 77.2±7.1 | 60.2±7.7 |
| NCDE† | 68.1±5.8 | 80.0±2.0 | 49.1±6.2 | 22.0±1.0 | 51.6±6.2 | 62.2±2.2 | 55.5±8.1 |
| **Log-NCDE†** | 74.2±2.0 | 82.1±1.4 | 54.0±2.6 | 35.9±6.1 | 57.2±5.6 | 82.8±2.7 | **64.4±7.6** |
| LRU† | 78.1±7.6 | 84.5±4.6 | 47.4±4.0 | 23.8±2.8 | 51.9±8.6 | 85.0±6.2 | 61.8±10.1 |
| S5† | 73.9±3.1 | 87.1±2.1 | 55.1±3.3 | 25.6±3.5 | 53.0±3.9 | 83.9±4.1 | 63.1±9.5 |
| Mamba† | 76.2±3.8 | 80.7±1.4 | 48.2±3.9 | 27.9±4.5 | 47.7±4.5 | 70.9±15.8 | 58.6±8.4 |
| S6† | 76.5±8.3 | 82.8±2.7 | 49.9±9.4 | 26.4±6.4 | 51.3±4.7 | 85.0±16.1 | 62.0±9.5 |
| LinOSS-IMEX† | 75.5±4.3 | 87.5±4.0 | 58.9±8.1 | 29.9±1.0 | 57.9±5.3 | 80.0±2.7 | 65.0±8.5 |
| **LinOSS-IM†** | 75.8±3.7 | 87.8±2.6 | 58.2±6.9 | 29.9±0.6 | 60.0±7.5 | 95.0±4.4 | **67.8±9.7** |
| Transformer‡ | 70.5±0.1 | 84.3±6.3 | 49.1±2.5 | **40.5±6.3** | 50.5±3.0 | **OOM** | 59.0±8.0 |
| RFormer‡ | 72.5±0.1 | 81.2±2.8 | 52.3±3.7 | 34.7±4.1 | 55.8±6.6 | 90.3±0.1 | 64.5±8.4 |
| **LrcSSM (Ours)** | 72.7±5.7 | 85.2±2.1 | 53.9±7.2 | 36.9±5.3 | 58.6±3.1 | 90.6±1.4 | **66.3±8.3** |

**🔴 复算 A：右列 "±标准误" 到底是什么？** 我用表内 6 个数据集均值逐行复算了**全部 12 个聚合行**：右列的 ± **= 6 个数据集均值构成的集合的均值的标准误**（即 sample std / √6），12 行全部吻合到 ±0.1（例：LrcSSM 六值均值 66.32，sample std 20.33，SE 8.30 → 论文报 66.3±8.3；LinOSS-IM 67.78 / 19.64 / 9.65 → 67.8±9.7）。**⇒ 这个误差棒衡量的是"数据集之间的异质性"，不是"切分之间的噪声"**。这有两个后果：(a) **不能**把 "±8.3" 读成"跑 5 个种子得到的抖动"；(b) 由于逐数据集的切分间误差只有 2.1–7.2，**聚合误差棒几乎完全由数据集差异撑起来** ⇒ **不同模型之间的差距（最大 66.3 vs 65.0 vs 64.5）在这个口径下远小于跨数据集离散度**。**论文未做任何显著性检验，未报置信区间，未报方差分解**。

**🔴 复算 B：Transformer's Average 只算了 5 个数据集**（Worms 为 OOM）。复算：$(70.5+84.3+49.1+40.5+50.5)/5=58.98$ → 论文 59.0±8.0（SE 亦按 5 值算，得 8.01）。⇒ **Transformer 的平均分与其它模型的 6 数据集平均分不同口径**。

**🔴 复算 C：逐数据集排名（本报告据论文 Table 1 自算，1 = 最好）**

| 数据集 | LrcSSM 排名 | 排在前面的模型 |
|---|---|---|
| Heart | **9 / 12** | LRU(78.1)、S6(76.5)、Mamba(76.2)、LinOSS-IM(75.8)、LinOSS-IMEX(75.5)、Log-NCDE(74.2)、NRDE(73.9)、S5(73.9) |
| SCP1 | **4 / 12** | LinOSS-IM(87.8)、LinOSS-IMEX(87.5)、S5(87.1) |
| SCP2 | **5 / 12** | LinOSS-IMEX(58.9)、LinOSS-IM(58.2)、S5(55.1)、**Log-NCDE(54.0)** |
| Ethanol | **2 / 12** | **Transformer(40.5)** ← LrcSSM 输给了 Transformer |
| Motor | **2 / 12** | LinOSS-IM(60.0) |
| Worms | **2 / 11** | LinOSS-IM(95.0)；RFormer 90.3 与 LrcSSM 90.6 仅差 0.3 pt 而 RFormer 报 ±0.1 |

**⇒ 读表要点（比"平均第二"精确得多）**：
- LrcSSM 的优势**集中在三个长序列数据集**（Ethanol / Motor / Worms，均为第 2 名），在三个短序列数据集上分别排 9 / 4 / 5 名。**这与作者自陈一致**（§5.1："we found that our LrcSSM model performed average on these tasks, and we suspect that these datasets lack interesting input correlations"）。
- 🔴 **论文 §6 讨论段有一处与 Table 1 不一致的表述**：原文"The only model that LrcSSMs generally does not outperform is the LinOSS-IM model"——**但 Table 1 的 Ethanol 列上 Transformer 40.5 > LrcSSM 36.9**。同理 Abstract 的"outperforms Transformers, LRU, S5, and Mamba"在**逐数据集**口径下并不成立（Heart 上 LRU 78.1、S6 76.5、Mamba 76.2、LinOSS-IM 75.8 全部高于 LrcSSM 72.7；SCP2 上 S5 55.1 > LrcSSM 53.9）。**"outperforms"只在平均口径成立**，引用时必须限定。
- 🔴 **唯一被超越的对象的反例**：在 SCP2 上，**连续时间基线 Log-NCDE 54.0 ± 2.6 微幅领先 LrcSSM 53.9 ± 7.2**；在 Worms 上 RFormer 90.3 ± 0.1 与 LrcSSM 90.6 ± 1.4 实为持平。**论文未报告任何配对检验**。
- **平均分排序（论文口径）**：LinOSS-IM 67.8 > **LrcSSM 66.3** > LinOSS-IMEX 65.0 > RFormer 64.5 > Log-NCDE 64.4 > S5 63.1 > S6 62.0 > LRU 61.8 > NRDE 60.2 > Transformer 59.0 > Mamba 58.6 > NCDE 55.5。
- ⚠️ **Transformer / RFormer 的 ±0.1 误差棒可疑小**（Heart 上 Transformer 70.5±0.1、RFormer 72.5±0.1；Worms 上 RFormer 90.3±0.1）——且这两个模型的数字**整体转引自 [29]**，口径与 [37] 不同源。**本报告不引用其 ±0.1 作为稳定性证据**。

**🔴 复算 D：Table 11 的 "65.6%" 是怎么来的（以及一处口径疑点）**。论文正文说复数参数把 MotorImagery 从 **54.3 ± 3.1** 提到 **58.6 ± 3.1**，"Substituting this result into the average accuracy reported in Table 1 would yield **65.6%**"。复算：把 **54.3** 代回 Table 1 的 LrcSSM 行，$(72.7+85.2+53.9+36.9+54.3+90.6)/6 = 65.60$ ✓；而把 **58.6** 代回（Table 1 本来就是 58.6）得 **66.3**。⇒ **论文的 "65.6%" 对应的是"把改进前的 54.3 代入"，而不是"把改进后的 58.6 代入"**，正文措辞在这一点上含混。
**由此暴露一处更深的疑点**：Table 11 的"ours"行 Motor 是 **55.7 ± 4.1**（固定配置、无超参搜索），而 **54.3 ± 3.1 这个数在 Table 11 里根本不存在**（Table 11 的 Motor 行是 55.7/53.2/53.9/52.5），54.3 ± 3.1 只见于 Table 2 的 **LstmSSM** 行（且那里是 **±3.3**，不是 ±3.1）。⇒ **"54.3 ± 3.1"（调优后的实参版本 Motor）只出现在正文散文里，没有任何表格承载**。连带的后果是：**Table 1 的 Motor 58.6 ± 3.1 与"复数调优后 = 58.6 ± 3.1"完全相同**，而论文同时声明"we opted to use real-valued learnable parameters in our main experiments" ⇒ **无法判定主表头条 66.3 是否已经吃到了复数参数在 Motor 上的增益**。**论文未澄清，本报告不替它补**（详见 §6.2）。

### 5.2 泛化性：同一套对角化技术套用到其它非线性 RNN（Table 2）

**固定配置**（输入编码 64、6 blocks、64 units，**无超参搜索**）：逐数据集报 mean ± std，末行报跨 6 数据集的 mean ± SE。

| | MguSSM | GruSSM | LstmSSM | **LrcSSM (ours)** |
|---|---|---|---|---|
| Heart | 74.0±4.8 | 75.7±4.7 | 75.0±3.5 | 75.0±2.6 |
| SCP1 | 78.3±6.6 | 80.2±4.2 | 78.8±3.1 | 84.8±2.8 |
| SCP2 | 49.6±9.9 | 52.5±3.3 | 51.1±9.5 | 55.4±7.7 |
| Ethanol | 31.1±4.2 | 34.5±1.9 | 32.6±5.6 | 36.1±1.1 |
| Motor | 56.4±4.7 | 49.6±7.3 | 54.3±3.3 | 55.7±4.1 |
| Worms | 90.0±5.2 | 86.1±6.3 | 82.2±4.5 | 85.6±5.4 |
| **Average** | **63.2±8.8** | **63.1±8.4** | **62.3±8.0** | **65.4±8.0** |

**读表要点**：LrcSSM 在这个固定配置下的平均分 **65.4**，与 Table 1 调优后的 66.3 接近；三种门控 RNN 改造体（Mgu/Gru/Lstm）平均分 62.3–63.2，**LrcSSM 领先 2.2–3.2 pt**。⇒ **"对角化"这条技术路线本身不依赖液态动力学**——把 GRU/LSTM/MGU 改造成对角 SSM 也能拿到 62–63 分，而**加上"液态电阻 + 液态电容 + 状态依赖"后才到 65.4**。这实际上是一份**意外的分离证据**：对角化给的是可并行性，液态动力学给的是那 +2~3 pt 的额外表达力。
⚠️ 但**论文没有做"稠密 Jacobian 的 GRU/LSTM/MGU"对照**，所以"液态部分贡献 +2~3 pt"只是**同技术族内的间接推断**，**论文未报告**这一分解。

### 5.3 消融（附录 E，全部在**固定配置**下：6 层 SSM block、64 状态、输入编码 64、lr 1e-4）

| 消融 | 表 | 结果（复算平均分与论文一致） | 读法 |
|---|---|---|---|
| **常数电容 vs 可变电容** | Table 8 | StcSSM 63.4±7.8 vs **LrcSSM 65.4±8.0** | 作者据此称"凸显非常数膜电容的必要性"。⚠️ 差距 2.0 pt 而误差棒为 7.8/8.0（SE，跨数据集异质性），**论文未做显著性检验**，且逐数据集看 Heart 上 StcSSM 75.7 反而高于 LrcSSM 75.0 |
| **稠密 Jacobian vs 对角 Jacobian** | Table 9 | LrcSSM-full(dense) 63.3±8.3 vs **LrcSSM(diagonal) 65.4±8.0** | 作者："we do not lose the expressive capabilities of LRCs by constraining the Jacobian matrix to be diagonal"（严格说**对角版本名义上还高 2.1 pt**，不是"持平"）。作者的解释是"严格结构促使模型学到更高效的表征"——**这是假设（hypothesize），不是实验结论** |
| **输入依赖 vs 状态依赖** | Table 10 | $A(x,u),b(x,u)$ **65.4±8.0** ／ $A(x,u),b(x,u)$（去掉 $b$ 的状态依赖）65.0±8.0 ／ $A(u),b(u)$ 63.8±8.4 | 去掉状态依赖后平均分下降（1.6 pt）；逐数据集看 SCP2 从 55.4 掉到 49.6，但 Motor 反而从 55.7 升到 57.9、Worms 从 85.6 升到 86.7 ⇒ **收益并不一致**。论文自己说"some datasets may benefit from both forms of dependency, while others may perform well with input-dependency alone" |
| **复数 vs 实数参数** | Table 11 | 全实参 65.4±8.0 ／ 仅 $g^{\max,x}$ 复数 64.6±7.5 ／ $g^{\max,x},k^{\max,x}$ 复数 65.4±7.8 ／ 全部复数 66.2±7.3 | 作者结论："no significant performance gains on average" ⇒ 主实验用实参。**唯一显著提升在 MotorImagery：54.3±3.1 → 58.6±3.1**；代回 Table 1 平均分 = **65.6%**，仍排第二 |

⚠️ **所有消融表的口径警示（论文自己写了，引用时必须带）**：
1. **固定配置、无超参搜索** ⇒ Table 8–11 的数字**不能与 Table 1 的调优后数字直接比较**（论文在 Table 10 下方明确说明："results reported here for LrcSSM do not match the results of the previous tables because we used a fix setup without hyperparameter tuning"）。
2. **消融表的方差口径不统一**：Table 2 / 10 / 11 的说明写"每个数据集报 mean 和 **standard deviation**，末行报 mean 和 **standard error**"；而 Table 8 / 9 的说明只写"Average"。**论文未报告消融的方差分解、置信区间或显著性检验**。
3. **消融表内部与 Table 2/10/11 的 "ours" 行完全一致**（75.0/84.8/55.4/36.1/55.7/85.6，平均 65.4±8.0），可互为交叉校验；Table 8 的 LrcSSM 列亦同。

### 5.4 稳定性对比：论文点名的五个模型（附录 A.1 末段）

这是本文对本仓最有引用价值的一段，逐条抄录并标注本仓含义：

| 模型 | 论文的判定（原文） | 本仓含义 |
|---|---|---|
| **S4 / S6** | "keep Re(A) < 0 and collapse the recurrence into a single convolution kernel. In this setting, forward activations are bounded and **back-propagated Jacobians never appear**." | 线性卷积路线，**没有真正的递推梯度链** ⇒ 本仓引用 S4 时不能拿它当"梯度稳定"的证据 |
| **Mamba** | "re-introduces recurrence via a gate σ(·) ∈ [0,1]; **if that gate is clipped the same ρ-Lipschitz bound as ours holds, but no proof is given**." | 门控裁剪**足以**产生同一条界，但**无证明** ⇒ 引用"Mamba 梯度稳定"须注明是经验性的 |
| **LinOSS** | "discretizes a non-negative diagonal ODE with a symplectic IMEX step, **proving** both state and gradient norms stay ≤ 1." | ✅ **有证明**，但**绑定其特定积分器** |
| 🔴 **Liquid-S4** | "**adds an input term $B u_t$ without clamping the spectrum, so stability relies on empirical eigenvalue clipping.**" | 🔴 **Liquid-S4 的稳定性只是经验性的特征值裁剪，没有形式化保证** |
| **LrcSSM** | "among truly recurrent models, only LrcSSM (and LinOSS under its specific integrator) enjoy a formal guarantee that **both** forward trajectories and full Jacobian chains remain inside the unit ball." | 本文的形式化保证 |
| 推论 | "set ρ ≈ 1, forget about gradient clipping, and tune ρ itself as a single parameter to trade off memory length versus regularization." | **ρ 是一个可调超参**，不是固定常数 |

> 🔴 **本仓可直接兑现的一条**：本仓 `lnn/core/variants.py:253` 的 `LiquidS4Cell` 用 `decay = torch.exp(-torch.exp(self.log_decay) * dt)`（`variants.py:271,286`），**没有对 $\rho$ 做任何钳制**（既无 tanh-clamp 也无 negative-softplus-exponential），且更新式是门控混合而非 $A(x,u)x+b(x,u)$。**按论文自己的判据，本仓的 LiquidS4 变体落在"经验性"一侧**——这条可以直接写进本仓对 S4/Liquid-S4 谱系变体的引用纪律。同理，本仓 `lnn/core/dss_cell.py` 自述"A in R^D — learned, parameterised in log-space for stability"且 **"A is unconstrained (can be positive OR negative)"**，也不满足 $\lambda_t\le\rho<1$。

### 5.5 运行成本（Table 6，1000 训练步的秒数；**非 LrcSSM 的数值全部取自 [37]**）

| | NRDE | NCDE | Log-NCDE | LRU | S5 | Mamba | S6 | LinOSS-IMEX | LinOSS-IM | **LrcSSM** |
|---|---|---|---|---|---|---|---|---|---|---|
| Heart | 9539 | 1177 | 826 | 8 | 11 | 34 | 4 | 4 | 7 | **23** |
| SCP1 | 1014 | 973 | 635 | 9 | 17 | 7 | 3 | 42 | 38 | **12** |
| SCP2 | 1404 | 1251 | 583 | 9 | 9 | 32 | 7 | 55 | 22 | **15** |
| Ethanol | 2256 | 2217 | 2056 | 16 | 9 | 255 | 4 | 48 | 8 | **15** |
| Motor | 7616 | 3778 | 730 | 51 | 16 | 35 | 34 | 128 | 11 | **31** |
| Worms | 5386 | 24595 | 1956 | 94 | 31 | 122 | 68 | 37 | 90 | **33** |

**读表要点**：LrcSSM 比 ODE 路线的 CDE 系列快 **约 2 个数量级**（Worms 上 33 s vs NCDE 24595 s），但**比最快的线性 SSM 慢 2–6 倍**（Heart 上 S6 4 s vs LrcSSM 23 s；Ethanol 上 S6 4 s vs 15 s）。作者的说法是"We do not lose significant runtime due to the extra iterations that are needed for the states to converge through the Newton-steps"——**这与 Table 6 的逐格读数不完全吻合**（在 Heart/Ethanol 上明显慢于 S6/S5）。⚠️ 硬件为 A100 80GB，训练时间"每个数据切分 1 到 2–3 小时"，**论文未报告显存占用实测值**。

### 5.6 附加实验（附录 C，Table 7：PPG-DaLiA 回归，MSE × 1e-2，5 种子）

| 模型 | MSE × 1e-2 |
|---|---|
| LinOSS-IM† | **6.40±0.23** |
| LinOSS-IMEX† | 7.50±0.46 |
| Log-NCDE† | 9.56±0.59 |
| NRDE† | 9.90±0.97 |
| **LrcSSM** | **10.89±0.96** |
| Mamba† | 10.65±2.20 |
| LRU† | 12.17±0.49 |
| S5† | 12.63±1.25 |
| S6† | 12.88±2.05 |
| NCDE† | 13.54±0.69 |

**读表要点**：作者自陈"LrcSSM achieves performance comparable to other models"。复算排名（本人据 Table 7 数值自算）：LrcSSM **第 6 / 10**，**输给 LinOSS-IM（6.40，差 70%）、LinOSS-IMEX、Log-NCDE、NRDE，也输过 Mamba（10.65）**，只比 LRU / S5 / S6 / NCDE 好。**这是唯一一个 LrcSSM 明显落后的任务**，而论文只用了"comparable"一词带过 ⇒ **本报告把它记为"落后于最优基线的回归任务"**。

### 5.7 贡献清单

1. **提出"结构性对角化"路线**：不靠事后取 Jacobian 对角线（quasi-DEER / quasi-ELK），而靠**修改 LRC 的突触结构**（自环化 + 学复对角）让 Jacobian **天生对角** ⇒ **并行更新从近似变成精确**，并删掉 Algorithm 1 的第 8 行。
2. **给出 LRC 动力学的时间常数因子分解**：$1/RC=\sigma(f)\sigma(\epsilon)$，液态电阻 × 液态电容两因子（本文 §2.1），并把"电阻只作用漏电、电容作用全体"的结构写进公式。
3. **给出一条可调 ρ 的形式化梯度稳定性保证**（Theorem 1 + Lemma 1 + Eq. 18），并逐一点名 S4/S6、Mamba、LinOSS、**Liquid-S4** 在这件事上的确切状态（🔴 **Liquid-S4 只是经验性特征值裁剪**）。
4. **证明该技术可推广**：把任意非线性 RNN 改写成对角 SSM 的通用配方（附录 D），并实测 MguSSM / GruSSM / LstmSSM（Table 2）。
5. **复杂度对账**（Table 3）：$O(TD)$ 计算 / $O(TD)$ 显存 / $O(\log T)$ 并行深度，与 Mamba 同阶但**显存比线性 SSM 差 $T$ 倍**。

---

## 6. 局限性与未来展望

### 6.1 作者自陈局限

论文**没有独立的 Limitations 章节**（唯一一处标着 "Limitations" 的是 §6 讨论段的最后一段）。自陈内容：

1. **牛顿迭代开销**（§6 末段）："LRCs need **multiple Newton steps** to converge at each iteration, which linear SSMs do not require. The number of iterations depends on the convergence of the state updates …（Figure 2）"。⇒ **论文承认"与线性 SSM 同样的复杂度"是靠额外的迭代次数换来的**。
2. **积分方案只是显式 Euler**（§5.1 与 §6）："Our current scheme is just a simple explicit Euler."；"more sophisticated integration schemes for LrcSSMs (which currently use explicit Euler) may be worth investigating."。作者把落后于 LinOSS-IM **部分归因于积分方案**（"The implicit integration scheme of the LinOSS-IM model seems to have played an important role, and we plan to investigate a similar integration scheme for LrcSSM, too"）。
3. **积分步长固定 Δt = 1**（§B.4）：理由是 [37] 试过不同 Δt 没看到实质增益；但作者自己补了一句"it might still be worth investigating this in our case as well"。**论文明确说他们试过一个 hybrid explicit-implicit 求解器但没观察到提升**，且承认"we did not explore it across the full hyperparameter grid"。
4. **短序列数据集表现平庸**（§5.1）："We found that our LrcSSM model performed average on these tasks, and we **suspect** that these datasets lack interesting input correlations."——这是**作者的猜测**，不是实验验证。
5. **状态依赖/输入依赖应当做成超参**（附录 E）："we also suggest that future work could treat these dependencies as tunable hyperparameters."
6. **未来方向**：更复杂的积分方案；复数参数；与 state-free inference（[33]）组合；把对角化推广到更多非线性 RNN。

### 6.2 隐含局限（本仓视角，非论文主张）

1. 🔴 **没有统计显著性检验，也没有置信区间/方差分解**。主表只给"5 切分均值 ± 误差"与"6 数据集聚合 ± SE"。**论文未报告**：配对检验、Wilcoxon/置换检验、置信区间、逐切分的原始数字、方差分解。本报告复算发现右列的 ± 是**跨数据集异质性**的 SE（12 行全部吻合），**因此 66.3 vs 65.0 vs 64.5 这三个数之间的差距，在该口径下远小于误差棒**。⇒ **"LrcSSM 第二"这个结论在统计上是不可分辨的**（论文未报告显著性，本文亦不替它补）。
2. 🔴 **基线数字大量是转述，不是同代码同超参重跑**。Table 1 的 11 行里 **9 行 †（来自 [37]）+ 2 行 ‡（来自 [29]）= 全部基线**；只有 LrcSSM 一行是作者自跑。超参网格（Table 4）也**直接沿用 [41, 37] 的取值**（论文原话："Same values as in [41, 37]"）。⇒ **"LrcSSM vs Mamba 66.3 vs 58.6"这类比较跨越了不同的实现与调参预算**。⚠️ 本报告沿用本仓既有做法：**转引数字必须标注来源**。
3. 🔴 **主表头条 66.3 是否吃到复数参数的增益，无法判定**（复算 D）。论文声明主实验用实参，但 Table 1 的 Motor 58.6 ± 3.1 与"复数调优后 58.6 ± 3.1"完全相同，而"实参调优后 54.3 ± 3.1"只出现在散文里、**没有任何表格承载**（且 ± 与 Table 2 里 LstmSSM 的 ±3.3 不一致）。**论文未报告、未澄清。**
4. 🔴 **零液态基线**（全文无 LTC / CfC / NCP 对照）⇒ **不得用于任何"LNN 家族优势"的论证**；按本仓 NR-06，也**不得**引用本文的"outperforms Transformers"作为"LNN 在主基准超过 Transformer"的证据（且该句在逐数据集口径下也不成立，见 §5.1 复算 C）。
5. 🔴 **完全没有不等间隔 / 不规则采样实验**。全部实验 **Δt = 1**、等间隔；论文**没有出现任何不等间隔采样的对照、也没有任何时间戳条件化**（Table 5 里甚至有一列 "include time"，六个数据集**全部为 False**，但论文**从未解释这一列的含义**）。⇒ **本篇无法回答本仓最关心的"连续时间在不等间隔采样下的收益"命题**，也**不能**用它支持"液态动力学在真实时序上有优势"。
6. 🔴 **Theorem 1 的两个前提在实际实验中都没有被落实/报告**：(a) **"损失只依赖末态"**——论文的主实验是 6 个**分类**任务（末态分类头），前提成立；但论文**没有讨论**逐时刻损失（如 PPG-DaLiA 回归、Table 7）下该界如何失效，**也没有给逐时刻损失的任何变体界**。(b) **$\rho$ 的取值从未被报告**——Table 4 的超参网格（lr / hidden / state-space dim / #blocks）**里没有 $\rho$**，Table 5 的最优超参表**也没有 $\rho$**。⇒ **Theorem 1 在本文实验中实际用到的 $\rho$ 是未知的**，其"形式化保证"在本文实测中**不可核验**。这是本篇最刺眼的一处缺口。
7. **复杂度声明的口径**。Table 3 说 LrcSSM 显存 $O(TD)$，比 Mamba/LinOSS 的 $O(D)$ 差 $T$ 倍；论文正文只强调"与 Mamba 同样的 $O(TD)$ 计算曲线"。而 $T$ 最大到 17,984（Worms）⇒ 激活显存是线性 SSM 的上万倍。**对本仓的边缘部署取向（状态小、显存紧），这是 LrcSSM 路线的结构性劣势**，论文未正面讨论（Table 6 只报时间不报显存）。
8. **"精确"的说法需要限定**。论文反复强调并行更新是"exact, not quasi"。严格说：**精确的是"用对角 Jacobian 做牛顿迭代"这一步**；但整个求解仍然需要**多次牛顿迭代**逼近不动点（论文自陈），所以端到端仍是**迭代近似**，只是**每一步内部不再有 quasi 近似**。⇒ 引用"exact"时必须带这一层。
9. **§3.4 的缩放律 $\beta\approx0.42$ 是外推的先验**，论文原话是"a defensible prior"、"we expect it to sit at—or slightly below—the 0.42–0.45 band"，并列出的是 Mamba/Hyena 的**他人**实测。⇒ **论文没有做 LrcSSM 自己的缩放律实验**，"在等算力下超过二次注意力 Transformer"是**未验证的断言**。
10. **Figure 2（各数据集平均牛顿迭代次数）只给图不给数**；**迭代次数的方差、收敛阈值 tol 的取值论文未报告**。⇒ "不损失运行时"这一说法无法核验。
11. **超参搜索预算与 [37] 一致，但 Table 5 显示 LrcSSM 的最优配置相当小**（state-space dim 16–64、#blocks 2–4，Worms 用 4 层 16 维）。这意味着 **LrcSSM 的竞争力可能来自"小模型"而非"液态动力学"**——论文**没有做等参数量对照**。⇒ 与本仓已研读的 `2612.24269`（参数量对齐 1.2% 以内才做对照）的纪律相比，本文的主表属于"**未对齐参数量**"的口径。
12. **PPG-DaLiA 上明显落后最优基线**（10.89 vs 6.40，差 70%），论文只用"comparable"一词带过（§5.6）。

### 6.3 未来方向

- **作者明示**：更复杂/更昂贵的积分方案（尤其隐式或 IMEX）、把 $\Delta t$ 作为超参重新搜索、复数参数、把输入/状态依赖做成可调超参、与 state-free inference 组合、把对角化推广到更多非线性 RNN。
- **本仓视角的补充方向**：
  1. **把"对角化"与"闭式"两条并行化路线叠加**——即"对角化的 CfC"，论文完全没碰；
  2. **把 $\rho$ 从"保证"变成"可调超参"接进本仓 bench**（见 §7.3）；
  3. **在不等间隔采样下重做 Table 1**——这是本仓最该做、也最可能推翻/坐实"连续时间收益"命题的一格（论文空白）；
  4. **等参数量对照**——本仓 `bench_cfc_vs_ssm.py` 的骨干已经参数对齐过，本文主表没有。

---

## 7. 对本仓的意义

> **前置澄清**：本仓 §0 当前的定位表述是"**LNN 不是 dense LLM 的替代品，定位是时间归纳偏置组件**"，并已积累了多条"**连续时间的收益必须与不规则采样 / 任务结构绑定才成立**"的证据（如 `docs/LNN_深度研读报告.md` 第 1959 行、第 2098 行对 `2612.24269` 的"连续时间 vs 离散基线负结果"记录、第 2227 行对 CfC 论文 Table 4 "等间隔 vs 事件采样"那一格的引用）。**"连续时间动力学本身带来收益"在本仓不是已被证实的命题，而是一条正在被反复压力测试的假设。** 本篇在证据等级上**既不能证实也不能证伪**它（零液态基线 + 无不等间隔对照），但它能**给这条假设补上两块拼图**：一是对角化的**结构性并行化路线**（本仓至今没有），二是**形式化稳定性保证的写法**（本仓至今只有经验正则）。

### 7.1 (a) 可作为 `lnn/core/variants.py` 的什么变体？

**先说清楚本仓现状（已逐行核对 `lnn/core/variants.py`，610 行 / 14 个类）**：

```
StrictCfCCell / StrictCfCNetwork          (闭式 CfC，无求解器)
HybridCfCCell / HybridCfCNetwork          (GRU 门控 + 连续时间)
CTLTCCell / CTLTCNetwork                  (ODE 求解器 rk4)
LiquidS4Cell / LiquidS4Network            (简化对角 S4 + 液态门控)
LRCCell / LRCNetwork                      (耦合式 RC，rk4 odeint)
CfCDTCell / CfCDTNetwork                  (闭式 + 逐样本 dt)
EulerLTCDTCell / EulerLTCDTNetwork        (显式 Euler + 逐样本 dt)
```

**🔴 一处必须纠正的表述**（任务交办时写的是"本仓变体库里至今没有 LRC 这一层"）：**本仓确实有 `LRCCell` / `LRCNetwork`**（`variants.py:346` / `:409`，并已导出在 `lnn/core/__init__.py:384,450`）。但它是**三缺其一**的版本，**不能当作本文的 LrcSSM**：

| 维度 | 本仓 `LRCCell`（`variants.py:389-396`） | 本文 LrcSSM（Eq. 11/13） |
|---|---|---|
| 电阻/电容的耦合 | **耦合**：$\dot h=(-h+\text{drive})/(RC)$ ⇒ 驱动项也被 $1/(RC)$ 缩放 | **解耦**：衰减 $=\sigma(f)\sigma(\epsilon)$，驱动 $=\sigma(\epsilon)$（**不含 $\sigma(f)$**） |
| Jacobian | **稠密**（三个门控都是 `Linear(input+hidden)` 全连接） | ✅ **对角**（自环化） |
| 求解方式 | `torchdiffeq.odeint(method='rk4')`，**逐时刻顺序** | **并行 scan + 牛顿/ELK 迭代**（精确） |
| 稳定性 | 无 $\rho$ 钳制 ⇒ **拿不到 Theorem 1** | $\rho$ 可调 ⇒ 有幂界 |

⇒ **准确表述是**：本仓有"**耦合式 RC + 顺序求解**"的 `LRCCell`，**没有**本文这一层——"**电阻与电容按 LRC 物理解耦 + 自环化对角 Jacobian + 并行 scan + $\rho$ 钳制**"。本文恰好同时**指出了本仓 `LRCCell` 的耦合缺陷**（与本仓 RLC 研读报告 §8.1 的判定一致，第二个独立佐证），并**给出了正确的目标形态**。

**真正可落地的三条变体候选**（按优先级）：

1. 🔴 **`DiagLrcCell`（结构对角化 + 解耦 RC，最小可行形态）**：把 `LRCCell` 拆成三个逐通道（self-loop）的头：$R$ 头、$C$ 头、驱动头，其中 $R=1/\sigma(f)$、$C=1/\sigma(\epsilon)$，**驱动只被 $C$ 缩放**（按 Eq. 11 的解耦结构）；同时把 $\sigma(f^*)\sigma(\epsilon^*)$ 夹到 $\rho$ 以内（tanh-clamp）。**关键点：这一版不需要并行 scan 就能先测"解耦 vs 耦合"这个消融**（本仓 `LRCCell` 就是耦合版对照组）——**这是本仓可以立刻做、且论文没做的对照**（论文只比了"有/无电容"，没比"电阻是否作用于驱动"）。
2. **`RhoClampedCfcCell`（把 Theorem 1 的 $\rho$ 接到本仓 CfC 主线）**：本仓 `cfc.py` 的衰减是 `decay = sigmoid(-f*softplus(tau)*dt)`（逐元素，值域 $(0,1)$，但**上界随 $f\to0$ 可以任意接近 1**）。加一个 $\rho$ 上界即得论文 Lemma 1 的 $\rho$-收缩，**从而把本仓 CfC 的梯度稳定性从"经验观察"升级为"有界的幂界"**（见 §7.3）。**这是本仓变体库里最便宜、收益最直接的一条**。
3. **`LrcSSMParityCell`（完整形态，工程量最大）**：真正的对角 SSM + 并行 scan。**⚠️ 但它与本仓主线方向相反**：本仓 §0 路线 A 是 **"Parallel-CfC 边缘推理化"**（闭式、免求解器、状态小）；LrcSSM 需要 **多次牛顿迭代 + $O(TD)$ 激活显存**（Table 3），在 $T\approx18{,}000$ 时显存是线性 SSM 的上万倍。⇒ **建议只作为"研究对照分支"，不作为生产变体**，并明确标注。

**❌ 不能做的**：不能把 LrcSSM 当作"LNN 变体"引入本仓变体库并计入"液态变体"目录——本文**零液态基线**（无 LTC/CfC/NCP 对照），且它的对照对象是**线性 SSM**。它属于"**非线性 RNN 的并行化方法论**"这一支，与本仓的 CfC/LTC 谱系是**互补**关系，不是同族。

### 7.2 (b) 可嫁接到哪个 bench 脚本？

| 目标脚本 | 嫁接方式 | 对应论文证据 |
|---|---|---|
| `scripts/bench_cfc_vs_ssm.py` | **首选**（本仓骨干对照脚本，backbone = cfc / gru / dss / mamba）。可加一个 `lrc_diag` backbone，同时**必须补上"参数量对齐"列**——本文主表未对齐参数量（§6.2 第 11 条），本仓这条脚本本就有参数对齐的先例 | Table 1 + Table 2 的横向表；§6.2 第 11 条 |
| `scripts/bench_irregular_dt.py` | **第二关键**：本文**完全没有不等间隔实验**（Δt 恒为 1）⇒ 这里正是本仓可以补论文空白、检验"液态机制在不等间隔下是否更有优势"的地方。**注意**：本文的动力学是"显式 Euler + 固定 Δt"的结构，补 $\Delta t$ 条件化需要自己实现（论文没有给） | §6.2 第 5 条（本文空白） |
| `scripts/bench_cfc_temporal_dropout.py` | 输入侧随机缺失扫描：论文的自陈逻辑是"LrcSSM 靠输入/状态依赖捕捉**有趣的输入相关性**"，而短序列数据集"lack interesting input correlations" ⇒ 缺失率正是"输入相关性"的操纵旋钮 | §5.1 作者对短序列表现平庸的自陈 |
| `scripts/bench_cfc_effective_rank.py` | 探针：论文的 Table 11 表明**复数参数**（即把对角阵的特征值放进复平面）与实参表现接近（65.4 vs 66.2）⇒ 可用来测"把 $A$ 的特征值搬进复平面对表征谱结构有没有用" | Table 11 |
| （新建）`scripts/bench_lrc_factorization.py` | **建议新建**：本仓 `LRCCell`（耦合）与本文 Eq. 11（解耦）的**唯一自变量对照**，在 `bench_cfc_temporal_smoothness.py` 或 `bench_cfc_vs_ssm.py` 上跑，报告精度 + 平缓度指标 | 本文 Eq. 6/11 的解耦结构 + 本仓 RLC 研读 §8.1 |

**🔴 一条必须遵守的协议纪律**：本篇**没有任何统计检验**（§6.2 第 1 条），而本仓自 2026-12 以来已把"**每条曲线必须报多种子方差**"列为硬性落后项（见 `docs/LNN_深度研读报告.md` 第 2098 行附近的四条新消融轴之④）。⇒ **本仓若引用本文的 66.3 / 67.8 / 64.4 等平均分，必须同时标注"原论文未做显著性检验"，并在引用时补上本仓自己的配对检验**（本仓 bench 已有 seeds 机制）。

### 7.3 (c) 提供哪个新 ablation axis？

**🔴 核心贡献：本篇给了本仓一条名为「**τ 的因子分解**」的、本仓 CfC 主线至今完全空白的消融轴。**

**本仓现状（已核对）**：本仓所有 τ 相关变体——`cfc.py` 的 `time_scale`（单标量）、`adaptive_time_constant_cfc.py` 的 `tau_net`（单标量）、`adaptive_gated_multitau_cfc.py` / `bench_cfc_n_tau.py` 的 **K 组独立标量**、liquid_tau 家族的 `tau_min/tau_max` 区间化单标量——**全部把 τ 当作"一个标量"**（要么逐通道一个，要么分成 K 组标量）。**没有任何一处把 τ 分解成"电阻因子 × 电容因子"两个独立可学的乘子**（唯一写了 `tau = R * C` 的是 `variants.py:394` 的 `LRCCell`，但那是**耦合式**且与 Eq. 11 的耦合结构不同，见 §7.1）。

**本文给出的完整四档设计**：

| 档位 | τ 的形态 | 论文对应 | 检验的问题 |
|---|---|---|---|
| **T0** | τ = 单一标量（逐通道） | 本仓现有 CfC 变体 / 本仓 `LRCCell` 的退化情形 | 基准 |
| **T1** | τ = R（电阻单因子）× 固定 C | 本文 STC 路线（Eq. 5，**恒定电容**） | 电容因子单独贡献多少 |
| **T2** | τ = 固定 R × C（电容单因子） | —（论文未做此档） | 电阻因子单独贡献多少 |
| **T3** | τ = R(x,u) × C(x,u)，**两者独立可学**（本文 LRC，Eq. 8–11） | 本文 LrcSSM / Table 8 | 两个因子**是否必须同时可变** |
| **T4（本仓新增）** | **解耦 vs 耦合**：$\dot h=\sigma(\epsilon)[-\sigma(f)h+\text{drive}]$（论文 Eq. 11，驱动**不含** $\sigma(f)$） vs $\dot h=(-h+\text{drive})/(RC)$（本仓 `LRCCell`） | 论文**没有这一档** | "**电阻到底该不该作用于驱动项**"——这是本仓与论文都能回答、且只有对照实验能回答的问题 |

**为什么 T4 是本仓能做出、论文做不出的贡献**：论文只比了"有电容 vs 无电容"（Table 8），**从未把"电阻作用于驱动"这个耦合结构单独拿出来消融**；而本仓 `LRCCell` 恰好就是那个"耦合版"，**可以直接当作现成对照组**。

**第二条从本篇衍生的轴：「$\rho$ 作为可调稳定性旋钮 + 保证等级 A/B/C 标注」**。本仓 §0 已确立三档保证等级（A = 构造性不变量 / B = 采样残差经验正则 / C = 数学下界），并明确"本仓现有 Lyapunov / ISS bench 产出**全部只是 B 级**"。本篇的 Theorem 1 给了本仓**第三条 A 级路线**：

$$\bigl\|\nabla_{x_\tau}L\bigr\|_2 \le \rho^{\,T-\tau}\,\bigl\|\nabla_{x_T}L\bigr\|_2$$

**落地方式（最便宜的一条）**：给 `cfc.py` 的 `CfCCell` 加一个 $\rho$ 上界（对 `decay` 做 clamp 或对 $\sigma(-f\tau)$ 的分子做 tanh-clamp），然后在 bench 里**同时报两栏**：
1. **实测**：训练全程的最大梯度范数 / 梯度范数随深度的曲线（检验"不会爆炸"）；
2. **理论界**：按 $\rho^{T-\tau}$ 画出上界曲线（检验"实测是否落在界内"）。

🔴 **本篇给本仓的一条直接纪律**：论文逐点名 **S4/S6 的稳定性来自 $\operatorname{Re}(A)<0$ + 卷积（反向根本没有 Jacobian 链）**、**Mamba 的门控裁剪能产生同一条界但无证明**、**Liquid-S4 只是经验性特征值裁剪**。⇒ **本仓今后引用 S4 / Liquid-S4 / Mamba 谱系的任何变体做稳定性论证时，必须标注"该保证属于 C 级（数学下界）或 B 级（经验正则）"**。**本仓自己的 `variants.py:253` `LiquidS4Cell` 与 `dss_cell.py` 都落在"经验性"一侧**（无 $\rho$ 钳制 / $A$ 无约束）——这条可以立刻写进本仓的引用纪律。

### 7.4 对本仓 §0 那条命题，这篇论文能回答什么、不能回答什么

| 本仓关心的问题 | 本文能否回答 | 理由 |
|---|---|---|
| "连续时间动力学本身带来收益" | 🔴 **不能**（既不能证实也不能证伪） | 零液态基线（无 LTC/CfC/NCP）；对照对象是线性 SSM；且本仓自己已有多条反证（`2612.24269` 的参数量对齐负结果、CfC 论文 Table 4 的 LTC 事件采样 49.11%） |
| "**不等间隔采样下**连续时间有收益" | 🔴 **完全不能** | 全部实验 Δt = 1、等间隔；**论文未做任何不等间隔对照** |
| "液态网络的并行化代价能否降下来" | ✅ **能（方法论层面）** | 对角化路线把并行更新从 quasi 近似变成精确；Table 3 给出 $O(TD)$ 计算 / $O(\log T)$ 深度 |
| "连续时间模型的梯度稳定性有没有形式化保证" | ✅ **能（写法层面）** | Theorem 1 的 $\rho$ 幂界写法 + 五个模型的逐个判定 |
| "τ 该不该被拆成多个因子" | ⚠️ **部分能（Table 8 只回答了"要不要电容因子"）** | 论文未做"电阻 vs 电容"的正交分解，也未做"解耦 vs 耦合"（§7.3 的 T2/T4 是本仓的活） |
| "连续时间基线（NRDE/NCDE/Log-NCDE）到底多强" | ✅ **能（横向表层面）** | Table 1 把三者放在同一张表上并给了平均精度：**NRDE 60.2 / NCDE 55.5 / Log-NCDE 64.4**（复算与论文一致）。🔴 **但必须带三条限定**：① 这**不是**"等间隔 vs 不等间隔"的对照实验（三个基线本身就擅长不等间隔，但这里没测）；② 9 个基线是转引自 [37]、非同代码重跑；③ **平均分的 ± 是跨数据集异质性的 SE，不是切分噪声**（§5.1 复算 A） |
| "LrcSSM 是不是液态网络更好" | 🔴 **不是这个命题** | 它的对比对象是 LRU/S5/S6/Mamba/LinOSS/Transformer；Table 2 里与 GRU/LSTM/MGU 的差距**来自"液态动力学 + 对角化"的合谋**，论文**未做分离** |

**⇒ 一句话总结本篇对本仓的位置**：**它不是"液态更好"的证据，而是"**液态路线如何在保持表达力的同时拿到并行化**"的一份工程方案 + 一份"**稳定性该怎么写**"的写法范例 + 一条"**τ 该不该因子化**"的新消融轴的起点。**

### 7.5 Verdict

- **作为「**把非线性 RNN 并行化，且并行更新是精确而非 quasi 近似**」的方法论 → TARGET-POSITIVE**：核心贡献清晰、可落地（自环化 + 复对角 + 直接复用 ELK 框架），且给出可迁移的通用配方（附录 D）与三族实例（Table 2）。本仓可据此设计 `DiagLrcCell` 与"解耦 vs 耦合"对照。
- **作为「**稳定性保证该怎么写**」的写法范例 → TARGET-POSITIVE（限于写法层面）**：Theorem 1 的 $\rho$ 幂界 + Lemma 1 + Eq. 18 是一套可以直接搬进本仓 bench 的 A 级保证表达；且它逐个点名了 S4/S6 / Mamba / LinOSS / **Liquid-S4**（经验性特征值裁剪）的确切状态，**直接可用于本仓对 S4/Liquid-S4 谱系的引用纪律**。🔴 **限定**：本篇**未报告实验所用的 $\rho$**，Theorem 1 在其自身实验中**不可核验**；且 Theorem 1 的前提"损失只依赖末态"在回归任务上不成立。
- **作为「**LrcSSM 性能超过线性 SSM**」的结论 → TARGET-DEPENDENT-WITH-NUANCE**：平均分第二（66.3）但**落后唯一的对照 LinOSS-IM（67.8）**；在 Ethanol 上**输给 Transformer（40.5 vs 36.9）**；在 SCP2 上**输给连续时间基线 Log-NCDE（54.0 vs 53.9，实为持平）**；**论文未做任何显著性检验**，而复算显示聚合 ± 是跨数据集异质性的 SE（误差棒 8.0–9.7），**三个头部模型的差距在该口径下不可分辨**；基线全部转引自 [37]。⇒ 引用必须带"第二/落后 LinOSS-IM/未做显著性检验/基线转引"四条限定。
- **作为「**液态 / LNN 家族优于 Transformer 或优于经典模型**」的证据 → TARGET-NEGATIVE-WITH-NUANCE**：**全文零液态基线**（无 LTC/CfC/NCP）；Abstract 的"outperforms Transformers, LRU, S5, and Mamba"**在逐数据集口径下不成立**（Heart 上 LRU/S6/Mamba 全胜、Ethanol 上 Transformer 胜）；按本仓 NR-06，**不得**引用本文作为"LNN 在主基准超过 Transformer"的证据。
- **作为「**τ 因子分解是值得单开一条消融轴**」的第三方依据 → TARGET-POSITIVE（限于这条轴）**：Table 8 证明"非常数电容"带来 +2.0 pt（但**未做显著性检验**，且 Heart 上 StcSSM 反而更高）；论文**没有**做电阻/电容正交分解，也**没有**做"解耦 vs 耦合"——**这正是本仓可以做出、论文做不出的对照（T2/T4）**。
- **作为「**连续时间基线并不自动更强**」的第三方横向表 → TARGET-POSITIVE（限于这张表的口径）**：Table 1 同表给出 NRDE 60.2 / NCDE 55.5 / Log-NCDE 64.4，与 Mamba 58.6、LRU 61.8 同列，是本仓此前没有的第三方横向证据；但**它不是"等间隔 vs 不等间隔"的对照**，**不能**用来回答本仓最关心的命题。

---

## 8. 一页速览

| 维度 | 结论 | 强度 |
|---|---|---|
| **最核心的创新** | 不是"取 Jacobian 对角线"，而是**改模型结构让 Jacobian 天生对角** ⇒ 并行更新从 quasi 近似变精确 | ✅ 强（方法论清晰，Table 9 给出对角 vs 稠密的直接对照） |
| **最值得抄的写法** | Theorem 1：$\lVert\nabla_{x_\tau}L\rVert_2\le\rho^{T-\tau}\lVert\nabla_{x_T}L\rVert_2$，$\rho$ 可调 | ✅ 强（但本文未报 $\rho$，不可直接核验） |
| **最该记住的引用纪律** | 🔴 **Liquid-S4 的稳定性只是经验性的特征值裁剪**；S4/S6 无反向 Jacobian 链；Mamba 的界无证明 | ✅ 强（论文逐条点名） |
| **最硬的数字** | Table 1 平均分 LrcSSM 66.3±8.3（第二，落后 LinOSS-IM 67.8±9.7）；Table 2 同技术套到 GRU/LSTM/MGU 上只有 62.3–63.2 | ⚠️ 中（无显著性检验 + 基线转引 + ± 是跨数据集 SE） |
| **最大的论文空白** | 🔴 **无不等间隔/不等 $\Delta t$ 实验**（Δt 恒为 1）；**无 $\rho$ 实测值**；**零液态基线** | — |
| **对本仓最直接的三个动作** | ① `LRCCell`（耦合）vs Eq. 11（解耦）的正交对照；② 给 CfC 加 $\rho$ 钳制 + 实测/理论双栏；③ 引用纪律表加一行"Liquid-S4 = 经验性" | ✅ 可立即执行 |

---

## 9. 证据行号索引（供抽查）

> 全部行号指向 `papers/2505.21717/2505.21717.txt`（1068 行）；PDF 二次核对点单独标注。

**元数据与摘要**
- 标题 / 作者 / 机构：L1–4、L40–43
- arXiv 版本与日期（v6, 2025-12-14）：L44
- 摘要全文（"outperforms Transformers, LRU, S5, and Mamba"）：L6–16
- NeurIPS 致谢：L568–574

**方法**
- LRC 动机（"capturing saturation effects … state-and-input dependent nature of their capacitance"）：L85–91
- 贡献清单（4 条）：L96–105
- Eq.1 遗忘电导：L120–125 ／ Eq.2 更新电导与 $k^{\max}$：L126–148
- Eq.3 elastance：L159–162
- Eq.4 LTC：L165–166 ／ Eq.5 STC：L167–168 ／ Eq.6 LRC：L169–170
- 🔴 **$1/RC=\sigma(f)\sigma(\epsilon)$ 与 R/C 定义**：L171–174（PDF 第 88 行二次核对，确认为**乘积**）
- Eq.7 显式 Euler：L175–176
- DEER / quasi-DEER / ELK 与 Algorithm 1：L178–211（Algorithm 1 第 8 行 `DIAG(Js)` 在 L204）
- "Our Parallelization"（结构对角化 vs 事后取对角）：L212–227
- Eq.8 / Eq.9 / Eq.10：L250–299
- Eq.11 LrcSSM 动力学：L300–305
- Eq.12 / Eq.13 / Eq.14：L306–347
- Eq.15 / Eq.16 线性 SSM 对照：L352–354；§3.2 四条差异：L355–370
- 与 LRC 的三条差异：L371–380
- §3.4 三条理论性质（O(TD)/O(log T)、形式化稳定性保证、$\beta\approx0.42$）：L381–393

**实验**
- 基准来源与超参协议（"exact same hyperparameter-tuning protocol of [37]"、"same seeds"）：L416–436
- 短序列任务与"average … lack interesting input correlations"：L437–442
- 长序列任务与 Ethanol 的"interesting input correlations"：L443–451
- 平均分 66.3 与"explicit Euler"自陈：L452–458
- **Table 1 表头与全部 12 行**：L460–480（Table 1 caption L460–464；序列长度/输入维度/类别数 L466–468；各模型行 L469–479；**LrcSSM 行 L480**）
- Table 2（固定配置 + 4 模型 × 6 数据集 + 平均行）：L491–502
- 消融章节导语：L503–509
- 讨论段（"The only model that LrcSSMs generally does not outperform is the LinOSS-IM model"）：L511–530
- 🔴 **Limitations 段（牛顿迭代开销）**：L538–544

**理论（附录 A）**
- Eq.17 离散递推与 $\rho$（0.9–0.99、tanh-clamp / negative-softplus-exponential）：L710–712
- Lemma 1：L714–716
- Eq.18 前向有界：L718–722
- 🔴 **Theorem 1（梯度稳定性）**：L724–734
- 受控消失（$\rho\approx0.99$）与深层堆叠界：L735–745
- 🔴 **五模型稳定性逐条判定（含 Liquid-S4 "stability relies on empirical eigenvalue clipping"）**：L746–758
- **Table 3 复杂度表**：L760–767
- 附录 A.2 可扩展性（DEER $O(TD^2)$/$O(TD^3)$、ELK 与本文均 $O(TD)$）：L768–776
- Eq.19 缩放律定义：L784–789；$\beta$ 带与"defensible prior"表述：L790–797
- 序列长度缩放（T≤64k 结论）：L798–820

**实验细节（附录 B）**
- 训练设置（A100 80GB、1–2-3 小时/切分、early stopping）：L821–825
- **Table 4 超参网格（lr / hidden / state-space dim / #blocks，Same values as in [41,37]）**：L826–833
- **Table 5 各数据集最优超参（含 include time 列全 False）**：L834–848
- §B.4 积分方案与 Δt=1：L860–869
- **Table 6 运行时间**：L870–879；Figure 2 只有图：L880–885

**附加与消融（附录 C–E）**
- Table 7（PPG-DaLiA）：L887–904
- 附录 D 通用改写 + D.1 GRU：L905–946
- 附录 E 固定配置声明（6 层 / 64 状态 / 编码 64 / lr 1e-4）：L947–950
- **Table 8（StcSSM vs LrcSSM）**：L963–978
- **Table 9（稠密 vs 对角 Jacobian）**：L979–999
- **Table 10（输入/状态依赖）**：L1000–1025
- 🔴 **Table 11（复数参数）与 "54.3 ± 3.1 to 58.6 ± 3.1 / would yield 65.6%"**：L1026–1067（关键句在 L1042–1045）

**本仓侧证据（非本文）**
- `lnn/core/variants.py` 14 个类清单：L7/43/86/124/167/209/253/304/346/409/453/487/532/568；`LRCCell` 实现（耦合式 `tau = R*C`，`dhdt = (-h + input_term)/tau`）：L389–396；`LRCCell` docstring 自陈"NOT the LRC of arXiv:2403.08791"：L353–360；`LiquidS4Cell` 的 `log_decay` / 无 $\rho$ 钳制：L271、L286
- 本仓 RLC 研读报告 §8.1（耦合 vs 解耦判定）：[RLC_Networks_Liquid_Resistance_Capacitance_2403.08791_研读报告.md](RLC_Networks_Liquid_Resistance_Capacitance_2403.08791_研读报告.md) L477–L512
- 本仓 §0 定位与"连续时间收益需绑定条件"的既有记录：`docs/LNN_深度研读报告.md` L12–60（§0）、L1959、L2098、L2227
- 本仓 CfC 的 τ 形态（单一 `time_scale` / K 组独立 τ）：`lnn/core/cfc.py` L19–L104
- 本仓稳定性模块全部为 B 级经验正则：`lnn/core/lyapunov_stable_cfc.py` L1–L25、`lnn/core/iss_stable_cfc.py` L1–L29
- 本仓 `dss_cell.py` 自述"A is unconstrained (can be positive OR negative)"：`lnn/core/dss_cell.py` L36–L42

---

## 10. 引用本篇时必须一起带的限定（速查）

1. **零液态基线**（无 LTC / CfC / NCP）⇒ 不得用于"LNN 家族优势"（本仓 NR-06）。
2. **对比对象是线性 SSM**，不是 CfC/LTC ⇒ 不得读作"液态网络更好"。
3. **无显著性检验、无置信区间、无方差分解**；聚合 ± 是**跨数据集异质性**的 SE（本人复算 12/12 行吻合），**不是**切分噪声。
4. **9 个基线转引自 [37]、2 个转引自 [29]**；只有 LrcSSM 一行是自跑；超参网格亦沿用 [41,37]。
5. **Transformer's Average 只算 5 个数据集**（Worms OOM）⇒ 与其它模型的 6 数据集平均分不同口径。
6. **Ethanol 上 LrcSSM 输给 Transformer**（36.9 vs 40.5）；Abstract 的"outperforms …"只在平均口径成立。
7. **§6 的"唯一没超越的是 LinOSS-IM"与 Table 1 不一致**（Ethanol 上的 Transformer）。
8. **Table 11 的 "54.3 ± 3.1" 只在正文散文里**；"65.6%" 实为把 **54.3**（改进前）代回 Table 1 的结果，措辞含混。
9. **全部实验 Δt = 1、等间隔** ⇒ 不得用于"不等间隔采样下连续时间有收益"。
10. **Theorem 1 的两个前提在实验中未落实**：损失只依赖末态（分类成立，回归未讨论）；**$\rho$ 取值从未报告**（不在 Table 4/5 的网格与最优表里）。
11. **"exact" 只指"每步牛顿迭代内部不再有 quasi 近似"**，端到端仍是多次迭代的近似解。
12. **$\beta\approx0.42$ 是外推先验**（论文原话 "a defensible prior"），无 LrcSSM 自己的缩放律实验。
13. **Figure 2 的迭代次数只有图没有数**；**tol 与收敛阈值未报**；**未报显存实测**。
14. **主表未对齐参数量**（LrcSSM 最优配置很小：state-space dim 16–64、#blocks 2–4）⇒ 引用与本仓等参数对照结果并列时须标注。
15. **PPG-DaLiA 上明显落后最优基线**（10.89 vs 6.40，差 70%），论文仅用 "comparable" 一词带过。
