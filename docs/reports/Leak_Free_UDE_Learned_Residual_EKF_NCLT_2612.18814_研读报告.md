---
title: "When Does a Learned Residual Help a Physics-Based EKF? A Leak-Free Study on NCLT"
date: 2027-01-02
tags: [LNN, UDE, Neural-ODE, EKF, 状态估计, 负结果, 评估协议, 泄漏受控, 消融纪律]
arxiv_id: 2612.18814v1
---

# 研读报告：Leak-Free UDE — 一个"学出来的残差"何时能帮到一个物理底座 EKF

> **本报告定位**：对 arXiv:2612.18814v1 的独立研读。全文数字**全部**来自 `papers/2612.18814/2612.18814.txt`（895 行 / 42164 字符，由本地 PDF 提取），文末 §8 给出**证据行号索引**，供抽查。凡论文未报告的内容，本报告一律写"论文未报告"，**不外推、不补全**。
>
> **诚实约束前置（三条，读者请先读）**：
> 1. **这是本仓"家族外"论文**。全文检索 `LTC` / `CfC` / `liquid` / `ODE-RNN` 命中 **0 次**（唯一命中的是一处泛指"recurrent network"的表述，见 L138）。它的坐标是 **UDE（Rackauckas 2020）+ Neural ODE（Chen 2018）+ neural differential equations（Kidger 2021）**，不是液态谱系。⇒ **本篇不得被读作"液态网络更好/更差"的任何形式证据**，也不得与本仓任何 CfC bench 结果并列比较（本仓 `AGENTS.md` NR-06）。
> 2. **结论范围严格限定**。论文的结论范围是 **"NCLT 机器人速度残差 + 平面 EKF + LOSO / chronological-shift 两种切分"**。它**不是**"UDE 不行"的结论——论文自己的合成正对照证明同一套流水线在真存在残差时**能**恢复它（见 §5.2）。
> 3. **本篇的负结果是"方法论/协议"层面的，不是"某模型不行"层面的**。它的价值在本仓的落点是 §7 的**评估协议四件套**与**"headroom 先验"检验**，而不是"我们也别做 UDE 了"。
>
> **硬件边界**：本文为纯文献研读与协议移植设计，不涉及任何真实硬件控制动作（沿用本仓 2026-06-09 用户偏好 critical 级）。

---

## 1. 元数据

- **论文标题**：When Does a Learned Residual Help a Physics-Based EKF? A Leak-Free Study on NCLT
- **作者**：Vishnu Rudrasamudram（IEEE Member, USA，L3–L5）, Prathamesh Dinesh Joshi（Vizuara AI Labs）, Raj Abhijit Dandekar（Vizuara AI Labs）, Rajat Dandekar（Vizuara AI Labs）, Sreedath Panat（Vizuara AI Labs）
- **机构**：Vizuara AI Labs（4 人）；Vishnu Rudrasamudram 个人署名
- **发表时间**：**2026-12-11**（arXiv:2612.18814v1，cs.RO，标注见 L100）
- **代码**：https://github.com/vvrs/ekf-ude （论文 §IV-C 自述，L405–406）
- **本地 PDF**：[papers/2612.18814/2612.18814.pdf](../../papers/2612.18814/2612.18814.pdf) ／ 纯文本 [papers/2612.18814/2612.18814.txt](../../papers/2612.18814/2612.18814.txt)（895 行 / 42164 字符）
- **arXiv**：https://arxiv.org/abs/2612.18814
- **数据集**：NCLT（University of Michigan North Campus long-term vision and LIDAR dataset, IJRR 2016）——27 个 session，Segway 机器人，2012-01 至 2013-04，UMich 北校区
- **关联概念**：UDE / Universal Differential Equation（Rackauckas 2020）/ Neural ODE（Chen 2018）/ Neural Differential Equations（Kidger 2021）/ Extended Kalman Filter / Joseph 形式协方差更新 / 残差学习 / Mahalanobis OOD 门控 / Ledoit–Wolf 收缩协方差 / Savitzky–Golay 滤波 / 留一会话交叉验证（LOSO）/ chronological shift / 精确 Wilcoxon 符号秩检验 / 合成正对照 / oracle headroom / 闭环转移因子
- **本仓定位**：🔴 **一篇"家族外"论文，也是一篇"负结果范式"论文**。它对本仓的价值**不在于"UDE 更好"的证据**（该结论方向恰好相反，且只在单一设定下成立），而在于**它把"泄漏受控的评估协议"做成了可复制的工程品**：固定主检验 + 分组留一 + 时间外推 + 合成正对照，并把"残差被放在没有 headroom 的自由度上"这件事用**不需要训练**的 oracle 测了出来。

---

## 2. 核心问题

**第一个问题：残差学习在滤波器里有一个训练/使用的不对称，这个不对称会直接改写滤波器的动力学。** 论文摘要第一句就把结构讲死了（L18–20）："A learned residual in a filter's process model is **fitted offline to per-step targets** but **used online, in closed loop, on the filter's own estimates**."。残差网络是**离线**用回归拟合到逐步（per-step）目标的；可它**在线**是长在一个**闭环**滤波器里的，而滤波器喂给网络的正是**滤波器自己的估计**。论文明确指出：这种结构"让滤波器保持结构"（Kalman 增益、观测模型、协方差更新都不变）是它受欢迎的真正原因，但也正因如此**容易过度信任**（L53–L62）："A residual that fits its targets well can still change the filter's dynamics."

**第二个问题：这类研究的评测极易被"泄漏"污染，而且污染的代价是双向的。** 论文点名了两条泄漏路径（L60–L62）：一是**任何一部分流水线见过被评测的 session**——"the network, its input scaling, a novelty detector, or the noise settings"都可能在打分 session 上见过数据；二是**指标与检验在看过结果之后才定**。作者自己的前作就踩了这两条坑，而且踩得很有代表性（L96–L99 脚注 1）：一篇**未发表的早期版本**曾报告残差**改善**了 NCLT 定位，但那次评测"let training, noise tuning and scoring share a session and used a **marginally stable discretization**"；两处都修正之后，**改善不复存在**。这篇论文因此把自己的定位写得很清楚（L63–L68）：**"the study and its failure analysis are the contribution"**，OOD 门控"is evaluated as a mitigation, **not as the method**"。

**第三个问题：即便协议干净了，"学残差"到底在什么条件下才可能有用？** 这个问题比"改进了多少"更前置——如果某个通道**本身就没有多少可改进空间**，那么把学习能力投到那个通道上，**学出来的东西大概率只能添乱**。论文用一组**不需要训练**的 oracle（把物理底座的预测直接换成 ground truth）来测每个通道的 headroom，并得到一个非常反直觉的结果：在 NCLT 上，速度通道几乎没有 headroom（**+3.8%**），而航向通道有（**+33.7%**）——**误差主要扛在航向上，残差却加在了速度上**。

**第四个问题（被论文自己重新表述的形式）**：不是"UDE 能不能改进 EKF"，而是——**"一个学出来的残差，在什么条件下才会帮到物理底座"**。为此论文把主检验**在报告的实验跑之前就固定**（L26–L27、L411–L421），并在最严格的 **LOSO（leave-one-session-out）** 切分下，用**唯一一次**主检验（精确配对 Wilcoxon）去回答它。答案是：在 NCLT 的速度残差这个具体设定上，**答案是"从不"**——27 个 session **全部**变差。

---

## 3. 方法论与核心思路

### 3.1 总体架构

```
                    ┌─────────────── 每个 fold 拟合的组件（只看训练 session）───────────────┐
                    │                                                                    │
  NCLT session S_i ─┼─► R: GPS 减 ground truth 的协方差 (fix 处)                          │
   (10 Hz 同步)      │                                                                    │
                    ├─► (q_v, τ) 网格 {1e-3..1} × {0.125,0.25,0.5,1,2}s:                     │
                    │     物理底座在每个训练 session 上跑，取最低平均位置 RMSE 的点          │
                    │                                                                    │
                    ├─► g_θ + scaler: 训练 session 的目标 (Eq.5) 拟合，                       │
                    │     减掉约 15%（≥2 个）作早停                                         │
                    │                                                                    │
                    └─► OOD 检测器: 物理底座在训练 session 上产生的特征 → Ledoit–Wolf       │
                          收缩协方差 + 11 维 Mahalanobis 距离                              │
                    └────────────────────────────────────────────────────────────────────┘
                                     │
   打分 session S_i (未出现在任何拟合集里 → 自动 provenance check，L401–403)
                                     │
              ┌──────────────────────┴──────────────────────────────────────┐
              ▼                      ▼                        ▼              ▼
        Baseline(仅上下文)     Physics scaffold           UDE           UDE + OOD gate
        v⁺ = v_enc           Eq.(1)+速度滞后模型        Eq.(1)+(2)+(3)   gate 关闭 → g=g_v=0
              │                      │                        │              │
              └──────────────────────┴──────────┬─────────────┴──────────────┘
                                                ▼
                        Joseph 形式 GPS 修正 → 位置 RMSE → 逐 session 配对分数
                                                ▼
                    唯一主检验: 两侧精确配对 Wilcoxon 符号秩检验 (UDE vs physics scaffold)
```

**四个模型在每一折、同一批 session、同一组设置下同时打分**（L407–L410）：

| 模型 | 速度预测 | 角色 |
|---|---|---|
| Baseline | 直接令 $v^{+}=v_{enc}$，公式 (1) 中用 $v_{enc}$ 代替 $v$（无速度动力学） | **仅作上下文**，不作统计比较对象 |
| Physics scaffold | 一阶滞后：速度以时间常数 $\tau$ 追随轮速编码器 | **参照系**（唯一主检验的对手方） |
| UDE | 滞后模型 + 学出来的残差加速度 $g_\theta(h)$ | 主对象 |
| UDE with OOD gate | 同上，但当 Mahalanobis 距离超阈值时把 $g$ 与 $\partial g_\theta/\partial v$ 置 0 | **缓解措施**，被明确定位为 mitigation 而非方法（L67–L68） |

**关键工程点**：论文强调"**模型在所有用到它的地方用同一种方式离散化**——在滤波器里、在训练目标里、在合成 session 里"（L210–L212）。这是 positive control 能成立的前提。

### 3.2 滤波器与物理底座（Eq. 1）

平面 EKF 的状态是 $x=[p_x, p_y, \psi, v]^{\top}$（位置、航向、前向速度），L162–L163。输入是**平均轮速编码器速度** $v_{enc}$ 与 **NCLT IMU 的偏航角速率** $\omega$（来自 `ms25.csv`）；**明确不用**数据集的光纤陀螺（`kvh.csv`），状态里**也没有陀螺零偏项**（L164–L166）。观测是 RTK GPS 位置 $z=[p_x,p_y]^{\top}+\nu$，$\nu\sim N(0,R)$，$H=[I_2\ \ 0]$（L167–L168）。

滤波器以固定步长 $\Delta t=0.1$ s 运行，在每个新 fix 到达时用 **Joseph 形式**（L169–L170）做修正：

$$p_x^{+} = p_x + v\cos\psi\,\Delta t,\qquad p_y^{+} = p_y + v\sin\psi\,\Delta t,\qquad \psi^{+}=\psi+\omega\,\Delta t \tag{1}$$

预测与协方差传播为 $x^{-}=f(x^{+},u)$、$P^{-}=FP^{+}F^{\top}+Q\Delta t$，其中 $F=\partial f/\partial x$，$Q$ 是**每秒**的过程噪声强度（这样噪声设置在任何采样率下含义相同，L171–L173）。滤波器**从 ground-truth 位姿起步**，$v=0$，$P_0=\mathrm{diag}(1,1,0.01,1)$（L173–L174）。

物理底座与 UDE **共享**位置与航向预测（Eq. 1），**只在速度预测方式上不同**（L175–L181）。

### 3.3 UDE 残差与零阶保持的精确解（Eq. 2–3）

物理底座把速度当作一个以时间常数 $\tau$ 追随轮速的状态；UDE 在这个滞后上加一个学出来的残差加速度：

$$\dot v = -\frac{v - v_{enc}}{\tau} + g_\theta(h) \tag{2}$$

其中 $h\in\mathbb{R}^{12}$ 是 Table I 的特征向量；**令 $g_\theta=0$ 就退化为物理底座**（L189–L192）。在一步内保持 $v_{enc}$ 与 $g_\theta$ 不变（零阶保持），(2) 的**精确解**是：

$$v^{+} = v_{enc} + (v - v_{enc})\,e^{-\Delta t/\tau} + g_\theta\,\tau\Bigl(1-e^{-\Delta t/\tau}\Bigr) \tag{3}$$

注意 (3) 里残差项的系数是 $\tau(1-e^{-\Delta t/\tau})$，它随 $\tau\to 0$ 消失——**残差的作用幅度被物理滞后的时间常数直接缩放**。这不是细节：它解释了为什么在折中选出的 $\tau=0.125$ s 上，残差其实"想要"很大的幅值才有效果，但真正发生的是它把**阻尼**改坏了（见 §3.4 与 §5.3）。

### 3.4 闭环雅可比与阻尼（Eq. 4）—— 本篇的"心脏"

速度行对状态速度的偏导是：

$$\frac{\partial v^{+}}{\partial v} = e^{-\Delta t/\tau} + \tau\Bigl(1-e^{-\Delta t/\tau}\Bigr)\frac{\partial g_\theta}{\partial v} \tag{4}$$

论文在这里给出全篇最锋利的一句物理判据（L204–L206）：**没有残差时，这个因子对任意正的步长都落在 $(0,1)$ 内——速度滞后的一阶标量转移是收缩的（contractive）**。$F$ 的其余行是解析的；$v$ 通过三个特征进入网络（$v$、$v_{enc}-v$、$|v_{enc}-v|$），$\partial g_\theta/\partial v$ 是**唯一需要自动微分求的标量**，其余特征都只是传感器输入的函数（L206–L210）。

**这就是全篇失败分析的枢轴**：一个用回归训练出来的网络，只要 $\partial g_\theta/\partial v>0$，就会把收缩因子**往上推**；当它推过 1，**该步就放大速度误差**。论文后文实测到的事实（§5.3）：物理底座在 $\tau=0.125$ s 下因子是 $e^{-\Delta t/\tau}=0.45$，加上残差后每 session 中位数变成 **0.72**（chronological shift 下 0.93），且在**中位 20.1% 的步**上因子**超过 1**。

### 3.5 残差网络、特征与训练目标（Eq. 5, Table I）

**网络**：两层 64 个 ReLU 隐单元的多层感知机（**12→64→64→1**，**5,057 参数**），输入用**它所拟合的那些 session 的统计量**标准化，输出是**加速度**（单位 m/s²）（L232–L236）。

**特征**（Table I，L213–L230）：12 维，全部**因果**——差分是后向的、滚动均值**滞后于** $v$。其中 #1 是状态速度 $v$、#2 是 $v_{enc}$、#3 是 IMU 前向加速度、#4 是 IMU 偏航角速率、#5 是 $|\omega|$ 转弯幅度、#6 是 $v_{enc}\omega$ 速度–转弯耦合、#7 是 $\dot v_{enc}$ 后向差分、#8 是 $v_{enc}-v$ 跟踪误差、#9 是 $\bar v_{enc}$ 三样本尾随均值、#10 是 $\bar\omega$ 三样本尾随均值、#11 是 $|v_{enc}-v|$ 绝对跟踪误差、#12 是 $\dot\psi_{imu}$ 后向差分。**关键不对称**：训练时用**平滑过的 ground truth 速度** $v^{\star}$ 构造特征，滤波时用**滤波器自己的估计** $v$（Table I 标题，L213–L217；L251–L253）。

**训练目标**（由 (3) 反解，L237–L250）：ground truth 速度 $v^{\star}$ 由 NCLT ground-truth 位置经**中心差分 + Savitzky–Golay 滤波**（窗口 51 样本，2 阶）得到；使 $v^{\star}_{k-1}$ 恰好被携带到 $v^{\star}_{k}$ 的残差为：

$$g^{\star}_{k} = \frac{v^{\star}_{k} - v_{enc,k} - \bigl(v^{\star}_{k-1} - v_{enc,k}\bigr)\,e^{-\Delta t/\tau}}{\tau\bigl(1-e^{-\Delta t/\tau}\bigr)} \tag{5}$$

**"逐步目标"的准确含义就在这里**：每个训练样本的目标是**一步之内把真值速度搬到真值速度的残差**，它对"这一步之后滤波器会跑偏"**零感知**。每个 session 的目标按 ±3σ 裁剪（σ 为该 session 目标的标准差，L254–L255）。

**训练配置**：Adam，学习率 $10^{-3}$，batch 256，最多 200 epoch，15 epoch 无新最优则学习率减半，损失为 MSE（L256–L258）。从训练 session 里**整段留出约 15%（至少两个）**作早停（按该折的种子抽取），网络与 scaler 在剩下的 session 上拟合，30 epoch 无新最优即停，保留最优 epoch 的权重（L259–L264）。

### 3.6 数值回退与 OOD 门控（Algorithm 1）

- **数值回退**：若残差或其导数不有限，该步**改用物理底座**（L266–L267）。
- **OOD 门控**：若该步的特征离"物理底座在训练 session 上产生的特征"太远，同样改用物理底座。度量方式是特征到其训练均值的**平方 Mahalanobis 距离** $d^2$：用 12 个特征中的 **11 个**（丢掉 $v_{enc}-v$，因为它是另外两个的精确线性组合），配 **Ledoit–Wolf 收缩协方差**，特征用检测器自己的均值/标准差标准化（L270–L274、L319–L321）。**检测器是用物理底座（带自己的滤波速度）在训练 session 上产生的特征拟合的**（L320–L321）——即"门控阈值定义在**没加残差**的世界里"。

**门控何时关闭**：当 $d^2$ 超过 $\chi^2_{11}$ 的 **99 百分位 = 24.7** 时关闭，设 $g_\theta=0$ 且 $\partial g_\theta/\partial v=0$；**阈值在报告的实验跑之前就固定**（L322–L325）。Algorithm 1（L301–L318）给出了这一步的完整伪码。

### 3.7 与 LTC / CfC / ODE-RNN / Neural ODE 的关系（**家族区分，必须写清**）

> 🔴 **本节是本仓引用纪律的核心。本文不是液态谱系的论文，也没有任何液态基线。**

| 模型 | 动力学形式 | "动态"来源 | 是否穿透训练 | 与本文的关系 |
|---|---|---|---|---|
| **Neural ODE**（Chen 2018, 文中 [7]） | $\dot z=f(t,z)$，连续时间积分 | 全部由网络学 | ✅ 反向传播穿过 ODE | 本文属该谱系，但**只把一个手写标量滞后放进 ODE**，不是端到端学序列模型 |
| **Neural differential equations**（Kidger 2021, 文中 [8]） | 放宽可微性/稳定性条件的一般框架 | — | — | 同谱系 |
| **UDE**（Rackauckas 2020, 文中 [3]） | 在**已知**微分方程里嵌入学习组件 | 已知物理 + 学习残差 | 取决于实现 | **本文的直接坐标**：学习项是**加性残差加速度**，且**不通过滤波器训练** |
| **ODE-RNN**（Rubanova 2019） | 用 ODE 编码器替换 RNN，BPTT 穿过 ODE 求解器 | 学出来的 | ✅ | **本文明确不是这种**：残差用**逐步回归**训练，**不穿透滤波器**——论文把这正是失败根源之一（L718–L720） |
| **LTC**（Hasani 2021） | $\dot z = -z/\tau(x) + f(x)W_x$，**输入依赖**的 $\tau$ | 时间常数随输入变化 | ✅ | **形式相似但本质不同**（见下） |
| **CfC**（Hasani 2022） | LTC 的闭式连续深度解，无求解器 | 同上 | ✅ | **本文的 Eq.(3) 就是同一个"闭式精确解"技巧**（见下） |
| **本文 UDE** | $\dot v = -(v-v_{enc})/\tau + g_\theta(h)$，$g_\theta$ 是 12→64→64→1 的 MLP | 物理滞后 + 学残差 | ❌ **回归，不穿透滤波器** | — |

**与 LTC 的关系（形式相似、机制相反）**：物理底座的 $\dot v = -(v-v_{enc})/\tau$ 与 LTC 的 $\dot z=-z/\tau+f(x)W_x$ **是同一个函数族**，但有两处关键差异：(a) 本文的 $\tau$ 是从固定网格里**选出来的超参**（$\tau\in\{0.125,0.25,0.5,1,2\}$ s，L369–L371），**既不输入依赖也不可学**；(b) 本文的学习项 $g_\theta(h)$ 是加在**已经正确**的通道上的**残差**，不是完整动力学。所以本文的 UDE **不是** LTC 的实现，也不能作为 LTC/CfC 的任何证据。

**与 CfC 的关系（本篇对本仓最锋利的一条推论）**：论文的 Eq.(3) 用的正是 **CfC 的核心技巧**——对已知 ODE 做闭式精确离散（零阶保持），从而**不需要求解器**；Eq.(4) 则是 CfC 里闭式插值因子的一阶展开。CfC 的稳定性/收缩性**恰恰依赖**那个指数衰减因子 $\sigma(-f\tau)\in(0,1)$。而本篇的实证发现是：**一个不受约束的学习加性项可以把这一步的转移因子从 0.45 推到 0.72、甚至超过 1**——即**把闭式 CfC 赖以成立的收缩性破坏掉**。

🔴 **对本仓的直接推论（§7.2 展开）**：本仓 `lnn/core/learned_beta_ps_ln_gres_cfc.py` 里 `h_new = h_cfc + alpha * h_residual` 这个模式（该文件 L34，docstring 自述"gated residual ON TOP of the CfC step"），以及 `lnn/core/dag_moe.py` 的 `h_new = h_base + h_lora`（L281）、`lnn/core/lora_moe.py` 的低秩加性适配器，**正是本篇所警示的结构**。本篇没有测这些具体实现，但**给出了"该结构何时会坏"的可检验判据**：检查闭环转移因子。

**与 ODE-RNN / Backprop-KF 的关系**：论文的相关工作明确区分了两类路线（L114–L135）："learned components in filters"（学误差模型）与"learned filters"（学滤波器本身，如 Neural EKF [19]、Backprop KF [20]、可微粒子滤波 [21]）。**本文属于前者**，且明确说明"our residual is trained by regression on ground-truth targets, **not through the filter**; Section V-D examines what that does to the filter"（L133–L135）——这句话就是全篇失败机制的预告。

**与 KalmanNet 的关系**：论文想做对比，但**判定为不公平**：KalmanNet 公开仓库的默认预处理用 **22 of 27** 个 NCLT session 建训练文件、另 2 个验证、3 个测试（L144–L147），且用**消费级 GPS** 而本文用 **RTK GPS 流**（L147–L148）。⇒ "A comparison with KalmanNet **retrained under our protocol** is planned for a later version"（L148–L149）。**本文没有做这个对比，本报告也不假装它做了。**

---

## 4. 核心公式提取

| 编号 | 公式 | 含义 |
|---|---|---|
| Eq. 1 | $$p_x^{+}=p_x+v\cos\psi\,\Delta t,\quad p_y^{+}=p_y+v\sin\psi\,\Delta t,\quad \psi^{+}=\psi+\omega\,\Delta t$$ | 物理底座与 UDE **共享**的位置/航向预测；两者只在速度预测上不同 |
| Eq. 2 | $$\dot v=-\frac{v-v_{enc}}{\tau}+g_\theta(h),\qquad h\in\mathbb{R}^{12}$$ | UDE 核心：**一阶速度滞后 + 学出来的残差加速度**；令 $g_\theta=0$ 即物理底座 |
| Eq. 3 | $$v^{+}=v_{enc}+(v-v_{enc})e^{-\Delta t/\tau}+g_\theta\,\tau\bigl(1-e^{-\Delta t/\tau}\bigr)$$ | (2) 在零阶保持下的**精确闭式解**（无求解器）；残差幅度被 $\tau(1-e^{-\Delta t/\tau})$ 缩放 |
| Eq. 4 | $$\frac{\partial v^{+}}{\partial v}=e^{-\Delta t/\tau}+\tau\bigl(1-e^{-\Delta t/\tau}\bigr)\frac{\partial g_\theta}{\partial v}$$ | **闭环速度转移因子**：无残差时落在 $(0,1)$（收缩）；$\partial g_\theta/\partial v>0$ 会**削弱阻尼**，越过 1 即**放大速度误差** |
| Eq. 5 | $$g^{\star}_{k}=\frac{v^{\star}_{k}-v_{enc,k}-\bigl(v^{\star}_{k-1}-v_{enc,k}\bigr)e^{-\Delta t/\tau}}{\tau\bigl(1-e^{-\Delta t/\tau}\bigr)}$$ | **逐步（per-step）训练目标**：反解 (3) 得到"一步内把真值速度搬到真值速度"的残差；对闭环失稳**零感知** |
| Gate | $$d^{2}(h)\ \text{（11 维）}>\ 24.7=\chi^{2}_{11}\text{ 的 99 百分位}\ \Rightarrow\ g\!\leftarrow\!0,\ \partial g_\theta/\partial v\!\leftarrow\!0$$ | Mahalanobis OOD 门控（Ledoit–Wolf 收缩协方差）；阈值**在报告实验前固定**；门控关闭时该步退回物理底座 |
| 回退 | $$g\text{ 或 }\partial g_\theta/\partial v\ \text{非有限}\ \Rightarrow\ g\!\leftarrow\!0,\ g_v\!\leftarrow\!0$$ | 数值回退：残差或其导数不有限时该步用物理底座 |
| 指标 | $$\text{residual gain}=\frac{\text{RMSE}_{\text{scaffold}}-\text{RMSE}_{\text{UDE}}}{\text{RMSE}_{\text{scaffold}}}$$ | 每 session 的相对位置 RMSE 减少量；**负值即退化**（L426–L429） |

---

## 5. 关键成果与贡献

### 5.1 主结果：LOSO 下 UDE 在 27 个 session 上**全部**劣于自己的物理底座

**协议**：NCLT 全部 **27** 个 session 都用（2012 年 24 个 + 2013 年 3 个，L329–L335）；每个 session 打分一次，由**在其他 26 个上拟合**的组件完成 ⇒ **27 折 / 每模型 27 个配对分数**（L348–L350）。另有 **chronological shift** 一折：在 **2012 年 1–6 月的 16 个 session**（01-08 至 06-15）上拟合，在 **2012 年 8 月至 2013 年 4 月的 11 个 session** 上打分（L351–L355）。⚠️ 协议演化必须写明：**更早的跑法用的是 21 个 session**（当时以为只有这些 session 有轮速数据，训练到 2012 年 5 月），发现另外 6 个也有之后，**在报告实验之前**把两套协议都扩到 27（L355–L359）。

**主指标与主检验**（L411–L421）：主指标 = 各 session 位置 RMSE 的**均值**；主检验 = UDE vs physics scaffold 在 LOSO session 上的**两侧精确配对 Wilcoxon 符号秩检验**；**有且仅有一个主检验**。**指标、检验、$(q_v,\tau)$ 网格、门控阈值都在报告的 27-session 实验跑之前固定**——但论文诚实地加了一句：**"not before we had seen any result"**（更早的 21-session 跑和本文的前一版都先于此），且 **p 值是 nominal 的**，因为**两折共享除一个以外的全部训练 session、session 又重复同一校区路线，配对差并非完全独立**（L421–L425）。

**Table II（L483–L491）——位置 RMSE（m）：**

| 模型 | LOSO 均值 | LOSO 中位数 | Chrono. shift 均值 | Chrono. shift 中位数 |
|---|---|---|---|---|
| Baseline（仅上下文） | 7.89 | 7.23 | 9.80 | 7.41 |
| **Physics scaffold** | **7.90** | **7.33** | **9.80** | **7.41** |
| **UDE** | **12.20** | **10.58** | **17.55** | **15.64** |
| UDE with OOD gate | 7.93 | 7.33 | 9.95 | 7.51 |

**精确引用的结论**（L478–L565）：

- **UDE 在全部 27 个 LOSO session 上都劣于它自己的物理模型**（"worse than the physics scaffold on **all 27 of the 27 sessions**"）。
- **平均位置 RMSE 从 7.90 m 恶化到 12.20 m**。
- **nominal exact Wilcoxon $p=1.5\times10^{-8}$**——这是 **27 对**下**可能取到的最小值**（L481–L482），并明确标注为 nominal。
- **中位 residual gain = −47.6%**，**最差退化 −136.7%**（session 2012-11-17）（L549–L551）。
- **不是时间切分造成的伪影**：每折的组件都拟合在**跨越 15 个月**的其他 26 个 session 上（网络还要再减去它的早停 session）（L551–L554）。
- **chronological shift 下同样全败**：11 个 session **全部**更差，均值 **9.80 m → 17.55 m**，$p=9.8\times10^{-4}$，中位 **−76.9%**，最差 **−153.6%**（2012-11-17）（L577–L580）。
- **上下文（不参与主结论）**：27 折**全部**选了同一个网格点 $(q_v,\tau)=(0.001, 0.125\,\text{s})$，即网格的**下角**（L561–L562）；此时物理底座**实际上等于** Baseline（中位差 −0.1%，$p=0.50$，最差 −2.8%）——"on NCLT, the lag model adds nothing over integrating the wheel speed"（L563–L565）。
- **物理底座对 $\tau$ 本身不敏感**：中位 session 的 RMSE 在 $\tau=1$ s 时变 +0.2%、$\tau=2$ s 时变 +1.4%，少数脆弱 session 在 2 s 时可达 +37.0%（L702–L705）。

### 5.2 合成正对照 —— **"负结果不是因为代码坏了"** 的关键证据

**这是本篇最不可省略的一节**（L439–L447、L594–L601）。

**做法**：跑同样的 LOSO 评测，但数据是 **27 个各 30 s 的合成 session**。真值速度按 (2) 演化、按 (3) 步进，$\tau=0.5$ s，并**注入一个落在网络模型类内的残差**：

$$g = -3|\omega| + (v_{enc}-v)$$

（语义：转弯时制动 + 更快地跟上轮速，L444–L445）。轮速、IMU 与 **1 Hz GPS** 流都带噪声生成。另有一个对照**不注入任何残差**。

**结果**：

| 合成控制 | 结果 |
|---|---|
| **注入残差**（真存在残差） | UDE 在 **27 个中的 25 个** session 上胜过物理底座，**中位 residual gain +5.8%，$p=1.0\times10^{-6}$** |
| **不注入残差**（真不存在残差） | UDE **无显著效应**（中位 −0.3%，$p=0.20$） |

**控制使用的是与真实数据结果**相同**的离散化、特征、训练与协议**（L599–L601）。

**为什么这一节决定了全篇的读法**：它把"UDE 输了"这个观察，从"**代码/训练/协议坏了**"这一竞争解释中**排除**了——同一套代码在残差**存在且有东西可赢**时**确实能把它找回来**。论文自己的措辞（L726–L728）："The positive control makes a broken pipeline unlikely: when the residual is inside the model class and has something to win, **the same code finds it**." ⇒ 因此剩下的解释只能来自**残差本身的性质**：它纠正的通道没有 headroom，且它削弱了物理底座的阻尼。

### 5.3 机制诊断（两个成因 + 两个补充诊断）

#### 诊断 A（成因一）：**残差被放在了没有 headroom 的自由度上**

用**不需要训练**的 oracle 测每个通道的天花板（"speed headroom" / "heading headroom"，L448–L476）：把物理底座的速度预测**直接换成**平滑过的 ground truth 速度 $v^{\star}$（LOSO 用 5.1 s 居中窗口平滑 ⇒ 该 oracle **看得见未来**，因此只是估计、不是上界，L451–L455），看位置 RMSE 降多少；航向 oracle 同理。

**Table III（L566–L576）——位置 RMSE 相对物理底座的中位增益：**

| GPS 断供 | 真值速度 LOSO | 真值速度 Chrono. | 真值航向 LOSO | 真值航向 Chrono. |
|---|---|---|---|---|
| 无 | **+3.8%** | +5.6% | **+33.7%** | +49.9% |
| 30 s | +3.7% | +4.7% | +38.3% | +45.2% |
| 60 s | −0.1% | +3.7% | +32.2% | +45.6% |
| 120 s | +0.2% | +2.1% | +29.1% | +33.2% |

**读法**（L603–L613）：

- **速度通道几乎没有改进空间**：LOSO 中位 **+3.8%**（$p=2.2\times10^{-5}$），chronological shift **+5.6%**。
- **航向通道有 +33.7%**（LOSO，**27 个里 26 个**更好，$p=4.5\times10^{-8}$），chronological shift **+49.9%**，**120 s 断供下仍有 +29.1%**。⇒ **误差扛在航向上，残差却加在了速度上**。
- **反直觉的一点**：GPS 断供越长，速度 headroom **反而越小**（120 s 断供下 +0.2%），"the opposite of what dead reckoning would suggest"（L607–L609）。
- ⚠️ **必须带上的限定**（论文自陈，L748–L760）：NCLT 的 ground truth 是一个**跨全部 session 的 SLAM 解**，它**也用了 RTK GPS**（节点之间用里程计插值）⇒ **$R$ 是"GPS 对一个部分由它自己构成的参考"的协方差**，而 ground-truth 速度在节点之间**可能偏向轮速**，这会**压低速度 headroom**。论文还明确指出：**"leak-free 在这里意味着没有任何拟合组件见过它的打分 session；参考本身是一个联合解，且滤波器从打分 session 的 ground-truth 位姿起步"**。

#### 诊断 B（成因二）：**训练出的残差削弱了物理模型的阻尼**

直接测量 Eq.(4) 的闭环速度转移因子（L614–L667）：

| 量 | 值 |
|---|---|
| 物理底座的因子 $e^{-\Delta t/\tau}$（$\tau=0.125$ s） | **0.45** |
| 加残差后的**每 session 中位**因子 | **0.72**（chronological shift 下 **0.93**） |
| 残差让速度**阻尼更弱**的步占比 | **98%** |
| 因子**超过 1**（该步放大速度误差）的步占比 | 中位 **20.1%**（最高 32.2%） |
| 未门控残差幅值 | 平均 **3.40 m/s²**（幅值，session 中位）；均值 **−2.15 m/s²** |
| 门控放行的步上的残差幅值 | **0.35 m/s²** |
| chronological shift 下残差符号**翻转** | 均值 **+1.18 m/s²** |
| 残差幅值 vs 轮速 / vs 转弯 | Spearman **−0.58** / **−0.03** |

**因果链**（L656–L662）：训练出的网络学到了 $\partial g_\theta/\partial v>0$ ⇒ **抵消掉了物理底座对速度的阻尼** ⇒ **速度估计漂进网络训练时从未见过的状态**（**外推区**）⇒ 在那里网络乱吐残差 ⇒ 误差进一步放大。**闭环正反馈**。

#### 补充诊断 C：把训练输入换成"滤波器的速度"（更接近滤波时的输入）—— **更差，不是更好**

L668–L675：在**物理底座自己的滤波速度**上重建特征重训（目标仍是 Eq.(5) 的真值目标），结果**比原 UDE 在 27 个中的 26 个上更差**；其中 **14 个**的误差增长到 **超过 $10^{16}$ m**（滤波器发散），以至于它的**中位 residual gain 本身就是一个爆炸值**；**带 OOD 门控的版本在 27 个里有 1 个发散**。⇒ **缩小训练/使用输入的不匹配，并不能救这个方案**——因为病根不在输入不匹配，而在**逐步回归目标对闭环动力学零感知**。

#### 补充诊断 D：**没有任何 session 条件能解释退化**

L676–L701：每个协议算 **26 个 Spearman 相关**（residual gain vs 最低/最高/平均温度、雪、雪深、树叶、日历日期、ground-truth 速度及其波动性、以及物理底座与 UDE 各自的 Mahalanobis 距离和门控率，各用自己**未门控**的速度）。结果：**LOSO 下 $|\rho|\le 0.31$、$p\ge 0.12$；chronological shift 下 $|\rho|\le 0.26$、$p\ge 0.44$**；**Bonferroni 校正（$p<1.9\times10^{-3}$）下 0 个通过**（两种协议都是 0，最小 p 值分别是 $2.6\times10^{-3}$ 和 $5.1\times10^{-3}$）。论文把最强的几条明确标为**仅探索性**：LOSO 下门控 UDE 的 gain vs UDE 的 Mahalanobis 距离（$\rho=+0.56$，$p=2.6\times10^{-3}$）、vs 平均 ground-truth 速度（$\rho=+0.54$，$p=3.6\times10^{-3}$）、UDE 的 vs UDE 的 Mahalanobis 距离（$\rho=+0.53$，$p=4.7\times10^{-3}$）；chronological shift 下门控 UDE 的 vs NCLT 雪标签（$\rho=+0.77$，$p=5.1\times10^{-3}$）。**结论**：UDE 的退化**不跟随任何被测条件**，而"与残差对滤波器动力学做了什么相一致"（L699–L701）。

### 5.4 OOD 门控：把损害限制住，**但没有换来收益**

| 指标 | LOSO（n=27） | Chrono. shift（n=11） |
|---|---|---|
| UDE + gate 平均位置 RMSE | **7.93 m**（物理底座 7.90 m） | **9.95 m**（物理底座 9.80 m） |
| UDE + gate vs 物理底座 | **$p=0.077$**，中位 **−0.2%**，最差 **−2.0%**（**无显著差异**） | 中位 **−1.6%**，**11 个里 0 个更好**，**$p=9.8\times10^{-4}$** |
| UDE + gate vs UDE | **27 个全部胜过 UDE**，中位 gain **+32.2%** | — |

**必须一起读的三句限定**（L554–L560、L580–L583）：

1. **"无显著差异" 不是"等价"**——论文原文："**No significant difference is not evidence of equivalence.**"（L559–L560）
2. **门控的关闭率暴露了它的作用方式**：LOSO 下门控在**中位 25.3% 的步**关闭（范围 22.4%–31.0%），chronological shift 下 26.5%。把**同一个检测器**用在**物理底座自己**的速度上，它只会在 **8.0%** 和 **9.0%** 的步关闭；但用在 **UDE 自己的、未门控的速度**上，它会在 **94.5%** 和 **94.3%** 的步关闭（每个 LOSO session **至少 88.8%**）⇒ **大多数关闭是残差自己把滤波器推出训练分布造成的**，不是数据里出现了新条件；**门控主要在限制 UDE 对自己造成的损害**（L584–L593）。
3. **chronological shift 的后 11 个 session 上，加了门控的 UDE 仍然在每一个上都更差**（11 个里 0 个更好，$p=9.8\times10^{-4}$）（L581–L583）。

论文自己的总结（L722–L727）："The OOD gate interrupts this loop, which is consistent with its bringing the UDE back close to the scaffold; but it does so by **switching the residual off on a median 25.3% of steps**, and **what remains of the residual adds nothing**."

### 5.5 贡献清单（论文自陈 4 条 + 本报告归纳）

**论文自陈（L69–L95）**：

1. **一套滤波器内学习组件的泄漏受控评测协议**：每个被拟合组件**逐折**只在训练 session 上拟合；每个打分结果**记录每个组件见过哪些 session**；**主指标与检验在报告的实验跑之前固定**。覆盖 **27 session 的 LOSO** 与**一个固定的 chronological-shift**。
2. **该协议下的结果**：UDE 在**每个** session 上都劣于物理底座（LOSO $p=1.5\times10^{-8}$），而**合成正对照**显示流水线能恢复注入的残差（$p=1.0\times10^{-6}$）。
3. **失败分析**：ground-truth oracle 估计出"速度 +3.8% vs 航向 +33.7%"；学到的残差在**每一折**都削弱底座的阻尼；"用滤波速度训练"的消融让回归**更糟**；没有任何被测的 session 条件与之相关。
4. **一个 Mahalanobis OOD 门控作为缓解措施的评估**：LOSO 下把 UDE 拉回接近物理底座（**无显著差异**——但这不是等价）；chronological shift 下在**全部 11 个 session** 上都略劣于底座；其关闭率提示它**主要关在自己制造的 state 上**。

**本报告归纳的两条（本仓视角）**：

5. **两条可迁移的"先验检验"**：**(a) headroom oracle**——学任何一个修正之前，先用 ground-truth oracle 测该通道的天花板（**这个检验不需要训练**，本篇若先做它就会指向航向）；**(b) 闭环转移因子检查**——不要只看残差对目标的拟合，要看它**是否把物理提供的阻尼拿掉**（L729–L734，原文："check the closed-loop transition factor of a learned residual, **not only its fit**"）。
6. **一个自我否证的诚实姿态**：脚注 1 主动披露"未发表的早期版本曾报告过改善，且改进不复存在"（L96–L99）——这是**负结果论文里罕见的自曝**，对本仓 §0 的"诚实负结果常态化"文化有直接教学价值。

---

## 6. 局限性与未来展望

### 6.1 作者自陈局限（L735–L762）

1. **残差与本系统绑定**：特征针对**带编码器和 IMU 的轮式机器人**设计，换平台**必须重新设计**；"the method is **not a component that transfers** without that work"（L736–L739）。
2. **要求一个对状态可微的物理模型**（这里是一阶滞后），既能精确离散 UDE，又能通过 $\partial g_\theta/\partial v$ 传播协方差（L740–L742）。
3. **训练/使用输入不一致**：网络用 ground truth 速度构造的特征训练，滤波时看到的是滤波器自己的估计；论文的 filter-speed 消融只**部分**缩小了这一差距（L743–L745）。
4. **逐步回归训练对闭环动力学零惩罚**："nothing in training penalizes a residual that changes the filter's dynamics"（L746–L748）。
5. **参考与输入不独立**：NCLT ground truth 是跨全部 session 的 SLAM 解，**也用了 RTK GPS** ⇒ $R$ 是"GPS 对一个部分由它自己构成的参考"的协方差；ground-truth 速度在节点之间可能偏向轮速，**会压低速度 headroom**（L748–L754）。
6. **"leak-free"的边界必须写清**：**"Leak-free here means that no fitted component saw its scored session; the reference is a joint solution, and the filter starts at the scored session's ground-truth pose."**（L754–L757）——即 **leak-free ≠ 参考独立 ≠ 起点无偏**。
7. **航向 headroom 可能部分反映了本文没用零偏状态**：用光纤陀螺（Brossard & Bonnabel 的做法）或加一个零偏状态是**应该先于学习残差**去试的经典修法（L757–L760）。
8. **"一个数据集、一个平台、每折一个种子、一个用平滑 ground truth 建的 oracle"**（L760–L762）。

### 6.2 隐含局限（本仓视角）

1. **统计效力弱，且论文自己知道**：配对差因两折共享训练 session、session 重复路线而**不独立**（L421–L425）；p 值被标为 nominal；相关分析只有 **27 / 11 个点**，论文明确说"with so few sessions these tests have little power"（L677–L679）。
2. **每折只有 1 个种子（seed 0）**（L403–L404）。⇒ **论文未报告**跨种子的方差/置信区间；"在 27 个 session 上全败"这一**主结论**是 session 层面的配对一致性（很硬），但**效应量的种子层面不确定性没有量化**。
3. **消融的统计口径偏弱**：filter-speed 消融用"14 个 session 误差超过 $10^{16}$ m"和"1 个 session 发散"来陈述（发散的 session 在其记分规则里**计为输**，不算被丢弃，L433–L438），这是一个**定性但有力**的陈述，不是带 CI 的效应量。⇒ **论文未报告**消融的方差/置信区间。
4. **网络容量/结构未做任何敏感性分析**：$12\to64\to64\to1$（5,057 参数）是给定的，论文**未报告**宽度/深度/正则/学习率/早停比例的敏感性，**也未报告**多数据集复现与跨任务泛化。
5. **结论只覆盖两种切分**：**LOSO** 与 **chronological shift**。没有"仅训练集内留出"、"单 session 训练"、跨平台留出等其它切分；**没有与 KalmanNet 的公平对比**（被推迟到后续版本，L148–L149）。
6. **OOD 门控的阈值虽"事前固定"，但选的是 $\chi^2_{11}$ 的 99 百分位这一通用默认**，论文**未报告**阈值扫描（例如闭门率-性能权衡曲线）。
7. **物理底座在 NCLT 上等于 Baseline**（中位差 −0.1%，$p=0.50$，L563–L565）⇒ 本文比较的其实是"UDE vs 一个几乎不提供任何额外建模价值的底座"。这**不削弱**结论（UDE 比它还差），但确实说明：**NCLT 这个数据集上，速度一阶滞后本身就没多少东西可学**——这与 headroom 的结论方向一致。
8. **基线对比是"仅上下文"**：Baseline、scaffold、UDE、UDE+gate 四个模型里，真正参与主检验的只有 UDE vs scaffold 一对；**没有**把"用 KalmanNet / Brossard GP 替换残差"作为对照。

### 6.3 未来方向（L763–L770，作者自陈三条 + 两条）

1. **穿过滤波器训练残差**，让它的闭环效应成为损失的一部分。
2. **约束 $\partial g_\theta/\partial v \le 0$，或把速度从输入里去掉**，使它**无法抵消阻尼**。
3. **把残差搬到偏航角速率上**，因为航向 oracle 显示 headroom 在那里。
4. **在本协议下重训的 KalmanNet 对比**。
5. **更多 session 与更多平台**。

---

## 7. 对本仓的意义

### 7.1 (a) 评估协议：**"四件套"可以直接移植到本仓现有 bench**

**本仓现状（已核查）**：`scripts/bench_*.py` 共 **238** 个；其中 **203** 个已跑多种子；但：

- 按 **group/session 级留一**（LOSO / group holdout）切分的 bench：**检索 `LOSO` / `leave_one_session` / `group_holdout` 在 `scripts/` 与 `lnn/core/` 下命中 0 次** ⇒ **本仓目前没有"按序列/分组留一"的评测范式**。
- 按位置切分（`int(0.8 * n)`、`split = int(train_frac * n)`）是主流；只有 **9** 个 bench 脚本提到 chronological split（如 `scripts/bench_multiseries_gates.py`、`scripts/bench_henry_hub_gates.py`，两者都显式标注 "chronological split, train-only normalisation (**no look-ahead leakage**)"）。
- `lnn/core/bench_suite.py` 的 toy 数据集（mackey_glass / sine / toy_class）是 **80/20 位置切分**。
- **好消息**：本仓**已经有**泄漏意识的自省机制——`scripts/probe_honest_val_ranking.py` 的 docstring 直接写 "**Critical caveat**: ranking by *test* MSE is leakage. Need honest val-set ranking to verify production value."

🔴 **可移植的四件套**（按落地成本从低到高）：

| 件 | 论文的做法 | 本仓最小落地形态 | 落点 |
|---|---|---|---|
| **① 主检验事前固定** | 指标 + 检验 + 超参网格 + 门控阈值**都在报告的实验跑之前固定**；**有且仅有一个主检验**；p 值标 nominal 并说明为什么 nominal | 在 bench 脚本顶部加一个 `# PROTOCOL (fixed before runs)` 块，写死：主指标、主检验族、网格、停止条件；**主检验不得超过一个**，其余一律降级为 secondary | 所有 bench 的 docstring/argparse 默认值 |
| **② 分组留一（LOSO）** | 27 个 session 各打一次分，组件只在**其它** session 上拟合；**自动 provenance check** 确认被打分的 session 不在任何拟合集里 | 把现有"按位置切分"换成**按 series/session 留一**：已有真实多序列数据（Henry Hub + WTI + 10Y Treasury + S&P Energy + 煤，5 条）→ 直接做 5 折 LOSO；toy 集 → 按"序列 id"留一而非按时间点留一 | `scripts/bench_multiseries_gates.py`、`scripts/bench_henry_hub_gates.py` |
| **③ 时间外推（chronological shift）** | 一个固定折：16 个早期 session 训练 → 11 个后期 session 打分 | 已有；**但要把"训练 session 集合"和"打分 session 集合"的 provenance 写进输出 JSON** | 同上两个脚本 |
| **④ 合成正对照** | 27 个 30 s 合成 session，注入**落在模型类内**的残差，证明同一套流水线能恢复它；另有一个"不注入残差"对照 | **本仓最大的缺口，也是最该补的**：本仓 238 个 bench 里，**没有一个有"合成正对照"**。建议做成通用夹具：`scripts/synthetic_positive_control.py`，对每个新机制生成一个"真值已知"的合成任务，先证明机制能被打捞出来，再去真实数据上评测 | 新建 + 接入 |

**并且要照搬论文的两个"诚实标注"**：(a) **"无显著差异 ≠ 等价"**；(b) **p 值是 nominal 的，并把"为什么 nominal"写进报告**（本仓若做 LOSO，同样会因折间共享训练集而不独立）。

### 7.2 (b) "学残差 + 物理/基线底座"这条范式，**在无 headroom 的方向上会主动变差** —— 本仓的隐含假设

**本仓现状（已核查）**：本仓有大量"基座 + 学习加性项"的变体，其 docstring 里普遍写着**正向假设**：

- `lnn/core/learned_beta_ps_ln_gres_cfc.py`（L10–L12）：`h_new = h_cfc + alpha * h_residual`，假设写为 "**H1 (positive)**: gated residual adds well-conditioned correction while preserving CfC stability"、"**H2 (negative)**: residual is redundant with CfC's tau_eff"。
- `lnn/core/dag_moe.py`（L281）：`h_new = h_base + h_lora`；`lnn/core/lora_moe.py`：低秩适配器**加性**叠加到基座输出。
- `lnn/core/cfc.py`（L237–L260）的 `PDNAPulseHead`：论文原话——"**a post-hoc augmentation of the full hidden-state tensor rather than a true continuous-time dynamic**"。

🔴 **本篇给出的、可证伪的批判**：这些变体全部建立在**"学出来的部分总能补上物理/基线缺的东西"**这一**未经检验**的前提上。本篇用**不需要训练**的 oracle 证明：**如果被修正的通道本身没有 headroom，那么学习到的残差只能添乱**；而且**更糟的是**，逐步回归训练出来的残差**没有理由保持**底座提供的阻尼/收缩性——它可以把闭环转移因子推过 1，让这一步**放大**误差。

**两条可直接落地的新 ablation axis（论文有、本仓没有）**：

| 轴 | 论文怎么做 | 本仓怎么落地 |
|---|---|---|
| **A1 · headroom oracle 轴** | 把基座的某通道预测**直接换成 ground truth**，测该通道天花板（不需要训练） | 对每个"加性修正"变体，先算一遍"把被修正的那个量换成真值能赢多少"。**若 oracle 收益 < 噪声量，则该变体从一开始就不该被期望为正** —— 这是一个**廉价的前置筛**（零训练成本），本仓可以把它做成 `scripts/probe_headroom_oracle.py` |
| **A2 · 闭环转移因子轴** | 测 Eq.(4) 的 $\partial v^{+}/\partial v$，看是否越过 1 | 对 CfC 系闭式变体，测"加性残差接上后一步更新的收缩因子"是否仍 $\in(0,1)$；若残差把某分支的有效 $\tau_{\text{eff}}$ 抵消甚至反号，则该变体在**稳定性**上已经输了，与精度无关。本仓 `bench_lyapunov_stable_cfc.py` / `bench_frozen_multibasin_lyapunov_cfc.py` / `bench_iss_stable_cfc.py` 已有稳定性工具，**加这个轴是零新增依赖** |

**一条与本仓直接相关的具体观察**：本篇的 Eq.(3) 是 CfC 的闭式精确解技巧，Eq.(4) 是它的转移因子展开 ⇒ **"给闭式 CfC 加一个学习加性项"这件事，在数学上就是"给收缩因子加一个可学习扰动"**。本篇实测：物理底座因子 0.45 → 加残差后 0.72（chronological shift 下 0.93），**中位 20.1% 的步超过 1**。这不证明本仓的 CfC 变体一定有问题（本仓的 `alpha` 是**标量门**、残差作用在**隐状态**而非**速度状态**上，结构并不相同），但它给出一条**可执行的检查**（A2 轴），且**检查成本远低于跑完整 bench**。

**同时必须避免的反向误用**：本篇**不能**被引为"残差学习/UDE/混合物理–ML 路线走不通"。论文自己给了三条未来方向（穿过滤波器训练、约束 $\partial g_\theta/\partial v\le 0$、把残差搬到有 headroom 的通道），**说明"学残差"这个范式本身并未被否定，被否定的是"在无 headroom 的通道上、用逐步回归训练、且不做闭环约束地学残差"这个具体组合**。

### 7.3 (c) 本仓 §0 需要的"诚实负结果"落地文化 —— 本篇是**方法论与协议**的负结果范式样本

**本仓 §0 已经把"诚实负结果常态化"列为方法论突破**（`docs/LNN_深度研读报告.md` §0："✅ **方法论突破**: 诚实负结果常态化 (r306 / r307 是 LNN 社区罕见的实证负结果态度)"），落地实体是 `analysis/negative_results/README.md` + `scripts/check_negative_results.py` 门禁（台账 §3 有 NR-01~NR-09，**九条已判定负结果**）。

**本篇给这条文化补上了一个新的、目前台账里没有的维度：负结果必须配一套"泄漏受控"的协议才有资格被登记。** 具体三条：

1. **台账 §1 的收录门槛可以加一条**："涉及**学习组件 + 闭环/递归系统**的负结果，必须附**分组留一**切分证据，并说明**每个被拟合组件见过哪些数据**（provenance）。"——本篇的 provenance 自动检查（L401–L403）是可直接照抄的实现。
2. **本篇提供了"负结果不是代码坏了"的配套证据模板**：**合成正对照**。本仓 NR-01/NR-02 的复现报告目前给的是"复现失败 + 失败机理"，**没有**"同一套代码在能成功时确实成功"的正向对照。这条应该升级成本仓负结果的**标准件**。
3. **本篇的自我否证姿态**（脚注 1 主动披露"未发表的早期版本报告过改善，且改进不复存在"，L96–L99）配得上本仓的"诚实约束"文化——但**必须注意引用纪律**：按台账 §2"**不得反向升级**"，本篇只能否证"**在 NCLT 速度残差 + EKF + LOSO 这个具体设定下，UDE 残差改善定位**"这**一条**主张，**不得**被引为"UDE 无用" / "混合物理–ML 路线失败" / "学残差无用"。

🔴 **本篇与本仓 `AGENTS.md` 的 NR-01~NR-09 约束表无任何冲突**：本篇不涉及 MDN-CfC、SDE-LNN、MT-LNN、LFM2.5、金融时序等任何被禁 claim。**本报告也不重复任何一条被禁 claim。**

### 7.4 Verdict

- **作为"泄漏受控的评估协议范式"（先固定主检验 + 分组留一 + 时间外推 + 合成正对照）→ TARGET-POSITIVE**：四件套**每一件都可直接移植**到本仓 238 个 bench（尤其多序列真实数据已有 5 条现成可做 LOSO），且本仓**目前完全没有**合成正对照这一环——这是本篇对本仓最大的**单点增量**。
- **作为"headroom oracle + 闭环转移因子"这两条先验检验 → TARGET-POSITIVE**：两条**都不需要训练**（或只需一次前向），可以在任何新变体上线**之前**跑，直接回答"这条修正有没有东西可赢"与"它有没有把底座的收缩性破坏掉"。本仓"基座 + 学习加性项"变体众多（`h_new = h_cfc + alpha * h_residual` 一类），这条检验的成本收益比极高。
- **作为"学残差 + 物理底座"会在无 headroom 方向上主动变差的证据 → TARGET-DEPENDENT-WITH-NUANCE**：证据**只在**"NCLT 机器人速度 + 平面 EKF + LOSO/chronological-shift"这一具体设定内成立；论文自己的 oracle 显示**同一系统上航向通道 headroom 是 +33.7%**，且作者把"把残差搬到航向"列为未来方向 ⇒ **该否证的是"在无 headroom 的通道上做残差学习"，不是"残差学习"**。
- **作为"UDE / 混合物理–ML 路线整体不可行"的结论 → TARGET-NEGATIVE-WITH-NUANCE**：**本篇不支持这条**。合成正对照显示同一套流水线在残差存在且有东西可赢时**能恢复它**（25/27，$p=1.0\times10^{-6}$）；OOD 门控也把损害压回物理底座附近（LOSO $p=0.077$，但**这不是等价**）。引用时**必须**同时给出协议范围、$p$ 值是 nominal、以及"门控后 chronological shift 的后 11 个 session 仍全败"。
- **作为"LNN / LTC / CfC" 的任何形式证据（无论正负）→ TARGET-NEGATIVE-WITH-NUANCE**：全文**零液态基线**（`LTC`/`CfC`/`liquid` 检索命中 0 次），**不得**与本仓任何 CfC bench 结果并列比较，也不得被引为 NR-06 的任何一侧证据。
- **作为"诚实负结果的写法范本" → TARGET-POSITIVE**（含脚注 1 的自我否证披露、$p$ 值 nominal 的标注、"无显著差异 ≠ 等价"的显式声明、以及对参考独立性的边界界定）。

---

## 8. 证据行号索引（供抽查）

> 全部行号指向 `papers/2612.18814/2612.18814.txt`（895 行 / 42164 字符）。格式：`L<起>-L<止>`。

**元数据与摘要**
- 标题：L1–L2 ｜ 作者与机构：L3–L17 ｜ 摘要全文：L18–L40 ｜ arXiv ID 与日期（v1, 11 Dec 2026, cs.RO）：L100 ｜ 致谢（Claude 参与代码/分析/写作）：L782–L786

**核心命题与贡献**
- "fitted offline to per-step targets but used online, in closed loop"：L18–L20 ｜ 残差学习的动机与"容易过度信任"：L42–L62 ｜ 本文定位（研究+失败分析是贡献，OOD gate 是 mitigation）：L63–L68
- 贡献 1（泄漏受控协议）：L69–L76 ｜ 贡献 2（主结果 + 正对照 p 值）：L77–L81 ｜ 贡献 3（失败分析）：L82–L88 ｜ 贡献 4（OOD gate）：L89–L95
- 脚注 1（早期未发表版本曾报告改善，改进不复存在）：L96–L99

**方法**
- 状态 / 输入 / 观测 / Joseph 形式 / $P_0$：L161–L174 ｜ Eq.(1)：L176–L181 ｜ Baseline：L183–L185
- Eq.(2)：L186–L192 ｜ Eq.(3)：L192–L197 ｜ Eq.(4) 与收缩性论断：L198–L206 ｜ 特征经 $v$ 入网 + autograd：L206–L210 ｜ 统一离散化：L210–L212
- Table I（12 特征定义；训练用 $v^\star$、滤波用滤波器估计）：L213–L230
- 网络（12→64→64→1, 5,057 参数）：L232–L236 ｜ Savitzky–Golay（51 样本 / 2 阶）：L237–L239 ｜ Eq.(5)：L240–L250 ｜ 训练/滤波输入不对称：L251–L253 ｜ ±3σ 裁剪：L254–L255 ｜ Adam 配置：L256–L258 ｜ 早停（约 15%，≥2 个，30 epoch）：L259–L264
- 数值回退：L266–L267 ｜ OOD 门控（11 特征、Ledoit–Wolf）：L270–L274 ｜ 检测器拟合来源：L319–L321 ｜ 阈值 24.7 = $\chi^2_{11}$ 99 百分位且事前固定：L322–L325 ｜ Fig.1 / Algorithm 1：L326、L301–L318

**数据与协议**
- NCLT 27 session / Segway / UMich / 2012-01~2013-04：L329–L335 ｜ 10 Hz 同步：L335–L337 ｜ RTK GPS / fix mode 3 / 多行合一：L337–L342 ｜ ground truth（跨全部 session 的 SLAM 解）+ 6 个文件最多 0.9 s 缺位姿：L343–L346
- LOSO（27 折 / 27 配对分数）：L348–L350 ｜ chronological shift（16 训 / 11 打分）：L351–L355 ｜ 早期 21-session 协议 → 扩展到 27：L355–L359 ｜ 雪标签仅 6/27：L359–L361
- 每折拟合什么（$R$ / $(q_v,\tau)$ 网格 / 网络 / 检测器）：L362–L379 ｜ provenance 自动检查 + seed 0 + 代码地址：L401–L406
- 四个被比较的模型：L407–L410
- 主指标与**唯一**主检验、四项事前固定、p 值 nominal、非独立性说明：L411–L426 ｜ residual gain 定义与次级结果：L426–L432 ｜ 发散计分规则：L433–L438
- 合成正对照设定（27×30 s，$\tau=0.5$ s，$g=-3|\omega|+(v_{enc}-v)$，1 Hz GPS，无残差对照）：L439–L447 ｜ 诊断清单：L448–L476

**结果**
- 主结果（27/27 全败，7.90 → 12.20 m，$p=1.5\times10^{-8}$，最小可能值）：L478–L482 ｜ Table II：L483–L491
- 中位 gain −47.6%、最差 −136.7%（2012-11-17）、非时间切分伪影：L549–L554 ｜ OOD gate vs UDE（27/27，中位 +32.2%）与 vs 底座（$p=0.077$、7.93 vs 7.90、中位 −0.2%、最差 −2.0%）、"无显著差异≠等价"：L554–L560
- 全部折同选 $(q_v,\tau)=(0.001,0.125\,s)$；底座 ≈ Baseline（中位 −0.1%，$p=0.50$，最差 −2.8%）：L561–L565
- Table III（headroom）：L566–L576
- chronological shift（11/11 全败，9.80 → 17.55 m，$p=9.8\times10^{-4}$，中位 −76.9%，最差 −153.6%）：L577–L580 ｜ gate 在 chrono 上中位 −1.6%、0/11 更好：L580–L583
- 门控关闭率（LOSO 中位 25.3%，范围 22.4–31.0%；chrono 26.5%；底座自身 8.0%/9.0%；UDE 自身 94.5%/94.3%，每 session ≥88.8%）：L584–L593
- 合成正对照结果（25/27，中位 +5.8%，$p=1.0\times10^{-6}$；无残差对照中位 −0.3%，$p=0.20$；同一离散化/特征/训练/协议）：L594–L601
- headroom 解读（速度 +3.8%，$p=2.2\times10^{-5}$；航向 +33.7%，26/27，$p=4.5\times10^{-8}$；120 s 断供下 +29.1%）：L602–L613
- 阻尼诊断（底座因子 0.45 → 0.72 / 0.93；98% 步阻尼变弱；中位 20.1%（最高 32.2%）步因子 >1；残差幅值 3.40 m/s²（均值 −2.15）vs 门控放行步 0.35；符号翻转 +1.18；Spearman −0.58 / −0.03）：L614–L667
- filter-speed 消融（26/27 更差；14 个 >$10^{16}$ m；带门控版本 1/27 发散）：L668–L675
- 相关分析（26 个 Spearman；LOSO $|\rho|\le0.31,p\ge0.12$；chrono $|\rho|\le0.26,p\ge0.44$；Bonferroni $p<1.9\times10^{-3}$ 下 0 通过；最小 p $2.6\times10^{-3}$/$5.1\times10^{-3}$；探索性 $\rho=+0.56/+0.54/+0.53/+0.77$）：L676–L701
- 底座对 $\tau$ 的敏感性（+0.2% @1 s，+1.4% @2 s，最脆弱 session +37.0%）：L702–L705

**讨论 / 局限 / 未来 / 结论**
- 两条成因的归纳（无 headroom 的通道 + 回归训练出削弱阻尼的残差）、chronological 上的漂移（−56.4% vs −76.9%）：L706–L712 ｜ 两条可迁移教训（先测 headroom；查闭环转移因子）：L729–L734
- 局限（平台绑定 / 需可微物理模型 / 训练-使用输入不一致 / 回归对闭环零惩罚 / 参考与输入不独立 / leak-free 的确切含义 / 航向 headroom 可能源于缺零偏状态 / 一数据集一平台一种子一 oracle）：L735–L762
- 未来工作（穿滤波器训练 / 约束 $\partial g_\theta/\partial v\le0$ 或去掉速度输入 / 把残差搬到偏航角速率 / 本协议下重训的 KalmanNet 对比 / 更多 session 与平台）：L763–L770
- 结论（"makes localization on NCLT worse on every session"；三条应做的检验）：L771–L781

**相关工作（家族定位）**
- UDE / Neural ODE / HNN / PINN 谱系：L101–L113 ｜ "learned components in filters" 与 "learned filters" 的区分、"not through the filter"：L114–L135 ｜ Brossard & Bonnabel 的时间留出切分（19/4/4）：L126–L128 ｜ KalmanNet 对比不可公平（22/27 训练文件、消费级 GPS、对比推迟）：L136–L156 ｜ KalmanNet NCLT 单 session：L139–L140 ｜ 分布偏移与"只在没见过的 session 上打分"：L150–L159
