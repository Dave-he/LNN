---
title: LNN 每日研究追踪 - 2027-01-02
date: 2027-01-02
tags: [LNN, daily, automation, arxiv, github, huggingface]
---

# LNN 每日研究追踪 - 2027-01-02

> 自动生成：聚合 arXiv、GitHub 与 Hugging Face 的 LNN / LTC / CfC / NCP / LFM 相关更新，供人工筛选后进入深度研读。

## 摘要
- arXiv 候选论文：108 篇
- GitHub 候选仓库：44 个
- Hugging Face 候选模型：18 个
- 已下载 PDF：0 个
- 下表每类仅渲染前 12 条；全量候选池见 `papers/daily/2027-01-02_lnn_research.json`，研读选择器以该 JSON 为准。

## arXiv 候选论文
| 日期 | 论文 | 作者 | 摘要 |
|---|---|---|---|
| 2026-12-17 | [A Liquid Neural Network That Learns Expectation and Surprise for Fetal Heart Rate Deceleration Detection and Intrapartum Acidemia Prediction](https://arxiv.org/abs/2612.29750v1) | Negar Bakhtiari Nia, Mostafa Khosh Chehreh, Ehsan Pouryousefzadeh | Cardiotocography (CTG) is read by eye against guideline rules and raises many false alarms. Most learning models classify the trace and return a score. We present CLiC-Net, a closed-form continuous-time (liquid) neural network that forecasts the fetal heart rate (FHR) of each 20… |
| 2026-12-17 | [How Much Can Small Language Models Learn on the Job? Measuring the Learning Potential of Notes, Retrieval and LoRA for Tool Use](https://arxiv.org/abs/2612.28037v1) | Sirisilp Kongsilp | Small on-device language models meet unfamiliar tools and often cannot send data away for retraining, so they would have to learn on the job. Such learning has mostly been studied in large models, one method at a time. We build an evaluation protocol and measure the learning pot… |
| 2026-12-15 | [Connectivity-Aware Synthesis for Low-Depth Generation of All Two-Body Parities](https://arxiv.org/abs/2612.25005v1) | Chengzhuo Xu, Zhihao Liu, Zhigang Li | Generating all two-body parities among $n$ data qubits is a fundamental problem in parity network synthesis, with circuit depth constrained by the underlying hardware connectivity. On a linear nearest-neighbor (LNN) architecture, alternating SWAP matchings give a depth bound of… |
| 2026-12-11 | [Sphota-240M Technical Report: Meaning-First Language Modelling at Sub-Billion Scale](https://arxiv.org/abs/2612.19228v2) | Durga Sankari S., Parshva Runwal, Hryadyansh Saraswat 等 | We present Sphota-240M, a 240-million-parameter language model built on the premise that meaning should be maintained as an explicit, evolving computational state rather than left as a by-product of the token sequence that expresses it. The model is pretrained and mid-trained on… |
| 2026-12-11 | [No More Engine Support Required: Turning Any PyTorch Model into Fast LLM Inference](https://arxiv.org/abs/2612.18018v1) | Ting Sun, Yixuan Qiu, Yanru Li 等 | Efficient inference is essential to both developing and deploying large language models (LLMs). However, existing inference engines rely on model-specific implementations that struggle to keep pace with rapidly evolving model architectures, leaving many models without efficient… |
| 2026-12-01 | [Liquid Reinforcement Learning-Based Beamtracking in RIS-empowered Wireless Networks](https://arxiv.org/abs/2612.01265v1) | Vasileios Kouvakis, Stylianos E. Trevlakis, Athanasios Chrysologou 等 | The temporal, non-stationary nature of mobile wireless channels, constrained by energy and latency requirements RIS controllers, constitute a paradigm shift from conventional artificial neural networks towards brain-inspired models that natively process time-varying signals. In… |
| 2026-11-30 | [LFM3 Technical Report](https://arxiv.org/abs/2612.00514v1) | Mayank Agarwal, Rouzbeh Amin Tafreshi, Alexander Amini 等 | We present LFM3, the third generation of Liquid Foundation Models: a family of natively multimodal models designed to run on phones, laptops, robots, and other edge devices. The first release contains six 2B-class models built on a single pre-trained backbone: models for local a… |
| 2026-11-29 | [LiquidMPPI: Liquid Neural Networks for Model-Based Control of Aerial Robots](https://arxiv.org/abs/2611.40124v1) | Amaras Nazarians, Aren Karapetyan, Astghik Hakobyan | Sampling-based quadrotor control requires repeated dynamics predictions, motivating compact models that balance predictive accuracy, computational efficiency, and tracking performance. We present LiquidMPPI, which embeds liquid neural dynamics within model predictive path integr… |
| 2026-11-25 | [You Only Look Multiple Times: YoloMT, a Real-Time Streaming Model on a T4](https://arxiv.org/abs/2611.34601v1) | Nessim Ben Abbes, Duc Han Le, Sabri Mtibaa 等 | We introduce a new model for real-time streaming captioning on a single GPU. YoloMT is a 449.8M-parameter streaming captioner that provides Pareto-frontier performance among generative vision models in its class. Distilled from a 27B teacher by SFT and GRPO, it leads every model… |
| 2026-11-25 | [DiCALM: Converting Autoregressive Convolution-Attention Language Models into Discrete Diffusion Language Models](https://arxiv.org/abs/2611.33919v1) | Phong Le, Ngoc-Quan Pham, Dat Quoc Nguyen | Existing methods for adapting autoregressive (AR) language models to diffusion generation focus mainly on full-attention architectures. More efficient hybrid architectures remain underexplored. We introduce DiCALM, a recipe for converting the hybrid convolution-attention models… |
| 2026-11-20 | [Decision models for UAVBench and the viability of edge deployment](https://arxiv.org/abs/2611.28331v1) | Matthew Michelson, Goran Muric, Adrien Bibal 等 | Small language models are often proposed for reasoning onboard a drone. However, a good benchmark score does not tell us whether a model will actually run, and run usefully, on an edge computer. In this paper we study three related questions using the UAV decision benchmark, UAV… |
| 2026-11-17 | [Weight Space Programming for Vision Language Model Repair](https://arxiv.org/abs/2611.23615v2) | Avinash Goutham Aluguvelly | In weight-space programming, a language model edits a network's weights directly, without gradients. We ask what a successful repair of this kind relies on. We plant faults in the weights of two vision-language models, SmolVLM-256M and LFM2-VL-450M, and check each edit made by a… |

## GitHub 候选仓库
| 更新 | 仓库 | Star | Fork | 语言 | 说明 |
|---|---|---:|---:|---|---|
| 2026-12-17 | [Ipsedo/LiquidNetworks](https://github.com/Ipsedo/LiquidNetworks) | 30 | 6 | Python | Liquid Time-constant Networks implementation with PyTorch |
| 2026-04-16 | [michaelkhany/liquid_time_constant_networks](https://github.com/michaelkhany/liquid_time_constant_networks) | 8 | 2 | Jupyter Notebook | Code Repository for Liquid Time-Constant Networks (LTCs) |
| 2026-12-29 | [AwareLiquid/O1](https://github.com/AwareLiquid/O1) | 4 | 2 | Python | MT-LNN — clean prototype of a brain-inspired liquid neural network (constant-memory recurrent state, O(1) generation cache). Early baseline; active development… |
| 2026-10-21 | [blacklike02/Liquid-Network-Model](https://github.com/blacklike02/Liquid-Network-Model) | 4 | 0 | Python | Liquid Neural Network language model with LTC and CfC dynamics |
| 2025-11-04 | [siddharthk27/Neural-Circuit-Policies](https://github.com/siddharthk27/Neural-Circuit-Policies) | 4 | 0 | Jupyter Notebook | This contains my experiments with Liquid Time Constant Networks (LTCs) and Closed Form Continuous Network (CFCs) architectures. |
| 2026-10-21 | [julschmidtJJL/lnn-vs-classical-forecasting](https://github.com/julschmidtJJL/lnn-vs-classical-forecasting) | 2 | 0 | Python | Bachelor's thesis: do liquid neural networks beat classical models on daily financial returns? No: 0 of 120 corrected comparisons. 11 LTC/CfC variants vs 8 bas… |
| 2026-07-31 | [middesurya/daily-webapp-2026-05-04-liquidlab](https://github.com/middesurya/daily-webapp-2026-05-04-liquidlab) | 2 | 0 | HTML | LiquidLab — Interactive Liquid Neural Networks & Continuous-Time Models Laboratory. 6 modules: LTC dynamics, Neural ODE, C. elegans connectome, CfC networks, a… |
| 2026-12-29 | [VIKNESHRAJD/SSL-Mamba-LNN](https://github.com/VIKNESHRAJD/SSL-Mamba-LNN) | 1 | 0 | Jupyter Notebook | Self-supervised multi-scale insider threat forecasting using Mamba-2, Liquid Neural Networks and Deep Survival Analysis. |
| 2026-12-21 | [jayshah5696/finetuning-labs](https://github.com/jayshah5696/finetuning-labs) | 1 | 0 | Python | LoRA fine-tuning of LiquidAI LFM2.5 models as an English text rewriter, with reviewed synthetic data and LLM-judge evaluations |
| 2026-11-15 | [uipo9243-svg/Fly-CfC](https://github.com/uipo9243-svg/Fly-CfC) | 1 | 0 | Python | Whole-brain Drosophila connectome-constrained Closed-Form Continuous-Time (CfC) neural network for ultra-low-latency autonomous flight |
| 2026-11-11 | [jhacksman/Surprise-Minimization-Liquid-Neural-Network](https://github.com/jhacksman/Surprise-Minimization-Liquid-Neural-Network) | 1 | 0 |  | Implementation of a real-time learning AI model combining Liquid Time Constant Neural Networks with surprise minimization-based learning rules |
| 2026-11-07 | [kds1123001/liquid-time-constant](https://github.com/kds1123001/liquid-time-constant) | 1 | 0 |  | Mojo-native Liquid Time-Constant neural network for edge robotics. Hand-built SIMD RK4 adaptive ODE solver, cache-tiled Struct-of-Arrays state, and lock-free p… |

## Hugging Face 候选模型
| 更新 | 模型 | 下载 | Likes | 任务 |
|---|---|---:|---:|---|
| 2027-01-01 | [Gavin-chen/LFM2.5-230M-Q3_8-Q2_8-GGUF](https://huggingface.co/Gavin-chen/LFM2.5-230M-Q3_8-Q2_8-GGUF) | 1144 | 0 |  |
| 2027-01-01 | [prabanta-dev/LFM2.5-24B-A2B-JNS](https://huggingface.co/prabanta-dev/LFM2.5-24B-A2B-JNS) | 0 | 0 | text-generation |
| 2027-01-01 | [prabanta-dev/LFM2.5-2.6B-JNS](https://huggingface.co/prabanta-dev/LFM2.5-2.6B-JNS) | 0 | 0 | text-generation |
| 2027-01-01 | [mrwhoisthis/LFM2.5-350M-Tiny-Image-Exp-6bit](https://huggingface.co/mrwhoisthis/LFM2.5-350M-Tiny-Image-Exp-6bit) | 0 | 0 | text-to-image |
| 2027-01-01 | [jakitliang/Echo-LFM2.5-1.2B-Thinking-NPU](https://huggingface.co/jakitliang/Echo-LFM2.5-1.2B-Thinking-NPU) | 0 | 0 | text-generation |
| 2027-01-01 | [jakitliang/Echo-LFM2.5-2.6B-NPU](https://huggingface.co/jakitliang/Echo-LFM2.5-2.6B-NPU) | 0 | 0 | text-generation |
| 2027-01-01 | [sdsdsddds/Idiomizer-LFM2.5-2.6B-Intent](https://huggingface.co/sdsdsddds/Idiomizer-LFM2.5-2.6B-Intent) | 0 | 0 | text-generation |
| 2027-01-01 | [aofusa/jp-tiny-chat-c2-lfm25-230m-jis1-c2](https://huggingface.co/aofusa/jp-tiny-chat-c2-lfm25-230m-jis1-c2) | 0 | 0 |  |
| 2027-01-01 | [Peymandc/LFM2.5-VL-1.6B-Uncensored-Heretic-Peymandc-GGUF](https://huggingface.co/Peymandc/LFM2.5-VL-1.6B-Uncensored-Heretic-Peymandc-GGUF) | 0 | 1 | image-text-to-text |
| 2026-12-31 | [LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) | 214231 | 1592 | text-generation |
| 2026-12-31 | [LiquidAI/LFM3-VL-2B](https://huggingface.co/LiquidAI/LFM3-VL-2B) | 62681 | 329 | image-text-to-text |
| 2026-12-31 | [LiquidAI/LFM3-1.7B-Base](https://huggingface.co/LiquidAI/LFM3-1.7B-Base) | 9789 | 188 | text-generation |

## 建议动作
- 对标题和摘要同时命中 LNN/LTC/CfC/NCP 的论文，优先用 `skills/paper-analyzer` 生成独立研读报告。
- 对最近更新且 Star 较高的仓库，优先记录复现成本、依赖栈和 Jetson 部署可行性。
- 对 LFM2/LFM2.5 相关模型，优先筛选 350M、450M、1.2B 等边缘友好规格，进入 Jetson 量化/推理验证队列。

## 数据源
- arXiv API: https://export.arxiv.org/api/query
- GitHub Search API: https://docs.github.com/rest/search/search
- Hugging Face Models API: https://huggingface.co/docs/hub/api
