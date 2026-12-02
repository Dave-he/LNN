---
title: LNN 每日研究追踪 - 2026-12-02
date: 2026-12-02
tags: [LNN, daily, automation, arxiv, github, huggingface]
---

# LNN 每日研究追踪 - 2026-12-02

> 自动生成：聚合 arXiv、GitHub 与 Hugging Face 的 LNN / LTC / CfC / NCP / LFM 相关更新，供人工筛选后进入深度研读。

## 摘要
- arXiv 候选论文：0 篇 ⚠️（**本次抓取失败**，空结果**不代表领域没有新条目**）
- GitHub 候选仓库：47 个
- Hugging Face 候选模型：9 个
- 已下载 PDF：0 个
- 下表每类仅渲染前 12 条；全量候选池见 `papers/daily/2026-12-02_lnn_research.json`，研读选择器以该 JSON 为准。

## 数据源状态
- ⚠️ 以下是**抓取失败**记录。对应来源的候选池本次**不完整**，其空结果或偏少的计数**不得读作「领域没有新条目」**（AGENTS.md 约束 #7）。
- `arXiv group '主线-LNN' failed: HTTPError: HTTP Error 403: Forbidden`
- `arXiv group '主线-LTC' failed: HTTPError: HTTP Error 403: Forbidden`
- `arXiv group '主线-CfC' failed: HTTPError: HTTP Error 403: Forbidden`
- `arXiv group '主线-NCP' failed: HTTPError: HTTP Error 403: Forbidden`
- `arXiv group '主线-state-space' failed: HTTPError: HTTP Error 403: Forbidden`
- `arXiv group '基础模型' failed: HTTPError: HTTP Error 403: Forbidden`
- `arXiv group '相关方法' failed: HTTPError: HTTP Error 403: Forbidden`
- `arXiv group '应用场景' failed: HTTPError: HTTP Error 403: Forbidden`
- `arXiv /api/query failed: all arXiv term groups failed`
- `arXiv RSS fallback returned 0 papers (likely weekend or empty category)`
- 若当天已有历史结果，脚本会保留上一轮成功获取的数据，避免 transient API 错误清空候选池。

## arXiv 候选论文
- ⚠️ **本次 arXiv 抓取失败**（见「数据源状态」），空结果**不代表领域没有新论文**。

## GitHub 候选仓库
| 更新 | 仓库 | Star | Fork | 语言 | 说明 |
|---|---|---:|---:|---|---|
| 2026-11-20 | [Ipsedo/LiquidNetworks](https://github.com/Ipsedo/LiquidNetworks) | 30 | 6 | Python | Liquid Time-constant Networks implementation with PyTorch |
| 2026-11-16 | [paragontasx/ferro](https://github.com/paragontasx/ferro) | 10 | 0 | C++ | Native OpenCL inference engine for Intel N100-class SoCs: EmbeddingGemma-2, LiquidAI d1-omni and LFM2.5 chat in one C++ binary, on the iGPU. Measured ~2x llama… |
| 2026-11-30 | [benmaster82/Pith_OS](https://github.com/benmaster82/Pith_OS) | 9 | 0 | Assembly | Pithos CORE: LiquidAI LFM3-1.7B and LFM2.5-350M inference in x86-64 NASM assembly, on Linux and as a standalone OS that boots from BIOS or UEFI into a Unicode… |
| 2026-11-07 | [daivarsi/TyphoonLLM](https://github.com/daivarsi/TyphoonLLM) | 9 | 1 | C++ | Fully local LLM inference on PlayStation Vita using LiquidAI LFM2.5-230M. |
| 2026-10-21 | [RESMP-DEV/lfm25-embedding-trainer](https://github.com/RESMP-DEV/lfm25-embedding-trainer) | 7 | 1 | Python | Fine-tune LiquidAI LFM2.5 Embedding models for dense retrieval using your own data |
| 2026-10-21 | [blacklike02/Liquid-Network-Model](https://github.com/blacklike02/Liquid-Network-Model) | 4 | 0 | Python | Liquid Neural Network language model with LTC and CfC dynamics |
| 2025-11-04 | [siddharthk27/Neural-Circuit-Policies](https://github.com/siddharthk27/Neural-Circuit-Policies) | 4 | 0 | Jupyter Notebook | This contains my experiments with Liquid Time Constant Networks (LTCs) and Closed Form Continuous Network (CFCs) architectures. |
| 2026-10-21 | [julschmidtJJL/lnn-vs-classical-forecasting](https://github.com/julschmidtJJL/lnn-vs-classical-forecasting) | 2 | 0 | Python | Bachelor's thesis: do liquid neural networks beat classical models on daily financial returns? No: 0 of 120 corrected comparisons. 11 LTC/CfC variants vs 8 bas… |
| 2026-07-31 | [middesurya/daily-webapp-2026-05-04-liquidlab](https://github.com/middesurya/daily-webapp-2026-05-04-liquidlab) | 2 | 0 | HTML | LiquidLab — Interactive Liquid Neural Networks & Continuous-Time Models Laboratory. 6 modules: LTC dynamics, Neural ODE, C. elegans connectome, CfC networks, a… |
| 2026-12-01 | [zadescoxp/liquidation-neural-network](https://github.com/zadescoxp/liquidation-neural-network) | 1 | 0 |  | Building a neural network that is trained to find liquidation cascade in a given period of time |
| 2026-11-15 | [uipo9243-svg/Fly-CfC](https://github.com/uipo9243-svg/Fly-CfC) | 1 | 0 | Python | Whole-brain Drosophila connectome-constrained Closed-Form Continuous-Time (CfC) neural network for ultra-low-latency autonomous flight |
| 2026-11-11 | [jhacksman/Surprise-Minimization-Liquid-Neural-Network](https://github.com/jhacksman/Surprise-Minimization-Liquid-Neural-Network) | 1 | 0 |  | Implementation of a real-time learning AI model combining Liquid Time Constant Neural Networks with surprise minimization-based learning rules |
- 同名 fork 已折叠 1 条（见 `papers/daily/2026-12-02_lnn_research.json` 的 `fork_variants` / `fork_of` 字段）

## Hugging Face 候选模型
| 更新 | 模型 | 下载 | Likes | 任务 |
|---|---|---:|---:|---|
| 2026-12-02 | [litert-community/LFM2.5-VL-3B](https://huggingface.co/litert-community/LFM2.5-VL-3B) | 1680 | 3 | image-text-to-text |
| 2026-12-02 | [litert-community/LFM2.5-VL-450M](https://huggingface.co/litert-community/LFM2.5-VL-450M) | 1382 | 4 | image-text-to-text |
| 2026-12-02 | [litert-community/LFM2.5-VL-1.6B](https://huggingface.co/litert-community/LFM2.5-VL-1.6B) | 1343 | 5 | image-text-to-text |
| 2026-12-02 | [NoxNotreve/LFM2.5-2.6B](https://huggingface.co/NoxNotreve/LFM2.5-2.6B) | 0 | 0 | text-generation |
| 2026-12-02 | [NoxNotreve/LFM2.5-VL-1.6B](https://huggingface.co/NoxNotreve/LFM2.5-VL-1.6B) | 0 | 0 | image-text-to-text |
| 2026-12-02 | [NoxNotreve/LFM2.5-VL-3B](https://huggingface.co/NoxNotreve/LFM2.5-VL-3B) | 0 | 0 | image-text-to-text |
| 2026-12-02 | [rifkiadiyat/receipt-extractor-lfm2.5-350m-litert](https://huggingface.co/rifkiadiyat/receipt-extractor-lfm2.5-350m-litert) | 0 | 0 | text-generation |
| 2026-11-29 | [nerdywhiskers/LiquidAI_LFM2.5-2.6B__project-dream-finetune-v04](https://huggingface.co/nerdywhiskers/LiquidAI_LFM2.5-2.6B__project-dream-finetune-v04) | 144 | 0 |  |
| 2026-05-06 | [P2SAMAPA/P2-ETF-LIQUID-NEURAL-ODE](https://huggingface.co/P2SAMAPA/P2-ETF-LIQUID-NEURAL-ODE) | 0 | 0 |  |

## 建议动作
- 对标题和摘要同时命中 LNN/LTC/CfC/NCP 的论文，优先用 `skills/paper-analyzer` 生成独立研读报告。
- 对最近更新且 Star 较高的仓库，优先记录复现成本、依赖栈和 Jetson 部署可行性。
- 对 LFM2/LFM2.5 相关模型，优先筛选 350M、450M、1.2B 等边缘友好规格，进入 Jetson 量化/推理验证队列。

## 数据源
- arXiv API: https://export.arxiv.org/api/query
- GitHub Search API: https://docs.github.com/rest/search/search
- Hugging Face Models API: https://huggingface.co/docs/hub/api
