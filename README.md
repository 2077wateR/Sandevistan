# Sandevistan

Sandevistan 是面向量化研究的 Python GPU 引擎。用类似 NumPy 的表达式描述因子，由 PyTorch 和 Triton 执行因子计算、参数搜索、IC 评估和组合回测。多卡任务可通过 Ray 分发。

[📘 English](README_EN.md) · [🧭 快速上手](#quick-start) · [🧩 API](docs/api.md) · [📐 架构](docs/architecture.md) · [📊 实测](docs/benchmarks.md) · [🤖 AI 技能](.agents/skills/sandevistan/SKILL.md)

## 环境要求

Linux、支持 CUDA 的 NVIDIA GPU、Python ≥ 3.10。核心依赖为 NumPy ≥ 1.24、PyTorch ≥ 2.11 和 Triton ≥ 3.6。请为本机驱动安装兼容的 CUDA 版 PyTorch。下文的双 RTX 3080 实测使用 PyTorch 2.11.0+cu128 和 Triton 3.6.0。

## 安装

在本项目的源码目录中执行。也可以先解压源码分发包，再进入解压后的目录。

```bash
python -m pip install .
```

需要读取 CSV/Parquet 和使用 Ray 多卡执行时，安装对应的可选依赖。

```bash
python -m pip install ".[io,cluster]"
```

## 配置

张量入口接收按时间、资产排列的 `[T, N]` 矩阵。评估时，因子输入和前瞻收益要使用相同的时间及资产顺序。文件入口 `load()` 接收长表 CSV 或 Parquet，默认识别 `code` 列和 `trade_time`、`datetime`、`timestamp` 或 `date` 时间列，也可用 `code_col`、`date_col` 指定。需要降频时传 `freq`，使用 A 股交易时段时传 `session="cn_a"`。

<a id="quick-start"></a>
## 快速上手

无需行情文件。以下代码在一张 GPU 上计算 5 根 Bar 收益的截面排名。

```python
import torch
import sandevistan as sdv

t = torch.arange(64, device="cuda", dtype=torch.float32)[:, None]
asset = torch.arange(1, 9, device="cuda", dtype=torch.float32)[None, :]
close = 100.0 + 0.1 * t + torch.sin(t / 4 + asset) + asset

factor = sdv.cs_rank(sdv.pct_change(close, 5))
print(sdv.compute(factor).shape)  # torch.Size([64, 8])
```

使用自己的行情时，先安装 `io`。以下以含 `date`、`code`、`close` 和 `volume` 列的日线长表为例，提前准备与你的研究口径一致的复权价格。

```python
import sandevistan as sdv

data = sdv.load("daily.parquet", date_col="date", fields=("close", "volume"), freq="1d")
score = -sdv.cs_rank(sdv.pct_change(data.close, 5))
report = sdv.quick_backtest(score, data, mode="top_k", top_k=20, rebalance_every=5)
report.show()
```

## 函数接口

| 任务 | 从这里开始 |
| --- | --- |
| 读行情、对齐或降频 | `load()`、`load_aligned_panels()`、`resample_ohlcv()`、`align_to_base()` |
| 写因子、查看中间结果 | `compute()`、`compute_to_host()`、`inspect_plan()`，以及 `ALPHA101` 和 `macd()`、`cs_rank()` 等算子 |
| 参数搜索和 IC 评估 | `param()`、`grid_search()`、`eval_factors()`、`cs_ic()`、`combine_factors()` |
| 多卡搜索或批量评估 | `cluster_grid_search()`、`cluster_eval_factors()` |
| 组合回测 | `quick_backtest()`、`backtest()`、`PortfolioConfig` |

[完整公开 API](docs/api.md)列出了包级导出、主要返回值，以及单卡参数向量与多卡笛卡尔参数轴的用法。

## 系统架构

![行情和因子表达式进入执行计划，GPU 计算产出因子值、IC 摘要或组合回测](docs/assets/architecture-overview.svg)

[查看五张架构图](docs/architecture.md)，包括分层、双卡部署、网格搜索流程和核心模块依赖。

## 双 RTX 3080 实测

2026-12-09 的 [v1.9 预览源码](https://github.com/2077wateR/Sandevistan/tree/1b90101b6357afa04da173f46db67461d40d889d)（快照 `d4acba8d…`） 在 **2 × RTX 3080（每卡 10 GiB）** 上通过 **788 项回归**及 **T2–T5 全尺寸 12/12 场景**。表中为实测端到端时间，显存列为 GPU 0 / GPU 1 的物理显存峰值。

| 双卡负载 | 组合 | 单卡 | 双卡 guided | 双卡显存峰值 |
| --- | ---: | ---: | ---: | ---: |
| T2.S15a · 5 分钟全市场 MACD | 512 | 63.70 s | **41.13 s** | 5,012 / 4,715 MiB |
| T3.S16 · 大网格在线 Pearson IC | 100,000 | 248.74 s | **137.59 s** | 1,014 / 717 MiB |

T1 在两张卡上分别以空缓存运行。内核选择耗时 **0.323 / 0.433 ms**，微校准调用均为 **0 次**。包含 Triton 首次编译的冷工作负载耗时 **8.34 / 8.70 s**。

[完整实测记录](docs/benchmarks.md)含 T3.S15a、static / guided 对照、显存与精确 IC 校验口径，以及历史 GPU 结果。

## AI 技能

[读取 `sandevistan` Agent Skill](.agents/skills/sandevistan/SKILL.md)。在打开本项目的 Codex 会话中使用 `$sandevistan`，让 AI 按当前版本的 API 写因子、做参数网格或迁移到多卡。若要在其他项目中使用，可将技能目录复制到 `~/.agents/skills/`。

遇到问题可通过 [GitHub Issues](https://github.com/2077wateR/Sandevistan/issues) 附上环境版本、输入形状和最小复现。
