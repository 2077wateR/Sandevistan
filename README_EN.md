# Sandevistan

Sandevistan is a Python GPU engine for quantitative research. Write NumPy-style factor expressions and use PyTorch and Triton to compute factors, sweep parameters, evaluate IC, and backtest portfolios. Ray distributes workloads across GPUs.

[📘 简体中文](README.md) · [🧭 Quick start](#quick-start) · [🧩 API](docs/api.md) · [📐 Architecture](docs/architecture.md#architecture-en) · [📊 Benchmarks](docs/benchmarks.md#benchmarks-en) · [🤖 AI skill](.agents/skills/sandevistan/SKILL.md)

## Requirements

Linux, a CUDA-capable NVIDIA GPU, and Python ≥ 3.10. Core dependencies are NumPy ≥ 1.24, PyTorch ≥ 2.11, and Triton ≥ 3.6. Install a CUDA build of PyTorch compatible with your driver. The dual RTX 3080 measurements below used PyTorch 2.11.0+cu128 and Triton 3.6.0.

## Installation

Run this from the project source directory or an extracted source distribution.

```bash
python -m pip install .
```

For CSV/Parquet input and Ray multi-GPU execution, install the corresponding extras.

```bash
python -m pip install ".[io,cluster]"
```

## Configuration

Tensor inputs use `[T, N]` layout, ordered by time and by asset. Factor inputs and forward returns must share both axes. The `load()` file interface accepts long-form CSV or Parquet, uses `code` as the default instrument column, and recognizes `trade_time`, `datetime`, `timestamp`, or `date` as the time column. Override these with `code_col` and `date_col`. Set `freq` to resample and `session="cn_a"` to use A-share trading sessions.

## Quick start

This example computes the cross-sectional rank of five-bar returns on one GPU using generated prices.

```python
import torch
import sandevistan as sdv

t = torch.arange(64, device="cuda", dtype=torch.float32)[:, None]
asset = torch.arange(1, 9, device="cuda", dtype=torch.float32)[None, :]
close = 100.0 + 0.1 * t + torch.sin(t / 4 + asset) + asset

factor = sdv.cs_rank(sdv.pct_change(close, 5))
print(sdv.compute(factor).shape)  # torch.Size([64, 8])
```

For market data, install the `io` extra. The code below expects long-form daily data with `date`, `code`, `close`, and `volume` columns. Prepare adjusted prices according to your research methodology.

```python
import sandevistan as sdv

data = sdv.load("daily.parquet", date_col="date", fields=("close", "volume"), freq="1d")
score = -sdv.cs_rank(sdv.pct_change(data.close, 5))
report = sdv.quick_backtest(score, data, mode="top_k", top_k=20, rebalance_every=5)
report.show()
```

## Python API

| Task | Entry points |
| --- | --- |
| Load, align, or resample market data | `load()`, `load_aligned_panels()`, `resample_ohlcv()`, `align_to_base()` |
| Build or inspect factors | `compute()`, `compute_to_host()`, `inspect_plan()`, plus `ALPHA101` and operators such as `macd()` and `cs_rank()` |
| Sweep parameters and evaluate IC | `param()`, `grid_search()`, `eval_factors()`, `cs_ic()`, `combine_factors()` |
| Distribute grids or factor evaluation | `cluster_grid_search()`, `cluster_eval_factors()` |
| Backtest portfolios | `quick_backtest()`, `backtest()`, `PortfolioConfig` |

The [public API reference](docs/api.md) lists package exports, result fields, and how to pass single-GPU parameter vectors or multi-GPU Cartesian axes.

## Architecture

![Market data and factor definitions feed the execution plan, which produces factor values, IC summaries, or portfolio backtests](docs/assets/architecture-overview-en.svg)

The [architecture atlas](docs/architecture.md#architecture-en) includes five diagrams covering the engine layers, dual-GPU deployment, grid-search flow, and core module dependencies.

## Dual RTX 3080 benchmarks

On 2026-12-09, the [v1.9 preview source](https://github.com/2077wateR/Sandevistan/tree/1b90101b6357afa04da173f46db67461d40d889d) (snapshot `d4acba8d…`) passed **788 regression tests** and **12/12 full-size T2–T5 cases** on **2 × RTX 3080 with 10 GiB each**. Times are end to end. Peak physical VRAM is listed for GPU 0 / GPU 1.

| Dual-GPU workload | Combinations | Single GPU | Dual GPU guided | Dual GPU peak VRAM |
| --- | ---: | ---: | ---: | ---: |
| T2.S15a · Five-minute market-wide MACD | 512 | 63.70 s | **41.13 s** | 5,012 / 4,715 MiB |
| T3.S16 · Large-grid online Pearson IC | 100,000 | 248.74 s | **137.59 s** | 1,014 / 717 MiB |

T1 ran on each card with an empty cache. Kernel selection took **0.323 / 0.433 ms** with **zero calibration calls**. The full cold workloads took **8.34 / 8.70 s**, including first-time Triton compilation.

The [full benchmark notes](docs/benchmarks.md#benchmarks-en) cover T3.S15a, static and guided scheduling, how memory and exact IC equality were measured, and earlier GPU results.

## AI skill

The [Sandevistan Agent Skill](.agents/skills/sandevistan/SKILL.md) documents how to build factors, run a parameter grid, and move a workload to multiple GPUs with the current API. Invoke `$sandevistan` in Codex with this repository open. To use it in other projects, copy the skill directory to `~/.agents/skills/`.

Report issues with your environment, the input shape, and a minimal reproduction through [GitHub Issues](https://github.com/2077wateR/Sandevistan/issues).
