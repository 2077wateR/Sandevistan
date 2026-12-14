<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/hero-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./assets/hero-light.svg">
  <img alt="SANDEVISTAN — Lazy GPU Factor Graph Compiler & Backtest Engine" src="./assets/hero-light.svg" width="100%">
</picture>

<br />

**English** &nbsp;·&nbsp; [简体中文](./README_ZH.md)

<br />

[![Python](https://img.shields.io/badge/Python-%E2%89%A53.10-FCEE0A?style=flat-square&labelColor=05050A&logo=python&logoColor=FCEE0A)](#install)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8%20to%202.15-FF003C?style=flat-square&labelColor=05050A&logo=pytorch&logoColor=FF003C)](#install)
[![Triton](https://img.shields.io/badge/Triton-3.4%20to%203.9-00F0FF?style=flat-square&labelColor=05050A&logo=nvidia&logoColor=00F0FF)](#install)
[![Factor Zoo](https://img.shields.io/badge/Factor%20Zoo-435%2F435%20PASS-FCEE0A?style=flat-square&labelColor=05050A)](#benchmarks)
[![Multi-GPU](https://img.shields.io/badge/2%C3%97%20A100-7.93B%20CELLS%2FS-00F0FF?style=flat-square&labelColor=05050A)](#a100-benchmarks)
[![License](https://img.shields.io/badge/LICENSE-MIT-FF003C?style=flat-square&labelColor=05050A)](./LICENSE)

<br />

**Chrome up your quant research** — before everyone else's CPU fan spins up, shred hundreds of alpha factors and 100,000 parameter combos on single- or multi-GPU Triton kernels.

<br />

**[Trailer](#trailer)** &nbsp;·&nbsp; **[Studio](#studio)** &nbsp;·&nbsp; **[Install](#install)** &nbsp;·&nbsp; **[Quick start](#quickstart)** &nbsp;·&nbsp; **[API](#api-reference)** &nbsp;·&nbsp; **[Features](#why)** &nbsp;·&nbsp; **[Architecture](#architecture)** &nbsp;·&nbsp; **[Benchmarks](#benchmarks)** &nbsp;·&nbsp; **[Feedback](#community)**

</div>

<a id="trailer"></a>

https://github.com/user-attachments/assets/db204672-33ae-4ddd-afaf-be81d5ebc6ab

<div align="center">

**48-second trailer** · Unmute for sound · [Download MP4 (1080p60, 46 MB)](https://github.com/2077wateR/Sandevistan/raw/refs/heads/media/Sandevistan.mp4) · [Silent preview and benchmark notes](https://github.com/2077wateR/Sandevistan/blob/media/README.md)

</div>

<a id="studio"></a>
## Sandevistan Studio

Write a factor, choose a GPU and compare backtests in your local browser. Studio supports English, Simplified Chinese, Japanese and Korean. The walkthrough below uses the Chinese interface and the built-in simulated market of 160 assets.

To try the latest [AI assistant](./studio/README.md#ai-助手), run Studio from `main` and enter `/skills`. Enter `/backtest` to preview the settings for your current strategy before you run it. For [RD-Agent research](./studio/README.md#聊天里的-rd-agent-工具), configure a model API and review the proposed dates, budget and GPUs. Once you confirm, Studio tests candidate factors and evaluates the shortlist on a separate holdout period.

[Run from source](#install) · [Studio guide (中文)](./studio/README.md) · [Windows and Linux preview installers](https://github.com/2077wateR/Sandevistan/releases/tag/v1.7.0-preview.1) · [Multi-GPU setup](./studio/README.md#本机和远程显卡一起回测)

### Run a parameter grid

Choose the price–volume reversal template (量价反转策略) and keep its 12 parameter sets. Open **设置时段**, set the range to 2024-01-02 through 2025-12-31 and select **按年添加 → 应用区间**. Click **运行回测** to test the full period and each year separately, for **36 backtests**.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/workbench-mobile-dark.png">
  <source media="(max-width: 600px) and (prefers-color-scheme: light)" srcset="./assets/studio/workbench-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/workbench-dark.png">
  <img src="./assets/studio/workbench-light.png" alt="Studio factor editor, 12 parameter sets and the 2024 strategy return plotted against the equal-weight benchmark" width="100%">
</picture>

### Explore the heatmap

Under **参数热图**, select 2024 and fix `weight = 0.4` to compare Sharpe ratios across `window` and `period`. Click `#02` in the top-left cell to see its return curve above.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/heatmap-mobile-dark.png">
  <source media="(max-width: 600px) and (prefers-color-scheme: light)" srcset="./assets/studio/heatmap-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/heatmap-dark.png">
  <img src="./assets/studio/heatmap-light.png" alt="Sharpe ratios for 2024 with set #02 selected, a 3-day reversal window, a 10-day volume average and a weight of 0.4" width="100%">
</picture>

### Compare periods

Open **时段对比** and keep `#02` selected. In this simulation the same parameters returned **+6.69%** in 2024 and **−13.55%** in 2025. Each period starts with fresh positions. Click **导出 CSV** to export all 36 rows.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/periods-mobile-dark.png">
  <source media="(max-width: 600px) and (prefers-color-scheme: light)" srcset="./assets/studio/periods-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/periods-dark.png">
  <img src="./assets/studio/periods-light.png" alt="Full-period and annual returns, Sharpe ratios, maximum drawdowns and win rates for parameter set #02" width="100%">
</picture>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/divider-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./assets/divider-light.svg">
    <img alt="" src="./assets/divider-light.svg" width="100%">
  </picture>
</p>

<a id="why"></a>
## <img src="https://api.iconify.design/lucide/zap.svg?color=%23eab308&width=22&height=22" width="22" height="22" align="absmiddle" /> 01 · Why Jack In Sandevistan?

In Night City, hesitation gets you flatlined. In quant research, slow loops cost you the alpha. Most pipelines hit the exact same three walls:

- Your alpha idea is 5 lines of math — yet sweeping **5,000+ symbols × tens of thousands of bars × thousands of parameter combos** turns your CPU into a space heater;
- Naive GPU tensor execution materializes giant 3D intermediates and blows straight into **OOM**;
- Hand-rolling CUDA / C++ extensions means fighting toolchains, recompiling on every formula tweak, and chasing subtle numerical drift.

**Sandevistan** is a **lazy GPU factor-graph compiler and vectorized backtesting engine** built for daily and intraday quantitative research. Plug in your own CSV / Parquet market files, write clean NumPy-style expressions, and let the cyberware handle the overclocking:

- <img src="https://api.iconify.design/lucide/cpu.svg?color=%2300c8d7&width=18&height=18" width="18" height="18" align="absmiddle" /> **Lazy Graph + Triton Kernel Fusion**: Automatic CSE, stage partitioning, and dynamic Triton / Gluon codegen — **zero C++ / NVCC build dependencies**, with compiled binaries reused across tensor shapes.
- <img src="https://api.iconify.design/lucide/gauge.svg?color=%23ff003c&width=18&height=18" width="18" height="18" align="absmiddle" /> **Online Reduction & Strict VRAM Control**: Large parameter sweeps reduce Pearson IC online without materializing giant 3D buffers — even an **8 GB laptop GPU** sweeps full-market grids cleanly.
- <img src="https://api.iconify.design/lucide/database.svg?color=%23eab308&width=18&height=18" width="18" height="18" align="absmiddle" /> **Bring Your Own Data + Native Resampling**: **sdv.load()** ingests CSV / Parquet directories with auto schema mapping, file-level date pruning, parallel resampling, and sub-second mmap caching.
- <img src="https://api.iconify.design/lucide/server.svg?color=%2300c8d7&width=18&height=18" width="18" height="18" align="absmiddle" /> **Cross-Factor Reuse & Multi-GPU Scaling**: Batch factor evaluation shares common stages with **bitwise 0.0 parity**; scale out across GPUs via Ray Core with no NVLink required.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/divider-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./assets/divider-light.svg">
    <img alt="" src="./assets/divider-light.svg" width="100%">
  </picture>
</p>

<a id="architecture"></a>
## <img src="https://api.iconify.design/lucide/layers.svg?color=%2300c8d7&width=22&height=22" width="22" height="22" align="absmiddle" /> 02 · System Architecture

From your local CSV / Parquet market files, through lazy expression compilation and Triton kernel fusion, straight to single- or multi-GPU execution and strategy outputs:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/architecture-en-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./assets/architecture-en-light.svg">
    <img src="./assets/architecture-en-light.svg" alt="Sandevistan System Architecture Overview" width="100%">
  </picture>
</p>

> For detailed engine layers, Ray multi-GPU deployment topology, grid-search dataflow, and module dependencies, see the full [**Architecture Atlas**](./docs/architecture.md#architecture-en).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/divider-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./assets/divider-light.svg">
    <img alt="" src="./assets/divider-light.svg" width="100%">
  </picture>
</p>

<a id="install"></a>
## <img src="https://api.iconify.design/lucide/terminal.svg?color=%23ff003c&width=22&height=22" width="22" height="22" align="absmiddle" /> 03 · Requirements & Installation

- **Hardware**: CUDA-capable NVIDIA GPU (verified on RTX 4060 Laptop 8 GB, RTX 3090 24 GB, and A100-SXM4-40GB)
- **Linux x86-64** · Python ≥ 3.10 · NumPy ≥ 1.24 · `torch>=2.8,<2.16` · `triton>=3.4,<3.10`
- **[Native Windows x64 preview](./docs/windows.md#english)** · Python 3.12, PyTorch 2.11.0+cu128 and `triton-windows==3.6.0.post26` are recommended. WSL is optional. An RTX 2080 Ti on Windows 10 passed the installer checks and Studio backtests and ran as both controller and worker with a Linux GPU. SM 7.5 support is experimental. In the [Windows preview tests](https://github.com/2077wateR/Sandevistan/releases/tag/v1.7.0-preview.1), two RTX 2080 Ti GPUs on one host matched the single-GPU reference across 52 parameter sets in both device orders.

In PowerShell, run the installer from the repository root. It checks GPU 0. The second command starts [Studio](./studio/README.md) at [localhost](http://127.0.0.1:8796/). A source checkout needs Node.js 24 and npm for the first Studio build. If you built the offline kit, run `.\install-offline.cmd` for the first step.

```powershell
.\install-windows.cmd
.\studio\start.cmd
```

On a machine with two visible GPUs, use `.\.venv\Scripts\python.exe -m sandevistan.check --devices 0 1` to check both cards.

The following instructions apply to Linux.

> [!NOTE]
> **Which Triton version should I use?**
> Use the Triton version required by PyTorch on Linux x86-64. On Triton 3.4 and 3.5 an experimental fallback bypasses Gluon radix and bitonic sorting and may cost extra memory and time.

See the [PyTorch and Triton pairings](./docs/compatibility.md). Use [RemoteGPU](./docs/remote-grid.md) to split a grid across the local GPU and one or more trusted SSH hosts with NVIDIA drivers.

```bash
git clone https://github.com/2077wateR/Sandevistan.git
cd Sandevistan

# Recommended: core GPU engine + native CSV/Parquet loading & resampling (polars)
pip install -e ".[io]"

# With Ray multi-GPU distribution
pip install -e ".[io,cluster]"
```

To start Studio on Linux, install Node.js 24 and npm, run `./studio/start.sh` from the repository root and open [the local workspace](http://127.0.0.1:8796/).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/divider-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./assets/divider-light.svg">
    <img alt="" src="./assets/divider-light.svg" width="100%">
  </picture>
</p>

<a id="quickstart"></a>
## <img src="https://api.iconify.design/lucide/rocket.svg?color=%23eab308&width=22&height=22" width="22" height="22" align="absmiddle" /> 04 · Quick Start: Using Your Own Market Data

Sandevistan works directly on your own **CSV / Parquet** files — no manual pivoting into 2D matrices required.

### What Input Layouts Are Supported?

- **Flexible path inputs**: a single Parquet / CSV file, a directory (recursively scanned, with automatic file-level date pruning for date-named files like 2024-01-02.parquet or 20240102.parquet), a glob pattern (my_data/*.parquet), or a list of paths.
- **Long-form table schema**: just include a **timestamp column**, a **symbol/code column**, and **OHLCV/amount fields** (open / high / low / close / volume / amount):
  - Timestamp columns auto-detect across **trade_time**, **datetime**, **timestamp**, and **date** when date_col=None;
  - **vol** automatically maps to **volume**;
  - Per-symbol CSV files without a code column automatically use the **filename stem** as the symbol code;
  - Any custom column naming maps cleanly via **column_map={"your_col": "standard_col"}**.

### Workflow 1: Load Your Data → Express a Factor → Backtest on GPU

```python
import sandevistan as sdv

# 1. Load your own CSV / Parquet file or directory
#    If raw files are minute bars, pass freq="1d" (or "15m" / "60m") to resample
#    in parallel on the fly and persist an instant mmap cache for subsequent runs
data = sdv.load(
    "path/to/your_market_data",
    column_map={"ts": "date", "symbol": "code", "turnover": "amount"},  # omit if already standard
    freq="1d",                        # set None if source is already at target frequency
    session="calendar",               # use "cn_a" for China A-share intraday sessions
    start_date="2022-01-01",
    end_date="2025-01-01",
    price_mode="close_to_close",      # automatically builds data.fwd_ret labels
    cache_dir=".sdv_cache",
)

# 2. Write a lazy factor expression directly on data fields (data.close / data["amount"])
ret_20 = data.close / sdv.delay(data.close, 20) - 1.0
liquid = sdv.where(sdv.ge(data.amount, 5e7), ret_20, float("nan"))
factor = -sdv.cs_rank(liquid)

# 3. Run suspension-aware GPU backtest (automatically respects data.tradable_mask & fees)
report = sdv.quick_backtest(
    factor,
    data,
    start="2022-06-01",               # omit to auto-start right after expression lookback
    end="2025-01-01",
    mode="top_k",                     # "top_k" | "quantiles" | "long_short"
    top_k=30,
    rebalance_every=5,
    fee_rate=0.001,
)
report.show()                         # prints tear-sheet table (including H1/H2 stability split)
nav_df = report.to_dataframe()        # pandas DataFrame (net_return / turnover / nav / cum_pnl)
```

### Workflow 2: Parameter Grid Search on Your Data (sdv.grid_search)

Declare sweepable parameters with **sdv.param("name")** and let **sdv.grid_search()** handle automatic VRAM chunking and online IC fusion:

```python
import itertools
import sandevistan as sdv

data = sdv.load("path/to/your_daily_data.parquet", start_date="2021-01-01")

# Parameterized MACD histogram expression
_, _, hist = sdv.macd(
    data.close,
    fast=sdv.param("fast"),
    slow=sdv.param("slow"),
    signal=sdv.param("signal"),
)

# Aligned per-combination parameter vectors (MACD requires fast <= slow)
combos = list(itertools.product([6, 8, 12, 16], [20, 26, 36, 52], [5, 7, 9, 12]))
params = {
    "fast": [f for f, _, _ in combos],
    "slow": [s for _, s, _ in combos],
    "signal": [q for _, _, q in combos],
}

# Jointly evaluate IC and Top-30 portfolio metrics on GPU
res = sdv.grid_search(
    hist,
    params,
    data.fwd_ret,
    metrics=("ic", "top_k"),
    portfolio_config=sdv.PortfolioConfig(mode="top_k", top_k=30, rebalance_every=5, fee_rate=0.001),
    tradable_mask=data.tradable_mask,
    config=sdv.CompileConfig(compute_dtype="float32"),
)

icir = res.ic_slices["all"].icir                  # shape: [P]
sharpe = res.portfolio.summary["all"].sharpe      # shape: [P]
```

### Workflow 3: Batch Factor Evaluation & Multi-GPU Scale-Out

```python
import sandevistan as sdv

# 1) Single-GPU batch factor evaluation (auto Multi-Factor Stage CSE + shared return sort)
data = sdv.load("path/to/your_daily_data.parquet")
my_factors = {
    "rev_10": lambda d: -sdv.cs_rank(d.close / sdv.delay(d.close, 10) - 1.0),
    "rsi_14": lambda d: -sdv.rsi(d.close, 14),
    "vol_price": lambda d: -sdv.rolling_corr(d.close, d.volume, 20),
}
eval_res = sdv.eval_factors(
    my_factors,
    data.fwd_ret,
    data=data,
    metrics=("ic", "rank_ic"),
)

# 2) Multi-GPU parameter grid search (workers load directly from your data_source)
cluster_grid = sdv.cluster_grid_search(
    lambda d: sdv.macd(d.close, fast=sdv.param("fast"), slow=sdv.param("slow"), signal=sdv.param("signal"))[2],
    params={"fast": [6, 8, 12, 16], "slow": [20, 26, 36, 52], "signal": [5, 7, 9]},
    data_source="path/to/your_market_data",
    load_kwargs={"freq": "1d", "start_date": "2020-01-01"},
    metrics=("ic",),
    num_gpus=2,
)

# 3) Multi-GPU evaluation of all 101 built-in Alpha101 factors (or your own factor dict)
cluster_zoo = sdv.cluster_eval_factors(
    sdv.ALPHA101,
    data_source="path/to/your_market_data",
    load_kwargs={"freq": "1d", "start_date": "2020-01-01"},
    metrics=("ic", "rank_ic"),
    num_gpus=2,
)
```

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/divider-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./assets/divider-light.svg">
    <img alt="" src="./assets/divider-light.svg" width="100%">
  </picture>
</p>

<a id="api-reference"></a>
## <img src="https://api.iconify.design/lucide/book-open.svg?color=%2300c8d7&width=22&height=22" width="22" height="22" align="absmiddle" /> 05 · Common Functions, Modes & Default Parameters

### 1. Data Loading: sdv.load(...) → MarketData

Returns a **MarketData** object exposing data.dates, data.codes, data.close (or data["field"]), data.fwd_ret, data.tradable_mask, and data.annual_periods.

| Parameter | Default | Modes & Description |
| :--- | :--- | :--- |
| **sources** | *(required)* | Single CSV / Parquet file, directory (recursive scan), glob pattern, or list of paths |
| **fields** | ("open", "high", "low", "close", "volume", "amount") | Numeric fields to load; missing fields are skipped while label price & volume are read internally |
| **date_col** | None | Timestamp column name; None auto-detects trade_time / datetime / timestamp / date |
| **code_col** | "code" | Asset identifier column; single-asset CSVs missing this column fall back to filename stem |
| **column_map** | None | Source-to-target rename dict, e.g. {"ts": "date", "vol": "volume"}; auto-maps vol when None |
| **freq** | None | Target resample frequency such as "5m", "15m", "60m", "1d"; None keeps native bars |
| **session** | "calendar" | Calendar bins by default. Intraday cn_a uses Shanghai time, keeps 09:25–11:30 and 13:00–15:00, and assigns the opening auction to the first bin |
| **agg_map** | None | Custom per-field aggregations: first / max / min / last / sum / mean |
| **start_date / end_date** | None | Filter by row timestamps, including both dates |
| **date_partitioned** | False | Skip files by date only for guaranteed daily partitions |
| **fwd_horizon** | 1 | Forward return label horizon in bars |
| **price_mode** | "close_to_close" | Label formula: **close_to_close** or **next_open_to_open** |
| **cache_dir** | ".sdv_cache" | mmap cache directory (cache hits skip Polars entirely); set None to disable caching |
| **device** | "cuda" | Target PyTorch device ("cuda", "cuda:0", "cpu", etc.) |

---

### 2. Backtesting & Portfolio Config: sdv.quick_backtest(...) / sdv.PortfolioConfig

#### sdv.quick_backtest(signal, data, ...) → StrategyReport

| Parameter | Default | Modes & Description |
| :--- | :--- | :--- |
| **signal** | *(required)* | Lazy Expr, CUDA Tensor, or NumPy array of shape [T, N] |
| **data** | *(required)* | MarketData returned by sdv.load() |
| **start / end** | None | Backtest date bounds; start=None automatically skips expression lookback to the first finite score row |
| **end_mode** | "settled" | Mask returns settling after end. Set "signal" to retain labels by signal date |
| **return_mode** | "daily" | Multi-bar labels require "rebalance" and rebalance_every equal to fwd_horizon |
| **mode** | "top_k" | Portfolio construction mode:<br>• **top_k**: equal-weight long top top_k (or top top_pct fraction) names<br>• **quantiles**: quantiles long-only buckets plus long-short spread Q_top − Q_01<br>• **long_short**: returns only the top-minus-bottom portfolio |
| **top_k** | 30 | Fixed holding count in top_k mode (overridden if top_pct is supplied) |
| **top_pct** | None | Top fraction in (0, 1] for top_k mode (e.g. 0.1 for top 10%) |
| **quantiles** | 10 | Number of quantile buckets (≥ 2) for quantiles / long_short modes |
| **rebalance_every** | 1 | Rebalance cadence in bars; suspended assets lock positions cleanly without forced turnover |
| **fee_rate** | 0.001 | One-way transaction cost rate (0.001 = 10 bps) |
| **annual_periods** | None | Annualization periods; None inherits data.annual_periods (252 for daily) |
| **split_half** | True | Automatically includes first-half / second-half stability breakdown in the report |
| **slices** | None | Custom evaluation windows, e.g. {"2024": ("2024-01-01", "2024-12-31")} |
| **compute_dtype** | "float32" | Execution precision: **float32** (fastest) or **float64** (highest precision) |

> **StrategyReport** exposes **report.show(digits=2)**, **report.to_dataframe()**, and **report.metrics** (annual_return, annual_vol, sharpe, max_drawdown, calmar, avg_turnover, win_rate).

#### Low-Level sdv.PortfolioConfig(...) (shared by grid_search, eval_factors, and backtest)

| Parameter | Default | Description |
| :--- | :--- | :--- |
| **mode** | "quantiles" | **quantiles** / **long_short** / **top_k** |
| **quantiles** | 5 | Number of quantile groups (≥ 2) |
| **top_k / top_pct** | None / None | Mutually exclusive selectors for top_k mode |
| **rebalance_every** | 1 | Rebalance interval in bars |
| **fee_rate** | 0.001 | Transaction cost rate |
| **annual_periods** | 252 | Annualization factor |
| **return_mode** | "daily" | Return accounting mode: **daily** (mark-to-market every bar) or **rebalance** |

---

### 3. Execution, Compilation, Grid Search & Factor Combination

| Function / Config | Parameters & Defaults | Modes & Behavior |
| :--- | :--- | :--- |
| **sdv.compute** | (exprs, *, config=None, use_cuda_graph=None) | Compiles and evaluates one or more expressions into float32 CUDA tensors; set use_cuda_graph=True for static-shape Graph replay |
| **sdv.CompileConfig** | compute_dtype="float64", block_n=128, pointwise_block=1024, fuse_epilogues=True, fuse_online_ic="auto", use_cuda_graph=False, locality_first=True, reuse_param_subgraphs=True | Controls fusion precision, online IC routing, locality-first VRAM scheduling, and partial-param subgraph reuse; use float32 for large sweeps |
| **sdv.grid_search** | (expr, params, forward_returns, *, metrics=("ic",), slices=None, param_chunk_size="auto", config=None, warmup_bars=None, fuse_online_ic=None, portfolio_config=None, tradable_mask=None, aligned_params=False, dates=None) | metrics accepts any subset of ic / rank_ic / portfolio / long_short / top_k; auto chunking adapts to live VRAM & SM count and enables online IC fusion under memory pressure |
| **sdv.eval_factors** | (factors, forward_returns, *, data=None, metrics=("ic", "rank_ic"), slices=None, dates=None, warmup_bars=None, config=None, portfolio_config=None, tradable_mask=None, reuse_factor_stages="auto", cache_vram_mb=None, vram_safety_margin_mb=None) | Evaluates a named factor dictionary; reuse_factor_stages="auto" enables cross-factor Stage CSE & shared return pre-sorting |
| **sdv.cs_ic** | (x, fwd_ret, method="spearman") | Cross-sectional IC per bar; method is **spearman** (default) or **pearson** |
| **sdv.combine_factors** | (factors, fwd_ret=None, *, method="icir", win=60, lag=None, shrinkage=0.1, min_periods=None) | Strictly lagged multi-factor combination; method supports **equal**, **ic**, **icir** (default), and **max_icir** (shrunk-covariance optimal ICIR weights) |

With unmodified data.fwd_ret from load, IC weights lag by h bars for close-to-close or h + 1 for next-open labels. Supply a safe lag for external or transformed tensors. Equal weighting ignores labels.

---

### 4. Multi-GPU Distributed APIs: sdv.cluster_grid_search & sdv.cluster_eval_factors

| Parameter | Default | Modes & Description |
| :--- | :--- | :--- |
| **data_source** | *(required)* | Path/directory of CSV or Parquet files (paired with load_kwargs), or an in-memory panel dict |
| **load_kwargs** | None | Dict forwarded to sdv.load (e.g. {"freq": "1d", "start_date": "2020-01-01"}) |
| **num_gpus** | 2 for Ray, inferred for direct grids | If specified, match the selected local device count plus the number of SSH targets. |
| **local_devices** | None | Grid search only. Pass `[0, 1]` for two local GPUs without Ray. Can be combined with `remote_gpu`. |
| **remote_gpu** | None | Grid search only. Pass one [RemoteGPU](./docs/remote-grid.md) or a list of targets to use Linux, WSL 2 or Windows workers without Ray. On trusted Linux, WSL and native Windows accounts, `RemoteGPU(..., cache=True)` retains inputs and kernels and enables incremental uploads. |
| **metrics** | ("ic",) | Same options as grid_search (ic / rank_ic / portfolio / long_short / top_k) |
| **micro_batch_size** | None | Combos per dispatched chunk; None auto-tunes per GPU |
| **scheduling** | "guided" | `cluster_grid_search` uses measured rates for **guided** batches. **static** assigns even contiguous ranges. With `remote_gpu`, **auto** estimates costs before SSH and can skip remote workers. |
| **reuse_factor_stages** | True | cluster_eval_factors only: enables per-GPU cross-factor Stage CSE caching |
| **out_memmap_path** | None | Optional .npy path for streaming huge grid summaries directly to disk (zero-copy mmap read) |
| **placement** | "auto" | Ray placement strategy; auto spans cluster nodes when the local node has no GPUs |

---

### 5. Built-In Operators (60+ Operators + Alpha101)

<details>
<summary><strong>Click to expand the full operator catalog</strong></summary>

| Category | Available Operators |
| :--- | :--- |
| **Pointwise & Logic** | abs, exp, log, sqrt, power, signedpower, sign, maximum, minimum, where, eq, ne, gt, ge, lt, le, logical_and, logical_or, logical_not, ffill, cummax |
| **Lags & Stateful Indicators** | delay, shift, diff, pct_change, ema, ewm_mean, ewm_std, ewm_var, rsi, macd, trange, atr, bbands, drawdown |
| **Rolling Time-Series** | rolling_sum, rolling_mean, rolling_std, rolling_prod, rolling_max, rolling_min (Van Herk O(1)), rolling_corr, rolling_cov (re-anchored O(1)), ts_rank, ts_argmax, ts_argmin, decay_linear |
| **Cross-Sectional** | cs_rank (ties="first" / "average"), cs_demean, cs_zscore, cs_winsorize, cs_scale, cs_neutralize (batched Ridge neutralization) |
| **Multi-Timeframe** | build_timeframe_index, resample_ohlcv, resample_series, align_to_base (mtf_mode="closed" / "live") |
| **Factor Library** | sdv.ALPHA101 (dictionary of all 101 WorldQuant Alpha101 factor builders) |

</details>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/divider-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./assets/divider-light.svg">
    <img alt="" src="./assets/divider-light.svg" width="100%">
  </picture>
</p>

<a id="community"></a>
## <img src="https://api.iconify.design/lucide/git-pull-request.svg?color=%23ff003c&width=22&height=22" width="22" height="22" align="absmiddle" /> 06 · Try It, Break It, Help Overclock It!

> [!TIP]
> Chrome only gets battle-tested in the wild. Run Sandevistan on your own market files, weirdest alpha expressions, and local GPUs — then drop every bug and optimization idea into **Issues / PRs**!

### <img src="https://api.iconify.design/lucide/bug.svg?color=%23ff003c&width=18&height=18" width="18" height="18" align="absmiddle" /> Bug Reports We Love

- **Numerical parity**: discrepancies vs NumPy / Pandas / TA-Lib, or edge cases with NaN, ±Inf, ties, suspension masks, or non-contiguous inputs;
- **VRAM & OOM**: unexpected OOMs, memory spikes, or retention on specific GPUs or [T, N, P] shapes;
- **Hardware & stacks**: RTX 30/40/50, A100/H100/L40S, heterogeneous multi-GPU rigs, or PyTorch / Triton version issues.

### <img src="https://api.iconify.design/lucide/sparkles.svg?color=%23eab308&width=18&height=18" width="18" height="18" align="absmiddle" /> Optimization Ideas & PRs

- **New operators**: native GPU rolling_quantile (completing Qlib Alpha158 to 158/158), dynamic parameter windows for delay / rolling_*;
- **Market realism**: asymmetric limit-up/down masks (buyable_mask / sellable_mask), native adjustment factors, benchmark excess & walk-forward pipelines;
- **Performance & UX**: ultra-wide sorting (N > 8,192), graceful fallback for older Triton versions, interactive HTML Tear Sheets.

> Including your **GPU model & VRAM**, PyTorch / Triton / Python versions, shape [T, N, P], and a minimal repro snippet helps us diagnose and patch bugs fast.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/divider-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./assets/divider-light.svg">
    <img alt="" src="./assets/divider-light.svg" width="100%">
  </picture>
</p>

<a id="benchmarks"></a>
## <img src="https://api.iconify.design/lucide/bar-chart-3.svg?color=%2300c8d7&width=22&height=22" width="22" height="22" align="absmiddle" /> 07 · Audited Benchmarks & Multi-GPU Telemetry

> [!IMPORTANT]
> Every figure below comes from real GPU hardware runs backed by independent audits (locked source SHA-256 manifests, zero-spill verification 0 spills, physical VRAM polling, and independent numerical oracles) — zero synthetic extrapolations.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/metrics-en-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./assets/metrics-en-light.svg">
    <img src="./assets/metrics-en-light.svg" alt="Sandevistan Key Audited Metrics" width="100%">
  </picture>
</p>

### <img src="https://api.iconify.design/lucide/shield-check.svg?color=%23eab308&width=18&height=18" width="18" height="18" align="absmiddle" /> 1. Accuracy & Correctness Verification

| Verification Scope | Coverage | Audited Result |
| :--- | :--- | :--- |
| **Open-Source Factor Zoo** | WorldQuant Alpha101 (101/101) + Qlib Alpha158 (148/158, 10 quantile ops unimplemented) + GTJA Alpha191 (186/191), verified in both FP64 & FP32 vs independent pure NumPy / Pandas oracles | **435 / 435 PASS**; all **870** runs recorded **0 spills**; finite-mask exactness **1.000000**; max normal-domain error (FP64 / FP32): Alpha101 8.88e-16 / 3.05e-5, Alpha158 5.44e-6 / 9.97e-7, Alpha191 7.63e-6 / 3.05e-5 |
| **Cross-Factor CSE Bitwise Parity** | All 435 open factors (FP64 / FP32) + 200 random complex expressions (including 1 MiB extreme cache eviction) | Reuse ON vs OFF: **0 bits mismatch**, 0 new kernels, **0 spills**, **0 bytes** VRAM leak |
| **Random Expression Differential Fuzzing** | Covers all 52 operator classes and 9 widths (1..5,718), 3-way verified (pure NumPy interpreter vs optimizations ON vs OFF) | **709 / 709 PASS**; bitwise identical ON vs OFF; **0 spills** across all sorting kernels; **0 bytes** VRAM growth |

---

<a id="a100-benchmarks"></a>
### <img src="https://api.iconify.design/lucide/server.svg?color=%23ff003c&width=18&height=18" width="18" height="18" align="absmiddle" /> 2. Dual-GPU 2× NVIDIA A100-SXM4-40GB Benchmarks

**Environment**: 2× NVIDIA A100-SXM4-40GB (sm_80, 108 SMs / 40,536 MiB VRAM per GPU, PHB interconnect **without NVLink**), Python 3.12.3, PyTorch 2.11.0+cu128, Triton 3.6.0, Ray 2.61.0.

#### Full-Market (N = 5,718) Three-Tier Reversal Scaling (v1.6.0 → v1.7.0)

Workload: 2× wide cross-sectional ranking (average tie) + 3-slice Pearson IC (FP32). v1.7.0 combines Partial-Param CSE + 1-Slot prefix cache, pure Gluon 4-bit LSD Radix Sort (0 spills), and double-buffered async pinned DMA.

| Tier | Shape [T, N] | Cells / Panel | Grid P | v1.6.0 E2E / Compute | v1.7.0 E2E / Compute | Speedup (E2E / Compute) | v1.7 Throughput (B cells/s) | v1.7 Peak VRAM (% of 40,536 MiB) |
| :--- | :--- | ---: | ---: | :---: | :---: | :---: | :---: | ---: |
| **Tier 1 · 6y Daily** | 1,523 × 5,718 | 8.71M | 16,384 | 73.880 s / 68.510 s | **23.571 s** / **17.988 s** | **3.134×** / **3.809×** | **6.053** / **7.932** | 17,336.56 MiB (42.77%) |
| **Tier 2 · 6y 5m** | 73,104 × 5,718 | 418M | 512 | 121.239 s / 103.229 s | **51.692 s** / **31.556 s** | **2.345×** / **3.271×** | **4.140** / **6.782** | 25,534.90 MiB (62.99%) |
| **Tier 3 · 2y 1m** | 120,000 × 5,718 | 686M | 512 | 198.971 s / 171.126 s | **74.499 s** / **56.188 s** | **2.671×** / **3.046×** | **4.716** / **6.252** | 31,436.71 MiB (77.55%) |
| **Single-GPU Ref · RTX 4060** | 1,523 × 5,718 | 8.71M | 512 | 12.726 s | **4.549 s** | **2.80×** | 0.980 | 8 GB Laptop GPU |

- **Prefix Cache & Async DMA**: On Tier 3 (1m), the 1-Slot prefix cache hit **448 / 512** times (exact theoretical 87.5% ceiling), while double-buffered pinned DMA cut panel load time from 22.15 s to **13.00 s (−41.3%)**.
- **Isolated Radix Sort Ablation (A100)**: Enabling Gluon Radix Sort alone cut Tier 1 compute from 68.510 s to 32.881 s (**2.084×**); kernel-level N = 5,718 speedups hit 2.08×–2.25× (masked), 2.64×–3.10× (tied), and **2.22×–3.63×** (spearman), all **0 spills**.
- **Dual-GPU 435-Factor Evaluation (1,523 × 5,718)**: cold 45.96 s (9.46 factors/s), warm **17.90 s** (**24.31 factors/s**), peak VRAM 2,338.73 MiB, single- vs dual-GPU error **0.0**.

<details>
<summary><strong>Click to expand: 2× A100 16-Strategy 180,384-Combo Endurance Run (242.32 s, 100% PASS)</strong></summary>

<br />

16 strategy families (**180,384** total combos) executed back-to-back in a single Ray session in **242.32 s**. Continuous 50 ms nvidia-smi polling (4,844 samples/GPU) recorded physical peaks of **GPU 0: 33,076 MiB / GPU 1: 33,020 MiB** (< 34,000 MiB), with steady-state memory locked at **[634.375, 578.375] MiB** (**zero leak**).

| Strategy Family | Operator / Workload Profile | Shape [T, N] | Combos P | Throughput | Key Accuracy & Memory Evidence |
| :--- | :--- | :--- | ---: | ---: | :--- |
| **100k Online IC Grid** | Online reduction + mmap output | Daily wide panel | **100,000** | **6,022.9 combos/s** | Wall time **16.60 s**; Driver RSS delta **0.95 MiB**; peak VRAM 1,847.27 MiB |
| **Dual MA + Drawdown Stop** | Stateful fusion | Daily wide panel | Grid | **2,475.6 combos/s** | Single- vs dual-GPU IC diff 0.0 |
| **ATR Momentum / RSI + EMA** | Stateful TA fusion | Daily wide panel | Grid | **1,935.8 / 1,863.4 combos/s** | Max error vs TA-Lib ≤ 2.07e-5 |
| **decay_linear + ts_rank** | Rolling time-series fusion | Daily wide panel | Grid | **1,505.0 combos/s** | Zero-spill execution |
| **Cross-Sectional Pipeline** | winsorize + zscore + scale | Daily wide panel | Grid | **968.7 combos/s** | Max error vs Pandas 4.60e-9 |
| **Top-K Suspension Backtest** | Ranking + locked holdings + fees | Daily wide panel | Grid | **936.7 combos/s** | Single- vs dual-GPU Sharpe max diff 1.33e-15 |
| **Multi-Timeframe Fusion** | Lookahead-free single-loop MTF | 12,000 × 2,048 | Grid | **575.5 combos/s** | Compressed VRAM footprint |
| **Dual cs_rank Reversal** | Wide cross-sectional ranking | 1,523 × 5,718 | 16,384 | **338.9 combos/s** | Max error vs Pandas 0.0 |
| **5-Factor Neutralization** | Ridge cross-sectional regression | Daily wide panel | Grid | **67.5 combos/s** | Stable batched linear solve |
| **5m Full-Market High-Freq** | rolling_corr / MACD / Reversal | 73,104 × 5,718 | 5m grid | **58.2 / 42.4 / 14.9 combos/s** | Peak actor allocation 31,895.44 MiB (zero OOM) |

</details>

---

### <img src="https://api.iconify.design/lucide/cpu.svg?color=%2300c8d7&width=18&height=18" width="18" height="18" align="absmiddle" /> 3. Single-GPU Consumer Baseline (1× RTX 4060 Laptop 8 GB + i9-12900HX)

#### Single-GPU Multi-Factor Stage CSE

| Workload | Factors & Panel | Metrics | Reuse OFF (Warm) | Reuse ON (Warm) | Speedup | Stage Skip Rate | Peak VRAM | Bitwise Diff / Leak |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **Open Zoo** | 435 (1,523 × 5,718) | ic + rank_ic | 15.709 s (27.69 /s) | **12.752 s** (**34.11 /s**) | **1.232×** | **46.00%** | 5,004.0 MiB | **0 bits** / **0 B** |
| **Mining Scale** | 1,035 (1,024 × 2,048) | ic + rank_ic | 9.705 s (106.64 /s) | **5.949 s** (**173.98 /s**) | **1.631×** (1.671× repro) | **66.13%** | 2,918.1 MiB | **0 bits** / **0 B** |
| **Backtest** | 101 (1,523 × 5,718) | ic + long_short | 3.456 s (29.23 /s) | **3.162 s** (31.94 /s) | **1.093×** | **14.45%** | 1,263.9 MiB | **0 bits** / **0 B** |

> Combining cross-factor Stage CSE (46% stages skipped) with shared return pre-sorting lets a single **8 GB laptop RTX 4060** finish all 435 full-market daily factors in **12.75 s**.

<details>
<summary><strong>Click to expand: 50,000-Bar Cross-Engine Benchmarks (vs VectorBT / KunQuant) & 1.786B-Row Resampling</strong></summary>

<br />

**50,000-Bar Stress Tracks (RTX 4060 Laptop 8 GB + 16-Core i9-12900HX)**

| Track | Workload & Shape | Sandevistan Result | Comparison / Memory |
| :--- | :--- | :--- | :--- |
| **Long-Series Grid E2E** | 50,000 × 2,048, P = 256 MACD | FP32 **9.09 s** / FP64 **15.47 s** (err 7.45e-09) | **6.15×** faster than 16-core VectorBT TA-Lib (55.84 s); **8.42×** faster than 16-core KunQuant AOT (76.46 s); resident VRAM **232.84 MiB** |
| **3-TF MTF Fusion** | 50,000 × 2,048 | **1.093×** speedup (live single-loop) | **4.00×** (live) / **4.60×** (closed) VRAM compression |
| **Large-Window Rolling** | 50,000 × 2,048, d = 250 | rolling_corr err 2.44e-08; Van Herk max/min err **0** | rolling_corr extra workspace 0 MiB; Van Herk suffix workspace **64.0 MiB** (down from 1.24 GiB) |
| **Full Alpha101** | 50,000 × 1,024, 101 factors | Resident **23.39 s** (E2E 29.70 s) | 101/101 zero OOM, zero inf, 0 spills |

**Native Multi-Frequency Resampling & mmap Loading (28.5 GiB / 1.786B-Row Minute Parquet)**

| Workload | Source → Output Panel | Cold Load (Resample + CUDA Upload + Cache) | Warm mmap Hit (Zero Polars) | Peak Host RSS |
| :--- | :--- | ---: | ---: | ---: |
| 322-Day Daily (1d) | 415M rows → 322 × 5,436 | **5.624 s** | **0.025 s** (222×) | 2,449 MiB |
| 1,523-Day Full (1d) | **1.786B rows** → 1,523 × 5,718 | **26.908 s** (66.39M rows/s) | **0.249 s** | **3,111 MiB** (zero OOM) |
| 1-Month 15m (cn_a) | 28.4M rows → 352 × 5,349 | **1.174 s** | — | 1,750 MiB |
| 1-Month 60m (cn_a) | 28.4M rows → 88 × 5,349 | **0.762 s** | — | 1,380 MiB |

</details>

---

### <img src="https://api.iconify.design/lucide/activity.svg?color=%23eab308&width=18&height=18" width="18" height="18" align="absmiddle" /> 4. Dual-GPU 2× RTX 3090 (24 GB) Hardware-Adaptive Preview (v1.9, In Progress)

> [!WARNING]
> Measured on **2× NVIDIA GeForce RTX 3090 (24 GB, sm_86, 82 SMs)** for the upcoming v1.9 hardware-adaptive & heterogeneous scheduling release (all 0 spills, 0 VRAM leak, bitwise 0.0 IC / RankIC parity). Final dual-GPU re-verification of the dynamic online-IC workspace budget fix is underway before merging to main.

| Capability | Scenario (2× RTX 3090) | Measured Result | Engineering Highlight |
| :--- | :--- | :--- | :--- |
| **Runtime Micro-Calibration** | Auto-probe sm_86 sort crossovers & FP64/32 ratio | Warm timing 84.9 ms / cache hit **0.21 ms** | Zero GPU-model hardcoding; adapts cleanly to any CUDA GPU, 0 spills |
| **Dual-GPU Scaling** | Daily MACD (8,192) / Dual cs_rank (16,384) | MACD 54.85 s → 31.87 s (**1.88×** dispatch)<br>Dual cs_rank 126.35 s → 67.60 s (**1.95×** dispatch) | Near-linear scaling with 12.3–12.7 ms tail skew |
| **WGSS Guided Scheduling** | static vs guided tail-latency gap | MACD 198.8 → 8.6 ms; Top-K 32.1 → 1.1 ms; 100k grid 60.3 → 0.39 ms | **23×–30×** tighter tail latency; 100k dual-GPU finish gap down to **0.39 ms** |
| **Heterogeneous VRAM Cap** | Hardware-capped GPU1 VRAM to 6% / 10% of GPU0 | Top-K: static 15.16 s → guided 14.55 s<br>1,035 factors: 20.18 s → 16.06 s (1.44× dispatch) | **Zero straggler bottleneck**: GPU0 keeps full batch/cache while GPU1 auto-scales down, zero OOM |
| **Multi-GPU Factor CSE** | 435 open factors / 1,035 mining factors | 435 cold 118.67 s → 23.01 s (**5.16×**)<br>1,035 factors 25.14 s → 13.10 s (**1.92×** E2E / 2.18× dispatch) | Per-GPU Belady Stage cache, 49%–64% stages skipped |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/divider-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./assets/divider-light.svg">
    <img alt="" src="./assets/divider-light.svg" width="100%">
  </picture>
</p>

## <img src="https://api.iconify.design/lucide/alert-triangle.svg?color=%23ff003c&width=22&height=22" width="22" height="22" align="absmiddle" /> 08 · Known Boundaries & Practical Notes

1. **Price Adjustment**: sdv.load() reads raw OHLCV columns without automatic adj_factor adjustment; apply forward-adjustment factors before cross-day production research.
2. **Symmetric Tradability Mask**: tradable_mask is currently symmetric (ideal for halted/suspended stocks) and does not yet distinguish asymmetric limit-up/limit-down rules.
3. **Static Rolling/Delay Windows**: delay, shift, and rolling_* window lengths currently require static integers (thresholds and stateful indicator periods like ema / rsi / macd support sdv.param()).
4. **Rolling Quantile**: Native GPU rolling_quantile is not yet implemented.
5. **Triton version**  The older sorting fallback is experimental.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/divider-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./assets/divider-light.svg">
    <img alt="" src="./assets/divider-light.svg" width="100%">
  </picture>
</p>

<div align="center">

<img src="https://api.iconify.design/lucide/zap.svg?color=%23eab308&width=18&height=18" width="18" height="18" align="absmiddle" /> **WAKE UP, QUANT. WE HAVE FACTORS TO BURN.**<br />
Like the chrome? Drop a **Star**, overclock your own data, and open an **Issue** with any bugs or optimization ideas!

</div>
