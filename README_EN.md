<div align="center">

# ⚡ Sandevistan

**Chrome up your quant research — NumPy-style lazy factor expressions fused into blazing-fast single- and multi-GPU Triton kernels.**

[简体中文](./README.md) | **English**

[![Python](https://img.shields.io/badge/Python-%E2%89%A53.10-3776AB?logo=python&logoColor=white)](#install)
[![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A52.11-EE4C2C?logo=pytorch&logoColor=white)](#install)
[![Triton](https://img.shields.io/badge/Triton-%E2%89%A53.6-76B900?logo=nvidia&logoColor=white)](#install)
[![Factor Zoo](https://img.shields.io/badge/Factor%20Zoo-435%2F435%20Verified-00C853)](#verification)
[![Multi-GPU](https://img.shields.io/badge/2%C3%97%20A100-7.93%20B%20cells%2Fs-blueviolet)](#a100-benchmarks)

</div>

---

## 🚀 What is Sandevistan?

If you do quantitative factor research, you probably know the pain:

- Your alpha idea is 5 lines of math — yet sweeping **5,000+ stocks × tens of thousands of bars × thousands of parameter combos** turns your CPU into a space heater;
- Moving to naive GPU tensors instantly blows up VRAM with materialized `[B, T, N]` intermediates and crashes with **OOM**;
- Writing custom CUDA/C++ kernels means fighting toolchains, recompiling on every formula tweak, and chasing subtle numerical drift.

**Sandevistan** is a **lazy GPU factor-graph compiler and vectorized backtesting engine** built to make that bottleneck disappear.

Write expressions like clean NumPy/Pandas — Sandevistan handles the heavy lifting underneath:

- 🧠 **Lazy Graph Compilation & Operator Fusion**: Automatic common subexpression elimination (CSE), stage partitioning, and dynamic **Triton / Gluon kernel codegen** — **zero C++ / NVCC build dependencies**, with compiled binaries reused across tensor shapes;
- 🫧 **Online Reduction & Strict VRAM Control**: Pearson IC grids reduce online without materializing giant `[B, T, N]` buffers — even an **8 GB RTX 4060 Laptop GPU** sweeps thousands of combos across 6 years of full-market equities without breaking a sweat;
- 🧭 **Lookahead-Free Multi-Timeframe (MTF) Fusion**: Native multi-frequency resampling and single-loop MTF fusion (`closed` / `live`) that slash VRAM while guaranteeing zero lookahead bias;
- 🗂️ **End-to-End Research Workflow**: One-line `sdv.load()` for parallel resampling + `mmap` caching, and one-line `sdv.quick_backtest()` for suspension-aware portfolio backtesting with bilingual tear-sheet tables;
- 🧬 **Multi-Factor Stage CSE**: Automatically shares common intermediate stages and return sorting across hundreds or thousands of heterogeneous factors with **bitwise `0.0` equivalence**;
- 🔥 **Seamless Multi-GPU Scaling**: Scales out via Ray Core (no NVLink required) with double-buffered async pinned DMA, dynamic load balancing, and streaming `mmap` outputs.

---

## ✨ Feature Highlights

| Layer | Key APIs & Capabilities |
| :--- | :--- |
| **Zero-Friction High-Level API** | `sdv.load()`, `sdv.quick_backtest()`, `StrategyReport` (`.show()` / `.to_dataframe()`) |
| **60+ Quantitative Operators** | Pointwise ops, stateful indicators (`ema` / `ewm_*` / `rsi` / `macd` / `atr` / `bbands` / `drawdown`), rolling ops (Van Herk $O(1)$ `rolling_max/min`, re-anchored `rolling_corr/cov`, `ts_rank`, `decay_linear`), wide cross-sectional ops (`cs_rank` / `cs_zscore` / `cs_winsorize` / `cs_demean` / `cs_scale` / `cs_neutralize`) |
| **Built-In Factor Library** | All 101 **WorldQuant Alpha101** factors (`sdv.ALPHA101`), plus verified coverage of **435 real open-source factors** across Alpha101 + Qlib Alpha158 + GTJA Alpha191 |
| **Parameter Grid Search** | `sdv.param()`, `sdv.compute_grid()`, `sdv.grid_search()` (`ic` / `rank_ic` / `long_short` / `top_k` / `quantiles` across arbitrary time slices) |
| **Multi-Factor Evaluation** | `sdv.eval_factors()` (cross-factor Stage CSE + shared return pre-sorting), `sdv.combine_factors()` |
| **Multi-GPU Distribution** | `sdv.cluster_grid_search()`, `sdv.cluster_eval_factors()` (Ray-backed, isolated Triton caches, zero P2P dependency) |
| **Multi-Timeframe Engine** | `sdv.load(..., freq="5m/15m/30m/60m/1d", session="cn_a")`, `resample_ohlcv`, `align_to_base` |

---

<a id="install"></a>
## 🛠️ Requirements & Installation

### Requirements
- **Hardware**: CUDA-capable NVIDIA GPU (tested on RTX 4060 Laptop 8 GB, RTX 3090 24 GB, and A100-SXM4-40GB)
- **OS**: Linux + CUDA (CUDA 12.8 recommended)
- **Core Dependencies**: `Python >= 3.10`, `numpy >= 1.24`, `torch >= 2.11`, `triton >= 3.6`

> 💡 **Why is `triton >= 3.6` currently required?**  
> Wide cross-sectional on-chip sorting kernels (`cs_rank` / Spearman) rely on Triton 3.6+ Gluon primitives (such as `triton.experimental.gluon.language.num_warps`). Older Triton 3.4 environments raise `AttributeError`. If you need an automatic fallback for older Triton/PyTorch stacks, let us know in an Issue!

### Install

```bash
git clone https://github.com/2077wateR/Sandevistan.git
cd Sandevistan

# Core installation (single-GPU factor engine & backtester)
pip install -e .

# Optional extras
pip install -e ".[io]"               # Native Parquet/CSV loading & resampling (polars)
pip install -e ".[cluster]"          # Multi-GPU distributed execution (ray)
pip install -e ".[io,cluster,test]"  # Full stack + test dependencies (pandas, pytest)
```

---

## ⚡ 30-Second Quick Start

### 1. 20-Line End-to-End: Minute Parquet → Daily Reversal Backtest

Full runnable examples live in [examples/daily_reversal_from_minute.py](examples/daily_reversal_from_minute.py) and [examples/daily_reversal_grid_search.py](examples/daily_reversal_grid_search.py).

```python
import sandevistan as sdv

# 1. Load minute Parquet directory, resample natively to daily bars, and cache via mmap
data = sdv.load(
    "data",
    freq="1d",
    fields=("open", "close", "volume", "amount"),
    start_date="2023-09-01",
    end_date="2025-01-01",
    cache_dir="cache/daily_reversal/native",
)

# 2. Express a cross-sectional reversal factor lazily (no GPU allocation yet)
trailing_return = data.close / sdv.delay(data.close, 20) - 1.0
liquid = sdv.where(sdv.ge(data.amount, 5e7), trailing_return, float("nan"))
screened = sdv.where(sdv.cs_rank(liquid) > 0.10, liquid, float("nan"))
score = -sdv.cs_rank(screened)

# 3. Run suspension-aware GPU portfolio backtest & print tear sheet
report = sdv.quick_backtest(
    score,
    data,
    start="2024-01-01",
    end="2025-01-01",
    mode="top_k",
    top_k=30,
    rebalance_every=5,
    fee_rate=0.001,
)
report.show()
nav_df = report.to_dataframe()
```

### 2. Pure-Tensor Mode: Parameterized MACD Grid Search on GPU

No external dataset needed — pass `[T, N]` CUDA tensors directly:

```python
import itertools
import torch
import sandevistan as sdv

T, N = 2000, 4096
close = torch.randn(T, N, device="cuda").cumsum(dim=0).abs() + 10.0
fwd_ret = torch.randn(T, N, device="cuda") * 0.01

# Declare sweepable parameters with sdv.param()
dif, dea, hist = sdv.macd(
    close,
    fast=sdv.param("fast"),
    slow=sdv.param("slow"),
    signal=sdv.param("signal"),
)

# grid_search takes combo-aligned parameter vectors (with fast <= slow)
combos = list(itertools.product([6, 8, 10, 12, 16, 20], [20, 26, 32, 40, 52, 60], [5, 7, 9, 12]))
params = {
    "fast": [f for f, _, _ in combos],
    "slow": [s for _, s, _ in combos],
    "signal": [q for _, _, q in combos],
}

# Automatic VRAM-aware chunking + online IC fusion (never materializes [B, T, N])
res = sdv.grid_search(hist, params, fwd_ret, metrics=("ic",))
print(res.ic_slices["all"].icir.shape)  # torch.Size([144])
```

### 3. Scale Out to Multi-GPU in One Call

```python
import sandevistan as sdv

# Distributed parameter grid search: pass an expr builder + Cartesian parameter axes
grid_res = sdv.cluster_grid_search(
    lambda data: sdv.macd(
        data.close,
        fast=sdv.param("fast"),
        slow=sdv.param("slow"),
        signal=sdv.param("signal"),
    )[2],
    params={"fast": [6, 8, 10, 12], "slow": [20, 26, 32, 40], "signal": [5, 7, 9]},
    data_source=data_dir_or_dict,
    metrics=("ic",),
    num_gpus=2,
)

# Distributed evaluation of a factor library (e.g., all 101 Alpha101 factors)
zoo_res = sdv.cluster_eval_factors(
    sdv.ALPHA101,
    data_source=data_dir_or_dict,
    metrics=("ic", "rank_ic"),
    num_gpus=2,
)
```

---

## 🤝 Try It, Break It, Help Make It Faster!

Sandevistan is evolving rapidly — it is built to run on real GPUs with real alpha ideas, not to sit on a shelf.

Whether you're running an 8 GB laptop GPU or a multi-GPU 3090 / 4090 / A100 / H100 rig, we would love for you to throw your own factors, datasets, and edge cases at it!

### 🐛 Found a Bug? Open an Issue!
We especially welcome reports on:
- **Numerical accuracy**: discrepancies against NumPy / Pandas / TA-Lib, or edge cases involving `NaN`, `±Inf`, ties, suspension masks, or non-contiguous tensors;
- **Memory / OOM behavior**: unexpected OOMs, VRAM spikes, or memory retention on specific GPUs or `[T, N, P]` shapes;
- **Hardware & stack compatibility**: different GPU architectures (Ampere / Ada / Hopper / Blackwell), heterogeneous multi-GPU setups, or PyTorch/Triton version mismatches.

### 💡 Optimization Ideas & Feature Requests? Let's Talk!
PRs and ideas grounded in real research workflows are super welcome, including:
- **New operators**: native GPU `rolling_quantile` (unlocking `158/158` Qlib Alpha158 coverage), dynamic `sdv.param(...)` window sizes for `delay` / `rolling_*`;
- **Market realism**: asymmetric limit-up/limit-down masks (`buyable_mask` / `sellable_mask`), native `adj_factor` adjustment & external panel alignment (industry, market cap, benchmarks), benchmark excess return & walk-forward validation;
- **Performance & ergonomics**: ultra-wide cross-sectional sorting (`N > 8,192`), graceful fallback for older Triton/PyTorch stacks, high-level `quick_grid_search`, and interactive HTML Tear Sheets.

> 📝 **Helpful Issue Checklist**: Sharing your **GPU model & VRAM**, `torch` / `triton` / `python` versions, tensor dimensions `[T, N, P]`, and a minimal repro snippet helps us squash bugs fast!

---

## 📊 Audited Benchmarks & Verification Data

> Fun pitch aside — let's switch to strict engineering mode. Every figure below comes from real hardware runs backed by independent audits, locked source SHA-256 manifests, kernel spill checks (`n_spills`), physical VRAM telemetry, and numerical oracle verification.

<a id="verification"></a>
### 1. Correctness, Factor Zoo & Differential Fuzzing

| Verification Gate | Scope & Conditions | Audited Result |
| :--- | :--- | :--- |
| **Full Regression Suite** | Remote `2× A100-SXM4-40GB` (`v1.7` stress audit)<br>Local `1× RTX 4060 Laptop 8 GB` (`v1.8`, with Ray) | **`747 / 747 passed`** (`0 failed, 0 skipped`, `80.48 s`)<br>**`769 passed, 1 skipped`** (`0 failed`, `770` total; 1 skipped is the 2-GPU CUDA Graph test) |
| **435 Open-Source Factor Zoo** | `WorldQuant Alpha101` (`101/101`) + `Qlib Alpha158` (`148/158`, 10 `rolling_quantile` ops explicitly excluded) + `GTJA Alpha191` (`186/191`, 5 unsupported/ambiguous explicitly excluded)<br>Every factor verified in both `float64` & `float32` vs independent pure NumPy/Pandas oracles | **`435 / 435 PASS`**; all **`870` executions recorded `0 spills`**; `finite_mask_exact_ratio == 1.000000`; max normal-domain error (`FP64 / FP32`): Alpha101 `8.88e-16 / 3.05e-5`, Alpha158 `5.44e-6 / 9.97e-7`, Alpha191 `7.63e-6 / 3.05e-5` |
| **Differential Random AST Fuzzing** | 3-way check (pure NumPy interpreter vs optimizations ON vs optimizations OFF)<br>Local `seed=1700` (`500` cases) + `seed=9999` (`100`) + independent blind `seed=7777` (`100`) + remote A100 spot checks (`9`) | **`709 / 709 PASS`**; covers all **`52` operators** and **`9` widths (`1..5,718`)**; optimizations ON vs OFF are **bitwise identical**; **`0 spills`** across all rank/Spearman kernels; **`0 bytes`** VRAM growth |
| **Multi-Factor CSE Bitwise Check** | `v1.8` all `435` factors (`FP64/FP32`) + independent blind `200` random complex AST factors (including `1 MiB` extreme cache eviction & forward/reverse order) | Raw `uint8` byte comparison: **`0 bits` mismatch**, `0` new fused kernels, **`0 spills`**, **`0 bytes`** leak |

---

<a id="a100-benchmarks"></a>
### 2. Dual-GPU `2× NVIDIA A100-SXM4-40GB` Benchmarks

**Testbed**: `2× NVIDIA A100-SXM4-40GB` (`sm_80`, `108 SMs` / `40,536 MiB` VRAM per GPU, `PHB` interconnect **without NVLink**), Python `3.12.3`, PyTorch `2.11.0+cu128`, Triton `3.6.0`, Ray `2.61.0`.

#### 2.1 Three-Tier Full-Market Reversal Scaling (`v1.6.0` vs `v1.7.0`)

Workload: Full-market width `N = 5,718` reversal strategy (`2× cs_rank(ties="average")` + 3-slice Pearson IC, `FP32`).  
`v1.7.0` combines: (1) Partial-Param CSE + 1-Slot cross-chunk prefix cache, (2) pure Triton/Gluon 4-bit LSD Radix Sort (warp-ballot histograms, `0 spills`), and (3) double-buffered async pinned DMA loading.

| Benchmark Tier | Shape `[T, N]` | Cells / Panel | Grid `P` | `v1.6.0` E2E / Compute | `v1.7.0` E2E / Compute | Speedup (E2E / Compute) | `v1.7` Throughput (`B cells/s`, E2E / Compute) | `v1.7` Peak VRAM (`%` of `40,536 MiB`) |
| :--- | :--- | ---: | ---: | :---: | :---: | :---: | :---: | ---: |
| **Tier 1: 6y Daily** | `[1,523 × 5,718]` | `8.71M` | `16,384` | `73.880 s` / `68.510 s` | **`23.571 s`** / **`17.988 s`** | **`3.134×`** / **`3.809×`** | **`6.053`** / **`7.932`** | `17,336.56 MiB` (`42.77%`) |
| **Tier 2: 6y 5m** | `[73,104 × 5,718]` | `418M` | `512` | `121.239 s` / `103.229 s` | **`51.692 s`** / **`31.556 s`** | **`2.345×`** / **`3.271×`** | **`4.140`** / **`6.782`** | `25,534.90 MiB` (`62.99%`) |
| **Tier 3: 2y 1m** | `[120,000 × 5,718]` | `686M` | `512` | `198.971 s` / `171.126 s` | **`74.499 s`** / **`56.188 s`** | **`2.671×`** / **`3.046×`** | **`4.716`** / **`6.252`** | `31,436.71 MiB` (`77.55%`) |
| **Local Ref: 1× RTX 4060** | `[1,523 × 5,718]` | `8.71M` | `512` | `12.726 s` | **`4.549 s`** | **`2.80×`** | `0.980` | `8 GB` Laptop GPU |

- **Prefix Cache & Async DMA**: On Tier 3 (`1m`, `B = 1`), the 1-Slot prefix cache hit **`448 / 512`** times (exact theoretical ceiling `7/8 = 87.5%`), while double-buffered pinned DMA cut panel load time from `22.15 s` to **`13.00 s` (`-41.3%`)**.
- **Isolated Radix Sort Ablation (A100)**: Enabling Gluon Radix Sort alone (`reuse=False`) cut Tier 1 compute time from `68.510 s` to `32.881 s` (**`2.084×`**); kernel-level `N = 5,718` speedups reached `2.08×–2.25×` (`masked`), `2.64×–3.10×` (`tied`), and **`2.22×–3.63×`** (`spearman`), all with **`0 spills`**.

#### 2.2 Dual-GPU `2× A100` 16-Strategy `180,384`-Combo Endurance Suite (`v1.7` Stress Audit)

16 distinct strategy families (`S01–S16`, **`180,384` total combos**) executed back-to-back in a single Ray session in **`242.32 s`** (**`16/16 PASS`**):

| Strategy ID | Workload & Operator Family | Shape `[T, N]` | Combos `P` | Throughput | Key Stability & Accuracy Evidence |
| :--- | :--- | :--- | ---: | ---: | :--- |
| **`S16`** | **100k-Combo Online IC Extreme Grid** | Daily wide panel | **`100,000`** | **`6,022.9 combos/s`** | Wall time **`16.60 s`**; Driver RSS delta **`0.95 MiB`**; peak VRAM `1,847.27 MiB`; `mmap` verified `100,000/100,000` finite |
| **`S04`** | Dual MA + Drawdown Stop | Daily wide panel | Grid | **`2,475.6 combos/s`** | Stateful fusion; single- vs dual-GPU IC error `0.0` |
| **`S03`** | ATR Momentum | Daily wide panel | Grid | **`1,935.8 combos/s`** | Max error vs TA-Lib `<= 2.07e-5` |
| **`S02`** | RSI + EMA | Daily wide panel | Grid | **`1,863.4 combos/s`** | Verified against TA-Lib |
| **`S08`** | `decay_linear` + `ts_rank` | Daily wide panel | Grid | **`1,505.0 combos/s`** | Rolling time-series operator fusion |
| **`S10`** | `cs_winsorize` + `cs_zscore` + `cs_scale` | Daily wide panel | Grid | **`968.7 combos/s`** | Max error vs Pandas `4.60e-9` |
| **`S14`** | Top-K Suspension-Aware Backtest | Daily wide panel | Grid | **`936.7 combos/s`** | Single- vs dual-GPU Sharpe max error `1.33e-15` |
| **`S13`** | Multi-Timeframe Fusion (MTF) | `[12,000 × 2,048]` | Grid | **`575.5 combos/s`** | Single-loop lookahead-free MTF fusion |
| **`S09`** | Dual `cs_rank` Reversal | `[1,523 × 5,718]` | `16,384` | **`338.9 combos/s`** | Max error vs Pandas `0.0` |
| **`S12`** | 5-Exposure Ridge Neutralization (`cs_neutralize`) | Daily wide panel | Grid | **`67.5 combos/s`** | Stable batched cross-sectional Ridge solve |
| **`S15a/b/c`** | 5m Full-Market (MACD / Reversal / `rolling_corr`) | `[73,104 × 5,718]` | 5m grid | **`42.4` / `14.9` / `58.2 combos/s`** | `S15a` actor peak `31,895.44 MiB` (safely below ceiling) |

- **Continuous VRAM & Zero-Leak Telemetry**: 50 ms `nvidia-smi` sampling across the entire run (**`4,844` samples/GPU**) recorded physical peaks of **`GPU 0: 33,076 MiB / GPU 1: 33,020 MiB`** (`< 34,000 MiB` ceiling), with steady-state memory between strategies locked at **`[634.375, 578.375] MiB`** (**zero leak**).
- **Dual-GPU 435-Factor Evaluation (`cluster_eval_factors`, `[1,523 × 5,718]`)**: cold `45.96 s` (`9.46 factors/s`), warm **`17.90 s`** (**`24.31 factors/s`**), peak VRAM `2,338.73 MiB`, 20-factor single- vs dual-GPU error **`0.0`**.

---

### 3. Single-GPU Consumer Baseline (`1× RTX 4060 Laptop 8 GB` + `i9-12900HX`)

No A100? An 8 GB consumer laptop GPU still flies.

#### 3.1 Cross-Engine Comparison & 50,000-Bar Stress Tracks (`v1.4.1`)

| Track | Workload & Shape | Sandevistan Result | Reference Comparison / Memory |
| :--- | :--- | :--- | :--- |
| **Track A: Long-Series Grid E2E** | `[50,000 × 2,048]`, `P = 256` MACD | FP32 **`9.09 s`** / FP64 **`15.47 s`** (err `7.45e-09`) | **`6.15×`** faster than 16-core VectorBT TA-Lib (`55.84 s`); **`8.42×`** faster than 16-core KunQuant AOT (`76.46 s`); resident VRAM only **`232.84 MiB`** |
| **Track B: 3-TF MTF Fusion** | `[50,000 × 2,048]` | **`1.093×`** speedup (`live` single-loop) | **`4.00×`** (`live`) / **`4.60×`** (`closed`) VRAM compression |
| **Track C: Large-Window Rolling** | `[50,000 × 2,048]`, `d = 250` | `rolling_corr` err `2.44e-08`; Van Herk max/min err **`0`** | `rolling_corr` extra workspace `0 MiB`; Van Herk suffix workspace **`64.0 MiB`** (down from `1.24 GiB`) |
| **Track D: Full Alpha101** | `[50,000 × 1,024]`, `101` factors | Resident **`23.39 s`** (E2E `29.70 s`) | `101/101` zero OOM, zero `inf`, `0 spills` |

#### 3.2 Native Multi-Frequency Resampling & `mmap` I/O (`v1.5.2`, 28.5 GiB / 1.786B-Row Minute Parquet)

| Workload | Source Size → Output Panel | Cold Load (Resample + CUDA Upload + Cache) | Warm `mmap` Hit (Zero `polars`) | Peak Host RSS |
| :--- | :--- | ---: | ---: | ---: |
| `daily-322` (`freq="1d"`) | 322 days / `415M` rows → `[322, 5436]` | **`5.624 s`** | **`0.025 s`** (`222×`) | `2,449 MiB` |
| `daily-full` (`freq="1d"`) | 1,523 days / **`1.786B` rows** → `[1523, 5718]` | **`26.908 s`** (`66.39M rows/s`) | **`0.249 s`** | **`3,111 MiB`** (zero OOM) |
| `15m cn_a` (16 bars/day) | 22 days / `28.4M` rows → `[352, 5349]` | **`1.174 s`** | — | `1,750 MiB` |
| `60m cn_a` (4 bars/day) | 22 days / `28.4M` rows → `[88, 5349]` | **`0.762 s`** | — | `1,380 MiB` |

#### 3.3 Single-GPU Multi-Factor Stage CSE (`v1.8`, RTX 4060 Laptop 8 GB)

| Benchmark | Factors & Panel | Metrics | `reuse=False` (Warm) | `reuse=True` (Warm) | Speedup | Stage Skip Rate | Peak VRAM | Bitwise Diff / Leak |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **`B1` Open Zoo** | `435` (`1523×5718`) | `ic + rank_ic` | `15.709 s` (`27.69 /s`) | **`12.752 s`** (**`34.11 /s`**) | **`1.232×`** | **`46.00%`** | `5,004.0 MiB` | **`0 bits`** / **`0 B`** |
| **`B2` Mining Scale** | `1,035` (`1024×2048`) | `ic + rank_ic` | `9.705 s` (`106.64 /s`) | **`5.949 s`** (**`173.98 /s`**) | **`1.631×`** (`1.671×` repro) | **`66.13%`** | `2,918.1 MiB` | **`0 bits`** / **`0 B`** |
| **`B3` Backtest** | `101` (`1523×5718`) | `ic + long_short` | `3.456 s` (`29.23 /s`) | **`3.162 s`** (`31.94 /s`) | **`1.093×`** | **`14.45%`** | `1,263.9 MiB` | **`0 bits`** / **`0 B`** |

> 💡 Combining cross-factor Stage CSE (`46%` stages skipped) with `WideReturnOrder` shared return pre-sorting lets a single **8 GB laptop RTX 4060** finish all 435 full-market daily factors in **`12.75 s`** — outpacing `v1.7`'s per-factor warm run on `2× A100` (`17.90 s`)!

---

### 4. Dual-GPU `2× RTX 3090 (24 GB)` Hardware-Adaptive Preview (`codex/v1.9-adaptive-multi-gpu`, Work in Progress)

> ⚠️ **Engineering Transparency Note**: The figures below come from initial full-scale hardware tests of the in-progress `codex/v1.9-adaptive-multi-gpu` branch on **`2× NVIDIA GeForce RTX 3090 (24 GB, sm_86, 82 SMs)`**. v1.9 removes GPU-model hardcoding in favor of runtime micro-calibration, WGSS guided scheduling, and heterogeneous multi-GPU HEFT scheduling. Its first audit caught two blockers (an unconditional `192 MiB` Online IC workspace cap throttling `S15a/S16` on 24 GB+ GPUs, and a PyTorch 2.8 `fp32_precision` test attribute mismatch); both fixes are patched locally (`782 passed, 2 skipped` on RTX 4060) and awaiting final dual-GPU re-verification before merging into `main`.

Verified highlights from real `2× RTX 3090` runs (all `0 spills`, `0` VRAM leak, bitwise `0.0` IC/RankIC parity):

| Test Item | Scenario (`2× RTX 3090`) | Measured Result | Key Takeaway |
| :--- | :--- | :--- | :--- |
| **`T1` Micro-Calibration** | Auto-probe `sm_86` sorting crossovers & FP64/FP32 ratio | Warm timing `84.9 ms` / cache hit **`0.21 ms`** | Zero hardcoding; auto-selected `rank=(4096,256)`, `spearman=(4097,64)`, `0 spills` |
| **`T2.S01` Daily MACD** | `8,192` combos | `1× 3090 54.85 s` → `2× 3090` **`31.87 s`** | **`1.88×`** dispatch speedup, `12.3 ms` tail skew |
| **`T3.S09` Dual `cs_rank`** | `16,384` combos | `1× 3090 126.35 s` → `2× 3090` **`67.60 s`** | **`1.95×`** dispatch speedup, `12.7 ms` tail skew |
| **`T3.S01 / S14 / S16`** | `static` vs `guided` (WGSS dynamic chunking) | Tail skew: `S01` `198.8 → 8.6 ms`, `S14` `32.1 → 1.1 ms`, `S16` `60.3 → 0.39 ms` | **`23×–30×`** tighter tail latency; `100k` grid dual-GPU finish gap down to **`0.39 ms`** |
| **Heterogeneous VRAM Cap** | Hardware-capped GPU1 VRAM at `6%` (`S14`) / `10%` (`B2`) of GPU0 | `S14`: `static 15.16 s → guided 14.55 s`<br>`B2`: `20.18 s → 16.06 s` (`1.44×` dispatch) | **Zero straggler bottleneck**: GPU0 kept `B=59` / `2,192 MiB` cache while GPU1 adapted to `B=35` / `840 MiB`, zero OOM |
| **`T4.B1 / B2` Multi-GPU CSE** | 435 open factors / 1,035 mining factors | `B1` cold `118.67 s → 23.01 s` (**`5.16×`**)<br>`B2` `25.14 s → 13.10 s` (**`1.92×`** E2E / `2.18×` dispatch) | Per-GPU Belady `FactorStageCache`, `49%–64%` stages skipped |

---

## 🧭 System Architecture

```mermaid
flowchart LR
    subgraph L1["1. Data Ingestion & Resampling"]
        IO["io.py + _resample_io.py\nCSV/Parquet/Dirs · Date Pruning · Parallel Resample · mmap"]
        EASY["easy.py\nsdv.load() -> MarketData"]
    end

    subgraph L2["2. Lazy IR & Compiler Optimizations"]
        IR["ir.py + alpha101.py\nExpr / Param / Alpha101"]
        PART["partition.py + lookback.py + _factor_cse.py\nCSE / Stage Partition / Locality / Cross-Factor Reuse"]
        CG["codegen.py + _cuda_graph.py\nTriton Codegen / CUDA Graph Replay"]
    end

    subgraph L3["3. GPU Execution & Multi-GPU Runtime"]
        RT["runtime.py + host.py + cluster.py\nVRAM-Aware Chunking / Ray Multi-GPU / Async Pinned DMA"]
        TR["ops_triton.py / rolling_triton.py\ncross_triton.py / timeframe.py\nGluon Radix Sort / Van Herk / Re-Anchored / MTF Fusion"]
    end

    subgraph L4["4. Evaluation, Backtesting & Reporting"]
        EV["eval.py + _factor_metrics.py\nOnline Pearson IC / Shared-Order Spearman Rank IC"]
        BT["backtest.py + _backtest_triton.py + _strategy_report.py\nSuspension-Aware Portfolio / Turnover & Fees / Reports"]
    end

    IO --> EASY --> IR --> PART --> CG --> RT --> TR --> EV --> BT
```

### Repository Layout
- `sandevistan/` — Core engine modules (IR, partitioning, Triton/Gluon codegen & kernels, online evaluation, portfolio backtesting, Ray multi-GPU runtime)
- `examples/` — End-to-end daily reversal & 3D GPU grid search examples
- `tests/` — Full unit, oracle accuracy, multi-GPU, and regression test suite (`pytest -q tests/`)
- `benchmarks/` — Single-GPU, dual-GPU, 50k long-series, and stress benchmark harnesses

---

## ⚠️ Known Limitations

In the spirit of engineering transparency, here are the current boundaries to keep in mind (and great places to contribute):

1. **Price Adjustment**: `sdv.load()` loads raw OHLCV fields without automatic `adj_factor` forward-adjustment yet; apply adjustment factors before cross-day production research.
2. **Symmetric Tradability Mask**: `backtest` currently takes a symmetric `tradable_mask` (ideal for suspended stocks), not yet separate `buyable_mask` / `sellable_mask` for asymmetric limit-up/limit-down rules.
3. **Static Rolling/Delay Windows**: Window sizes for `delay`, `shift`, and `rolling_*` currently require static integers (scalar thresholds and stateful indicator parameters already support `sdv.param(...)`).
4. **Missing `rolling_quantile`**: Native GPU `rolling_quantile` is not implemented yet (accounting for the 10 excluded `QTLU/QTLD` factors in Qlib Alpha158).
5. **Triton Version**: Wide cross-sectional Gluon sorting currently requires `triton >= 3.6`.

---

<div align="center">

**Like where this is going? Drop a ⭐ Star, run it on your GPU, and throw your bugs & optimization ideas into Issues!**

</div>
