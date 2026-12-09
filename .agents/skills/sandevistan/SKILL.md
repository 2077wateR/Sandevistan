---
name: sandevistan
description: Use when building, evaluating, or debugging quantitative factor expressions, IC or Rank IC, parameter grids, portfolio backtests, or Ray multi-GPU workloads with the Sandevistan Python package.
---

# Sandevistan

Use the public `sandevistan` API exposed by the installed version. In a source checkout, see [the public API reference](../../../docs/api.md) and [package exports](../../../sandevistan/__init__.py). If only the package or a copied skill is available, check `sandevistan.__all__`, `inspect.signature`, and the relevant docstrings.

## Choose an entry point

| Task | API and result |
| --- | --- |
| Align long-form CSV or Parquet | `load(..., freq=..., session=...)` yields a `MarketData` object with `inputs`, `dates`, `codes`, `fwd_ret`, and `tradable_mask`. Install the `io` extra. |
| Compute factor values | `compute(expr)` yields CUDA tensors. `compute_to_host(expr)` yields CPU tensors. `compute_grid(expr, params)` materializes the parameter batch as `[P, T, N]`. |
| Screen one parameter grid | `grid_search(expr, params, forward_returns, metrics=("ic",))` takes equal-length parameter vectors, one combination per position. Read mean IC and ICIR from `result.ic_slices["all"]` with the default slice, or daily IC from `result.daily_ic`. |
| Evaluate named factors | `eval_factors(factors, forward_returns, data=data)` accepts named expressions or builders. Read the axes through `names`, `slice_names`, and `metric_names`. |
| Distribute across GPUs | `cluster_grid_search(builder, axes, data_source, num_gpus=2)` expands independent host parameter axes as a Cartesian product. `cluster_eval_factors(builders, data_source)` accepts named builders. Install the `cluster` extra. |
| Backtest a portfolio | `quick_backtest(score, data, ...)` yields a `StrategyReport`. Use `.show()` to display it or `.to_dataframe()` with pandas. Use `backtest()` and `PortfolioConfig` for the lower-level tensor API. |

## Keep data and execution aligned

- Use `[T, N]` inputs ordered by time and asset. Match calendar, asset order, and forward-return horizon. Single-GPU evaluation expects float32 CUDA forward returns on the same device as the factor tensors. Use only information observable at the signal time when constructing features.
- For Ray, build the expression in a callable using worker-local `data.close` or `data["close"]`. Supply CSV/Parquet sources, or a mapping with `inputs` and `fwd_ret` backed by host arrays or `.npy` paths. Every actor must be able to read shared paths. Validate every Cartesian combination, especially MACD axes with `fast <= slow`.
- Multi-GPU `summary` follows `param_names`, then `slice_names` and `metric_names`. IC columns hold mean IC. `out_memmap_path` persists the summary. Factor mode uses the caller's factor order for its first axis.
- Online Pearson IC can avoid materializing `[P, T, N]` when `metrics=("ic",)` and one fused stage produces the root. `fuse_online_ic=True` still requires an eligible plan. Inspect the plan with `inspect_plan()` when this path matters.
- Keep rolling and lag windows as static integers. Use `param()` only where the operator accepts it. Prepare adjusted prices for the research period and account for the symmetric buy/sell `tradable_mask`.

## MACD grid on one GPU

Use the histogram from `macd()`. The two vectors below represent exactly two combinations. `close` and `fwd_ret` are the user's aligned panels.

```python
import sandevistan as sdv

_, _, hist = sdv.macd(close, fast=sdv.param("fast"), slow=sdv.param("slow"), signal=9)
result = sdv.grid_search(hist, {"fast": [8, 12], "slow": [24, 26]}, fwd_ret)
mean_ic = result.ic_slices["all"].ic_mean
```

On two GPUs, build the histogram with the same formula inside the worker callable. The same axes passed to `cluster_grid_search` evaluate four combinations and share a grid warmup. If all four pairs are valid, select only the two desired entries using the returned axes. To evaluate exactly two paired settings, pass two named fixed-parameter histogram builders to `cluster_eval_factors(..., metrics=("ic",))` instead. This route applies each factor's own lookback by default. Read the mean IC in `summary[:, 0, 0]` for the default slice and the requested metric, in the order of `param_values[0]`.
