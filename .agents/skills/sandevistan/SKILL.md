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
| Use the local GPU and SSH GPUs | Pass one `sdv.RemoteGPU("user@host")` or a list to `cluster_grid_search(..., remote_gpu=...)`. Use only explicitly authorized trusted targets. Read [deployment requirements](../../../docs/remote-grid.md) before sending data. Ray is optional for this path. |
| Backtest entry and exit signals | Build adjacent-bar crosses with `cross_up` and `cross_down`, materialize both with `compute((buy, sell))`, and pass CUDA panels to `signal_backtest(buy, sell, close, lag=1)`. Read `portfolio`, `trades` and optional `events`. Each asset retains its own cash. The final close is for settlement only. Studio mode `signals` accepts `buy`, `sell`, and optional `stop_loss`, `take_profit`, `max_hold_days` parameters. |
| Backtest a portfolio | `quick_backtest(score, data, ...)` yields a `StrategyReport`. Use `.show(csv_path=...)` for summary tables and CSV, or `.to_dataframe()` with pandas for the time series. Use `backtest()` and `PortfolioConfig` for the lower-level tensor API. |

## Keep data and execution aligned

- Use `[T, N]` inputs ordered by time and asset. Match calendar, asset order, and forward-return horizon. Single-GPU evaluation expects float32 CUDA forward returns on the same device as the factor tensors. Use only information observable at the signal time when constructing features.
- For Ray, build the expression in a callable using worker-local `data.close` or `data["close"]`. Supply CSV/Parquet sources, or a mapping with `inputs` and `fwd_ret` backed by host arrays or `.npy` paths. Every actor must be able to read shared paths. Validate every Cartesian combination, especially MACD axes with `fast <= slow`.
- Report selected grid or factor statistics with `field(name, slice_name)`, `show(csv_path=...)`, and `to_csv()`. `show()` displays the top 20 by default and exports all rows with a CSV path. Set `csv_scope="shown"` for just the displayed rows. CSV uses unrounded values by default. `to_dataframe()` requires pandas.
- Pass date-string pairs in `slices` for calendar windows. Supply `dates=data.dates` to `grid_search`, pass `data` to `eval_factors`, or provide a source with dates for Ray. A date-only end includes all bars for that date.
- Multi-GPU `summary` follows `param_names`, then `slice_names` and `metric_names`. IC columns hold mean IC and portfolio columns hold Sharpe. `out_memmap_path` persists this layout. `summary_fields` defaults to all computed fields and also accepts `"compact"` or a field-name sequence. Extended memmaps use a sibling `*.fields.npy`. Factor mode uses the caller's factor order for its first axis.
- Online Pearson IC can avoid materializing `[P, T, N]` when `metrics=("ic",)` and one fused stage produces the root. `fuse_online_ic=True` still requires an eligible plan. Inspect the plan with `inspect_plan()` when this path matters.
- Keep rolling and lag windows as static integers. Use `param()` only where the operator accepts it. Prepare adjusted prices for the research period and account for the symmetric buy/sell `tradable_mask`.
- For IC weighting, pass the original `data.fwd_ret` to infer the settlement lag. Explicitly set `lag` for transformed or external labels. Use one-bar labels for daily accounting. For multi-bar portfolio labels use `return_mode="rebalance"` and match the holding period. The default backtest `end_mode="settled"` masks returns settling after the requested end.

## MACD grid on one GPU

Use the histogram from `macd()`. The two vectors below represent exactly two combinations. `close` and `fwd_ret` are the user's aligned panels.

```python
import sandevistan as sdv

_, _, hist = sdv.macd(close, fast=sdv.param("fast"), slow=sdv.param("slow"), signal=9)
result = sdv.grid_search(hist, {"fast": [8, 12], "slow": [24, 26]}, fwd_ret)
mean_ic = result.ic_slices["all"].ic_mean
```

On two GPUs, build the histogram with the same formula inside the worker callable. The same axes passed to `cluster_grid_search` evaluate four combinations and share a grid warmup. If all four pairs are valid, select only the two desired entries using the returned axes. To evaluate exactly two paired settings, pass two named fixed-parameter histogram builders to `cluster_eval_factors(..., metrics=("ic",))` instead. This route applies each factor's own lookback by default. Read the mean IC in `summary[:, 0, 0]` for the default slice and the requested metric, in the order of `param_values[0]`.
