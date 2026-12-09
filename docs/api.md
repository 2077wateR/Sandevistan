# Sandevistan Python API

[中文首页](../README.md) · [English home](../README_EN.md) · [Architecture / 架构](architecture.md) · [Agent Skill](../.agents/skills/sandevistan/SKILL.md)

这里按任务列出 `import sandevistan as sdv` 可直接访问的接口。函数的参数和默认值以当前源码为准。

This reference groups the names exported by `import sandevistan as sdv`. The linked source defines the full signatures and defaults.

## 数据与执行 · Data and execution

| Public API | 用途 / Usage |
| --- | --- |
| [`load`, `MarketData`](../sandevistan/easy.py) | 对齐 CSV/Parquet，可降频，字段以张量形式返回。 / Load, optionally resample, and align long-form data into tensor panels with dates, codes, forward returns, and tradability. |
| [`load_aligned_panels`, `AlignedPanels`, `io`](../sandevistan/io.py) | 直接返回 NumPy 面板和元数据，适合准备主机侧输入。 / Return host-side NumPy panels and metadata. |
| [`TimeframeIndex`, `build_timeframe_index`, `resample_series`, `resample_ohlcv`, `align_to_base`](../sandevistan/timeframe.py) | 在已对齐的张量上建立周期索引、聚合和对齐。 / Index higher timeframes, aggregate series or OHLCV, and align back to the base timeline. |
| [`compute`, `compute_grid`](../sandevistan/runtime.py), [`compute_to_host`](../sandevistan/host.py) | 分别物化普通因子、参数化批次，以及普通因子的 CPU 结果。 / Materialize factors on CUDA, parameter batches on CUDA, or ordinary factor outputs on the CPU. |
| [`CompileConfig`](../sandevistan/partition.py), [`infer_lookback`](../sandevistan/lookback.py), [`inspect_plan`, `inspect_code`, `clear_cache`](../sandevistan/codegen.py), [`clear_cuda_graph_cache`](../sandevistan/_cuda_graph.py) | 配置、查看计算阶段与代码，检查预热长度或清理缓存。 / Configure or inspect compilation, infer hard lookback, or clear code and CUDA Graph caches. |

## 评估、调度与回测 · Evaluation, scheduling, and backtesting

| Public API | 用途 / Usage |
| --- | --- |
| [`grid_search`, `eval_factors`, `EvalFactorsResult`](../sandevistan/runtime.py) | 在单卡评估一个参数网格或一组命名因子。 / Evaluate parameter combinations or a named set of factors on one GPU. |
| [`cs_ic`, `GridSearchResult`, `SliceMetrics`](../sandevistan/eval.py) | 按截面计算 Pearson/Spearman IC，读取逐期 IC 或按切片汇总。 / Compute cross-sectional Pearson or Spearman IC and inspect daily or slice metrics. |
| [`combine_factors`](../sandevistan/combine.py) | 等权或使用滞后的历史 IC 权重合成因子。 / Combine factors using equal weights or lagged historical IC weights. |
| [`cluster_grid_search`, `cluster_eval_factors`, `ClusterGridResult`](../sandevistan/cluster.py) | 在 Ray GPU Actor 上运行参数轴或因子构造函数，可将摘要写入 `.npy`。 / Distribute Cartesian grids or named builders to Ray GPU actors, with optional `.npy` summary output. |
| [`quick_backtest`, `StrategyReport`](../sandevistan/easy.py) | 从 `MarketData` 和分数做组合回测，用 `.show()` 查看，用 `.to_dataframe()` 导出（需 pandas）。 / Backtest a score against `MarketData`. Use `.show()` or export with `.to_dataframe()` (pandas required). |
| [`backtest`, `PortfolioConfig`, `BacktestResult`, `BacktestMetrics`](../sandevistan/backtest.py) | 从对齐的分数、收益标签和可交易掩码运行底层组合回测。 / Run the lower-level portfolio simulator from aligned scores, forward returns, and an optional tradability mask. |

### 参数与结果 · Parameters and results

- `compute_grid(expr, params)` 与 `grid_search(expr, params, forward_returns)` 接收等长的一维参数向量。同一下标描述一组组合。`compute_grid` 返回 `[P, T, N]`。 / These single-GPU calls accept equal-length vectors with one combination per position. `compute_grid` returns `[P, T, N]`.
- `grid_search(..., metrics=("ic",))` 的逐期 IC 在 `result.daily_ic`，默认全区间的均值与 ICIR 在 `result.ic_slices["all"]`。使最终结果适合作为单个融合阶段输出的 Pearson-only 网格可使用在线 IC，自动选择还会考虑显存。 / Read daily IC in `result.daily_ic` and the default full-slice mean IC and ICIR in `result.ic_slices["all"]`. Online IC can avoid a `[P, T, N]` output buffer for eligible Pearson-only, single fused output-stage plans. The automatic policy also considers available memory.
- `cluster_grid_search(builder, params, data_source, num_gpus=2)` 以主机侧参数轴展开笛卡尔积。构造函数在 Actor 内从 `data.close` 等本地输入建立表达式。数据源可以是文件，或 `{"inputs": {"close": close_on_host}, "fwd_ret": returns_on_host}`。跨节点使用每个 Actor 都能读取的路径。 / Ray expands the host parameter axes as a Cartesian product. Build expressions with worker-local data. Pass file sources or host arrays in the shown mapping, with worker-readable paths across nodes.
- 多卡返回的 `summary` 按 `param_names`、`slice_names`、`metric_names` 排列。IC 列为平均 IC。 / Multi-GPU `summary` axes follow `param_names`, `slice_names`, and `metric_names`. IC columns contain mean IC. For factor evaluation the first axis follows the caller's factor order.

## 因子与算子 · Factors and operators

以下算子由 [`sandevistan.ir`](../sandevistan/ir.py) 定义并在包级导出。[`ALPHA101`](../sandevistan/alpha101.py) 是命名因子构造函数字典。

The operators below are package exports defined in the linked IR module. The Alpha101 collection maps names to factor builders.

| Family / 类别 | Public names |
| --- | --- |
| Expressions / 表达式 | `Expr`, `Param`, `param`, `ALPHA101` |
| Elementwise / 逐元素 | `abs`, `exp`, `log`, `sqrt`, `sign`, `power`, `signedpower`, `minimum`, `maximum`, `where`, `eq`, `ne`, `gt`, `ge`, `lt`, `le`, `logical_and`, `logical_or`, `logical_not` |
| Time series / 时序变换 | `delay`, `shift`, `diff`, `pct_change`, `ffill`, `cummax`, `drawdown` |
| Rolling / 滚动窗口 | `rolling_sum`, `rolling_mean`, `rolling_min`, `rolling_max`, `rolling_std`, `rolling_prod`, `rolling_cov`, `rolling_corr`, `ts_argmin`, `ts_argmax`, `ts_rank`, `decay_linear` |
| Stateful indicators / 有状态指标 | `ema`, `ewm_mean`, `ewm_var`, `ewm_std`, `rsi`, `macd`, `trange`, `atr`, `bbands` |
| Cross-section / 截面 | `cs_rank`, `cs_zscore`, `cs_demean`, `cs_scale`, `cs_winsorize`, `cs_neutralize` |

包级名称以 [`sandevistan.__all__`](../sandevistan/__init__.py) 为准。 / See the package initializer for the canonical export list.

## 研究边界 · Research constraints

- `load()` 使用提供的价格。跨日研究根据交易口径预处理复权。 / `load()` uses the supplied prices. Apply any corporate-action adjustment required by the study before loading.
- `delay`、`shift` 和 `rolling_*` 的窗口使用静态整数。MACD 等支持 `Param` 的指标可以做参数搜索。 / Use static integer windows for `delay`, `shift`, and `rolling_*`. Sweep parameters only where the operator accepts `Param`.
- `tradable_mask` 是布尔面板，对买卖方向使用同一规则。 / `tradable_mask` is a boolean panel applied symmetrically to buys and sells.
