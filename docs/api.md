# Sandevistan Python API

[中文首页](../README_ZH.md) · [English home](../README.md) · [Architecture / 架构](architecture.md) · [Agent Skill](../.agents/skills/sandevistan/SKILL.md)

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
| [`quick_backtest`, `StrategyReport`](../sandevistan/easy.py) | 从 `MarketData` 和分数做组合回测，用 `.show(csv_path=...)` 查看并导出汇总 CSV，或用 `.to_dataframe()` 导出日序列（需 pandas）。 / Backtest a score against `MarketData`. Use `.show(csv_path=...)` to print and export the summary, or `.to_dataframe()` for the time series (pandas required). |
| [`backtest`, `PortfolioConfig`, `BacktestResult`, `BacktestMetrics`](../sandevistan/backtest.py) | 从对齐的分数、收益标签和可交易掩码运行底层组合回测。 / Run the lower-level portfolio simulator from aligned scores, forward returns, and an optional tradability mask. |
| [`signal_backtest`, `SignalResult`](../sandevistan/signals.py) | 在 CUDA 上逐标的回测买卖信号、风控规则和成交事件。 / Simulate per-instrument signals, exit rules and fills on CUDA. |

### 条件交易 · Signal trading

```python
import torch
import sandevistan as sdv

close = torch.tensor([9., 10., 11., 12., 9.5, 9., 10.], device="cuda")[:, None]
buy, sell = sdv.compute((sdv.cross_up(close, 10), sdv.cross_down(close, 10)))
run = sdv.signal_backtest(buy, sell, close, fee_rate=0.0003, lag=1)
print(run.events[0, :, 0].tolist())  # [0, 0, 0, 1, 0, 2]
print(run.trades["trade_count"].item())  # 1
```

`close` 和可选布尔掩码 `tradable_mask` 的形状为 `[T,N]`。买卖信号形状相同，取 `[T,N]` 或 `[P,T,N]`，有限正值触发。每只标的初始资金等额，空仓只买入，持仓只卖出。冲突时卖出优先。默认 `lag=1`，按次日收盘成交，最后一个收盘价只结算。止损 `stop_loss`、止盈 `take_profit` 按相对入场价格的小数幅度设置，`max_hold_days` 按交易日计。三项默认关闭。详见 [Studio 执行口径](../studio/README.md#条件交易与成交明细)。

Use CUDA tensors for all panels. Each instrument starts with the same cash and compounds independently. Supply matching entry and exit signals (finite, positive values trigger) on panels of shape `[T,N]` or `[P,T,N]` and prices of shape `[T,N]`. An exit overrides a simultaneous entry. An unavailable order is skipped on entry and carried forward on exit. Signals and price stops execute at the next close by default. The final close only marks the account. The optional holding limit counts rows since the fill and takes effect without an extra lag.

`run.portfolio` 保留批次维度，`run.trades` 提供 `trade_count`、`trade_win_rate`、`payoff_ratio`、`avg_hold_days` 和 `open_positions`。前四项只统计已平仓交易。 / The portfolio always retains its batch dimension. Trade statistics exclude open lots except for the open count. Undefined ratios are NaN. Events have shape `[P,T-start-1,N]` and codes 0 (none), 1 (buy), 2 (sell), 3 (stop loss), 4 (take profit), 5 (expiry). Use `capture_events=False` to omit them.

### 参数与结果 · Parameters and results

- `compute_grid(expr, params)` 与 `grid_search(expr, params, forward_returns)` 接收等长的一维参数向量。同一下标描述一组组合。`compute_grid` 返回 `[P, T, N]`。 / These single-GPU calls accept equal-length vectors with one combination per position. `compute_grid` returns `[P, T, N]`.
- `grid_search(..., metrics=("ic",))` 的逐期 IC 在 `result.daily_ic`，默认全区间的均值与 ICIR 在 `result.ic_slices["all"]`。使最终结果适合作为单个融合阶段输出的 Pearson-only 网格可使用在线 IC，自动选择还会考虑显存。 / Read daily IC in `result.daily_ic` and the default full-slice mean IC and ICIR in `result.ic_slices["all"]`. Online IC can avoid a `[P, T, N]` output buffer for eligible Pearson-only, single fused output-stage plans. The automatic policy also considers available memory.
- `cluster_grid_search(builder, params, data_source, num_gpus=2)` 以主机侧参数轴展开笛卡尔积。构造函数在 Actor 内从 `data.close` 等本地输入建立表达式。数据源可以是文件，或 `{"inputs": {"close": close_on_host}, "fwd_ret": returns_on_host}`。跨节点使用每个 Actor 都能读取的路径。 / Ray expands the host parameter axes as a Cartesian product. Build expressions with worker-local data. Pass file sources or host arrays in the shown mapping, with worker-readable paths across nodes.
- 多卡返回的 `summary` 按 `param_names`、`slice_names`、`metric_names` 排列。IC 列为平均 IC。 / Multi-GPU `summary` axes follow `param_names`, `slice_names`, and `metric_names`. IC columns contain mean IC. For factor evaluation the first axis follows the caller's factor order.

### 本机与多台远端 · Direct GPU grids

`cluster_grid_search(..., local_devices=[0, 1])` 在 Linux 或[原生 Windows](windows.md) 上直连两张本机 GPU。编号以 PyTorch 可见顺序为准。每张卡单独加载输入，构造函数应始终生成同一表达式。输出顺序与原笛卡尔积一致。

Pass `local_devices=[0, 1]` for two visible local GPUs without Ray. Each device holds its own data and builds the same expression. To mix local and SSH devices, set both `local_devices` and `remote_gpu`.

`cluster_grid_search(..., remote_gpu=sdv.RemoteGPU("user@host"))` 通过 SSH 运行参数网格。向 `remote_gpu` 传入两个目标组成的列表，可以使用两台远端，也可以指定同一台远端的 `device=0` 和 `device=1`，与本机一起计算。可按目标指定 `platform="linux"`（默认）、`"wsl"` 或 `"windows"`。同时省略 `local_devices` 和 `remote_gpu` 时使用 Ray。详见[三机示例和限制](remote-grid.md)和[本机版本表](compatibility.md)。

Pass one `RemoteGPU` or a nonempty sequence to `remote_gpu`. The controller compiles kernels and sends required data to each trusted target. The GPU count is the selected local count (one by default) plus the target count. See the [three-host example and requirements](remote-grid.md) and [version matrix](compatibility.md). Omitting both arguments retains the Ray path.

对允许保留输入的 Linux、WSL 或原生 Windows 远端可设置 `RemoteGPU(..., cache=True)`，按内容复用行情和内核并增量同步。指定 `scheduling="auto"` 后，工作量较小时可能只使用本机。第一张本机显卡的 `worker_stats` 中可查看 `scheduling`，各远端项的 `transfer` 记录传输量和缓存统计。详见[缓存和调度说明](remote-grid.md#可选的远端缓存和智能调度)。

Use `RemoteGPU(..., cache=True)` only on trusted Linux, WSL or native Windows targets that may retain inputs and kernels. Use `scheduling="auto"` for cost-based selection before SSH. The first local entry in `worker_stats` records the scheduling decision. Each participating remote entry includes transfer and reuse statistics.

### 多空选股比例 · Long and short selection

在 `backtest`、`quick_backtest` 或 `PortfolioConfig` 中设置 `mode="long_short", long_pct=0.10, short_pct=0.15`，即可做多前 10%、做空后 15%。Python 接口要求同时传入两个正数，步长为 0.0001，合计不超过 1。省略两者时仍按 `quantiles` 取最高和最低两组。Studio 填写百分数 10 和 15，默认各 20%。

Pass `mode="long_short", long_pct=0.10, short_pct=0.15` to `backtest`, `quick_backtest` or `PortfolioConfig` to go long the top 10% and short the bottom 15%. Supply both as positive multiples of 0.0001 that sum to at most 1, or omit both to use the outer quantile groups. Studio accepts 10 and 15 for this example and defaults to 20 on each side.

每次调仓按有限因子值且可交易的标的数计算。多头数量向下取整，有候选时至少取一只。空头数量向上取整且不超过剩余数量。两侧独立等权，停牌仓位继续锁定。仅一只候选时只选入多头。

At each rebalance, count tradable names with finite scores. Round the long count down, selecting at least one when available. Round the short count up and cap it at the remaining count. Each side is equally weighted after reserving its locked positions. A single eligible name goes to the long side only.

### 时间与收益口径 · Timing and returns

- `load` 和 `load_aligned_panels` 默认按行过滤日期。`date_partitioned=True` 只适用于保证分区正确的按日文件。`cn_a` 日内分箱采用上海时间，包含 09:25–11:30、13:00–15:00。 / Date filters use row timestamps. Only enable filename pruning for guaranteed daily partitions. Intraday A-share sessions use Shanghai time and include both endpoints.
- `combine_factors` 直接使用 `data.fwd_ret` 时，`lag=None` 取收盘标签的 h 或次开盘标签的 h+1。手工生成、切片或复制的收益要显式给出足够的滞后期。 / Use the unmodified label tensor from `load` to infer the minimum IC lag. Set an explicit lag on external, sliced or copied labels.
- `quick_backtest` 默认按结算边界处理 `end`。`end_mode="signal"` 允许标签跨过截止日。`slices` 按行归属指标，不会单独重算标签。报表保留 `all` 和启用的半段名称。 / The default end masks unsettled returns. The signal mode keeps forward labels. Slices group signal rows and do not recompute labels. Strategy reports reserve built-in window names.
- 逐行组合收益使用单期标签。多期标签仅能配合 `return_mode="rebalance"` 和等于标签跨度的 `rebalance_every` 使用。原始张量或数组不携带跨度时需由调用方保证。 / Daily portfolios require one-bar returns. Multi-bar labels require the matching rebalance interval and rebalance mode. Callers supplying raw arrays are responsible for label timing.
- 集群组合指标默认继承数据源的 `annual_periods`。传入的 `PortfolioConfig` 优先。用数组构造数据源时，可显式传入 `fwd_horizon`、`price_mode` 和 `annual_periods`。 / Cluster portfolios inherit annualization from the source unless a portfolio configuration is supplied. Set horizon and price convention on raw array mappings.

## 网格指标与导出 · Grid metrics and export

`slices` 接受命名的整数区间 `(start, stop)`、单位步长的 Python `slice` 及日期字符串区间。日期结束边界包含当日全部数据。单卡 `grid_search` 传 `dates=data.dates`，`eval_factors` 可直接从 `data` 读取日历，集群入口读取数据源中的日历。

`slices` accepts named half-open row ranges, unit-step Python slices, or date-string pairs. A date-only end includes the entire day. Pass `dates=data.dates` to `grid_search`. Named factor evaluation can use the calendar from `data`, and cluster calls use the calendar in the source.

| `metrics` | `field_names` |
| --- | --- |
| `"ic"` | `ic_mean`, `ic_std`, `icir`, `ic_win_rate`, `valid_days` |
| `"rank_ic"` | `rank_ic_mean`, `rank_ic_std`, `rank_icir`, `rank_ic_win_rate`, `rank_valid_days` |
| `"top_k"`, `"long_short"`, `"portfolio"` | `annual_return`, `annual_vol`, `sharpe`, `max_drawdown`, `calmar`, `avg_turnover`, `win_rate` |

`result.field("sharpe", "样本外")` 返回指定区间的 NumPy 数组。集群结果省略区间名可取得包含全部区间的视图，也可用 `result.sharpe`。单卡省略区间名时查询 `"all"`。使用自定义切片时，按 `result.slice_names` 选取区间。

Use `result.field("sharpe", "样本外")` to get a NumPy array for one slice. Cluster results also expose `result.sharpe` and return a view across all slices when the slice name is omitted. Single-device `field()` defaults to the `"all"` slice. Use `result.slice_names` to select a custom slice.

集群默认使用 `summary_fields="full"`，可传 `"compact"` 或指标名序列。原有 `summary` 和 `out_memmap_path` 仍按请求的 metric 顺序保存 IC 均值和夏普。全量及自定义模式的 `field_summary` 由同目录的 `*.fields.npy` 支持，列顺序见 `field_names`。

Cluster calls default to `summary_fields="full"` and accept `"compact"` or a sequence of fields. Legacy `summary` and `out_memmap_path` keep mean IC and Sharpe columns in metric request order. For full or custom selections, disk-backed `field_summary` is written to a sibling `*.fields.npy` with columns in `field_names` order.

```python
result = sdv.grid_search(
    expr, params, data.fwd_ret, dates=data.dates, metrics=("ic", "top_k"),
    slices={"样本外": ("2025-01-01", "2025-12-31")},
)
result.show(sort_by="sharpe", top_n=20, csv_path="outputs/grid.csv")
result.to_csv("outputs/grid_wide.csv", layout="wide", fields=("annual_return", "sharpe"))
```

默认 `show()` 会按可用绩效指标排序，只显示前 20 行。指定 CSV 路径时默认导出全量数据，`csv_scope="filtered"` 保留切片和字段筛选，`"shown"` 只导出展示的行。CSV 默认写入未舍入数值，采用 UTF-8 BOM。除非显式传 `sort_by`，全量和筛选导出保留原始行顺序。长表每行对应一组参数或一个因子及一个切片，宽表用 `切片__字段` 命名列。参数名与报表列同名时，导出列添加 `param__` 前缀。调用 `to_dataframe()` 需安装 pandas。

`show()` ranks rows by an available performance field and displays up to 20 rows by default. With a CSV path, it exports all data by default. Use `csv_scope="filtered"` to keep slice and field selections or `"shown"` for the displayed rows. CSV defaults to unrounded values and a UTF-8 BOM. Full and filtered exports preserve input order unless `sort_by` is supplied. Long layout uses one row per combination or factor per slice. Wide layout prefixes each field with its slice name and `__`. Parameter names that collide with report headings receive a `param__` prefix in the export. Install pandas to use `to_dataframe()`.

完整导出后，若同名扩展文件仍存在，紧凑导出会拒绝覆盖。请换用新路径。 / A compact export refuses to replace a primary file when a matching fields file exists. Choose a new output path.

## 因子与算子 · Factors and operators

以下算子由 [`sandevistan.ir`](../sandevistan/ir.py) 定义并在包级导出。[`ALPHA101`](../sandevistan/alpha101.py) 是命名因子构造函数字典。

The operators below are package exports defined in the linked IR module. The Alpha101 collection maps names to factor builders.

| Family / 类别 | Public names |
| --- | --- |
| Expressions / 表达式 | `Expr`, `Param`, `param`, `ALPHA101` |
| Elementwise / 逐元素 | `abs`, `exp`, `log`, `sqrt`, `sign`, `power`, `signedpower`, `minimum`, `maximum`, `where`, `eq`, `ne`, `gt`, `ge`, `lt`, `le`, `logical_and`, `logical_or`, `logical_not` |
| Time series / 时序变换 | `delay`, `shift`, `diff`, `pct_change`, `cross_up`, `cross_down`, `ffill`, `cummax`, `drawdown` |
| Rolling / 滚动窗口 | `rolling_sum`, `rolling_mean`, `rolling_min`, `rolling_max`, `rolling_std`, `rolling_prod`, `rolling_cov`, `rolling_corr`, `ts_argmin`, `ts_argmax`, `ts_rank`, `decay_linear` |
| Stateful indicators / 有状态指标 | `ema`, `ewm_mean`, `ewm_var`, `ewm_std`, `rsi`, `macd`, `trange`, `atr`, `bbands` |
| Cross-section / 截面 | `cs_rank`, `cs_zscore`, `cs_demean`, `cs_scale`, `cs_winsorize`, `cs_neutralize` |

包级名称以 [`sandevistan.__all__`](../sandevistan/__init__.py) 为准。 / See the package initializer for the canonical export list.

## 研究边界 · Research constraints

- `load()` 使用提供的价格。跨日研究根据交易口径预处理复权。 / `load()` uses the supplied prices. Apply any corporate-action adjustment required by the study before loading.
- `delay`、`shift` 和 `rolling_*` 的窗口使用静态整数。MACD 等支持 `Param` 的指标可以做参数搜索。 / Use static integer windows for `delay`, `shift`, and `rolling_*`. Sweep parameters only where the operator accepts `Param`.
- `tradable_mask` 是布尔面板，对买卖方向使用同一规则。 / `tradable_mask` is a boolean panel applied symmetrically to buys and sells.
