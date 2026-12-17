"""NumPy-style lazy factor expressions backed by PyTorch and Triton."""

import sys as _sys

from . import io
from ._cuda_graph import clear as clear_cuda_graph_cache
from ._remote_cuda import RemoteGPU
from .backtest import BacktestMetrics, BacktestResult, PortfolioConfig, backtest
from .signals import SignalResult, signal_backtest
from .codegen import clear_cache, inspect_code, inspect_plan
from .combine import combine_factors
from .eval import GridSearchResult, SliceMetrics, cs_ic
from .io import AlignedPanels, load_aligned_panels
from .ir import (
    Expr, Param, abs, atr, bbands, cross_down, cross_up, cs_demean, cs_neutralize, cs_rank, cs_scale, cs_winsorize, cs_zscore, cummax, decay_linear, delay, diff, drawdown, ema, eq,
    ewm_mean, ewm_std, ewm_var, exp, ffill, ge, gt, le, log, logical_and, logical_not, logical_or, lt,
    macd, maximum, minimum, ne, param, pct_change, power,
    rolling_corr, rolling_cov, rolling_max, rolling_mean, rolling_min, rolling_prod, rolling_std, rolling_sum, rsi, shift,
    sign, signedpower, sqrt, trange, ts_argmax, ts_argmin, ts_rank, where,
)
from .lookback import infer_lookback
from .partition import CompileConfig
from .runtime import EvalFactorsResult, compute, compute_grid, eval_factors, grid_search
from .easy import MarketData, StrategyReport, load, quick_backtest
from .cluster import ClusterGridResult, cluster_eval_factors, cluster_grid_search
from .host import compute_to_host
from .timeframe import TimeframeIndex, align_to_base, build_timeframe_index, resample_ohlcv, resample_series

from .alpha101 import ALPHA101

if _sys.platform == "win32":
    from ._remote_windows import configure_triton as _configure_triton

    _configure_triton()

__all__ = [
    "ALPHA101", "AlignedPanels", "BacktestMetrics", "BacktestResult", "PortfolioConfig", "backtest", "io", "load_aligned_panels",
    "MarketData", "StrategyReport", "load", "quick_backtest",
    "ClusterGridResult", "RemoteGPU", "cluster_eval_factors", "cluster_grid_search",
    "SignalResult", "signal_backtest",
    "CompileConfig", "EvalFactorsResult", "Expr", "GridSearchResult", "Param", "SliceMetrics", "TimeframeIndex", "abs", "align_to_base", "atr", "bbands", "build_timeframe_index", "clear_cache", "clear_cuda_graph_cache",
    "combine_factors", "compute", "compute_grid", "compute_to_host", "cross_down", "cross_up", "cs_demean", "cs_ic", "cs_neutralize",
    "cs_rank", "cs_scale", "cs_winsorize", "cs_zscore", "cummax", "decay_linear", "delay", "diff", "drawdown", "ema",
    "eq", "eval_factors", "ewm_mean", "ewm_std", "ewm_var", "exp", "ffill", "ge", "gt",
    "grid_search", "infer_lookback", "inspect_code", "inspect_plan", "le", "log", "logical_and", "logical_not", "logical_or", "lt", "macd", "maximum", "minimum",
    "ne", "param", "pct_change", "power",
    "resample_ohlcv", "resample_series", "rolling_corr", "rolling_cov", "rolling_max", "rolling_mean",
    "rolling_min", "rolling_prod", "rolling_std", "rolling_sum", "rsi", "shift", "sign", "signedpower", "sqrt", "trange", "ts_argmax", "ts_argmin", "ts_rank", "where",
]
