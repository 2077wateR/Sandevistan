"""High-level market data and strategy workflows."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from ._labels import ReturnLabel
from ._slices import _date_window
from ._strategy_report import StrategyReport
from .backtest import backtest
from .io import AggName, SessionMode, _DAY_NS, _MINUTE_NS, _PANEL_FIELDS, _parse_freq, load_aligned_panels
from .ir import Expr
from .lookback import infer_lookback
from .partition import CompileConfig
from .runtime import compute


@dataclass(eq=False)
class MarketData:
    """Aligned market panels and metadata for strategy calculations.

    Input panels are available by field name, for example ``data.close`` or
    ``data["close"]``. Assign ``annual_periods`` to override the inferred value.
    """

    dates: np.ndarray
    codes: np.ndarray
    inputs: dict[str, torch.Tensor]
    fwd_ret: torch.Tensor
    tradable_mask: torch.Tensor
    annual_periods: int
    fwd_horizon: int = 1
    price_mode: Literal["close_to_close", "next_open_to_open"] = "close_to_close"

    def __post_init__(self):
        if isinstance(self.fwd_ret, torch.Tensor):
            ReturnLabel(self.fwd_horizon, self.price_mode).attach(self.fwd_ret)

    def __getitem__(self, name: str) -> torch.Tensor:
        return self.inputs[name]

    def __getattr__(self, name: str) -> torch.Tensor:
        try:
            return object.__getattribute__(self, "inputs")[name]
        except KeyError:
            raise AttributeError(f"MarketData has no field {name!r}") from None

    @property
    def device(self) -> torch.device:
        return self.fwd_ret.device


def _infer_annual_periods(dates: np.ndarray, freq: str | None = None, session: SessionMode = "calendar") -> int:
    _, width = _parse_freq(freq)
    if width is not None:
        if width >= _DAY_NS:
            return max(1, round(252 * _DAY_NS / width))
        return 252 * max(1, round(240 * _MINUTE_NS / width))
    original = np.asarray(dates)
    calendar = original.astype("datetime64[ns]", copy=False)
    if np.isnat(calendar).any() or (original.dtype.kind == "M" and
                                   not np.array_equal(calendar.astype(original.dtype, copy=False), original)):
        raise ValueError("dates must be representable as valid nanosecond timestamps")
    if len(calendar) < 2:
        return 252
    hour_ns = 3_600_000_000_000
    gaps = np.diff(calendar).astype(np.int64)
    if (gaps <= 0).any():
        raise ValueError("dates must be valid and strictly increasing to infer annual_periods")
    interval_ns = np.median(gaps)
    if interval_ns >= 12 * hour_ns:
        return 252
    return 252 * max(1, round(4 * hour_ns / interval_ns))


def load(
    sources: str | Path | Sequence[str | Path],
    *,
    fields: Sequence[str] = _PANEL_FIELDS,
    date_col: str | None = None,
    code_col: str = "code",
    column_map: Mapping[str, str] | None = None,
    freq: str | None = None,
    session: SessionMode = "calendar",
    agg_map: Mapping[str, AggName] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    fwd_horizon: int = 1,
    price_mode: Literal["close_to_close", "next_open_to_open"] = "close_to_close",
    cache_dir: str | Path | None = ".sdv_cache",
    date_partitioned: bool = False,
    device: str | torch.device = "cuda",
) -> MarketData:
    """Align CSV/Parquet sources and put the available requested panels on a device.

    Timestamp names and the ``vol`` alias are inferred per source by default.
    The price used for return labels and volume used for tradability are read
    even if they are omitted from ``fields``. Pass ``freq`` to aggregate bars
    before alignment and to set the annualization from the target frequency.
    """
    panels = load_aligned_panels(
        sources, fields=fields, date_col=date_col, code_col=code_col,
        column_map=column_map, auto_column_map=column_map is None, allow_missing_fields=True,
        freq=freq, session=session, agg_map=agg_map,
        start_date=start_date, end_date=end_date, fwd_horizon=fwd_horizon,
        price_mode=price_mode, cache_dir=cache_dir, date_partitioned=date_partitioned,
    )

    def to_tensor(array: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
        # The cache uses read-only memory maps. A CPU tensor must have writable backing storage.
        return torch.as_tensor(np.require(array, requirements=["C", "W"]), dtype=dtype, device=device)

    return MarketData(
        dates=panels.dates,
        codes=panels.codes,
        inputs={name: to_tensor(array, torch.float32) for name, array in panels.inputs.items()},
        fwd_ret=to_tensor(panels.fwd_ret, torch.float32),
        tradable_mask=to_tensor(panels.tradable_mask, torch.bool),
        annual_periods=_infer_annual_periods(panels.dates, freq=freq, session=session),
        fwd_horizon=int(fwd_horizon), price_mode=price_mode,
    )


def _first_score_row(scores: torch.Tensor | np.ndarray, first: int, stop: int) -> int:
    # Probe in time order without a second full-panel finite mask.
    tile = max(1, 1_048_576 // scores.shape[1])
    for offset in range(first, stop, tile):
        block = scores[offset:min(offset + tile, stop)]
        if isinstance(block, torch.Tensor):
            valid = torch.isfinite(block).any(dim=-1).nonzero(as_tuple=True)[0]
        else:
            valid = np.flatnonzero(np.isfinite(block).any(axis=-1))
        if len(valid):
            return offset + int(valid[0])
    raise ValueError("The requested backtest period has no bars with finite scores after warmup")


def _strategy_slices(index, split_half, slices):
    total = len(index)
    windows = {"前半段": (0, total // 2), "后半段": (total // 2, total)} if split_half and total > 1 else {}
    if slices is not None and not isinstance(slices, Mapping):
        raise TypeError("slices must map names to date ranges, row ranges, or slices")
    for name, bounds in (slices or {}).items():
        if name == "all" or name in windows:
            raise ValueError(f"Slice name {name!r} is reserved for a built-in report window")
        if isinstance(bounds, tuple) and len(bounds) == 2 and any(isinstance(value, str) for value in bounds):
            if not all(isinstance(value, str) for value in bounds):
                raise ValueError(f"Date slice {name!r} requires two date strings")
            bounds = _date_window(index, *bounds)
            if bounds[0] >= bounds[1]:
                raise ValueError(f"Date slice {name!r} has no bars in the backtest period")
        windows[name] = bounds
    return windows


def quick_backtest(
    signal: Expr | torch.Tensor | np.ndarray,
    data: MarketData,
    *,
    start: str | None = None,
    end: str | None = None,
    end_mode: Literal["settled", "signal"] = "settled",
    mode: Literal["top_k", "quantiles", "long_short"] = "top_k",
    top_k: int = 30,
    top_pct: float | None = None,
    long_pct: float | None = None,
    short_pct: float | None = None,
    quantiles: int = 10,
    rebalance_every: int = 1,
    return_mode: Literal["daily", "rebalance"] = "daily",
    fee_rate: float = 0.001,
    annual_periods: int | None = None,
    split_half: bool = True,
    slices: Mapping[str, tuple[str, str] | tuple[int, int] | slice] | None = None,
    compute_dtype: Literal["float32", "float64"] = "float32",
) -> StrategyReport:
    """Evaluate a score panel or CUDA expression and report a dated backtest.

    Expressions are computed on the original data so preceding bars warm up
    stateful calculations. Without an explicit ``start``, trading begins at
    the first finite score row after the expression's hard lookback. Date-only
    ends include the full day. By default returns settling after an explicit
    end are masked as in load(end_date=...). Use end_mode="signal" to retain
    those labels. Multi-bar labels require return_mode="rebalance" and a
    matching rebalance_every. Date slices intersect the trading window, and
    integer slices are relative to that window. In top-k mode, ``top_pct``
    replaces the fixed count when supplied. In long-short mode, pass both
    ``long_pct`` and ``short_pct`` to specify the top and bottom fractions.
    """
    if end_mode not in ("settled", "signal"):
        raise ValueError("end_mode must be 'settled' or 'signal'")
    label = ReturnLabel(data.fwd_horizon, data.price_mode)
    label.check_portfolio(return_mode, rebalance_every)
    calendar = data.dates.astype("datetime64[ns]", copy=False).view(np.int64)
    first, stop = _date_window(calendar, start, end)
    if first >= stop:
        raise ValueError("The requested backtest period has no market bars")

    lookback = 0
    if isinstance(signal, Expr):
        if start is None:
            lookback = infer_lookback(signal)
        if lookback >= stop:
            raise ValueError("The requested backtest period has no bars after warmup")
        scores = compute(signal, config=CompileConfig(compute_dtype=compute_dtype))
    elif isinstance(signal, (torch.Tensor, np.ndarray)):
        scores = signal
    else:
        raise TypeError("signal must be an Expr, torch.Tensor or NumPy array")
    if scores.shape != data.fwd_ret.shape or scores.ndim != 2:
        raise ValueError("signal must match the market data's [time, asset] shape")
    if start is None:
        first = _first_score_row(scores, lookback, stop)

    window = slice(first, stop)
    selected = _strategy_slices(calendar[window], split_half, slices)
    returns = data.fwd_ret[window]
    if end is not None and end_mode == "settled":
        returns = returns.clone() if isinstance(returns, torch.Tensor) else returns.copy()
        returns[-label.delay:] = float("nan")
    result = backtest(
        scores[window], returns, return_mode=return_mode, mode=mode, quantiles=quantiles,
        top_k=top_k if mode == "top_k" and top_pct is None else None,
        top_pct=top_pct if mode == "top_k" else None,
        long_pct=long_pct, short_pct=short_pct,
        rebalance_every=rebalance_every, tradable_mask=data.tradable_mask[window], fee_rate=fee_rate,
        annual_periods=data.annual_periods if annual_periods is None else annual_periods, slices=selected,
    )
    return StrategyReport(raw=result, dates=data.dates[window], mode=mode)
