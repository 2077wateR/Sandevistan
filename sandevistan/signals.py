"""GPU trading from entry/exit signals, independent of cross-sectional selection."""

import math
from dataclasses import dataclass

import torch
import triton

from ._signals_triton import (
    STATE_ROWS,
    _execute_signals,
    _signal_moments,
    _signal_totals,
)
from .backtest import (
    BacktestMetrics,
    BacktestResult,
    _is_real,
    _metrics,
    _validate_integer,
)

_BLOCK = 128
_STATS = 7


@dataclass(frozen=True)
class SignalResult:
    """Portfolio metrics and round trips. Event codes are indexed by execution day."""

    portfolio: BacktestResult
    trades: dict[str, torch.Tensor]
    events: torch.Tensor | None


def _summarize(totals, assets, events=None, annual_periods=252):
    days = (totals.shape[-1] - _STATS) // 2
    value, volume, stats = totals.split((days, days, _STATS), dim=-1)
    before = torch.cat((torch.full_like(value[..., :1], assets), value[..., :-1]), dim=-1)
    daily = (value - before) / before
    # We already know absolute marked equity. Recompounding rounded daily
    # returns would introduce a batch-dependent drift on long paths.
    equity = value / assets
    turnover = volume / before
    moments = totals.new_empty((len(daily), 3))
    with torch.cuda.device(totals.device):
        _signal_moments[(len(daily),)](daily, turnover, moments, days, WIDTH=256, enable_fp_fusion=False)
    summary = BacktestMetrics(*_metrics(daily, turnover, equity, annual_periods, moments=moments.unbind(-1)))
    portfolio = BacktestResult(equity, daily.cumsum(-1), daily, turnover, {"all": summary})
    count, wins, losses, gains, costs, durations, opened = stats.unbind(-1)
    # Undefined ratios stay missing (no exits, no winners or no losers).
    missing = torch.full_like(count, torch.nan)
    trades = {
        "trade_count": count,
        "trade_win_rate": torch.where(count > 0, wins / count, missing),
        "payoff_ratio": torch.where((wins > 0) & (losses > 0), (gains / wins) / (costs / losses), missing),
        "avg_hold_days": torch.where(count > 0, durations / count, missing),
        "open_positions": opened,
    }
    return SignalResult(portfolio, trades, events)


def _run_signals(signal, close, terminal, mask, rules, start, lag, *, capture=False, annual_periods=252):
    """All prices except the final settlement share the indicator input panel."""
    t, n = close.shape
    batch, days = len(rules), t - start
    tiles = triton.cdiv(n, _BLOCK)
    size = 2 * days + _STATS
    device = close.device
    partials = torch.empty((batch, size, tiles), dtype=torch.float64, device=device)
    totals = torch.empty((batch, size), dtype=torch.float64, device=device)
    events = torch.empty((batch, days, n), dtype=torch.uint8, device=device) if capture else None
    from ._grid_tiles import FactorTiles, day_blocks

    with torch.cuda.device(device):
        tiled = isinstance(signal, FactorTiles)
        state = close.new_empty((batch, STATE_ROWS, n)) if tiled else mask
        # Lag shifts the observation calendar, never the clock used for risk checks.
        origin = start - lag
        blocks = day_blocks(t - lag, origin) if tiled else [(origin, t - lag)]
        for left, right in blocks:
            action = signal.block(left, right) if tiled else signal
            if left >= origin:
                _execute_signals[(tiles, batch)](
                    action, close, terminal, mask, rules, partials, events if capture else mask,
                    t, n, start, lag, tiles, action.stride(0), state, left - origin, right - origin,
                    BLOCK=_BLOCK, CAPTURE=capture, TILED=tiled, num_warps=4, enable_fp_fusion=False,
                )
            del action
        _signal_totals[(batch * size,)](partials, totals, tiles, WIDTH=triton.next_power_of_2(tiles),
                                        num_warps=1, enable_fp_fusion=False)
    return _summarize(totals, n, events, annual_periods)


@torch.no_grad()
def signal_backtest(buy, sell, close, *, tradable_mask=None, fee_rate=0.001, lag=1, stop_loss=0.,
                    take_profit=0., max_hold_days=0, start=0, annual_periods=252, capture_events=True):
    """Backtest positive buy/sell conditions on CUDA, with equal initial cash per asset.

    Pass [T,N] close prices and matching [T,N] or [P,T,N] conditions. Each
    parameter row is independent. Output always has a leading batch dimension.
    The final close only marks equity. start is the first execution row. Lag
    is zero or one and applies to signals and price stops. Only blocked exits
    are queued. Zero disables a stop or holding limit. On a conflict the exit
    wins. Events contain 0 (none), 1 (buy), 2 (sell), 3 (loss), 4 (profit)
    or 5 (expiry) for each execution row from start through T-2.
    """
    _validate_integer(start, "start", 0)
    _validate_integer(lag, "lag", 0)
    _validate_integer(annual_periods, "annual_periods", 1)
    _validate_integer(max_hold_days, "max_hold_days", 0)
    if lag > 1 or max_hold_days > 1_000_000:
        raise ValueError("lag must be 0 or 1 and max_hold_days must be <= 1000000")
    if (not all(_is_real(v) and math.isfinite(v) and v >= 0 for v in (fee_rate, stop_loss, take_profit))
            or fee_rate >= 1 or stop_loss > 1):
        raise ValueError("Require 0 <= fee_rate < 1, 0 <= stop_loss <= 1 and finite take_profit >= 0")
    if not isinstance(capture_events, bool):
        raise TypeError("capture_events must be a bool")
    if not (isinstance(close, torch.Tensor) and close.is_cuda and close.ndim == 2
            and close.is_floating_point() and close.shape[1] > 0 and len(close) > start + 1):
        raise ValueError("close must be a floating CUDA [T,N] panel with at least one settlement after start")
    if not all(isinstance(v, torch.Tensor) and v.device == close.device and v.ndim in (2, 3)
               and v.shape[-2:] == close.shape and not v.is_complex() for v in (buy, sell)) or buy.shape != sell.shape:
        raise ValueError("buy and sell must have matching [T,N] or [P,T,N] shapes on the close device")
    if buy.ndim == 2:
        buy, sell = buy[None], sell[None]
    if not 0 < len(buy) <= 65535:
        raise ValueError("signals require 1 to 65535 parameter rows")
    if tradable_mask is None:
        tradable_mask = torch.ones_like(close, dtype=torch.bool)
    elif not (isinstance(tradable_mask, torch.Tensor) and tradable_mask.device == close.device
              and tradable_mask.shape == close.shape and tradable_mask.dtype == torch.bool):
        raise ValueError("tradable_mask must be a bool [T,N] panel on the close device")
    buy, sell = buy[:, :-1], sell[:, :-1]
    signal = torch.where(sell.isfinite() & (sell > 0), -1, (buy.isfinite() & (buy > 0)).to(torch.int8))
    rules = torch.tensor([[stop_loss, take_profit, max_hold_days, fee_rate]], device=close.device,
                         dtype=torch.float64).repeat(len(buy), 1)
    close = close.contiguous()
    return _run_signals(signal.contiguous(), close[:-1], close[-1], tradable_mask[:-1].contiguous(),
                        rules, start, lag, capture=capture_events, annual_periods=annual_periods)
