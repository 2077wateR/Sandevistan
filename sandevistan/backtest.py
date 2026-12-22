"""CUDA portfolio construction, transaction costs, and performance metrics."""

from collections.abc import Mapping
from dataclasses import dataclass
import math
from numbers import Integral, Real
from typing import Literal

import numpy as np
import torch
import triton

from . import _backtest_triton as _cuda
from ._labels import label_of

__all__ = ["BacktestMetrics", "BacktestResult", "PortfolioConfig", "backtest"]

_RANK_TILE_ELEMENTS = 512 * 1024
_REBALANCE_TILE_ROWS = 256
_LOCKED_TILE_ELEMENTS = 128 * 1024
_SUMMARY_TILE_ELEMENTS = 1024 * 1024
_TRITON_MASK_MAX_WIDTH = 4096


@dataclass(frozen=True)
class PortfolioConfig:
    """Portfolio allocation and evaluation parameters shared with grid search."""

    quantiles: int = 5
    mode: Literal["quantiles", "long_short", "top_k"] = "quantiles"
    top_k: int | None = None
    top_pct: float | None = None
    rebalance_every: int = 1
    fee_rate: float = 0.001
    annual_periods: int = 252
    return_mode: Literal["daily", "rebalance"] = "daily"
    long_pct: float | None = None
    short_pct: float | None = None

    def __post_init__(self):
        if self.mode not in ("quantiles", "long_short", "top_k"):
            raise ValueError("mode must be 'quantiles', 'long_short', or 'top_k'")
        _validate_integer(self.quantiles, "quantiles", 2)
        _validate_integer(self.rebalance_every, "rebalance_every", 1)
        _validate_integer(self.annual_periods, "annual_periods", 1)
        if self.top_k is not None:
            _validate_integer(self.top_k, "top_k", 1)
        if self.top_pct is not None and (
            not _is_real(self.top_pct) or not 0 < self.top_pct <= 1
        ):
            raise ValueError("top_pct must be in (0, 1]")
        if self.top_k is not None and self.top_pct is not None:
            raise ValueError("specify at most one of top_k and top_pct")
        if self.mode != "top_k" and (self.top_k is not None or self.top_pct is not None):
            raise ValueError("top_k and top_pct require mode='top_k'")
        if self.long_pct is not None or self.short_pct is not None:
            if self.mode != "long_short":
                raise ValueError("long_pct and short_pct require mode='long_short'")
            if _tail_bps(self.long_pct) + _tail_bps(self.short_pct) > 10000:
                raise ValueError("long_pct and short_pct must sum to at most 1")
        if not _is_real(self.fee_rate) or not math.isfinite(self.fee_rate) or self.fee_rate < 0:
            raise ValueError("fee_rate must be finite and nonnegative")
        if self.return_mode not in ("daily", "rebalance"):
            raise ValueError("return_mode must be 'daily' or 'rebalance'")


@dataclass(frozen=True)
class BacktestMetrics:
    annual_return: torch.Tensor
    annual_vol: torch.Tensor
    sharpe: torch.Tensor
    max_drawdown: torch.Tensor
    calmar: torch.Tensor
    avg_turnover: torch.Tensor
    win_rate: torch.Tensor


@dataclass(frozen=True)
class BacktestResult:
    equity_curve: torch.Tensor
    cum_pnl: torch.Tensor
    daily_returns: torch.Tensor
    daily_turnover: torch.Tensor
    summary: dict[str, BacktestMetrics]


def _is_real(value):
    return isinstance(value, Real) and not isinstance(value, bool)


def _tail_bps(value):
    # Use exact integer cutoffs even for fractions like 0.29 at a multiple of 100 names.
    if _is_real(value) and 0 < value < 1:
        bps = round(float(value) * 10000)
        if 0 < bps < 10000 and math.isclose(float(value), bps / 10000, rel_tol=1e-12):
            return bps
    raise ValueError("provide both long_pct and short_pct as fractions in steps of 0.0001")


def _validate_integer(value, name, minimum):
    if not isinstance(value, Integral) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _validate_slices(slices, time):
    windows = {"all": (0, time)}
    if slices is None:
        return windows
    if not isinstance(slices, Mapping):
        raise TypeError("slices must be a mapping from names to slices or (start, stop) pairs")
    for name, window in slices.items():
        if not isinstance(name, str) or not name:
            raise ValueError("slice names must be nonempty strings")
        if isinstance(window, slice):
            if window.step not in (None, 1):
                raise ValueError(f"slice {name!r} must have unit step")
            start = 0 if window.start is None else window.start
            stop = time if window.stop is None else window.stop
        elif isinstance(window, tuple) and len(window) == 2:
            start, stop = window
        else:
            raise ValueError(f"slice {name!r} must be a slice or a (start, stop) pair")
        _validate_integer(start, f"slice {name!r} start", 0)
        _validate_integer(stop, f"slice {name!r} stop", 1)
        if not start < stop <= time:
            raise ValueError(f"slice {name!r} must satisfy 0 <= start < stop <= {time}")
        windows[name] = (int(start), int(stop))
    return windows


def _as_panel(value, name, device, *, mask=False):
    if not isinstance(value, (np.ndarray, torch.Tensor)):
        raise TypeError(f"{name} must be a NumPy array or PyTorch tensor")
    if mask and (
        (isinstance(value, torch.Tensor) and value.dtype != torch.bool)
        or (isinstance(value, np.ndarray) and value.dtype != np.dtype(bool))
    ):
        raise ValueError(f"{name} must have boolean dtype")
    if isinstance(value, np.ndarray):
        if not value.flags.writeable or not value.dtype.isnative or any(s < 0 for s in value.strides):
            value = np.array(value, dtype=value.dtype.newbyteorder("="), copy=True, order="C")
        if not mask and value.dtype.kind not in "fiu":
            raise ValueError(f"{name} must have a real numeric dtype")
        tensor = torch.from_numpy(value)
    else:
        tensor = value.detach()
        if tensor.layout != torch.strided or tensor.is_complex() or (not mask and tensor.dtype == torch.bool):
            raise ValueError(f"{name} must be a strided tensor with a real numeric dtype")
    if tensor.is_cuda and tensor.device != device:
        raise ValueError("all CUDA inputs must be on the same device")
    if not mask and tensor.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        tensor = tensor.to(device=device, dtype=torch.float64)
    return tensor.to(device=device)


def _leg_counts(config):
    if config.mode == "quantiles":
        return int(config.quantiles), int(config.quantiles) + 1
    return 1, 1


def _rank_parameters(config, width):
    k, pct = 0, 0.0
    long_bps = short_bps = 0
    if config.mode == "top_k":
        if config.top_k is not None:
            k = min(int(config.top_k), width)
        else:
            pct = 1.0 / config.quantiles if config.top_pct is None else float(config.top_pct)
    elif config.long_pct is not None:
        long_bps, short_bps = _tail_bps(config.long_pct), _tail_bps(config.short_pct)
    return int(config.quantiles), k, pct, long_bps, short_bps


def _portfolio_workspace_bytes(n, config, *, masked, tile_scale=1):
    """Upper planning allowance for ranking and locking, in addition to output series."""
    legs, groups = _leg_counts(config)
    state_groups = legs if n > _TRITON_MASK_MAX_WIDTH else groups
    if config.mode == "long_short":
        state_groups = 2
    lock_elements = max(_LOCKED_TILE_ELEMENTS * tile_scale, state_groups * n) if masked else 0
    # Rank keys, sort results and segmented sort scratch may coexist.
    return 64 * max(_RANK_TILE_ELEMENTS * tile_scale, 2 * n) + lock_elements * 8


def _rank_tile(factor, mask, descending, *, inverse=True):
    eligible = factor.isfinite()
    if mask is not None:
        eligible.logical_and_(mask)
    count = eligible.sum(dim=-1, dtype=torch.int32).contiguous()
    sentinel = -torch.inf if descending else torch.inf
    candidates = factor.masked_fill(~eligible, sentinel).contiguous()
    indices = candidates.sort(dim=-1, descending=descending, stable=True).indices
    if not inverse:
        return indices, count, count
    ranks = torch.empty_like(indices, dtype=torch.int32)
    width = factor.shape[-1]
    _cuda._inverse_ranks[(count.numel(), triton.cdiv(width, 256))](
        indices, count, ranks, width, BLOCK=256, num_warps=4,
    )
    return indices, count, ranks


def _wide_masked_block():
    # These compiler versions can spill registers in the 1024-column masked kernel.
    return 512 if triton.__version__.startswith(("3.4.", "3.5.", "3.7.")) else 1024


def _wide_masked_tile(
    ranks, counts, fwd_ret, mask, state, gross, turnover, first_day, period, config, rank_parameters,
):
    """Handle arbitrarily wide masked cross-sections in a tiled Triton kernel."""
    combined = config.mode == "long_short"
    legs, out_groups = _leg_counts(config)
    block = _wide_masked_block()
    _cuda._wide_masked_portfolio[(legs, state.shape[0])](
        ranks, counts, fwd_ret, mask, state, gross, turnover,
        state.shape[2], fwd_ret.shape[0], period, first_day, counts.shape[1], out_groups, state.shape[1],
        *rank_parameters, int(config.return_mode == "rebalance"),
        *fwd_ret.stride(), *mask.stride(), COMBINED=combined, BLOCK=block,
        num_warps=8, enable_fp_fusion=False,
    )


@torch.no_grad()
def _portfolio_series(factor, fwd_ret, config, tradable_mask=None, *, tile_scale=1, orders=None):
    """Return float64 CUDA net returns and turnover with the public result shape."""
    if orders is not None:
        # Studio supplies a complete, already masked order for each rebalance.
        # Portfolio state and both output series are always freshly allocated.
        indices = None
        counts, ranks = orders
        time, width = fwd_ret.shape
        batch = len(counts)
        if (tradable_mask is None or config.mode not in ("long_short", "top_k")
                or counts.shape != (batch, triton.cdiv(time, config.rebalance_every))
                or ranks.shape != (*counts.shape, width) or not ranks.is_contiguous()
                or not counts.is_contiguous() or ranks.device != fwd_ret.device or counts.device != fwd_ret.device):
            raise ValueError("Invalid cached portfolio order")
        unbatched = False
    else:
        unbatched = factor.ndim == 2
        factor = factor.unsqueeze(0) if unbatched else factor
        batch, time, width = factor.shape
    period = min(int(config.rebalance_every), time)
    rebalances = triton.cdiv(time, period)
    legs, groups = _leg_counts(config)
    combined = config.mode == "long_short"
    masked = tradable_mask is not None
    wide_mask = width > _TRITON_MASK_MAX_WIDTH
    if masked and combined and width > 1024:
        # The 4096-name long/short tile specializes both column strides to one.
        wide_mask |= fwd_ret.stride(1) != 1 or tradable_mask.stride(1) != 1
    # Triton's masked kernel indexes state with the output group stride.
    state_groups = legs if wide_mask else groups
    if combined and wide_mask:
        state_groups = 2
    # The extra sorted row carries the last target across stateless tile boundaries.
    halo = 0 if masked or rebalances == 1 else 1
    rank_elements = _RANK_TILE_ELEMENTS * tile_scale
    shared = None
    if orders is None and masked and tile_scale > 1 and 4096 < width <= 8192:
        from ._shared_rank import masked_kernel, masked_ranks

        shared = masked_kernel(factor, tradable_mask)
        if shared:
            # This path only needs one int32 rank per cell. Larger tiles
            # still fit inside the ordinary 64 bytes/cell workspace budget.
            rank_elements *= 8
    locked_elements = _LOCKED_TILE_ELEMENTS * tile_scale
    if orders is not None:
        rows, batch_tile = rebalances, batch
    elif masked and batch > 1:
        min_rows = min(rebalances, 8)
        batch_tile = max(1, min(
            batch,
            rank_elements // ((min_rows + halo) * width),
            locked_elements // (state_groups * width),
        ))
        rows = min(rebalances, _REBALANCE_TILE_ROWS, max(1, rank_elements // (batch_tile * width) - halo))
    else:
        rows = min(rebalances, _REBALANCE_TILE_ROWS, max(1, rank_elements // width - halo))
        batch_tile = max(1, min(batch, rank_elements // ((rows + halo) * width)))
        if masked:
            batch_tile = max(1, min(batch_tile, locked_elements // (state_groups * width)))
    gross = torch.empty((batch, groups, time), dtype=torch.float64, device=fwd_ret.device)
    turnover = torch.empty_like(gross)
    rank_parameters = _rank_parameters(config, width)
    sparse_returns = int(config.return_mode == "rebalance")
    with torch.cuda.device(fwd_ret.device):
        for start in range(0, batch, batch_tile):
            stop = min(batch, start + batch_tile)
            gross_block, turnover_block = gross[start:stop], turnover[start:stop]
            if masked:
                state = torch.zeros(
                    (stop - start, state_groups, width), dtype=torch.float64, device=fwd_ret.device,
                )
            for first in range(0, rebalances, rows):
                last = min(first + rows, rebalances)
                first_day, end_day = first * period, min(last * period, time)
                previous = int(halo and first > 0)
                rank_start = (first - previous) * period
                if orders is not None:
                    indices = None
                    counts, ranks = orders
                elif shared:
                    indices = None
                    counts, ranks = masked_ranks(shared, factor[start:stop], tradable_mask, first_day,
                                                 period, last - first, config.mode == "top_k")
                else:
                    signal = factor[start:stop, rank_start:end_day:period]
                    mask = tradable_mask[rank_start:end_day:period] if masked else None
                    indices, counts, ranks = _rank_tile(
                        signal, mask, descending=config.mode == "top_k", inverse=masked or rebalances > 1,
                    )
                if not masked:
                    _cuda._steady_portfolio[(end_day - first_day, legs, stop - start)](
                        indices, counts, ranks, fwd_ret, gross_block, turnover_block,
                        width, time, period, first_day, previous, counts.shape[1], groups, *rank_parameters,
                        sparse_returns, *fwd_ret.stride(), COMBINED=combined, BLOCK=256,
                        num_warps=4, enable_fp_fusion=False,
                    )
                elif not wide_mask:
                    _cuda._masked_portfolio[(legs, stop - start)](
                        ranks, counts, fwd_ret, tradable_mask, state, gross_block, turnover_block,
                        width, time, period, first_day, counts.shape[1], groups, *rank_parameters,
                        sparse_returns, *fwd_ret.stride(), *tradable_mask.stride(), COMBINED=combined,
                        num_warps=8, enable_fp_fusion=False,
                    )
                else:
                    _wide_masked_tile(
                        ranks, counts, fwd_ret, tradable_mask, state, gross_block, turnover_block,
                        first_day, period, config, rank_parameters,
                    )
                del indices, counts, ranks
            if masked:
                del state
    if config.mode == "quantiles":
        torch.sub(gross[:, -2], gross[:, 0], out=gross[:, -1])
        torch.add(turnover[:, -2], turnover[:, 0], out=turnover[:, -1])
    gross.add_(turnover, alpha=-float(config.fee_rate))
    if config.mode != "quantiles":
        gross, turnover = gross.squeeze(1), turnover.squeeze(1)
    if unbatched:
        gross, turnover = gross.squeeze(0), turnover.squeeze(0)
    return gross, turnover


def _daily_scan(paths, operation):
    """Accumulate each FP64 portfolio in trading-day order, independent of batch size."""
    # CUDA's last-axis scan changes its reduction tree with the row count.
    # A time-major scan advances one day at a time per portfolio. A singleton
    # needs a second column to avoid dispatching to the flat scan instead.
    days = paths.mT
    if days.is_cuda and days.shape[1] == 1:
        days = days.expand(-1, 2)
    return operation(days, dim=0, dtype=torch.float64).mT[:len(paths)]


def _equity(returns):
    growth = (1.0 + returns).clamp_min_(0.0)
    return _daily_scan(growth, torch.cumprod).nan_to_num_()


def _daily_moments(values, *, turnover=None, count=None):
    """Compute sample standard deviation, mean and optional average turnover."""
    moments = values.new_empty((len(values), 3))
    with torch.cuda.device(values.device):
        _cuda._daily_moments[(len(values),)](
            values.contiguous(), turnover.contiguous() if turnover is not None else None,
            count, moments, values.shape[1], WIDTH=256, enable_fp_fusion=False,
        )
    return moments.unbind(-1)


def _metrics(returns, turnover, equity, annual_periods):
    length = returns.shape[-1]
    final = equity[:, -1]
    annual_return = torch.where(
        final > 0, torch.expm1(final.log() * (annual_periods / length)), -1.0,
    )
    if returns.is_cuda:
        volatility, mean, avg_turnover = _daily_moments(returns, turnover=turnover)
    else:
        volatility, mean = torch.std_mean(returns, dim=-1, correction=int(length > 1))
        avg_turnover = turnover.mean(-1)
    expected_scale = math.sqrt(annual_periods)
    sharpe = torch.where(volatility > 0, (mean / volatility) * expected_scale, 0.0)
    peak = equity.cummax(dim=-1).values.clamp_min_(1.0)
    max_drawdown = (1.0 - equity / peak).amax(dim=-1).clamp_min_(0.0)
    calmar = torch.where(max_drawdown > 0, annual_return / max_drawdown, 0.0)
    return (
        annual_return.nan_to_num_(), (volatility * expected_scale).nan_to_num_(),
        sharpe.nan_to_num_(), max_drawdown.nan_to_num_(), calmar.nan_to_num_(),
        avg_turnover, (returns > 0).sum(-1).double() / length,
    )


def _portfolio_result(daily_returns, daily_turnover, annual_periods, slices, *, reduction_rows=None):
    time = daily_returns.shape[-1]
    shape = daily_returns.shape[:-1]
    windows = _validate_slices(slices, time)
    returns = daily_returns.double().reshape(-1, time)
    turnover = daily_turnover.double().reshape(-1, time)
    rows = max(1, _SUMMARY_TILE_ELEMENTS // time)
    if reduction_rows is not None:
        rows = min(rows, reduction_rows)
    equity = torch.empty_like(returns)
    cumulative = torch.empty_like(returns)
    for start in range(0, returns.shape[0], rows):
        sl = slice(start, start + rows)
        equity[sl] = _equity(returns[sl])
        cumulative[sl] = _daily_scan(returns[sl], torch.cumsum)
    summary = {}
    for name, (start, end) in windows.items():
        tile_rows = max(1, _SUMMARY_TILE_ELEMENTS // (end - start))
        if reduction_rows is not None:
            tile_rows = min(tile_rows, reduction_rows)
        blocks = []
        for first in range(0, returns.shape[0], tile_rows):
            sl = slice(first, first + tile_rows)
            sample = returns[sl, start:end]
            traded = turnover[sl, start:end]
            full = (start, end) == (0, time)
            window_equity = equity[sl] if full else _equity(sample)
            blocks.append(_metrics(sample, traded, window_equity, annual_periods))
        summary[name] = BacktestMetrics(*(torch.cat(field).reshape(shape) for field in zip(*blocks, strict=True)))
    return BacktestResult(
        equity.reshape(daily_returns.shape), cumulative.reshape(daily_returns.shape),
        daily_returns, daily_turnover, summary,
    )


@torch.no_grad()
def backtest(
    factor: np.ndarray | torch.Tensor,
    fwd_ret: np.ndarray | torch.Tensor,
    *,
    quantiles: int = 5,
    mode: Literal["quantiles", "long_short", "top_k"] = "quantiles",
    top_k: int | None = None,
    top_pct: float | None = None,
    long_pct: float | None = None,
    short_pct: float | None = None,
    rebalance_every: int = 1,
    tradable_mask: np.ndarray | torch.Tensor | None = None,
    fee_rate: float = 0.001,
    annual_periods: int = 252,
    slices: Mapping[str, tuple[int, int] | slice] | None = None,
    return_mode: Literal["daily", "rebalance"] = "daily",
) -> BacktestResult:
    """Rank one factor panel or a batch and evaluate each portfolio on CUDA.

    A panel has shape `[T, N]` or `[B, T, N]`, and labels and the optional boolean
    trading mask share `[T, N]`. Ranking breaks ties in column order. Quantile
    mode returns the long-only groups worst to best, then their top-minus-bottom
    portfolio. Other modes return only the selected portfolio. Outputs are
    float64 tensors with time on the last axis. For long_short, supply both
    long_pct and short_pct as fractions (e.g. 0.1 and 0.15) to override the
    two extreme quantiles. Each side is still separately equal weighted.

    The first rebalance starts from cash. Suspended positions retain their
    previous weights until they can trade. Nonfinite labels contribute zero
    realized return. Pass daily labels with `return_mode="daily"`. Use
    `"rebalance"` with non-overlapping period labels, which contribute only on
    scheduled rebalances while preserving the original time axis.

    Equity stays at zero after a total loss. Each summary slice starts at unit equity.
    """
    config = PortfolioConfig(
        quantiles=quantiles, mode=mode, top_k=top_k, top_pct=top_pct,
        long_pct=long_pct, short_pct=short_pct,
        rebalance_every=rebalance_every, fee_rate=fee_rate, annual_periods=annual_periods,
        return_mode=return_mode,
    )
    label_of(fwd_ret).check_portfolio(config.return_mode, config.rebalance_every)
    panels = (factor, fwd_ret, tradable_mask)
    device = next(
        (item.device for item in panels if isinstance(item, torch.Tensor) and item.is_cuda),
        None,
    )
    if device is None:
        if not torch.cuda.is_available():
            raise RuntimeError("backtest requires CUDA")
        device = torch.device("cuda", torch.cuda.current_device())
    factor = _as_panel(factor, "factor", device)
    fwd_ret = _as_panel(fwd_ret, "fwd_ret", device)
    if factor.ndim not in (2, 3) or 0 in factor.shape:
        raise ValueError("factor must be a nonempty [T, N] or [B, T, N] panel")
    if fwd_ret.shape != factor.shape[-2:]:
        raise ValueError("fwd_ret must match the [T, N] shape of factor")
    if tradable_mask is not None:
        tradable_mask = _as_panel(tradable_mask, "tradable_mask", device, mask=True)
        if tradable_mask.shape != fwd_ret.shape:
            raise ValueError("tradable_mask must match the [T, N] shape of factor")
    windows = _validate_slices(slices, factor.shape[-2])
    if windows["all"] != (0, factor.shape[-2]):
        raise ValueError("Slice name 'all' is reserved for the full backtest")
    returns, turnover = _portfolio_series(factor, fwd_ret, config, tradable_mask)
    return _portfolio_result(returns, turnover, int(annual_periods), windows)
