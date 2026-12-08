"""Independent, time-tiled NumPy baseline for portfolio acceptance and timing."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ReferenceMetrics:
    annual_return: np.ndarray
    annual_vol: np.ndarray
    sharpe: np.ndarray
    max_drawdown: np.ndarray
    calmar: np.ndarray
    avg_turnover: np.ndarray
    win_rate: np.ndarray


@dataclass(frozen=True)
class ReferenceResult:
    equity_curve: np.ndarray
    cum_pnl: np.ndarray
    daily_returns: np.ndarray
    daily_turnover: np.ndarray
    summary: dict[str, ReferenceMetrics]


def _bucket_ids(scores, tradable, quantiles, mode, top_k, top_pct):
    valid = np.isfinite(scores)
    if tradable is not None:
        valid &= tradable
    descending = mode == "top_k"
    ordered = np.argsort(np.where(valid, -scores if descending else scores, np.inf), axis=1, kind="stable")
    count = valid.sum(axis=1, keepdims=True)
    position = np.arange(scores.shape[1])[None, :]

    if descending:
        if top_k is not None:
            selected = np.minimum(count, top_k)
        elif top_pct is not None:
            selected = np.ceil(count * top_pct)
        else:
            selected = (count + quantiles - 1) // quantiles
        sorted_buckets = np.where(position < selected, 0, -1)
    else:
        occupied = np.minimum(quantiles, count)
        compact = position * occupied // np.maximum(count, 1)
        spread_out = compact * (quantiles - 1) // np.maximum(occupied - 1, 1)
        buckets = np.where(occupied < quantiles, spread_out, compact)
        buckets = np.where(occupied == 1, quantiles - 1, buckets)
        sorted_buckets = np.where(position < count, buckets, -1)

    result = np.empty(scores.shape, dtype=np.int32)
    np.put_along_axis(result, ordered, sorted_buckets, axis=1)
    return result


def _sums_by_bucket(buckets, group_count, values=None):
    # The first bin of each row absorbs assets outside the eligible universe.
    width = group_count + 1
    indices = buckets + (np.arange(len(buckets)) * width + 1)[:, None]
    weights = None if values is None else values.ravel()
    totals = np.bincount(indices.ravel(), weights=weights, minlength=len(buckets) * width)
    return totals.reshape(-1, width)[:, 1:]


def _unlocked_one_day(buckets, returns, group_count, previous_buckets, previous_counts):
    counts = _sums_by_bucket(buckets, group_count)
    sums = _sums_by_bucket(buckets, group_count, returns)
    gross = sums / np.maximum(counts, 1)
    lagged_buckets = np.concatenate((previous_buckets[None, :], buckets[:-1]), axis=0)
    unchanged = np.where(buckets == lagged_buckets, buckets, -1)
    overlap = _sums_by_bucket(unchanged, group_count)
    lagged_counts = np.concatenate((previous_counts[None, :], counts[:-1]), axis=0)
    # The L1 difference is both invested masses less twice their common mass.
    both = (counts > 0).astype(np.float64) + (lagged_counts > 0)
    common = overlap / np.maximum(np.maximum(counts, lagged_counts), 1)
    return gross.T, (both - 2.0 * common).T, counts[-1]


def _held_periods(buckets, returns, tradable, group_count, every, realize_rebalance, held):
    n_days = len(returns)
    gross = np.zeros((group_count, n_days), dtype=np.float64)
    turnover = np.zeros_like(gross)
    group_ids = np.arange(group_count)[:, None]
    for rebalance, labels in enumerate(buckets):
        day = rebalance * every
        selected = group_ids == labels
        locked = held * ~tradable[day] if tradable is not None else np.zeros_like(held)
        invest = np.maximum(1.0 - locked.sum(axis=1, keepdims=True), 0.0)
        target = locked + selected * (invest / np.maximum(selected.sum(axis=1, keepdims=True), 1))
        turnover[:, day] = np.abs(target - held).sum(axis=1)
        held = target
        end = day + 1 if realize_rebalance else min(day + every, n_days)
        gross[:, day:end] = np.einsum("gi,ti->gt", held, returns[day:end], optimize=False)
    return gross, turnover, held


def _summarize(returns, turnover, annual_periods):
    n_days = returns.shape[-1]
    zero = np.zeros(returns.shape[:-1], dtype=np.float64)
    if n_days == 0:
        return ReferenceMetrics(zero, zero, zero, zero, zero, zero, zero)

    equity = np.cumprod(1.0 + returns, axis=-1)
    peak = np.maximum.accumulate(np.maximum(equity, 1.0), axis=-1)
    drawdown = np.max(1.0 - equity / peak, axis=-1)
    annual_return = np.maximum(equity[..., -1], 0.0) ** (annual_periods / n_days) - 1.0
    std = np.std(returns, axis=-1, ddof=1) if n_days > 1 else zero
    std = np.where(np.all(returns == returns[..., :1], axis=-1), 0.0, std)
    annual_vol = std * np.sqrt(annual_periods)
    sharpe = np.divide(
        returns.mean(axis=-1) * np.sqrt(annual_periods), std, out=zero.copy(), where=std > 0,
    )
    calmar = np.divide(annual_return, drawdown, out=zero.copy(), where=drawdown > 0)
    return ReferenceMetrics(annual_return, annual_vol, sharpe, drawdown, calmar,
                            turnover.mean(axis=-1), (returns > 0).mean(axis=-1))


def backtest_numpy(factor, fwd_ret, quantiles=5, mode="quantiles", top_k=None, top_pct=None,
                   rebalance_every=1, tradable_mask=None, fee_rate=0.001, annual_periods=252,
                   slices=None, return_mode="daily"):
    """Backtest NumPy-compatible panels with independent sorting and accounting."""
    factor = np.asarray(factor)
    fwd_ret = np.asarray(fwd_ret)
    tradable = None if tradable_mask is None else np.asarray(tradable_mask, dtype=bool)
    batched = factor.ndim == 3
    panels = factor if batched else factor[None, ...]
    batch_count, day_count, asset_count = panels.shape
    groups = 1 if mode == "top_k" else quantiles
    portfolios = groups + 1 if mode == "quantiles" else 1
    daily_returns = np.empty((batch_count, portfolios, day_count), dtype=np.float64)
    daily_turnover = np.empty_like(daily_returns)
    fast_path = (tradable is None or tradable.all()) and rebalance_every == 1
    tile_length = 128 * rebalance_every

    for batch, panel in enumerate(panels):
        held = np.zeros((groups, asset_count), dtype=np.float64)
        previous_buckets = np.full(asset_count, -1, dtype=np.int32)
        previous_counts = np.zeros(groups, dtype=np.int64)
        for start in range(0, day_count, tile_length):
            stop = min(start + tile_length, day_count)
            tile_mask = None if tradable is None else tradable[start:stop]
            signals_mask = None if tile_mask is None else tile_mask[::rebalance_every]
            buckets = _bucket_ids(panel[start:stop:rebalance_every], signals_mask,
                                  quantiles, mode, top_k, top_pct)
            tile_returns = fwd_ret[start:stop]
            tile_returns = np.where(np.isfinite(tile_returns), tile_returns, 0.0)
            if fast_path:
                gross, turnover, previous_counts = _unlocked_one_day(
                    buckets, tile_returns, groups, previous_buckets, previous_counts,
                )
                previous_buckets = buckets[-1]
            else:
                gross, turnover, held = _held_periods(
                    buckets, tile_returns, tile_mask, groups, rebalance_every, return_mode == "rebalance", held,
                )

            if mode == "top_k":
                daily_returns[batch, :, start:stop] = gross - fee_rate * turnover
                daily_turnover[batch, :, start:stop] = turnover
                continue

            spread = gross[-1] - gross[0]
            # The high and low portfolios are disjoint even for retained weights.
            spread_turnover = turnover[-1] + turnover[0] if groups > 1 else np.zeros_like(spread)
            if mode == "quantiles":
                daily_returns[batch, :-1, start:stop] = gross - fee_rate * turnover
                daily_turnover[batch, :-1, start:stop] = turnover
            daily_returns[batch, -1, start:stop] = spread - fee_rate * spread_turnover
            daily_turnover[batch, -1, start:stop] = spread_turnover

    if mode != "quantiles":
        daily_returns, daily_turnover = daily_returns[:, 0], daily_turnover[:, 0]
    if not batched:
        daily_returns, daily_turnover = daily_returns[0], daily_turnover[0]
    summary = {}
    for name, bounds in {"all": slice(None), **(slices or {})}.items():
        selection = slice(*bounds) if isinstance(bounds, tuple) else bounds
        summary[name] = _summarize(daily_returns[..., selection], daily_turnover[..., selection], annual_periods)
    return ReferenceResult(np.cumprod(1.0 + daily_returns, axis=-1), np.cumsum(daily_returns, axis=-1),
                           daily_returns, daily_turnover, summary)
