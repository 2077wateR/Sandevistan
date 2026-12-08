"""Shared inputs and CPU evaluation for the three-engine benchmark."""

import numpy as np

try:
    from numba import njit, prange, set_num_threads
except ImportError:
    njit = None
    prange = range
    set_num_threads = None


def macd_panel(t, n):
    """Generate the same contiguous float32 prices for every engine."""
    close = np.random.default_rng(12001).standard_normal((t, n), dtype=np.float32)
    np.cumsum(close, axis=0, out=close)
    close *= np.float32(0.25)
    close += np.float32(100)
    future = np.full_like(close, np.nan)
    future[:-1] = close[1:] / close[:-1] - 1
    return close, future


def alpha_panel(t, n):
    """Generate dense synthetic OHLCV and three fixed classification levels."""
    rng = np.random.default_rng(12002)
    shape = (t, n)

    def uniform():
        return rng.random(shape, dtype=np.float32)

    close = 15 + 70 * uniform() + 10 * uniform().cumsum(axis=0) / t
    day = np.arange(t, dtype=np.float32)
    cycle = np.sin(day * np.float32(6 * np.pi / 7))
    # Supply continuous rank variation for Alpha096's nested correlations.
    close[:, 1] = 6 + 0.08 * cycle + 0.001 * day
    opening = close + 3 * (uniform() - 0.5)
    high = np.maximum(opening, close) + uniform()
    low = np.minimum(opening, close) - uniform()
    volume = 1e5 + 9e5 * uniform()
    vwap = (opening + high + low + close) * 0.25
    volume[:, 1] = 200_000 * (1 + 0.25 * cycle) / vwap[:, 1]
    ret = np.full_like(close, np.nan)
    ret[1:] = close[1:] / close[:-1] - 1
    cap = close * (1e5 + 1e7 * uniform())
    groups = np.broadcast_to(np.arange(n, dtype=np.int32) % 108, shape).copy()
    return dict(open=opening, high=high, low=low, close=close, volume=volume,
                vwap=vwap, returns=ret, cap=cap, sector=groups // 9,
                industry=groups // 3, subindustry=groups)


def macd_params(p):
    """Aligned, unique triplets with fast < slow."""
    return dict(
        fast=[5 + i % 16 for i in range(p)],
        slow=[24 + (i // 16) % 8 for i in range(p)],
        signal=[5 + i // 128 for i in range(p)],
    )


def first_ic_row(params):
    return max(slow + signal - 2 for slow, signal in zip(params["slow"], params["signal"]))


def _pearson_impl(factors, returns):
    p, t, n = factors.shape
    result = np.empty((p, t), dtype=np.float32)
    for item in prange(p * t):
        batch, day = item // t, item % t
        sx, sy, count = 0.0, 0.0, 0
        for col in range(n):
            x = np.float64(factors[batch, day, col])
            y = np.float64(returns[day, col])
            if np.isfinite(x) and np.isfinite(y):
                sx += x
                sy += y
                count += 1
        result[batch, day] = np.nan
        if count < 2:
            continue
        mx, my = sx / count, sy / count
        cov, vx, vy = 0.0, 0.0, 0.0
        for col in range(n):
            x = np.float64(factors[batch, day, col])
            y = np.float64(returns[day, col])
            if np.isfinite(x) and np.isfinite(y):
                dx, dy = x - mx, y - my
                cov += dx * dy
                vx += dx * dx
                vy += dy * dy
        if vx > 0 and vy > 0:
            corr = cov / np.sqrt(vx * vy)
            result[batch, day] = max(-1.0, min(corr, 1.0))
    return result


_parallel_pearson = None if njit is None else njit(parallel=True, nogil=True, cache=True)(_pearson_impl)


def configure_numba(cores):
    if set_num_threads is None:
        raise ImportError("Numba is required for parallel CPU Pearson IC")
    set_num_threads(cores)


def pearson_ic(factors, returns):
    """Parallel pairwise-finite Pearson IC, using FP64 sums and FP32 output."""
    if _parallel_pearson is None:
        raise ImportError("Numba is required for parallel CPU Pearson IC")
    return _parallel_pearson(factors, returns)


def summarize_ic(daily, start):
    """Compute the same all-period statistics as grid_search."""
    values = daily[:, start:].astype(np.float64)
    finite = np.isfinite(values)
    count = finite.sum(axis=1)
    totals = np.where(finite, values, 0).sum(axis=1)
    safe = np.maximum(count, 1)
    mean = totals / safe
    squares = np.where(finite, values - mean[:, None], 0.0) ** 2
    std = np.sqrt(squares.sum(axis=1) / np.maximum(count - 1, 1))
    win = (finite & (values > 0)).sum(axis=1) / safe
    ratio = np.full_like(mean, np.nan)
    np.divide(mean, std, out=ratio, where=(count >= 2) & (std > 0))
    return np.stack((np.where(count > 0, mean, np.nan), np.where(count >= 2, std, np.nan),
                     ratio, np.where(count > 0, win, np.nan), count))
