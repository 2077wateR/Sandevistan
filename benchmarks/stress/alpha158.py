"""Qlib Alpha158DL expressions and independent FP64 reference calculations.

Definitions are pinned to microsoft/qlib revision
8a165037314818e6d6b93dc165841e5582063a74 (qlib/contrib/data/loader.py
and qlib/data/ops.py). Qlib uses partial windows and keeps original
time positions through missing observations. The native Sandevistan
operators use complete windows, so the builders compose them with
partial-window reductions where required.
"""

from collections.abc import Callable, Mapping
from functools import partial
from typing import NamedTuple

import numpy as np
import pandas as pd

import sandevistan as sdv


WINDOWS = (5, 10, 20, 30, 60)
_EPS = 1e-12
_MIN_STD = 2e-5
_NAN = float("nan")


def _field(panel, name):
    return sdv.shift(panel[name] if isinstance(panel, Mapping) else getattr(panel, name), 0)


def _finite(x):
    return sdv.lt(sdv.abs(x), float("inf"))


def _zero_missing(x):
    return sdv.where(_finite(x), x, 0.0)


def _fold(seed, window, merge):
    """Reduce a trailing window in logarithmic steps, with truncated history."""
    # Keep the memo local to the expression. A recursive cached closure would
    # retain the input tensors until the next cyclic garbage collection.
    return _reduce_width(window, {1: seed}, merge)


def _reduce_width(width, memo, merge):
    if width not in memo:
        older = width // 2
        newer = width - older
        memo[width] = merge(_reduce_width(newer, memo, merge), _reduce_width(older, memo, merge), newer)
    return memo[width]


def _sum(x, d):
    x = _zero_missing(x)
    dense = sdv.rolling_sum(x, d)
    partial_sum = _fold(x, d, lambda a, b, lag: a + _zero_missing(sdv.shift(b, lag)))
    return sdv.where(_finite(dense), dense, partial_sum)


def _mean(x, d):
    count = _sum(_finite(x), d)
    dense = sdv.rolling_mean(x, d)
    return sdv.where(sdv.eq(count, d), dense, _sum(x, d) / count)


class _Centered(NamedTuple):
    count: sdv.Expr
    anchor: tuple[sdv.Expr, ...]
    total: tuple[sdv.Expr, ...]
    square: tuple[sdv.Expr, ...]
    cross: sdv.Expr


def _centered(x, d, y=None, *, time_axis=False):
    """Sliding centered moments over valid observations without compacting time."""
    valid = _finite(x) if y is None else _finite(x) & _finite(y)
    zero = valid * 0.0
    anchors = (sdv.where(valid, x, 0.0),)
    if y is not None or time_axis:
        anchors += (zero if time_axis else sdv.where(valid, y, 0.0),)
    zeros = (zero,) * len(anchors)

    def merge(a, b, lag):
        older_count = _zero_missing(sdv.shift(b.count, lag))
        newer_valid = a.count > 0
        older_valid = older_count > 0
        older_anchor = tuple(_zero_missing(sdv.shift(v, lag)) for v in b.anchor)
        if time_axis:
            older_anchor = older_anchor[0], older_anchor[1] - lag
        older_total = tuple(_zero_missing(sdv.shift(v, lag)) for v in b.total)
        older_square = tuple(_zero_missing(sdv.shift(v, lag)) for v in b.square)
        translated = tuple(
            sdv.where(newer_valid & older_valid, v - u, 0.0)
            for u, v in zip(a.anchor, older_anchor)
        )
        anchor = tuple(sdv.where(newer_valid, u, v) for u, v in zip(a.anchor, older_anchor))
        total = tuple(
            s + t + older_count * delta
            for s, t, delta in zip(a.total, older_total, translated)
        )
        square = tuple(
            p + q + delta * (2 * t + older_count * delta)
            for p, q, t, delta in zip(a.square, older_square, older_total, translated)
        )
        cross = zero
        if len(anchors) == 2:
            dx, dy = translated
            tx, ty = older_total
            cross = a.cross + _zero_missing(sdv.shift(b.cross, lag)) + dx * ty + dy * tx + older_count * dx * dy
        return _Centered(a.count + older_count, anchor, total, square, cross)

    return _fold(_Centered(valid, anchors, zeros, zeros, zero), d, merge)


def _sum_squares(moments, axis=0):
    total = moments.total[axis]
    return sdv.maximum(moments.square[axis] - total * total / moments.count, 0.0)


def _std(x, d):
    moments = _centered(x, d)
    partial_std = sdv.sqrt(_sum_squares(moments) / (moments.count - 1))
    return sdv.where(
        sdv.eq(moments.count, d),
        sdv.rolling_std(x, d),
        sdv.where(moments.count >= 2, partial_std, _NAN),
    )


def _regression(close, d, family):
    # For a dense window the centered time/price product is
    # d*(d+1)/2 * (decay_linear(close, d) - rolling_mean(close, d)).
    # Compute the same centered product without subtracting rounded price
    # means. Missing bars contribute neither mass nor moments to the fit.
    moments = _centered(close, d, time_axis=True)
    mean_price, mean_time = (total / moments.count for total in moments.total)
    ss_time = _sum_squares(moments, 1)
    cross = moments.cross - moments.total[0] * mean_time
    slope = cross / ss_time
    if family == "BETA":
        value = slope / close
    elif family == "RESI":
        value = ((close - moments.anchor[0]) - mean_price + slope * (moments.anchor[1] + mean_time)) / close
    else:
        ss_price = _sum_squares(moments)
        r_squared = cross * cross / (ss_time * ss_price)
        value = sdv.where(sdv.sqrt(ss_price / (moments.count - 1)) > _MIN_STD, r_squared, _NAN)
    return sdv.where(moments.count >= 2, value, _NAN)


def _extreme(x, d, *, maximum, index=False):
    native = (sdv.ts_argmax if maximum else sdv.ts_argmin) if index else (
        sdv.rolling_max if maximum else sdv.rolling_min
    )
    dense = native(x, d)
    compare = sdv.ge if maximum else sdv.le
    valid = _finite(x)
    zero = valid * 0.0

    def merge(newer, older, lag):
        nv, ni, nc = newer
        ov, oi, oc = (sdv.shift(value, lag) for value in older)
        old_exists = _finite(oi)
        old_valid = _finite(ov)
        new_valid = _finite(nv)
        old_wins = old_exists & (
            (compare(ov, nv) & old_valid & new_valid)
            | ((~old_valid) if index else (old_valid & ~new_valid))
        )
        return (
            sdv.where(old_wins, ov, nv),
            sdv.where(old_wins, oi - lag, ni),
            nc + _zero_missing(oc),
        )

    result, position, count = _fold((sdv.where(valid, x, _NAN), zero, valid), d, merge)
    if index:
        # Qlib's raw numpy argmax/argmin select the earliest NaN when at
        # least one observation is finite. Positions remain one-based.
        length = _sum(zero + 1, d)
        partial_result = sdv.where(count > 0, position + length, _NAN)
        return sdv.where(_finite(dense), dense + 1, partial_result)
    return sdv.where(_finite(dense), dense, result)


def _rank(x, d):
    # Rank(pct=True) uses average ties and the number of finite observations.
    # Compute the incomplete-window counts from the original bar positions.
    dense = sdv.ts_rank(x, d)
    total = _finite(x)
    twice_position = total * 2
    for lag in range(1, d):
        prev = sdv.shift(x, lag)
        valid = _finite(prev)
        total = total + valid
        twice_position = twice_position + sdv.where(valid, 2 * (prev < x) + sdv.eq(prev, x), 0)
    partial_rank = sdv.where(_finite(x), twice_position / (2 * total), _NAN)
    return sdv.where(_finite(dense), dense, partial_rank)


def _corr(x, y, d):
    moments = _centered(x, d, y)
    sx = _sum_squares(moments)
    sy = _sum_squares(moments, 1)
    cross = moments.cross - moments.total[0] * moments.total[1] / moments.count
    corr = cross / sdv.sqrt(sx * sy)
    # Qlib tests variance on each original series, separately from the
    # pairwise deletion used to compute the correlation itself.
    eligible = (_std(x, d) > _MIN_STD) & (_std(y, d) > _MIN_STD)
    return sdv.where((moments.count >= 2) & eligible, corr, _NAN)


def _fractional_change(x):
    previous = sdv.shift(x, 1)
    return (x - previous) / previous


def _log_one_plus(x):
    # Correct for rounding in 1 + x before computing log(1 + x).
    rounded = 1 + x
    return sdv.where(sdv.eq(rounded, 1), x, sdv.log(rounded) * (x / (rounded - 1)))


def _candle(panel, name):
    o, h, low, close = (_field(panel, name) for name in ("open", "high", "low", "close"))
    span = h - low
    if name == "KLEN":
        return span / o
    if name.startswith("KMID"):
        numerator = close - o
    elif name.startswith("KUP"):
        numerator = h - sdv.maximum(o, close)
    elif name.startswith("KLOW"):
        numerator = sdv.minimum(o, close) - low
    else:
        numerator = 2 * close - h - low
    return numerator / (span + _EPS if name.endswith("2") else o)


def _price(panel, name):
    return _field(panel, name.lower()) / _field(panel, "close")


def _movement(panel, family, d):
    x = _field(panel, "volume" if family.startswith("V") else "close")
    change = x - sdv.shift(x, 1)
    positive = _sum(sdv.maximum(change, 0), d)
    negative = _sum(sdv.maximum(-change, 0), d)
    denominator = _sum(sdv.abs(change), d) + _EPS
    direction = family[-1]
    numerator = positive if direction == "P" else negative if direction == "N" else positive - negative
    return sdv.where(_sum(_finite(change), d) > 0, numerator / denominator, _NAN)


def _rolling(panel, family, d):
    close = _field(panel, "close")
    if family == "ROC":
        return sdv.shift(close, d) / close
    if family == "MA":
        return _mean(close, d) / close
    if family == "STD":
        return _std(close, d) / close
    if family in {"BETA", "RSQR", "RESI"}:
        return _regression(close, d, family)
    if family == "RANK":
        return _rank(close, d)
    if family in {"MAX", "MIN", "RSV", "IMAX", "IMIN", "IMXD"}:
        index = family.startswith("I")
        if family in {"MAX", "RSV", "IMAX", "IMXD"}:
            high = _extreme(_field(panel, "high"), d, maximum=True, index=index)
        if family in {"MIN", "RSV", "IMIN", "IMXD"}:
            low = _extreme(_field(panel, "low"), d, maximum=False, index=index)
        if family == "RSV":
            return (close - low) / (high - low + _EPS)
        if family == "IMXD":
            return (high - low) / d
        if family in {"MAX", "IMAX"}:
            return high / (d if index else close)
        return low / (d if index else close)
    if family.startswith("CNT"):
        previous = sdv.shift(close, 1)
        positive = _mean(close > previous, d)
        negative = _mean(close < previous, d)
        return positive if family == "CNTP" else negative if family == "CNTN" else positive - negative
    if family.startswith(("SUM", "VSUM")):
        return _movement(panel, family, d)

    volume = _field(panel, "volume")
    if family == "CORR":
        return _corr(close, sdv.log(volume + 1), d)
    if family == "VMA":
        return _mean(volume, d) / (volume + _EPS)
    if family == "VSTD":
        return _std(volume, d) / (volume + _EPS)
    if family == "CORD":
        # Removing constant offsets of 1 and log(2) leaves the
        # correlation and standard-deviation cutoffs unchanged.
        return _corr(_fractional_change(close), _log_one_plus(_fractional_change(volume) / 2), d)
    if family == "WVMA":
        weighted = sdv.abs(_fractional_change(close)) * volume
        return _std(weighted, d) / (_mean(weighted, d) + _EPS)
    raise ValueError(f"Unknown Alpha158 feature family {family!r}")


def _ref_field(panel, name):
    return pd.DataFrame(np.asarray(panel[name], dtype=np.float64))


def _ref_candle(panel, name):
    o, h, low, c = (np.asarray(panel[name], dtype=np.float64) for name in ("open", "high", "low", "close"))
    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            "KMID": lambda: (c - o) / o,
            "KLEN": lambda: (h - low) / o,
            "KMID2": lambda: (c - o) / (h - low + _EPS),
            "KUP": lambda: (h - np.maximum(o, c)) / o,
            "KUP2": lambda: (h - np.maximum(o, c)) / (h - low + _EPS),
            "KLOW": lambda: (np.minimum(o, c) - low) / o,
            "KLOW2": lambda: (np.minimum(o, c) - low) / (h - low + _EPS),
            "KSFT": lambda: (2 * c - h - low) / o,
            "KSFT2": lambda: (2 * c - h - low) / (h - low + _EPS),
        }[name]()


def _ref_price(panel, name):
    return (_ref_field(panel, name.lower()) / _ref_field(panel, "close")).to_numpy()


def _ref_regression(close, d, family):
    values = close.to_numpy()
    result = np.full_like(values, np.nan)
    for row in range(1, len(values)):
        window = values[max(0, row + 1 - d):row + 1]
        times = np.arange(len(window), dtype=np.float64)
        valid = np.isfinite(window)
        full = valid.all(axis=0)
        if np.any(full):
            y = window[:, full]
            # Center the dependent variable before fitting to preserve small residuals.
            anchored = y - y[-1]
            coefficients = np.polyfit(times, anchored, 1)
            if family == "BETA":
                result[row, full] = coefficients[0]
            elif family == "RESI":
                result[row, full] = (
                    -coefficients[0] * times[-1] - coefficients[1]
                )
            else:
                centered = anchored - anchored.mean(axis=0)
                residual = anchored - (times[:, None] * coefficients[0] + coefficients[1])
                with np.errstate(divide="ignore", invalid="ignore"):
                    result[row, full] = np.where(
                        y.std(axis=0, ddof=1) > _MIN_STD,
                        1 - np.sum(residual ** 2, axis=0) / np.sum(centered ** 2, axis=0),
                        np.nan,
                    )

        for col in np.flatnonzero(~full & (valid.sum(axis=0) >= 2)):
            known = valid[:, col]
            y = window[known, col]
            t = times[known]
            anchored = y - y[-1]
            coefficients = np.polyfit(t, anchored, 1)
            if family == "BETA":
                result[row, col] = coefficients[0]
            elif family == "RESI":
                if known[-1]:
                    result[row, col] = -np.polyval(coefficients, times[-1])
            elif np.std(y, ddof=1) > _MIN_STD:
                result[row, col] = 1 - np.sum((anchored - np.polyval(coefficients, t)) ** 2) / np.sum(
                    (anchored - anchored.mean()) ** 2
                )
    if family != "RSQR":
        with np.errstate(divide="ignore", invalid="ignore"):
            result /= values
    return result


def _ref_corr(x, y, d):
    xr, yr = x.rolling(d, min_periods=1), y.rolling(d, min_periods=1)
    return xr.corr(y).mask((xr.std() <= _MIN_STD) | (yr.std() <= _MIN_STD))


def _ref_rolling(panel, family, d):
    def roll(frame):
        return frame.rolling(d, min_periods=1)

    c = _ref_field(panel, "close")
    if family == "ROC":
        return (c.shift(d) / c).to_numpy()
    if family in {"BETA", "RSQR", "RESI"}:
        return _ref_regression(c, d, family)
    if family == "MA":
        return (roll(c).mean() / c).to_numpy()
    if family == "STD":
        return (roll(c).std() / c).to_numpy()
    if family == "RANK":
        return roll(c).rank(pct=True).to_numpy()
    if family in {"MAX", "MIN", "RSV", "IMAX", "IMIN", "IMXD"}:
        high = roll(_ref_field(panel, "high")) if family in {"MAX", "RSV", "IMAX", "IMXD"} else None
        low = roll(_ref_field(panel, "low")) if family in {"MIN", "RSV", "IMIN", "IMXD"} else None
        if family == "MAX":
            return (high.max() / c).to_numpy()
        if family == "MIN":
            return (low.min() / c).to_numpy()
        if family == "RSV":
            upper, lower = high.max(), low.min()
            return ((c - lower) / (upper - lower + _EPS)).to_numpy()
        imax = high.apply(lambda a: np.argmax(a) + 1, raw=True) if high is not None else None
        imin = low.apply(lambda a: np.argmin(a) + 1, raw=True) if low is not None else None
        index = imax if family == "IMAX" else imin if family == "IMIN" else imax - imin
        return (index / d).to_numpy()
    if family.startswith("CNT"):
        up = roll(c.gt(c.shift(1))).mean()
        down = roll(c.lt(c.shift(1))).mean()
        return (up if family == "CNTP" else down if family == "CNTN" else up - down).to_numpy()
    if family.startswith(("SUM", "VSUM")):
        source = _ref_field(panel, "volume") if family.startswith("V") else c
        change = source.diff()
        up = roll(change.clip(lower=0)).sum()
        down = roll((-change).clip(lower=0)).sum()
        direction = family[-1]
        numerator = up if direction == "P" else down if direction == "N" else up - down
        return (numerator / (roll(change.abs()).sum() + _EPS)).to_numpy()
    v = _ref_field(panel, "volume")
    with np.errstate(divide="ignore", invalid="ignore"):
        if family == "CORR":
            return _ref_corr(c, np.log(v + 1), d).to_numpy()
        if family == "CORD":
            return _ref_corr(c / c.shift(1), np.log(v / v.shift(1) + 1), d).to_numpy()
        if family == "VMA":
            return (roll(v).mean() / (v + _EPS)).to_numpy()
        if family == "VSTD":
            return (roll(v).std() / (v + _EPS)).to_numpy()
        if family == "WVMA":
            weighted = (c / c.shift(1) - 1).abs() * v
            return (roll(weighted).std() / (roll(weighted).mean() + _EPS)).to_numpy()
    raise ValueError(f"Unknown Alpha158 feature family {family!r}")


_CANDLE_NAMES = ("KMID", "KLEN", "KMID2", "KUP", "KUP2", "KLOW", "KLOW2", "KSFT", "KSFT2")
_PRICE_NAMES = ("OPEN", "HIGH", "LOW", "VWAP")
_ROLLING_FAMILIES = (
    "ROC", "MA", "STD", "BETA", "RSQR", "RESI", "MAX", "MIN", "RANK", "RSV",
    "IMAX", "IMIN", "IMXD", "CORR", "CORD", "CNTP", "CNTN", "CNTD", "SUMP",
    "SUMN", "SUMD", "VMA", "VSTD", "WVMA", "VSUMP", "VSUMN", "VSUMD",
)


FACTORS: dict[str, Callable] = {
    **{name: partial(_candle, name=name) for name in _CANDLE_NAMES},
    **{f"{name}0": partial(_price, name=name) for name in _PRICE_NAMES},
    **{f"{family}{d}": partial(_rolling, family=family, d=d) for family in _ROLLING_FAMILIES for d in WINDOWS},
}

REFERENCES: dict[str, Callable] = {
    **{name: partial(_ref_candle, name=name) for name in _CANDLE_NAMES},
    **{f"{name}0": partial(_ref_price, name=name) for name in _PRICE_NAMES},
    **{f"{family}{d}": partial(_ref_rolling, family=family, d=d) for family in _ROLLING_FAMILIES for d in WINDOWS},
}

UNSUPPORTED = {f"{family}{d}": "UNSUPPORTED_OP (rolling_quantile)" for family in ("QTLU", "QTLD") for d in WINDOWS}
