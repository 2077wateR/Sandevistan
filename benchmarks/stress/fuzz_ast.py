"""Deterministic numerical differential testing of Sandevistan factor DAGs."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
import json
import operator
import os
from pathlib import Path
import sys
import time
import traceback
from unittest.mock import patch

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


WIDTHS = (1, 2, 7, 64, 128, 1025, 4096, 4097, 5718)
COMPARISONS = ("lt", "le", "gt", "ge", "eq", "ne")
POINT = {
    "add": operator.add, "sub": operator.sub, "mul": operator.mul, "div": operator.truediv,
    "neg": operator.neg, "lt": operator.lt, "le": operator.le, "gt": operator.gt, "ge": operator.ge,
    "eq": operator.eq, "ne": operator.ne,
}
WINDOWS = (
    "rolling_mean", "rolling_std", "rolling_sum", "rolling_min", "rolling_max", "rolling_prod",
    "rolling_corr", "rolling_cov", "ts_argmax", "ts_argmin", "ts_rank", "decay_linear",
)
CROSS = (
    "rank_first", "rank_average", "cs_demean", "cs_zscore", "winsor_mad", "winsor_sigma",
    "cs_scale", "cs_group_demean", "cs_neutralize",
)
FEATURES = (
    *POINT, "where", "signedpower", "log", "sqrt", "abs", "sign", "delay", "diff", "pct_change",
    "ema", "ewm_mean", "ewm_std", "rsi", "atr", "trange", "bbands", "macd", "ffill", "cummax",
    "drawdown", *WINDOWS, *CROSS,
)


@dataclass(frozen=True)
class Node:
    op: str
    inputs: tuple[int, ...] = ()
    options: tuple = ()


@dataclass(frozen=True)
class Case:
    seed: int
    index: int
    shape: tuple[int, int]
    nodes: tuple[Node, ...]
    params: tuple[tuple[str, tuple], ...]
    feature: str
    depth: int


def _rng(seed, index, stream):
    return np.random.default_rng(np.random.SeedSequence((seed, index, stream)))


def generate_case(seed: int, index: int) -> Case:
    """Generate a reachable typed DAG, with reproducible independent case IDs."""
    rng = _rng(seed, index, 0)
    width_order = _rng(seed, index // len(WIDTHS), 1).permutation(WIDTHS)
    feature_order = _rng(seed, index // len(FEATURES), 2).permutation(FEATURES)
    width = int(width_order[index % len(WIDTHS)])
    feature = str(feature_order[index % len(FEATURES)])
    shape = (int(rng.integers(32, 97)), width)
    depth = int(rng.integers(3, 9))
    p_count = index % 4
    nodes = []
    depths = []

    def add(op, *inputs, options=()):
        index = len(nodes)
        nodes.append(Node(op, inputs, options))
        depths.append(1 + max(depths[i] for i in inputs) if inputs else 0)
        return index

    def literal(value):
        return add("literal", options=(value,))

    x, y, q = (add("input", options=(name,)) for name in ("x", "y", "positive"))
    period = int(rng.integers(2, 8))
    dynamic_period = bool(p_count and (feature in ("ema", "atr", "rsi", "macd") or index % 6 == 2))
    param_types = ["period" if dynamic_period else "scalar"] + ["scalar"] * (p_count - 1)
    if not p_count:
        param_types = []
    names = [f"p{i}" for i in range(p_count)]
    param = [add("param", options=(name,)) for name in names]
    size = param[0] if dynamic_period else literal(period)
    source = x if index % 4 or feature in (*CROSS, "ema", "macd") else y
    if feature in COMPARISONS or feature == "where":
        test = feature if feature in COMPARISONS else str(rng.choice(COMPARISONS))
        shared = add("where", add(test, x, y), x, y)
    elif feature in ("add", "sub", "mul"):
        shared = add(feature, source, y if source == x else x)
    elif feature == "div":
        shared = add("div", x, add("input", options=("extreme",)))
    elif feature in ("sqrt", "log"):
        shared = add(feature, x if index % 2 else q)
    elif feature in ("neg", "abs", "sign", "ffill", "cummax", "drawdown",
                     "rank_first", "rank_average", "cs_demean", "cs_zscore", "cs_group_demean", "cs_neutralize"):
        if feature == "sign":
            source = add("input", options=("extreme",))
        shared = add(feature, source, options=(int(rng.integers(1, 4)),) if feature == "ffill" else ())
    elif feature == "signedpower":
        shared = add(feature, source, literal(float(rng.choice((0.5, 1.0, 1.5, 2.0)))))
    elif feature in ("ema", "rsi"):
        shared = add(feature, source, size)
    elif feature in ("trange", "atr"):
        ohlc = tuple(add("input", options=(name,)) for name in ("high", "low", "close"))
        shared = add(feature, *ohlc, *((size,) if feature == "atr" else ()))
    elif feature == "macd":
        shared = add(feature, x, size, literal(10), literal(3), options=(int(rng.integers(0, 3)),))
    elif feature == "bbands":
        deviation = param[0] if param and not dynamic_period else literal(1.25)
        band = 0 if param and deviation == param[0] else int(rng.integers(0, 3))
        shared = add(feature, source, deviation, options=(period, 2.0, band))
    elif feature in ("ewm_std", "ewm_mean"):
        shared = add(feature, source, options=(
            float(rng.choice((0.25, 0.5, 0.125))), bool(rng.integers(0, 2)),
            int(rng.integers(1, 4)), bool(rng.integers(0, 2)), bool(rng.integers(0, 2)),
        ))
    elif feature in WINDOWS:
        others = (y if source == x else x,) if feature in ("rolling_cov", "rolling_corr") else ()
        shared = add(feature, source, *others, options=(period, int(rng.integers(0, 2))))
    elif feature == "cs_scale":
        shared = add(feature, source, param[0] if param and not dynamic_period else literal(0.75))
    elif feature in ("winsor_mad", "winsor_sigma"):
        shared = add(feature, source, options=(float(rng.choice((1.25, 2.0, 3.0))),))
    else:
        shared = add(feature, q if feature == "pct_change" else source, options=(int(rng.integers(1, 4)),))

    if dynamic_period and feature not in ("ema", "rsi", "atr", "macd"):
        shared = add("ema", shared, size)

    used_params = {node_id for node in nodes for node_id in node.inputs if node_id in param}
    remaining = [item for item in param if item not in used_params]
    left_source = right_source = shared
    if depth >= depths[shared] + 3 and index % 5 == 0 and feature != "div":
        # Distinct standalone stages consume the same intermediate result.
        left_source = add("delay", shared, options=(2,))
        right_source = add("rolling_mean", shared, options=(3, 0))
    left = add("mul", left_source, remaining.pop(0) if remaining else literal(0.5))
    if depth >= depths[left] + 2 and p_count >= 2 and feature not in ("div", "cs_neutralize") and index % 5 == 1:
        # A materialization boundary separates the prefix that uses one axis
        # from the merge that uses the remaining axes.
        left = add("delay", left, options=(1,))
    right = add("sub", right_source, remaining.pop(0) if remaining else literal(-0.125))
    depth = max(depth, max(depths[left], depths[right]) + 1)
    while max(depths[left], depths[right]) + 1 < depth:
        # Keep branches asymmetric, and preserve output-scale bounds for sustained coverage.
        mode = int(rng.integers(0, 5))
        if mode == 0:
            left = add("add", left, y)
        elif mode == 1:
            left = add("mul", left, literal(0.25))
        elif mode == 2:
            left = add("neg", left)
        elif mode == 3:
            left = add("abs", left)
        else:
            left = add("where", add("gt", x, literal(0)), left, y)
    if remaining:
        right = add("mul", right, remaining.pop())
    merge = str(rng.choice(("add", "sub", "where")))
    if merge == "where":
        add("where", add("gt", y, literal(-0.125)), left, right)
    else:
        add(merge, left, right)

    p = int(rng.integers(4, 25)) if p_count else 1
    params = {}
    for name, kind in zip(names, param_types):
        values = [2, 3, 4, 5] if kind == "period" else [0.125, 0.25, 0.5, 0.75, 1.0]
        axis = values[:int(rng.integers(2, 5))]
        params[name] = tuple(axis[(i // 2 ** names.index(name)) % len(axis)] for i in rng.permutation(p))
    axis_order = rng.permutation(names)
    return Case(seed, index, shape, tuple(nodes), tuple((str(key), params[key]) for key in axis_order),
                feature, depths[-1])


def make_panels(case: Case, replay: int) -> dict[str, np.ndarray]:
    rng = _rng(case.seed, case.index, 10 + replay)
    t, n = case.shape
    x = (rng.integers(-96, 97, case.shape) / 32).astype(np.float32)
    y = (rng.integers(-32, 65, case.shape) / 64).astype(np.float32)
    positive = (rng.integers(32, 129, case.shape) / 64).astype(np.float32)
    close = (rng.integers(64, 193, case.shape) / 64).astype(np.float32)
    high = close + np.float32(0.25)
    low = close - np.float32(0.125)
    extreme = np.where(x >= 0, np.float32(0.25), np.float32(-0.5))
    extreme[t // 2, 0] = np.float32(1e5)
    extreme[t // 2 + 1, 0] = np.float32(1e-5)
    extreme[t // 2 + 2, 0] = np.float32(-1e5)
    extreme[t // 2 + 3, 0] = np.float32(-1e-5)
    extreme[t // 2 + 4, 0] = np.float32(0)
    extreme[t // 2 + 5, 0] = np.float32(-0.0)
    # Non-overlapping injected events keep narrow N=1 cases meaningful.
    for data in (x, y, high, low, close):
        data[2:5, ::max(2, n // 13)] = np.nan
        data[7, ::max(2, n // 17)] = np.inf
        data[10, ::max(3, n // 19)] = -np.inf
        data[13, ::max(2, n // 23)] = -0.0
        data[14, ::max(2, n // 23)] = 0.0
        data[16, :] = np.nan
        data[19, :] = 0.5
    positive[2:5, ::max(2, n // 11)] = np.nan
    positive[7, 0] = np.inf
    positive[10, 0] = -np.inf
    positive[16, :] = np.nan
    groups = rng.integers(0, max(1, min(n // 2, 11)), case.shape, dtype=np.int32)
    groups[6, ::max(2, n // 13)] = -1
    exposures = (rng.integers(-32, 33, (*case.shape, 2)) / 16).astype(np.float32)
    exposures[11, 0, 0] = np.nan
    returns = (rng.integers(-32, 33, case.shape) / 32).astype(np.float32)
    returns[5, ::max(2, n // 11)] = np.inf
    returns[16, :] = np.nan
    return dict(x=x, y=y, positive=positive, high=high, low=low, close=close, extreme=extreme,
                groups=groups, exposures=exposures, returns=returns)


def _lag(x, period):
    out = np.full_like(x, np.nan)
    out[period:] = x[:-period]
    return out


def _ema(x, period, seed_end=None):
    seed_end = period if seed_end is None else seed_end
    result = np.full_like(x, np.nan)
    state = np.zeros_like(x[0])
    count = np.zeros(x.shape[1], dtype=np.int32)
    alpha = x.dtype.type(2 / (period + 1))
    for i, row in enumerate(x):
        valid = np.isfinite(row)
        count += valid
        used_for_seed = valid & (count > seed_end - period) & (count <= seed_end)
        state = np.where(used_for_seed, state + row, state)
        state = np.where(valid & (count == seed_end), state / period, state)
        state = np.where(valid & (count > seed_end), state + alpha * (row - state), state)
        result[i] = np.where(count >= seed_end, state, np.nan)
    return result


def _last_finite_change(close):
    out = np.full_like(close, np.nan)
    last = out[0].copy()
    for index, row in enumerate(close):
        out[index] = np.where(np.isfinite(row), row - last, np.nan)
        last = np.where(np.isfinite(row), row, last)
    return out


def _true_range(high, low, close):
    result = np.full_like(close, np.nan)
    last = result[0].copy()
    for index, (h, low_row, c) in enumerate(zip(high, low, close)):
        valid = np.isfinite(h) & np.isfinite(low_row) & np.isfinite(c)
        span = np.maximum(h - low_row, np.maximum(np.abs(h - last), np.abs(low_row - last)))
        result[index] = np.where(valid, span, np.nan)
        last = np.where(valid, c, last)
    return result


def _wilder(x, period):
    out = np.full_like(x, np.nan)
    state = np.zeros_like(x[0])
    count = np.zeros(x.shape[1], dtype=np.int32)
    for i, row in enumerate(x):
        valid = np.isfinite(row)
        count += valid
        update = np.where(count <= period, state + row, (state * (period - 1) + row) / period)
        state = np.where(valid, np.where(count == period, update / period, update), state)
        out[i] = np.where(count >= period, state, np.nan)
    return out


def _ewm(x, op, alpha, adjust, minimum, ignore_na, bias):
    """Exponentially weighted mean and weighted central second moment."""
    result = np.full_like(x, np.nan)
    mean = np.zeros_like(x[0])
    moment, weights, squared_weights = np.zeros((3, x.shape[1]), dtype=x.dtype)
    count = np.zeros(x.shape[1], dtype=np.int32)
    decay = x.dtype.type(1 - alpha)
    decay_sq = decay * decay
    addition = x.dtype.type(1 if adjust else alpha)
    for i, row in enumerate(x):
        valid = np.isfinite(row)
        first = valid & (count == 0)
        carry = (~valid & ignore_na)
        old_weight = np.where(carry, weights, weights * decay)
        old_square = np.where(carry, squared_weights, squared_weights * decay_sq)
        total = old_weight + addition
        ratio = addition / total
        delta = row - mean
        merged = (1 - ratio) * (moment + ratio * delta * delta)
        mean = np.where(valid, np.where(first, row, mean + ratio * delta), mean)
        moment = np.where(valid, np.where(first, 0, merged), moment)
        count += valid
        square = old_square + addition * addition
        if adjust:
            weights = np.where(first, 1, np.where(valid, total, old_weight))
            squared_weights = np.where(first, 1, np.where(valid, square, old_square))
        else:
            weights = np.where(valid, 1, old_weight)
            squared_weights = np.where(first, 1, np.where(valid, square / total**2, old_square))
        if op == "ewm_mean":
            value = mean
        else:
            correction = 1 - squared_weights / weights**2
            value = np.sqrt(moment if bias else np.where((count >= 2) & (correction > 1e-15),
                                                        moment / correction, np.nan))
        result[i] = np.where(count >= minimum, value, np.nan)
    return result


def _window(op, x, size, ddof, y=None):
    out = np.full_like(x, np.nan, dtype=np.float32)
    if size > len(x):
        return out
    windows = np.lib.stride_tricks.sliding_window_view
    a = windows(x.astype(np.float64), size, axis=0)
    valid = np.isfinite(a).all(axis=-1)
    if op == "rolling_mean":
        value = a.mean(axis=-1)
        valid = ~np.isnan(a).any(axis=-1)
    elif op in ("rolling_cov", "rolling_corr"):
        b = windows(y.astype(np.float64), size, axis=0)
        valid &= np.isfinite(b).all(axis=-1)
        a, b = (v - v.mean(axis=-1, keepdims=True) for v in (a, b))
        cov = (a * b).sum(axis=-1)
        if op == "rolling_cov":
            value = cov / (size - ddof)
        else:
            aa, bb = (np.square(v).sum(axis=-1) for v in (a, b))
            valid &= (aa > size * 1e-15) & (bb > size * 1e-15)
            value = np.clip(cov / np.sqrt(aa * bb), -1, 1)
    elif op == "rolling_std":
        value = a.std(axis=-1, ddof=ddof)
    elif op == "ts_rank":
        value = ((a < a[..., -1:]).sum(axis=-1) + ((a == a[..., -1:]).sum(axis=-1) + 1) / 2) / size
    elif op == "decay_linear":
        weights = np.arange(1, size + 1, dtype=np.float64)
        value = (a * weights).sum(axis=-1) / weights.sum()
    else:
        functions = {"rolling_sum": np.sum, "rolling_prod": np.prod, "rolling_min": np.min, "rolling_max": np.max,
                     "ts_argmin": np.argmin, "ts_argmax": np.argmax}
        value = functions[op](a, axis=-1)
    out[size - 1:] = np.where(valid, value, np.nan)
    return out


def _ranks(values, average):
    if not average:
        ranks = np.empty(values.size, dtype=np.float64)
        ranks[np.argsort(values, kind="stable")] = np.arange(1, values.size + 1)
        return ranks
    _, members, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[members]


def _cross(op, x, opts, panels, dtype):
    out = np.full_like(x, np.nan, dtype=np.float32)
    x = x.astype(np.float64)
    for i, row in enumerate(x):
        valid = ~np.isnan(row) if op in ("rank_first", "cs_demean", "cs_zscore") else np.isfinite(row)
        values = row[valid]
        if not values.size:
            continue
        if op in ("rank_first", "rank_average"):
            out[i, valid] = _ranks(values, op == "rank_average") / len(values)
        elif op in ("cs_demean", "cs_zscore"):
            center = values - values.mean()
            if op == "cs_demean":
                out[i, valid] = center
            elif len(values) > 1 and np.isfinite(center).all() and (center != 0).any():
                out[i, valid] = center / center.std(ddof=1)
        elif op in ("winsor_mad", "winsor_sigma"):
            middle = np.median(values) if op == "winsor_mad" else values.mean()
            spread = np.median(np.abs(values - middle)) if op == "winsor_mad" else values.std()
            out[i, valid] = np.clip(values, middle - opts[0] * spread, middle + opts[0] * spread) if spread else values
        elif op == "cs_scale":
            denom = np.abs(values).sum()
            if denom:
                out[i, valid] = values * opts[0] / denom
        elif op == "cs_group_demean":
            groups = panels["groups"][i]
            mask = valid & (groups >= 0)
            if mask.any():
                ids = groups[mask]
                sizes = np.bincount(ids)
                sums = np.bincount(ids, weights=row[mask])
                out[i, mask] = row[mask] - sums[ids] / sizes[ids]
        else:
            design = panels["exposures"][i]
            valid &= np.isfinite(design).all(axis=1)
            design = np.column_stack((design[valid].astype(np.float64), np.ones(valid.sum())))
            k = design.shape[1]
            if len(design) > k:
                ridge = 1e-5 if dtype == "float32" else 1e-6
                a = np.concatenate((design, np.sqrt(ridge) * np.eye(k)))
                b = np.concatenate((row[valid], np.zeros(k)))
                coeff = np.linalg.lstsq(a, b, rcond=None)[0]
                out[i, valid] = row[valid] - design @ coeff
    return out


def _interpret(nodes, panels, bindings, dtype):
    cast = np.dtype(dtype).type
    values = []
    sensitive = []
    shape = panels["x"].shape
    # A rolling or cross-sectional stage reads a stored FP32 panel. A second
    # consumer (e.g. delay) of that same value sees the identical rounding.
    stored = {index for node in nodes if node.op in WINDOWS for index in node.inputs}
    stored.update(node.inputs[0] for node in nodes if node.op in CROSS)
    with np.errstate(all="ignore"):
        for node in nodes:
            op, indices, opts = node.op, node.inputs, node.options
            args = tuple(values[i] for i in indices)
            incoming = tuple(sensitive[i] for i in indices)
            small = False
            if op == "input":
                value = panels[opts[0]]
            elif op == "literal":
                value = opts[0]
            elif op == "param":
                value = bindings[opts[0]]
            elif op in POINT:
                value = POINT[op](*[cast(arg) for arg in args])
                if op not in COMPARISONS:
                    small = np.logical_or.reduce(np.broadcast_arrays(*incoming))
                if op == "div":
                    denom = np.abs(args[1])
                    small = small | ((denom > 0) & (denom <= 1e-4))
            elif op == "where":
                value = np.where(*args)
                small = np.where(args[0], incoming[1], incoming[2])
            elif op in ("abs", "sign", "sqrt", "log", "signedpower"):
                x = cast(args[0])
                if op == "signedpower":
                    value = np.sign(x) * np.abs(x) ** cast(args[1])
                    small = incoming[0]
                elif op == "log":
                    value = np.where(np.isfinite(x) & (x > 0), np.log(x), np.nan)
                    small = incoming[0]
                else:
                    value = getattr(np, op)(x)
                    if op != "sign":
                        small = incoming[0]
            elif op in ("delay", "diff", "pct_change"):
                (x,) = args
                lag = _lag(x, opts[0])
                if op == "delay":
                    value = lag
                elif op == "diff":
                    value = cast(x) - cast(lag)
                else:
                    value = cast(x) / cast(lag) - 1
                    denom = np.abs(lag)
                    small = (denom > 0) & (denom <= 1e-4)
                if np.ndim(incoming[0]):
                    shifted = np.zeros(shape, dtype=bool)
                    shifted[opts[0]:] = incoming[0][:-opts[0]]
                    small = shifted if op == "delay" else small | incoming[0] | shifted
            elif op in ("ffill", "cummax", "drawdown"):
                x = cast(args[0])
                if op == "ffill":
                    last = np.maximum.accumulate(np.where(np.isnan(x), -1, np.arange(len(x))[:, None]), axis=0)
                    age = np.arange(len(x))[:, None] - last
                    value = np.where((last >= 0) & (age <= opts[0]), np.take_along_axis(x, last, axis=0), np.nan)
                else:
                    peak = np.fmax.accumulate(x, axis=0)
                    if op == "cummax":
                        value = np.where(np.isnan(x), np.nan, peak)
                    else:
                        value = np.where(peak != 0, x / peak - 1, np.nan)
                        small = np.isfinite(x) & (np.abs(peak) > 0) & (np.abs(peak) <= 1e-4)
            elif op == "ema":
                value = _ema(cast(args[0]), int(args[1]))
                # EMA carries prior values, including a previously ill-conditioned observation.
                if np.ndim(incoming[0]):
                    small = np.logical_or.accumulate(incoming[0], axis=0)
            elif op in ("ewm_mean", "ewm_std"):
                value = _ewm(cast(args[0]), op, *opts)
            elif op == "rsi":
                delta = _last_finite_change(cast(args[0]))
                gain = _wilder(np.maximum(delta, 0), int(args[1]))
                loss = _wilder(np.maximum(-delta, 0), int(args[1]))
                total = gain + loss
                value = 100 * gain / np.where(total == 0, 1, total)
            elif op in ("atr", "trange"):
                value = _true_range(*map(cast, args[:3]))
                if op == "atr" and args[3] != 1:
                    value = _wilder(value, int(args[3]))
            elif op == "macd":
                x, fast, slow, signal = args
                x = cast(x)
                line = _ema(x, int(fast), int(slow)) - _ema(x, int(slow))
                signal = _ema(line, int(signal))
                value = (np.where(np.isnan(signal), np.nan, line), signal, line - signal)[opts[0]]
            elif op == "bbands":
                x, up = args
                period, down, band = opts
                mean = _window("rolling_mean", x.astype(np.float32), period, 0)
                spread = _window("rolling_std", x.astype(np.float32), period, 0)
                value = (cast(mean) + cast(up) * cast(spread), mean, cast(mean) - cast(down) * cast(spread))[band]
            elif op in WINDOWS:
                x, *paired = [a.astype(np.float32) for a in args]
                value = _window(op, x, *opts, *paired)
            elif op in CROSS:
                value = _cross(op, args[0].astype(np.float32), (*args[1:], *opts), panels, dtype)
            else:
                raise ValueError(f"Unsupported oracle operator {op}")
            if len(values) in stored and isinstance(value, np.ndarray):
                value = value.astype(np.float32, copy=False)
            values.append(value)
            sensitive.append(small)
    return np.asarray(values[-1], dtype=np.float32), np.broadcast_to(sensitive[-1], shape)


def reference(nodes, panels, bindings, dtype):
    """Run the independent CPU interpreter without Sandevistan compiler or runtime."""
    return _interpret(nodes, panels, bindings, dtype)[0]


def _expression(nodes, tensors):
    import sandevistan as sdv

    values = []
    for node in nodes:
        op, opts = node.op, node.options
        args = tuple(values[i] for i in node.inputs)
        if op == "input":
            value = sdv.Expr("input", attrs={"tensor": tensors[opts[0]]})
        elif op == "literal":
            value = opts[0]
        elif op == "param":
            value = sdv.param(opts[0])
        elif op in POINT and op not in COMPARISONS:
            value = POINT[op](*args)
        elif op in ("rank_first", "rank_average"):
            value = sdv.cs_rank(*args, ties=op.removeprefix("rank_"))
        elif op == "cs_group_demean":
            value = sdv.cs_demean(*args, group_id=tensors["groups"])
        elif op == "cs_neutralize":
            value = sdv.cs_neutralize(*args, exposures=tensors["exposures"])
        elif op.startswith("winsor_"):
            value = sdv.cs_winsorize(*args, method=op.removeprefix("winsor_"), n=opts[0])
        elif op in ("rolling_std", "rolling_cov"):
            value = getattr(sdv, op)(*args, opts[0], ddof=opts[1])
        elif op in WINDOWS:
            value = getattr(sdv, op)(*args, opts[0])
        elif op in ("ewm_mean", "ewm_std"):
            alpha, adjust, minimum, ignore_na, bias = opts
            attrs = dict(alpha=alpha, adjust=adjust, min_periods=minimum, ignore_na=ignore_na)
            value = sdv.ewm_mean(*args, **attrs) if op == "ewm_mean" else sdv.ewm_std(*args, bias=bias, **attrs)
        elif op == "bbands":
            period, down, band = opts
            value = sdv.bbands(args[0], period, args[1], down)[band]
        elif op == "macd":
            value = sdv.macd(*args)[opts[0]]
        else:
            value = getattr(sdv, op)(*args, *opts)
        values.append(value)
    return values[-1]


def _correlations(factors, returns):
    pearson = np.full(factors.shape[:-1], np.nan, dtype=np.float32)
    spearman = pearson.copy()
    for index, grid in enumerate(factors):
        for row, (a, b) in enumerate(zip(grid, returns, strict=True)):
            valid = np.isfinite(a) & np.isfinite(b)
            x, y = a[valid].astype(np.float64), b[valid].astype(np.float64)
            if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
                continue
            ranked = (_ranks(x, True), _ranks(y, True))
            for out, (u, v) in zip((pearson, spearman), ((x, y), ranked), strict=True):
                u, v = u - u.mean(), v - v.mean()
                out[index, row] = np.clip(np.dot(u, v) / np.sqrt(np.dot(u, u) * np.dot(v, v)), -1, 1)
    return pearson, spearman


def _reference_run(case, panels, dtype):
    if case.params:
        names, columns = zip(*case.params, strict=True)
        bindings = (dict(zip(names, row, strict=True)) for row in zip(*columns, strict=True))
    else:
        bindings = ({},)
    values, small = zip(*(_interpret(case.nodes, panels, b, dtype) for b in bindings), strict=True)
    return np.stack(values), np.stack(small)


@contextmanager
def _algo(value):
    key = "SANDEVISTAN_RANK_ALGO"
    old = os.environ.get(key)
    os.environ[key] = value
    try:
        yield
    finally:
        if old is None:
            del os.environ[key]
        else:
            os.environ[key] = old


def _cuda_grid(expr, params, returns, config, chunk):
    # Observe the public grid search's materialized chunks before metrics consume them.
    # This leaves the scheduler, prefix reuse, and actual chunk widths under test.
    import sandevistan as sdv
    from sandevistan import runtime

    factor = np.empty((len(next(iter(params.values()))), *returns.shape), dtype=np.float32)
    seen = np.zeros(len(factor), dtype=bool)
    execute = runtime._grid_chunk
    execute_reuse = runtime._GridReuse.execute
    reused = 0

    def record(plan, configuration, prepared, bindings, start, stop, *, reuse=None):
        result = execute(plan, configuration, prepared, bindings, start, stop, reuse=reuse)
        factor[start:stop] = result.cpu().numpy()
        seen[start:stop] = True
        return result

    def record_reuse(*args):
        nonlocal reused
        result = execute_reuse(*args)
        reused += result is not None
        return result

    with patch.object(runtime, "_grid_chunk", record), patch.object(runtime._GridReuse, "execute", record_reuse):
        summary = sdv.grid_search(expr, params, returns, config=config, param_chunk_size=chunk,
                                  warmup_bars=0, metrics=("ic", "rank_ic"), aligned_params=True)
    if not seen.all():
        raise RuntimeError("grid_search did not materialize every requested parameter row")
    return {"factor": factor, "ic": summary.daily_ic.cpu().numpy(),
            "rank_ic": summary.daily_rank_ic.cpu().numpy()}, {"limit": summary.chunk_size, "reused": reused}


def _cuda_unparametrized(expr, returns, config, graph=False):
    import sandevistan as sdv

    factor = sdv.compute(expr, config=config, use_cuda_graph=graph)
    ic = sdv.cs_ic(factor, returns, method="pearson")
    rank_ic = sdv.cs_ic(factor, returns, method="spearman")
    return {"factor": factor.cpu().numpy()[None], "ic": ic.cpu().numpy()[None],
            "rank_ic": rank_ic.cpu().numpy()[None]}, factor


def _position(mask, expected, actual):
    position = tuple(int(i) for i in np.argwhere(mask)[0])
    return {"index": position, "expected": repr(float(expected[position])), "actual": repr(float(actual[position]))}


def _compare(expected, actual, *, tolerance, small=None, bitwise=False, allow_below=None):
    if expected.shape != actual.shape or expected.dtype != actual.dtype:
        return {"pass": False, "shape": (list(expected.shape), list(actual.shape)),
                "dtype": (str(expected.dtype), str(actual.dtype))}
    finite = np.isfinite(expected) & np.isfinite(actual)
    mask_diff = ((np.isnan(expected) != np.isnan(actual)) | (np.isposinf(expected) != np.isposinf(actual))
                 | (np.isneginf(expected) != np.isneginf(actual)))
    delta = np.zeros(expected.shape, dtype=np.float64)
    np.subtract(expected, actual, out=delta, where=finite, dtype=np.float64)
    np.abs(delta, out=delta)
    result = {"max_abs_err": float(delta.max(initial=0)), "finite": int(finite.sum()),
              "mask_mismatch": int(mask_diff.sum())}
    if bitwise:
        bits_diff = expected.view(np.uint32) != actual.view(np.uint32)
        bad = bits_diff
        if allow_below is not None:
            # The exception permits numerical differences, while special values and zero signs stay exact.
            nonzero = (expected != 0) | (actual != 0)
            bad = bits_diff & (~finite | ~nonzero | (delta >= allow_below))
        result["bit_mismatch"] = int(bits_diff.sum())
        result["allowed_bit_mismatch"] = int(bits_diff.sum() - bad.sum())
        bad = bad | mask_diff
    else:
        bad = finite & (delta > tolerance)
        if small is not None:
            mixed_atol = 1e-4 + 1e-3 * np.where(np.isfinite(expected), np.abs(expected), 0)
            allowed = bad & small & (delta <= mixed_atol)
            result["small_denominator_cells"] = int(small.sum())
            result["mixed_tolerance_passes"] = int(allowed.sum())
            bad = bad & ~allowed
        bad = bad | mask_diff
    result["pass"] = not bad.any()
    if not result["pass"]:
        result["bad_cells"] = int(bad.sum())
        result["first_difference"] = _position(bad, expected, actual)
    return result


def _rank_binaries(device):
    from sandevistan import cross_triton, eval as grid_eval

    kernels = (*cross_triton.RANK_KERNELS, grid_eval._rank_sorted_kernel,
               grid_eval._wide_spearman_kernel, grid_eval._wide_spearman_radix_kernel)
    binaries = {}
    for kernel in kernels:
        if device.index in kernel.device_caches:
            for binary in kernel.device_caches[device.index][0].values():
                binaries[f"{binary.name}:{binary.hash[:12]}"] = int(binary.n_spills)
    return binaries


def _cuda_allocations(device):
    import torch
    from sandevistan.cross_triton import _RANK_RADIX_WORKSPACES

    torch.cuda.synchronize(device)
    allocated = torch.cuda.memory_allocated(device)
    workspace = _RANK_RADIX_WORKSPACES.get(device)
    # Radix scratch is intentionally persistent and bounded by the runtime.
    # Match its live allocator blocks because memory_allocated includes padding
    # on unsplit blocks, such as the 13.5 MiB key buffer allocated on A100.
    cached = logical = 0
    if workspace is not None:
        tensors = tuple(value for value in (workspace.keys, workspace.indices, workspace.ranks) if value is not None)
        addresses = {value.data_ptr() for value in tensors}
        blocks = {
            block["address"]: block["size"]
            for segment in torch.cuda.memory_snapshot() if segment["device"] == device.index
            for block in segment["blocks"]
            if block["state"] == "active_allocated" and block["address"] in addresses
        }
        if blocks.keys() != addresses:
            raise RuntimeError("Could not identify every rank workspace buffer in the CUDA allocator snapshot")
        cached = sum(blocks.values())
        logical = sum(value.nbytes for value in tensors)
    return {"allocated_bytes": allocated, "rank_workspace_bytes": cached,
            "rank_workspace_padding_bytes": cached - logical, "other_bytes": allocated - cached}


def _inputs(case, panels, device):
    import torch

    names = {node.options[0] for node in case.nodes if node.op == "input"} | {"returns"}
    operators = {node.op for node in case.nodes}
    if "cs_neutralize" in operators:
        names.add("exposures")
    if "cs_group_demean" in operators:
        names.add("groups")
    return {name: torch.from_numpy(panels[name]).to(device=device) for name in sorted(names)}


def _warm_cuda_libraries(device):
    import sandevistan as sdv
    import torch

    # Initialize PyTorch's persistent BLAS/solver scratch before leak accounting.
    with torch.cuda.device(device), torch.no_grad():
        x = torch.arange(32, dtype=torch.float32, device=device).view(4, 8)
        exp = torch.stack((x / 32, (x % 3) - 1), dim=-1)
        expr = sdv.cs_neutralize(x * sdv.param("scale"), exp)
        for dtype in ("float32", "float64"):
            config = sdv.CompileConfig(compute_dtype=dtype)
            sdv.compute_grid(expr, {"scale": [0.5, 1.0]}, config=config)
            sdv.compute(sdv.cs_neutralize(x, exp), config=config)


def _run_dtype(case, device, dtype, record):
    import sandevistan as sdv
    from sandevistan import _cuda_graph

    params = dict(case.params)
    operators = {node.op for node in case.nodes}
    tolerance = 1e-5 if dtype == "float64" else 1e-4
    baseline_cfg = sdv.CompileConfig(compute_dtype=dtype, reuse_param_subgraphs=False, fuse_online_ic=False)
    target_cfg = sdv.CompileConfig(compute_dtype=dtype, reuse_param_subgraphs=True, fuse_online_ic=False)
    panels = make_panels(case, 0)
    ref, small = _reference_run(case, panels, dtype)
    gpu = _inputs(case, panels, device)
    expr = _expression(case.nodes, gpu)
    record.update(checks={}, chunks={}, graph_replays=0, graph_fallbacks=0)

    def check(label, outputs, reference_outputs, *, math=False, risky=small):
        for name, output in outputs.items():
            neutral = ("cs_neutralize" in operators and dtype == "float32")
            exception = 1e-6 if neutral or name == "rank_ic" else None
            record["checks"][f"{label}.{name}"] = _compare(
                reference_outputs[name], output, tolerance=tolerance,
                small=risky if math and name == "factor" else None, bitwise=not math, allow_below=exception,
            )

    def check_oracle(label, actual, factor=ref, risky=small, returns=panels["returns"]):
        check(f"oracle_vs_{label}", {"factor": actual["factor"]}, {"factor": factor}, math=True, risky=risky)
        # Recompute reductions on the same representable FP32 values. A one-ULP
        # factor change can split a Spearman tie without violating the factor gate.
        pearson, spearman = _correlations(actual["factor"], returns)
        check(f"oracle_reduction_vs_{label}", {"ic": actual["ic"], "rank_ic": actual["rank_ic"]},
              {"ic": pearson, "rank_ic": spearman}, math=True)

    with _algo("bitonic"):
        if params:
            baseline, chunk = _cuda_grid(expr, params, gpu["returns"], baseline_cfg, len(next(iter(params.values()))))
            record["chunks"]["baseline"] = chunk
        else:
            baseline, _ = _cuda_unparametrized(expr, gpu["returns"], baseline_cfg)
    check_oracle("baseline", baseline)

    for algo, limit in (("auto", "auto"), ("radix", "auto"), ("auto", 1)) if params else (
        ("auto", None), ("radix", None),
    ):
        label = f"{algo}_chunk_{limit}" if params else algo
        with _algo(algo):
            if params:
                actual, chunk = _cuda_grid(expr, params, gpu["returns"], target_cfg, limit)
                record["chunks"][label] = chunk
            else:
                actual, _ = _cuda_unparametrized(expr, gpu["returns"], target_cfg)
        check(f"baseline_vs_{label}", actual, baseline)
        check_oracle(label, actual)

    if params:
        return
    capture_expected = "cs_neutralize" not in operators
    capture = None
    with _algo("auto"):
        captured, retained = _cuda_unparametrized(expr, gpu["returns"], target_cfg, graph=True)
        current = _cuda_graph._GRAPHS.get(device)
        check("baseline_vs_graph_initial", captured, baseline)
        check_oracle("graph_initial", captured)
        if current is not None:
            capture = current[1]
        elif capture_expected:
            record["capture_missing"] = True
        else:
            record["graph_fallbacks"] += 1
        for replay in (1, 2):
            new_panels = make_panels(case, replay)
            new_reference, new_small = _reference_run(case, new_panels, dtype)
            new_gpu = _inputs(case, new_panels, device)
            new_expr = _expression(case.nodes, new_gpu)
            with _algo("bitonic"):
                new_baseline, _ = _cuda_unparametrized(new_expr, new_gpu["returns"], baseline_cfg)
            actual, replay_output = _cuda_unparametrized(new_expr, new_gpu["returns"], target_cfg, graph=True)
            check(f"baseline_vs_graph_replay_{replay}", actual, new_baseline)
            check_oracle(f"graph_replay_{replay}", actual, new_reference, new_small, new_panels["returns"])
            current = _cuda_graph._GRAPHS.get(device)
            if capture is not None and current is not None and current[1] is capture:
                record["graph_replays"] += 1
            elif capture_expected:
                record["capture_missing"] = True
            else:
                record["graph_fallbacks"] += 1
            del replay_output, new_gpu, new_expr
        record["checks"]["graph_output_ownership.factor"] = _compare(
            captured["factor"], retained.cpu().numpy()[None], tolerance=0, bitwise=True,
        )


def run_case(case: Case, device) -> dict:
    import sandevistan as sdv
    import torch

    before = _cuda_allocations(device)
    binaries_before = set(_rank_binaries(device))
    result = {"case": case.index, "feature": case.feature, "shape": case.shape, "depth": case.depth,
              "ops": dict(Counter(node.op for node in case.nodes if node.inputs)),
              "params": len(case.params), "combinations": len(case.params[0][1]) if case.params else 1,
              "dtypes": {}}
    started = time.perf_counter()
    for dtype in ("float64", "float32"):
        details = {}
        result["dtypes"][dtype] = details
        try:
            with torch.cuda.device(device), torch.no_grad():
                _run_dtype(case, device, dtype, details)
        except Exception as exc:
            details["error"] = f"{type(exc).__name__}: {exc}"
            details["traceback"] = traceback.format_exc()
        finally:
            sdv.clear_cuda_graph_cache()
    after = _cuda_allocations(device)
    compiled = _rank_binaries(device)
    result["new_rank_binaries"] = {name: count for name, count in compiled.items() if name not in binaries_before}
    result["allocations"] = {"before": before, "after": after, "delta_other_bytes": after["other_bytes"] - before["other_bytes"]}
    result["seconds"] = time.perf_counter() - started
    result["pass"] = (
        result["allocations"]["delta_other_bytes"] == 0 and not any(result["new_rank_binaries"].values()) and all(
            "error" not in stats and not stats.get("capture_missing") and all(c["pass"] for c in stats["checks"].values())
            for stats in result["dtypes"].values()
        )
    )
    return result


def _atomic_write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def write_repro(case, result, directory):
    path = directory / f"case_{case.index}.py"
    # A literal graph is embedded so a future generator change cannot alter the failing AST.
    header = """#!/usr/bin/env python3
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmarks.stress.fuzz_ast import Case, Node, _warm_cuda_libraries, run_case

"""
    body = f"case = {case!r}\n"
    body += (
        f"# Input summary: seed={case.seed}, shape={case.shape!r}, replay streams 10, 11, 12\n"
        "# Inputs regenerate deterministically with NaN blocks/rows, signed zeros, infinities,\n"
        "# constant rows, masked groups/exposures, and an extreme-denominator panel.\n"
        "requested = torch.device(sys.argv[1] if len(sys.argv) > 1 else 'cuda')\n"
        "device = torch.device('cuda', torch.cuda.current_device() if requested.index is None else requested.index)\n"
        "_warm_cuda_libraries(device)\n"
        "report = run_case(case, device)\n"
        "print(json.dumps(report, indent=2))\n"
        "raise SystemExit(0 if report['pass'] else 1)\n"
    )
    _atomic_write(path, header + body)
    result["repro"] = str(path)


def _report(result):
    lines = [
        "Sandevistan v1.7 stage 3 · AST differential fuzzing",
        f"Seed {result['seed']}, start case {result['start_case']}, device {result['device']}",
        f"Cases {result['passed']}/{result['cases']} passed, {result['seconds']:.2f} s",
        f"Maximum error FP64 {result['max_abs_err']['float64']:.8g}, FP32 {result['max_abs_err']['float32']:.8g}",
        f"Small denominator observations {result['small_denominator_cells']}, mixed tolerance passes {result['mixed_tolerance_passes']}",
        f"CUDA Graph replays {result['graph_replays']}, documented neutralization fallbacks {result['graph_fallbacks']}",
        f"Chunks that reused parameter subgraphs {result['reused_chunks']}",
        f"Rank/Spearman kernels {len(result['rank_spills'])}, spills {result['spills']}",
        f"Maximum adjusted CUDA allocation increase {result['max_cuda_growth_bytes']} bytes, final increase {result['final_cuda_growth_bytes']} bytes",
        f"Maximum exact radix allocator padding {result['max_rank_workspace_padding_bytes']} bytes",
        f"Gate status {'PASS' if result['pass'] else 'FAIL'}",
        "",
        "Operator coverage (reachable nodes)",
    ]
    lines.extend(f"{op:24s} {count:6d}" for op, count in result["coverage"].items())
    lines.extend(("", "Panel widths", ", ".join(f"{n}: {count}" for n, count in result["widths"].items())))
    lines.extend(("", "Rank/Spearman binaries", *(f"{name}: {spills} spills" for name, spills in result["rank_spills"].items())))
    lines.extend(("", "Case results"))
    for case in result["results"]:
        detail = []
        for name, stats in case["dtypes"].items():
            if "error" in stats:
                detail.append(f"{name} {stats['error']}")
            if stats.get("capture_missing"):
                detail.append(f"{name} graph capture/replay missing")
            for label, check in stats.get("checks", {}).items():
                if not check["pass"]:
                    detail.append(f"{name} {label} {check.get('bad_cells', 0)} cells, max {check.get('max_abs_err', float('nan')):.8g}")
        if growth := case["allocations"]["delta_other_bytes"]:
            detail.append(f"adjusted CUDA allocation delta {growth} bytes")
        detail.extend(f"{name}: {spills} spills" for name, spills in case["new_rank_binaries"].items() if spills)
        lines.append(f"{case['case']:4} {'PASS' if case['pass'] else 'FAIL'} {case['feature']:17} {case['shape']} "
                     f"P={case['combinations']:2} {case['seconds']:.3f} s" + (" | " + " | ".join(detail) if detail else ""))
        if "repro" in case:
            lines.append(f"     Repro {case['repro']}")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1700)
    parser.add_argument("--cases", type=int, default=500)
    parser.add_argument("--start-case", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--report", type=Path, default=Path("artifacts/v1.7_stress_fuzz_report.txt"))
    parser.add_argument("--json", type=Path, default=Path("artifacts/v1.7_stress_fuzz_report.json"))
    parser.add_argument("--repro-dir", type=Path, default=Path("artifacts/fuzz_repros"))
    parser.add_argument("--progress-every", type=int, default=25)
    args = parser.parse_args(argv)
    if args.cases < 1 or min(args.seed, args.start_case, args.progress_every) < 0:
        parser.error("--cases must be positive and --seed, --start-case and --progress-every must be nonnegative")

    import torch

    chosen = torch.device(args.device)
    if chosen.type != "cuda" or not torch.cuda.is_available():
        parser.error("CUDA is required for the baseline, optimized execution, and memory/spill checks")
    device = torch.device("cuda", torch.cuda.current_device() if chosen.index is None else chosen.index)
    _warm_cuda_libraries(device)
    initial = _cuda_allocations(device)
    started = time.perf_counter()
    results = []
    coverage = Counter()
    widths = Counter()
    for index in range(args.start_case, args.start_case + args.cases):
        case = generate_case(args.seed, index)
        result = run_case(case, device)
        results.append(result)
        coverage.update(result["ops"])
        widths.update([case.shape[1]])
        if not result["pass"]:
            write_repro(case, result, args.repro_dir)
        if not result["pass"] or (args.progress_every and len(results) % args.progress_every == 0):
            print(f"case {index} {'PASS' if result['pass'] else 'FAIL'} · {len(results)}/{args.cases}", flush=True)

    details = [v for result in results for v in result["dtypes"].values()]
    checks = [v for detail in details for v in detail.get("checks", {}).values()]
    all_spills = _rank_binaries(device)
    aggregate = {
        "seed": args.seed, "start_case": args.start_case, "cases": args.cases,
        "device": f"{device} {torch.cuda.get_device_name(device)}",
        "seconds": time.perf_counter() - started,
        "passed": sum(r["pass"] for r in results),
        "coverage": {op: coverage[op] for op in sorted(FEATURES)}, "widths": dict(sorted(widths.items())),
        "max_abs_err": {dtype: max((
            check["max_abs_err"] for item in results for label, check in item["dtypes"][dtype].get("checks", {}).items()
            if label.startswith("oracle_vs_") and "max_abs_err" in check
        ), default=0) for dtype in ("float64", "float32")},
        "small_denominator_cells": sum(check.get("small_denominator_cells", 0) for check in checks),
        "mixed_tolerance_passes": sum(check.get("mixed_tolerance_passes", 0) for check in checks),
        "graph_replays": sum(detail.get("graph_replays", 0) for detail in details),
        "graph_fallbacks": sum(detail.get("graph_fallbacks", 0) for detail in details),
        "reused_chunks": sum(item["reused"] for detail in details for item in detail.get("chunks", {}).values()),
        "rank_spills": all_spills, "spills": sum(all_spills.values()), "results": results,
        "max_rank_workspace_padding_bytes": max(r["allocations"]["after"]["rank_workspace_padding_bytes"] for r in results),
        "max_cuda_growth_bytes": max(r["allocations"]["after"]["other_bytes"] - initial["other_bytes"] for r in results),
        "final_cuda_growth_bytes": results[-1]["allocations"]["after"]["other_bytes"] - initial["other_bytes"],
    }
    aggregate["pass"] = (
        aggregate["passed"] == args.cases and not aggregate["spills"] and aggregate["max_cuda_growth_bytes"] == 0
    )
    _atomic_write(args.report, _report(aggregate))
    _atomic_write(args.json, json.dumps(aggregate, indent=2, allow_nan=False) + "\n")
    print(f"Stage 3 {'PASS' if aggregate['pass'] else 'FAIL'} · {aggregate['passed']}/{args.cases} case passes",
          flush=True)
    return 0 if aggregate["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
