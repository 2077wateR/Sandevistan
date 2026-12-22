"""Hard lookbacks on the original time axis."""

from bisect import bisect_left
from collections.abc import Mapping, Sequence

import torch

from ._runtime_period import period_bound
from .ir import _WINDOW_OPS, _canonicalize
from .partition import _normalize_roots, _period_inputs, _value_inputs


def _read_periods(vector, name):
    """Read the small period vector before submitting GPU work."""
    if not isinstance(vector, torch.Tensor):
        if isinstance(vector, Sequence) and any(isinstance(value, bool) for value in vector):
            raise ValueError(f"period parameter {name!r} must contain integers")
        try:
            original = torch.as_tensor(vector)
        except (OverflowError, RuntimeError) as exc:
            raise ValueError(f"Invalid period parameter vector {name!r}") from exc
        vector = torch.as_tensor(vector, dtype=torch.float64) if original.is_floating_point() else original
    if (vector.ndim != 1 or not vector.numel() or vector.layout != torch.strided
            or vector.dtype == torch.bool or vector.is_complex()):
        raise ValueError(f"period parameter {name!r} must be a vector of positive integers")
    host = vector.detach().to(device="cpu")
    if host.is_floating_point():
        host = host.double()
        valid = (host > 0) & (host < 2**63) & (host == host.trunc())
    else:
        # Some PyTorch versions lack uint16/uint32 comparisons. Values of
        # uint64 above INT64_MAX wrap negative and are rejected as well.
        host = host.to(torch.int64)
        valid = host > 0
    if not bool(valid.all()):
        raise ValueError(f"period parameter {name!r} must contain finite positive integers")
    return host.to(torch.int64)


def _max_lookback(graph, root_gids, periods):
    columns = {key: value.tolist() for key, value in periods.items()}
    count = len(next(iter(columns.values()))) if columns else 1
    maximum = 0
    for row in range(count):
        lookbacks = []
        for node in graph:
            values = _value_inputs(node)
            lookback = max((lookbacks[dep] for dep in values), default=0)
            delay = 0
            period_deps = _period_inputs(node)
            if period_deps:
                span = graph[period_deps[0]]
                size = columns[span.attrs["name"]][row] if span.op == "param" else span.attrs["val"]
                end = size
                if len(period_deps) == 2:
                    slow = graph[period_deps[1]]
                    end = columns[slow.attrs["name"]][row] if slow.op == "param" else slow.attrs["val"]
                    if size > end:
                        raise ValueError("MACD fast period must be <= slow period in each parameter combination")
                delay = end - int(node.op == "ema")
            elif "alpha" in node.attrs:
                minimum = node.attrs["min_periods"]
                if node.op == "ewm_var" and not node.attrs["bias"]:
                    minimum = max(2, minimum)
                delay = minimum - 1
            elif node.op in ("trange", "diff1", "pct_change1"):
                delay = 1
            elif node.op == "shift":
                delay = period_bound(node.attrs["periods"])
            elif node.op in (*_WINDOW_OPS, "rolling_mean", "rolling_std", "mean_projection", "std_projection"):
                delay = period_bound(node.attrs["window"]) - 1 + period_bound(node.attrs.get("lag", 0))
            tf = node.attrs.get("timeframe")
            if tf is None:
                lookback += delay
            else:
                closes = tf._close_offsets
                bar = bisect_left(closes, lookback) + delay
                if bar >= tf.num_bars:
                    raise ValueError(
                        f"TimeframeIndex has {tf.num_bars} bars, insufficient for {node.op} lookback {bar}"
                    )
                if node.attrs["mtf_mode"] == "closed":
                    lookback = closes[bar]
                elif bar:
                    lookback = max(lookback, closes[bar - 1] + 1)
            lookbacks.append(lookback)
        maximum = max(maximum, *(lookbacks[gid] for gid in root_gids))
    return maximum


def infer_lookback(expr, params=None) -> int:
    """Return the maximum hard lookback over the aligned parameter combinations."""
    roots, _, _ = _normalize_roots(expr)
    graph, root_gids, _ = _canonicalize(roots)
    period_gids = {gid for node in graph for gid in _period_inputs(node)}
    names = {graph[gid].attrs["name"] for gid in period_gids if graph[gid].op == "param"}
    if params is None:
        params = {}
    if not isinstance(params, Mapping):
        raise TypeError("params must be a mapping")
    if not names <= params.keys():
        raise KeyError(f"Missing period parameters: {', '.join(sorted(names - params.keys()))}")
    periods = {name: _read_periods(params[name], name) for name in names}
    if len({vector.numel() for vector in periods.values()}) > 1:
        raise ValueError("All period vectors must have the same length")
    return _max_lookback(graph, root_gids, periods)
