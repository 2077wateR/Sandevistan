"""Independent NumPy execution of the registered Alpha101 formula DAGs.

The formula spellings come from the repository's Alpha101 registry, based on
Appendix A of https://arxiv.org/abs/1601.00991. This oracle checks how those
formulas execute. The handwritten equations in tests/test_v12_alpha101.py
also provide checks of the registry's formula translations.

NumPy uses FP64 math with FP32 storage at tensor inputs, standalone
operator inputs and outputs, and the returned output. Pointwise operands
from an earlier standalone depth also cross an FP32 storage boundary.
Pointwise operations at the same depth retain their FP64 precision.
"""

import numpy as np

from sandevistan.ir import OpCategory, _canonicalize
from sandevistan.partition import FusedStage, _partition


_POINTWISE = {
    "abs": np.abs,
    "add": np.add,
    "div": np.divide,
    "eq": np.equal,
    "ge": np.greater_equal,
    "gt": np.greater,
    "le": np.less_equal,
    "lt": np.less,
    "maximum": np.maximum,
    "minimum": np.minimum,
    "mul": np.multiply,
    "neg": np.negative,
    "sign": np.sign,
    "sub": np.subtract,
}
_REDUCTIONS = {
    "rolling_sum": np.sum,
    "rolling_mean": np.mean,
    "rolling_max": np.max,
    "rolling_min": np.min,
    "rolling_prod": np.prod,
    "ts_argmax": np.argmax,
    "ts_argmin": np.argmin,
}
_WINDOWS = {*_REDUCTIONS, "decay_linear", "rolling_std", "rolling_corr", "rolling_cov", "ts_rank"}
_CROSS = {"cs_group_demean", "cs_scale", "cs_rank"}
_STANDALONE = _WINDOWS | _CROSS | {"shift"}


def _stored(x):
    return np.asarray(x, dtype=np.float32).astype(np.float64)


def _shift(x, n):
    if n == 0:
        return x
    out = np.full_like(x, np.nan)
    if n < len(x):
        out[n:] = x[:-n]
    return out


def _window(op, inputs, attrs):
    d = attrs["window"]
    x = _shift(_stored(inputs[0]), attrs.get("lag", 0))
    out = np.full_like(x, np.nan)
    if d > len(x):
        return out

    view = np.lib.stride_tricks.sliding_window_view
    a = view(x, d, axis=0)
    valid = np.isfinite(a).all(axis=-1)
    if op in _REDUCTIONS:
        value = _REDUCTIONS[op](a, axis=-1)
        if op == "rolling_mean":
            valid = ~np.isnan(a).any(axis=-1)
    elif op == "rolling_std":
        value = a.std(axis=-1, ddof=attrs["ddof"])
    elif op == "ts_rank":
        latest = a[..., -1:]
        value = ((a < latest).sum(axis=-1) + ((a == latest).sum(axis=-1) + 1) / 2) / d
    elif op == "decay_linear":
        weights = np.arange(1, d + 1, dtype=np.float64)
        value = np.sum(a * weights, axis=-1) / weights.sum()
    else:
        b = view(_stored(inputs[1]), d, axis=0)
        valid &= np.isfinite(b).all(axis=-1)
        # Center on an observed value. Leave the division by the count
        # outside the determinant to preserve exact zeros on discrete ranks.
        a, b = (x - x[..., :1] for x in (a, b))
        sa, sb = a.sum(axis=-1), b.sum(axis=-1)
        cross = d * (a * b).sum(axis=-1) - sa * sb
        if op == "rolling_cov":
            value = cross / (d * (d - attrs["ddof"]))
        else:
            aa = d * (a * a).sum(axis=-1) - sa * sa
            bb = d * (b * b).sum(axis=-1) - sb * sb
            valid &= (aa > d * d * 1e-15) & (bb > d * d * 1e-15)
            value = np.clip(cross / np.sqrt(aa * bb), -1, 1)

    out[d - 1:] = np.where(valid, value, np.nan)
    return _stored(out)


def _rank(x, ties):
    out = np.full_like(x, np.nan)
    for row, destination in zip(x, out, strict=True):
        valid = np.isfinite(row) if ties == "average" else ~np.isnan(row)
        values = row[valid]
        if not values.size:
            continue
        if ties == "average":
            _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
            positions = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
        else:
            positions = np.empty(values.size, dtype=np.float64)
            positions[np.argsort(values, kind="stable")] = np.arange(1, values.size + 1)
        destination[valid] = positions / values.size
    return out


def _group_demean(x, group_id):
    out = np.full_like(x, np.nan)
    for row, labels, destination in zip(x, group_id, out, strict=True):
        valid = np.isfinite(row) & (labels >= 0)
        _, index, counts = np.unique(labels[valid], return_inverse=True, return_counts=True)
        values = row[valid]
        means = np.bincount(index, weights=values) / counts
        destination[valid] = values - means[index]
    return out


def _cross(op, x, attrs):
    x = _stored(x)
    if op == "cs_rank":
        result = _rank(x, attrs.get("ties", "first"))
    elif op == "cs_group_demean":
        result = _group_demean(x, attrs["group_id"].detach().numpy())
    else:
        valid = np.isfinite(x)
        denom = np.where(valid, np.abs(x), 0).sum(axis=1, keepdims=True)
        result = np.where(valid & (denom != 0), attrs["a"] * x / denom, np.nan)
    return _stored(result)


def _multiply_add32(a, b, c):
    # A double-precision product holds the FP32 significands before the sum
    # and final single-precision rounding.
    return np.asarray(np.asarray(a, dtype=np.float64) * b + c, dtype=np.float32)


def _ewm(x, attrs):
    """Recursive exponentially weighted mean with elapsed-bar decay."""
    if attrs["adjust"] or attrs["ignore_na"] or attrs["min_periods"] != 1:
        raise ValueError("The staged oracle only supports Alpha191's recursive mean")
    dtype = x.dtype.type
    alpha, decay = dtype(attrs["alpha"]), dtype(1 - attrs["alpha"])
    out = np.empty_like(x)
    mean = np.full(x.shape[1], np.nan, dtype=dtype)
    weight = np.ones_like(mean)
    for index, observation in enumerate(x):
        valid = np.isfinite(observation)
        weight *= decay
        inverse = 1 / (weight + alpha)
        old_fraction, new_fraction = weight * inverse, alpha * inverse
        delta = observation - mean
        if dtype is np.float32:
            plus = _multiply_add32(new_fraction, delta, mean)
            minus = _multiply_add32(-old_fraction, delta, observation)
        else:
            plus, minus = mean + new_fraction * delta, observation - old_fraction * delta
        updated = np.where(old_fraction >= new_fraction, plus, minus)
        mean = np.where(valid, np.where(np.isnan(mean), observation, updated), mean)
        weight = np.where(valid, dtype(1), weight)
        out[index] = mean
    return out


def _apply(op, args, attrs):
    if op in _POINTWISE:
        return _POINTWISE[op](*args)
    if op in _WINDOWS:
        return _window(op, args, attrs)
    if op in _CROSS:
        return _cross(op, args[0], attrs)
    if op == "shift":
        return _shift(_stored(args[0]), attrs["periods"])
    if op == "diff1":
        return args[0] - _shift(args[0], 1)
    if op == "logical_and":
        return (args[0] != 0) & (args[1] != 0)
    if op == "logical_or":
        return (args[0] != 0) | (args[1] != 0)
    if op == "where":
        return np.where(args[0] != 0, args[1], args[2])
    if op == "log":
        x = args[0]
        return np.where(np.isfinite(x) & (x > 0), np.log(x), np.nan)
    if op == "signedpower":
        x, exponent = args
        return np.sign(x) * np.power(np.abs(x), exponent)
    if op == "power":
        return np.power(*args)
    if op in ("ema", "ewm_mean"):
        return _ewm(args[0], attrs)
    raise ValueError(f"Unsupported NumPy oracle operator {op!r}")


def reference(expr):
    """Evaluate a registered Alpha101 expression bound to CPU tensors."""
    graph, (root,), _ = _canonicalize((expr,))
    values = []
    depths = []
    with np.errstate(all="ignore"):
        for node in graph:
            op, attrs = node.op, node.attrs
            depth = max((depths[gid] for gid in node.input_gids), default=0) + (op in _STANDALONE)
            args = tuple(
                _stored(values[gid]) if depths[gid] < depth and graph[gid].op != "const" else values[gid]
                for gid in node.input_gids
            )
            if op == "input":
                value = _stored(attrs["tensor"].detach().numpy())
            elif op == "const":
                value = np.float64(attrs["val"])
            else:
                value = _apply(op, args, attrs)
            # Boolean comparisons become numeric inside the expression IR.
            values.append(np.asarray(value, dtype=np.float64))
            depths.append(depth)
        return _stored(values[root])


def staged_reference(expr, config):
    """Evaluate an Alpha191 expression with an independent NumPy stage oracle.

    The CPU partition supplies fusion membership only. All operands, window
    reductions and state updates are computed here from the input panels.
    Values crossing kernel boundaries are rounded to FP32, including the
    original store preserved by a folded standalone epilogue.
    """
    plan = _partition(expr, config)
    graph = plan.graph
    fused_groups = {}
    pointwise_groups = set()
    barriers = {OpCategory.STANDALONE_TS, OpCategory.CROSS_SECTIONAL}
    for index, stage in enumerate(plan.stages):
        if isinstance(stage, FusedStage):
            fused_groups.update(dict.fromkeys(stage.node_gids, index))
            pointwise_groups.add(index)
        else:
            for gid in stage.output_gids:
                # Folded epilogue nodes are still present in the formula DAG.
                # They retain compute precision after the reduction's FP32 store.
                while graph[gid].category not in barriers:
                    fused_groups[gid] = index
                    (gid,) = (dep for dep in graph[gid].input_gids if graph[dep].op != "const")

    values, stored = [], []
    compute_dtype = np.dtype(config.compute_dtype)

    def load(dep, group, dtype):
        same_group = group is not None and fused_groups.get(dep) == group
        source = values if graph[dep].op == "const" or same_group else stored
        return np.asarray(source[dep], dtype=dtype)

    with np.errstate(all="ignore"):
        for gid, node in enumerate(graph):
            if node.op == "input":
                value = node.attrs["tensor"].detach().numpy()
            elif node.op == "const":
                value = np.float64(node.attrs["val"])
            else:
                group = fused_groups.get(gid)
                dtype = compute_dtype if group is not None else np.float64
                args = tuple(load(dep, group, dtype) for dep in node.input_gids)
                op = {"mean_projection": "rolling_mean", "std_projection": "rolling_std"}.get(node.op, node.op)
                value = _apply(op, args, node.attrs)
                if dtype == np.float32 and group in pointwise_groups and op in ("add", "sub"):
                    # Only contract a product computed in this same kernel.
                    for index, dep in enumerate(node.input_gids):
                        if graph[dep].op == "mul" and fused_groups.get(dep) == group:
                            a, b = (load(term, group, dtype) for term in graph[dep].input_gids)
                            other = args[1 - index]
                            if op == "sub":
                                if index == 0:
                                    other = -other
                                else:
                                    a = -a
                            value = _multiply_add32(a, b, other)
                            break
                value = np.asarray(value, dtype=dtype)
            values.append(value)
            stored.append(np.asarray(value, dtype=np.float32))
    (root,) = plan.root_gids
    return stored[root]
