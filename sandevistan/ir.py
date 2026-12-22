"""Lazy expressions and value-aware graph lowering."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from enum import Enum
from numbers import Real
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, Mapping

import torch

from ._runtime_period import RUNTIME_VALUES, RuntimePeriod
from .timeframe import TimeframeIndex

if TYPE_CHECKING:
    from .partition import CompileConfig


class OpCategory(Enum):
    INPUT = "input"
    FUSABLE = "fusable"
    ELEMENTWISE = "elementwise"
    STANDALONE_TS = "standalone_ts"
    CROSS_SECTIONAL = "cross_sectional"


_EXTREMA_OPS = ("rolling_max", "rolling_min", "ts_argmax", "ts_argmin")
_PAIR_WINDOW_OPS = ("rolling_cov", "rolling_corr")
_PREPROCESS_OPS = ("cs_winsorize", "cs_group_demean", "cs_scale", "cs_neutralize")
_WINDOW_OPS = ("rolling_sum", "rolling_prod", "decay_linear", "ts_rank", *_EXTREMA_OPS, *_PAIR_WINDOW_OPS)
_ELEMENTWISE_OPS = (
    "add", "sub", "mul", "div", "neg", "abs", "log", "sign", "exp", "sqrt", "power", "signedpower",
    "maximum", "minimum", "lt", "le", "gt", "ge", "eq", "ne", "logical_and", "logical_or",
    "logical_not", "where", "mask_like", "drawdown",
)

_OP_CATEGORIES = {
    **dict.fromkeys(_WINDOW_OPS, OpCategory.STANDALONE_TS),
    **dict.fromkeys(_PREPROCESS_OPS, OpCategory.CROSS_SECTIONAL),
    **dict.fromkeys(_ELEMENTWISE_OPS, OpCategory.ELEMENTWISE),
    "input": OpCategory.INPUT,
    "shift": OpCategory.STANDALONE_TS,
    "rolling_mean": OpCategory.STANDALONE_TS,
    "rolling_std": OpCategory.STANDALONE_TS,
    "mean_projection": OpCategory.STANDALONE_TS,
    "std_projection": OpCategory.STANDALONE_TS,
    "cs_demean": OpCategory.CROSS_SECTIONAL,
    "cs_zscore": OpCategory.CROSS_SECTIONAL,
    "cs_rank": OpCategory.CROSS_SECTIONAL,
}


@dataclass(frozen=True, eq=False)
class Expr:
    """An immutable expression node. Tensor leaves reference their original storage."""

    op: str
    inputs: tuple[Expr, ...] = ()
    attrs: Mapping[str, torch.Tensor | TimeframeIndex | int | float | str] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "inputs", tuple(self.inputs))
        object.__setattr__(self, "attrs", MappingProxyType(dict(self.attrs)))

    def __bool__(self) -> bool:
        raise TypeError(
            "Truth value of an Expr is ambiguous. "
            "Use sandevistan.where() for elementwise selection."
        )

    def __add__(self, other):
        return _node("add", self, other)

    def __radd__(self, other):
        return _node("add", other, self)

    def __sub__(self, other):
        return _node("sub", self, other)

    def __rsub__(self, other):
        return _node("sub", other, self)

    def __mul__(self, other):
        return _node("mul", self, other)

    def __rmul__(self, other):
        return _node("mul", other, self)

    def __truediv__(self, other):
        return _node("div", self, other)

    def __rtruediv__(self, other):
        return _node("div", other, self)

    def __pow__(self, other):
        return power(self, other)

    def __rpow__(self, other):
        return power(other, self)

    def __and__(self, other):
        return logical_and(self, other)

    def __rand__(self, other):
        return logical_and(other, self)

    def __or__(self, other):
        return logical_or(self, other)

    def __ror__(self, other):
        return logical_or(other, self)

    def __invert__(self):
        return logical_not(self)

    def __neg__(self):
        return _node("neg", self)

    def __abs__(self):
        return _node("abs", self)

    def __gt__(self, other):
        return _node("gt", self, other)

    def __lt__(self, other):
        return _node("lt", self, other)

    def __ge__(self, other):
        return _node("ge", self, other)

    def __le__(self, other):
        return _node("le", self, other)

    def rolling_mean(self, window: int) -> Expr:
        """Compute a trailing mean over a complete window."""
        return rolling_mean(self, window)

    def ewm_std(self, span=None, alpha=None, adjust=True, bias=False, min_periods=1, ignore_na=False) -> Expr:
        """Compute an exponentially weighted standard deviation."""
        return ewm_std(self, span, alpha, adjust, bias, min_periods, ignore_na)

    def ewm_mean(self, span=None, alpha=None, adjust=True, min_periods=1, ignore_na=False) -> Expr:
        return ewm_mean(self, span, alpha, adjust, min_periods, ignore_na)

    def ewm_var(self, span=None, alpha=None, adjust=True, bias=False, min_periods=1, ignore_na=False) -> Expr:
        return ewm_var(self, span, alpha, adjust, bias, min_periods, ignore_na)

    def ffill(self, limit=None) -> Expr:
        return ffill(self, limit)

    def diff(self, n=1) -> Expr:
        return diff(self, n)

    def pct_change(self, n=1) -> Expr:
        return pct_change(self, n)

    def rolling_sum(self, d) -> Expr:
        return rolling_sum(self, d)

    def rolling_prod(self, d) -> Expr:
        return rolling_prod(self, d)

    def decay_linear(self, d) -> Expr:
        return decay_linear(self, d)

    def rolling_max(self, d) -> Expr:
        return rolling_max(self, d)

    def rolling_min(self, d) -> Expr:
        return rolling_min(self, d)

    def ts_argmax(self, d) -> Expr:
        return ts_argmax(self, d)

    def ts_argmin(self, d) -> Expr:
        return ts_argmin(self, d)

    def ts_rank(self, d) -> Expr:
        return ts_rank(self, d)

    def rolling_cov(self, y, d, ddof=1) -> Expr:
        return rolling_cov(self, y, d, ddof)

    def rolling_corr(self, y, d) -> Expr:
        return rolling_corr(self, y, d)

    def cs_winsorize(self, method="mad", n=3.0) -> Expr:
        return cs_winsorize(self, method, n)

    def cs_demean(self, group_id=None) -> Expr:
        return cs_demean(self, group_id)

    def cs_scale(self, a=1.0) -> Expr:
        return cs_scale(self, a)

    def cs_neutralize(self, exposures, ridge=1e-6, add_intercept=True, *,
                      compute_dtype: Literal["float64", "float32"] | None = None) -> Expr:
        return cs_neutralize(self, exposures, ridge, add_intercept, compute_dtype=compute_dtype)

    def cs_zscore(self) -> Expr:
        return cs_zscore(self)

    def cs_rank(self, ties="first") -> Expr:
        return cs_rank(self, ties)

    def compute(self, block_n: int = 128, *, config: CompileConfig | None = None) -> torch.Tensor:
        """Evaluate this expression on the input tensors' CUDA device."""
        from .runtime import compute

        return compute(self, block_n=block_n, config=config)


class Param(Expr):
    """A named scalar supplied once per parameter combination."""

    def __init__(self, name: str):
        if not isinstance(name, str) or not name:
            raise ValueError("parameter name must be a nonempty string")
        super().__init__("param", attrs={"name": name})


def param(name: str) -> Param:
    return Param(name)


def _wrap(value) -> Expr:
    if isinstance(value, Expr):
        return value
    if isinstance(value, torch.Tensor):
        return Expr("input", attrs={"tensor": value})
    if isinstance(value, RUNTIME_VALUES):
        return Expr("const", attrs={"val": value})
    if isinstance(value, (int, float)):
        return Expr("const", attrs={"val": float(value)})
    raise TypeError(f"Expected an Expr, torch.Tensor, or Python scalar, got {type(value).__name__}")


def _node(op: str, *operands) -> Expr:
    return Expr(op, tuple(map(_wrap, operands)))


def _period(value) -> Expr:
    if isinstance(value, Param):
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("period (span) must be a positive integer")
    if isinstance(value, float) and (not math.isfinite(value) or not value.is_integer()):
        raise ValueError("period (span) must be a finite positive integer")
    if not 1 <= value < 2**63:
        raise ValueError("period (span) must be a positive 64-bit integer")
    return Expr("period", attrs={"val": int(value)})


MTFMode = Literal["closed", "live"]


def _timeframe_attrs(timeframe, mtf_mode):
    if not isinstance(mtf_mode, str) or mtf_mode not in ("closed", "live"):
        raise ValueError("mtf_mode must be 'closed' or 'live'")
    if timeframe is None:
        if mtf_mode != "closed":
            raise ValueError("mtf_mode='live' requires a timeframe")
        return {}
    if not isinstance(timeframe, TimeframeIndex):
        raise TypeError("timeframe must be a TimeframeIndex")
    return {"timeframe": timeframe, "mtf_mode": mtf_mode}


def ema(x, period: int | Param | None = None, *, span: int | Param | None = None,
        timeframe: TimeframeIndex | None = None, mtf_mode: MTFMode = "closed") -> Expr:
    """Seed with the SMA of the first period finite samples, then carry across gaps."""
    if span is not None:
        if period is not None:
            raise TypeError("Specify only one of period and span")
        period = span
    return Expr("ema", (_wrap(x), _period(period)), _timeframe_attrs(timeframe, mtf_mode))


def macd(close, fast=12, slow=26, signal=9, *, timeframe: TimeframeIndex | None = None,
         mtf_mode: MTFMode = "closed") -> tuple[Expr, Expr, Expr]:
    """Return the TA-Lib MACD line, signal line, and unscaled histogram.

    Static fast/slow periods are swapped when reversed, as in TA-Lib.
    Parameter grids raise ValueError for any combination with fast > slow.
    """
    attrs = _timeframe_attrs(timeframe, mtf_mode)
    x = _wrap(close)
    f, s, q = _period(fast), _period(slow), _period(signal)
    if f.op == s.op == "period" and f.attrs["val"] > s.attrs["val"]:
        f, s = s, f
    # Both price EMAs seed at the slow lookback. The fast seed uses the
    # last fast samples of that same starting window.
    dif = Expr("ema", (x, f, s), attrs) - Expr("ema", (x, s), attrs)
    dea = Expr("ema", (dif, q), attrs)
    return Expr("mask_like", (dif, dea)), dea, dif - dea


def rsi(close, period=14, *, timeframe: TimeframeIndex | None = None, mtf_mode: MTFMode = "closed") -> Expr:
    """Wilder's RSI. Period one measures the latest valid price change."""
    return Expr("rsi", (_wrap(close), _period(period)), _timeframe_attrs(timeframe, mtf_mode))


def trange(high, low, close, *, timeframe: TimeframeIndex | None = None, mtf_mode: MTFMode = "closed") -> Expr:
    """True range against the last close from a fully finite bar."""
    return Expr("trange", tuple(map(_wrap, (high, low, close))), _timeframe_attrs(timeframe, mtf_mode))


def atr(high, low, close, period=14, *, timeframe: TimeframeIndex | None = None,
        mtf_mode: MTFMode = "closed") -> Expr:
    """Average true range with an SMA seed and Wilder smoothing."""
    attrs = _timeframe_attrs(timeframe, mtf_mode)
    size = _period(period)
    prices = tuple(map(_wrap, (high, low, close)))
    if size.op == "period" and size.attrs["val"] == 1:
        return Expr("trange", prices, attrs)
    return Expr("atr", (*prices, size), attrs)


def _ewm_attrs(span, alpha, adjust, min_periods, ignore_na):
    if (span is None) == (alpha is None):
        raise ValueError("Specify exactly one of span and alpha")
    name, value = ("alpha", alpha) if span is None else ("span", span)
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(value) or (value < 1 if span is not None else not 0 < value <= 1):
        raise ValueError("span must be finite and >= 1, or alpha must be in (0, 1]")
    if not isinstance(adjust, bool) or not isinstance(ignore_na, bool):
        raise TypeError("adjust and ignore_na must be bool")
    _check_int("min_periods", min_periods, 0)
    if min_periods >= 2**63:
        raise ValueError("min_periods must fit in a signed 64-bit integer")
    alpha = 2.0 / (value + 1.0) if span is not None else value
    return {"alpha": alpha, "adjust": adjust, "min_periods": max(1, min_periods), "ignore_na": ignore_na}


def ewm_mean(x, span=None, alpha=None, adjust=True, min_periods=1, ignore_na=False) -> Expr:
    """Compute the Pandas-style exponentially weighted mean."""
    attrs = _ewm_attrs(span, alpha, adjust, min_periods, ignore_na)
    # Route the recursive mean through EMA with a first-observation seed and
    # elapsed-bar weight decay. Public ema() retains its SMA seed.
    op = "ema" if not adjust and not ignore_na and attrs["min_periods"] == 1 else "ewm_mean"
    return Expr(op, (_wrap(x),), attrs)


def ewm_var(x, span=None, alpha=None, adjust=True, bias=False, min_periods=1, ignore_na=False) -> Expr:
    """Compute the exponentially weighted variance with optional bias correction."""
    if not isinstance(bias, bool):
        raise TypeError("bias must be bool")
    attrs = _ewm_attrs(span, alpha, adjust, min_periods, ignore_na)
    return Expr("ewm_var", (_wrap(x),), {**attrs, "bias": bias})


def ewm_std(x, span=None, alpha=None, adjust=True, bias=False, min_periods=1, ignore_na=False) -> Expr:
    """Compute the exponentially weighted standard deviation."""
    return sqrt(maximum(ewm_var(x, span, alpha, adjust, bias, min_periods, ignore_na), 0.0))


def ffill(x, limit=None) -> Expr:
    """Carry the most recent non-NaN value across at most limit missing bars."""
    if limit is not None:
        _check_int("limit", limit, 1)
        if limit >= 2**63:
            raise ValueError("limit must fit in a signed 64-bit integer")
    return Expr("ffill", (_wrap(x),), {"limit": -1 if limit is None else limit})


def cummax(x) -> Expr:
    """Track the running maximum of each column, passing through missing values."""
    return _node("cummax", x)


def drawdown(x) -> Expr:
    """Return x / its running maximum - 1, with NaN at a zero peak."""
    node = _wrap(x)
    return _node("drawdown", node, cummax(node))


def diff(x, n=1) -> Expr:
    """Subtract the value n bars earlier."""
    _check_int("n", n, 1)
    node = _wrap(x)
    if n == 1:
        return _node("diff1", node)
    return node - shift(node, n)


def pct_change(x, n=1) -> Expr:
    """Return the fractional change from n bars earlier."""
    _check_window("n", n, 1)
    node = _wrap(x)
    if n == 1:
        return _node("pct_change1", node)
    return node / shift(node, n) - 1.0


def _band_deviation(value) -> Expr:
    if isinstance(value, Param):
        return Expr("param", attrs={"name": value.attrs["name"], "band_deviation": True})
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("nbdev must be a finite real number or a Param")
    if not math.isfinite(value):
        raise ValueError("nbdev must be finite")
    return _wrap(value)


def bbands(close, period=20, nbdevup=2.0, nbdevdn=2.0) -> tuple[Expr, Expr, Expr]:
    """SMA Bollinger bands with population deviation and signed multipliers."""
    _check_int("BBANDS period", period, 2)
    up, down = _band_deviation(nbdevup), _band_deviation(nbdevdn)
    source = (_wrap(close),)
    middle = Expr("mean_projection", source, {"window": period, "ddof": 0})
    std = Expr("std_projection", source, {"window": period, "ddof": 0})
    return middle + up * std, middle, middle - down * std


def where(cond, x, y) -> Expr:
    return _node("where", cond, x, y)


def lt(a, b) -> Expr:
    return _node("lt", a, b)


def le(a, b) -> Expr:
    return _node("le", a, b)


def gt(a, b) -> Expr:
    return _node("gt", a, b)


def ge(a, b) -> Expr:
    return _node("ge", a, b)


def eq(a, b) -> Expr:
    """Compare values without changing Expr object equality."""
    return _node("eq", a, b)


def ne(a, b) -> Expr:
    return _node("ne", a, b)


def logical_and(a, b) -> Expr:
    return _node("logical_and", a, b)


def logical_or(a, b) -> Expr:
    return _node("logical_or", a, b)


def logical_not(x) -> Expr:
    return _node("logical_not", x)


def abs(x) -> Expr:
    return _node("abs", x)


def sign(x) -> Expr:
    return _node("sign", x)


def log(x) -> Expr:
    """Natural log of finite positive values, with NaN outside that domain."""
    return _node("log", x)


def power(x, a) -> Expr:
    """Raise x to a, preserving NaN for negative bases and fractional exponents."""
    return _node("power", x, a)


def signedpower(x, a) -> Expr:
    """Return sign(x) times the exponentiated magnitude of x."""
    return _node("signedpower", x, a)


def exp(x) -> Expr:
    return _node("exp", x)


def sqrt(x) -> Expr:
    return _node("sqrt", x)


def maximum(x, y) -> Expr:
    return _node("maximum", x, y)


def minimum(x, y) -> Expr:
    return _node("minimum", x, y)


def _check_int(name: str, value: int, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")


def _check_window(name, value, minimum):
    if isinstance(value, RuntimePeriod):
        if value.minimum < minimum:
            raise ValueError(f"{name} must be at least {minimum}")
    else:
        _check_int(name, value, minimum)


def shift(x, periods: int | RuntimePeriod) -> Expr:
    """Lag each column by a nonnegative number of bars."""
    if not isinstance(periods, RuntimePeriod):
        _check_int("periods", periods, 0)
    node = _wrap(x)
    if periods == 0:
        return node
    if (node.op == "shift" and "timeframe" not in node.attrs
            and isinstance(periods, int) and isinstance(node.attrs["periods"], int)):
        periods += node.attrs["periods"]
        (node,) = node.inputs
    return Expr("shift", (node,), {"periods": periods})


delay = shift


def cross_up(x, y) -> Expr:
    """One on a move from x <= y to x > y on adjacent bars, zero otherwise."""
    spread = _wrap(x) - y
    previous = delay(spread, 1)
    # A division by zero can produce an infinite indicator. Neither side
    # of a crossover may use such a quote as an edge.
    return (previous > -math.inf) & (previous <= 0) & (spread > 0) & (spread < math.inf)


def cross_down(x, y) -> Expr:
    """One on a move from x >= y to x < y on adjacent bars, zero otherwise."""
    return cross_up(y, x)


def rolling_mean(x, window: int | RuntimePeriod) -> Expr:
    """Compute a trailing mean requiring a complete, non-NaN window."""
    _check_window("window", window, 1)
    node = _wrap(x)
    if window == 1:
        return node
    attrs = {"window": window}
    if node.op == "shift" and isinstance(node.attrs["periods"], int):
        attrs["lag"] = node.attrs["periods"]
        (node,) = node.inputs
    return Expr("rolling_mean", (node,), attrs)


def rolling_std(x, window: int, ddof: int = 1) -> Expr:
    """Compute a trailing standard deviation requiring a complete window."""
    _check_int("ddof", ddof, 0)
    if isinstance(window, RuntimePeriod):
        _check_window("window", window, ddof + 1)
    else:
        _check_int("window", window, 1)
        if window <= ddof:
            raise ValueError("window must be greater than ddof")
    return Expr("rolling_std", (_wrap(x),), {"window": window, "ddof": ddof})


def _fixed_window(op, x, d):
    _check_window("d", d, 1)
    return Expr(op, (_wrap(x),), {"window": d})


def rolling_sum(x, d) -> Expr:
    """Sum a complete finite trailing window of d bars."""
    return _fixed_window("rolling_sum", x, d)


def rolling_prod(x, d) -> Expr:
    """Multiply a full window of finite values; a one-bar window is identity."""
    if isinstance(d, RuntimePeriod):
        _check_window("d", d, 2)
    else:
        _check_int("d", d, 1)
    return _wrap(x) if d == 1 else _fixed_window("rolling_prod", x, d)


def decay_linear(x, d) -> Expr:
    """Average d finite bars with weights from 1 (oldest) to d (newest)."""
    return _fixed_window("decay_linear", x, d)


def rolling_max(x, d) -> Expr:
    """Return the maximum of a complete finite trailing window."""
    return _fixed_window("rolling_max", x, d)


def rolling_min(x, d) -> Expr:
    """Return the minimum of a complete finite trailing window."""
    return _fixed_window("rolling_min", x, d)


def ts_argmax(x, d) -> Expr:
    """Return the oldest zero-based position of the window maximum."""
    return _fixed_window("ts_argmax", x, d)


def ts_argmin(x, d) -> Expr:
    """Return the oldest zero-based position of the window minimum."""
    return _fixed_window("ts_argmin", x, d)


def ts_rank(x, d) -> Expr:
    """Return the average-tie percentile rank of the latest window value."""
    return _fixed_window("ts_rank", x, d)


def rolling_cov(x, y, d, ddof=1) -> Expr:
    """Return d-bar trailing covariance with divisor d - ddof."""
    if isinstance(d, RuntimePeriod):
        _check_int("ddof", ddof, 0)
        _check_window("d", d, ddof + 1)
    elif (isinstance(d, bool) or not isinstance(d, int) or isinstance(ddof, bool)
            or not isinstance(ddof, int) or not 0 <= ddof < d):
        raise ValueError("rolling_cov requires integer d and ddof with 0 <= ddof < d")
    return Expr("rolling_cov", (_wrap(x), _wrap(y)), {"window": d, "ddof": ddof})


def rolling_corr(x, y, d) -> Expr:
    """Return trailing Pearson correlation, with NaN for a degenerate window."""
    if isinstance(d, RuntimePeriod):
        if d.minimum < 2:
            raise ValueError("A runtime correlation window must be at least 2")
    elif isinstance(d, bool) or not isinstance(d, int) or d < 2:
        raise ValueError("rolling_corr requires integer d >= 2")
    return Expr("rolling_corr", (_wrap(x), _wrap(y)), {"window": d})


def _cross_input(x):
    if isinstance(x, torch.Tensor) and x.ndim == 3:
        return Expr("input", attrs={"tensor": x, "batched_input": True})
    return _wrap(x)


def _finite_real(name, value):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite real number")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def cs_winsorize(x, method="mad", n=3.0) -> Expr:
    """Clip finite values per row using unscaled MAD or population deviation."""
    if not isinstance(method, str) or method not in ("mad", "sigma"):
        raise ValueError("method must be 'mad' or 'sigma'")
    n = _finite_real("n", n)
    if n <= 0:
        raise ValueError("n must be positive")
    return Expr("cs_winsorize", (_cross_input(x),), {"method": method, "n": n})


def cs_demean(x, group_id=None) -> Expr:
    """Subtract the market mean or each row's mean within a supplied group."""
    x = _cross_input(x)
    if group_id is None:
        return _node("cs_demean", x)
    if (not isinstance(group_id, torch.Tensor) or group_id.ndim != 2
            or group_id.dtype not in (torch.int32, torch.int64) or group_id.layout != torch.strided):
        raise ValueError("group_id must be an int32 or int64 [T, N] tensor")
    return Expr("cs_group_demean", (x,), {"group_id": group_id})


def cs_scale(x, a=1.0) -> Expr:
    """Divide each row by its sum of absolute finite values and multiply by a."""
    attrs = {"scale_param": a.attrs["name"]} if isinstance(a, Param) else {"a": _finite_real("a", a)}
    return Expr("cs_scale", (_cross_input(x),), attrs)


def cs_neutralize(x, exposures, ridge=1e-6, add_intercept=True, *,
                  compute_dtype: Literal["float64", "float32"] | None = None) -> Expr:
    """Return masked ridge residuals for each time row.

    The precision inherits the compile configuration by default (FP64). An
    explicit ``compute_dtype`` overrides it. FP32 uses a ridge of at least
    ``1e-5`` and retries numerically unstable rows in FP64.
    """
    if (not isinstance(exposures, torch.Tensor) or exposures.ndim != 3
            or exposures.dtype != torch.float32 or exposures.layout != torch.strided):
        raise ValueError("exposures must be a float32 [T, N, K] tensor")
    ridge = _finite_real("ridge", ridge)
    if ridge < 0:
        raise ValueError("ridge must be nonnegative")
    if not isinstance(add_intercept, bool):
        raise TypeError("add_intercept must be bool")
    attrs = {"exposures": exposures, "ridge": ridge, "add_intercept": add_intercept}
    if compute_dtype is not None:
        if compute_dtype not in ("float64", "float32"):
            raise ValueError("compute_dtype must be float64 or float32")
        attrs["compute_dtype"] = compute_dtype
    return Expr("cs_neutralize", (_cross_input(x),), attrs)


def cs_zscore(x) -> Expr:
    """Standardize each row using its non-NaN sample standard deviation."""
    return _node("cs_zscore", _cross_input(x))


def cs_rank(x, ties="first") -> Expr:
    """Return percentile ranks, with column-order or average tie handling."""
    if not isinstance(ties, str) or ties not in ("first", "average"):
        raise ValueError("ties must be 'first' or 'average'")
    return Expr("cs_rank", (_cross_input(x),), {} if ties == "first" else {"ties": ties})


@dataclass(frozen=True)
class GraphNode:
    op: str
    input_gids: tuple[int, ...]
    attrs: Mapping[str, torch.Tensor | TimeframeIndex | RuntimePeriod | int | float | str]

    @property
    def category(self) -> OpCategory:
        return _OP_CATEGORIES.get(self.op, OpCategory.FUSABLE)


def _canonicalize(
    roots: tuple[Expr, ...],
) -> tuple[tuple[GraphNode, ...], tuple[int, ...], list[set[int]]]:
    """Value-aware CSE across all stages, including standalone operators."""
    cse = {}
    visited = {}
    unique_nodes: list[GraphNode] = []
    consumers: list[set[int]] = []

    for root in roots:
        stack = [(root, False)]
        while stack:
            node, expanded = stack.pop()
            if node in visited:
                continue
            if not expanded:
                stack.append((node, True))
                stack.extend((child, False) for child in reversed(node.inputs))
                continue

            op = node.op
            in_ids = tuple(visited[child] for child in node.inputs)
            if op == "input":
                key = (op, id(node.attrs["tensor"]), node.attrs.get("batched_input", False))
            elif op == "const":
                # Bitwise keys distinguish positive/negative zero and deduplicate NaNs.
                value = node.attrs["val"]
                key = (op, value if isinstance(value, RUNTIME_VALUES) else struct.pack(">d", value))
            else:
                attrs = tuple((name, id(value) if name in ("group_id", "exposures") else value)
                              for name, value in sorted(node.attrs.items()))
                key = (op, in_ids, attrs)

            if key not in cse:
                gid = len(unique_nodes)
                cse[key] = gid
                unique_nodes.append(GraphNode(op, in_ids, node.attrs))
                consumers.append(set())
                for dep in in_ids:
                    consumers[dep].add(gid)
            visited[node] = cse[key]

    return tuple(unique_nodes), tuple(visited[root] for root in roots), consumers
