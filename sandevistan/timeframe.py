"""Market-wide bar boundaries and close-aligned GPU panel operations."""

import re
from dataclasses import dataclass, field
from numbers import Integral

import numpy as np
import torch
import triton
import triton.language as tl


@dataclass(frozen=True, eq=False)
class TimeframeIndex:
    """A fixed timestamp calendar. Treat its cached tensors as read-only.

    The last supplied row of each observed bucket, including the terminal
    bucket, is its close. Supply the full calendar when evaluating live data.
    """

    bar_close_mask: torch.Tensor
    closed_bar_idx: torch.Tensor
    bar_close_indices: torch.Tensor
    num_bars: int
    length: int
    _close_offsets: tuple[int, ...] = field(repr=False)
    _device_closes: torch.Tensor = field(repr=False)


_FREQ_SECONDS = {"m": 60, "h": 3600, "d": 86400}


def _integer_time_scale(timestamps):
    magnitude = max(abs(int(timestamps[0])), abs(int(timestamps[-1])))
    if magnitude >= 10**17:
        return 10**9
    # Whole-minute cadence distinguishes offset-from-zero series even with gaps.
    steps = np.diff(timestamps)
    steps = steps[steps > 0]
    if steps.size:
        cadence = int(np.gcd.reduce(steps))
        for scale in (10**9, 10**3):
            if cadence % (60 * scale) == 0:
                return scale
    return 10**3 if magnitude >= 10**11 else 1



def build_timeframe_index(timestamps, freq, *, device=None) -> TimeframeIndex:
    """Group nondecreasing timestamps into fixed-width, epoch-aligned buckets.

    Integer widths use the supplied timestamp unit. String widths accept minute,
    hour and day suffixes, and read integer timestamps as Unix seconds, ms or ns.
    For datetime64 timestamps, an integer width is in the array's native unit.
    Pass a numeric width if an integer series has ambiguous timestamp units.
    """
    if isinstance(timestamps, torch.Tensor):
        if device is None and timestamps.is_cuda:
            device = timestamps.device
        if timestamps.layout != torch.strided or timestamps.is_floating_point() or timestamps.is_complex():
            raise ValueError("timestamps must contain integers or datetime64 values")
        timestamps = timestamps.detach().cpu().numpy()
    ts = np.asarray(timestamps)
    if ts.ndim != 1 or not ts.size:
        raise ValueError("timestamps must be a nonempty one-dimensional sequence")
    is_datetime = np.issubdtype(ts.dtype, np.datetime64)
    if is_datetime:
        if np.isnat(ts).any():
            raise ValueError("timestamps must not contain NaT")
    elif not np.issubdtype(ts.dtype, np.integer):
        raise ValueError("timestamps must contain integers or datetime64 values")
    if np.any(ts[1:] < ts[:-1]):
        raise ValueError("timestamps must be monotonically nondecreasing")
    if isinstance(freq, str):
        match = re.fullmatch(r"([1-9][0-9]*)([mhd])", freq)
        if match is None:
            raise ValueError("freq must be a positive integer or a frequency such as '5m', '1h' or '1d'")
        width = int(match[1]) * _FREQ_SECONDS[match[2]]
        if is_datetime:
            ts = ts.astype("datetime64[s]")
        else:
            width *= _integer_time_scale(ts)
    elif isinstance(freq, Integral) and not isinstance(freq, (bool, np.bool_)) and freq > 0:
        width = int(freq)
    else:
        raise ValueError("freq must be a positive integer or a frequency such as '5m', '1h' or '1d'")

    if is_datetime:
        ts = ts.astype(np.int64)
    # Python integers also handle unsigned timestamp arrays and very large widths.
    if width <= np.iinfo(ts.dtype).max:
        buckets = ts // width
    else:
        buckets = ts.astype(object) // width
    length = ts.size
    closes = np.append(np.flatnonzero(buckets[1:] != buckets[:-1]), length - 1).astype(np.int64)
    mask = np.zeros(length, dtype=np.bool_)
    mask[closes] = True
    closed = np.cumsum(mask, dtype=np.int32) - 1
    host_closes = torch.from_numpy(closes)
    device = "cuda" if device is None else device
    return TimeframeIndex(
        torch.from_numpy(mask).to(device),
        torch.from_numpy(closed).to(device),
        host_closes,
        closes.size,
        length,
        tuple(closes.tolist()),
        host_closes.to(device),
    )


def _validate_timeframe(timeframe, *, device, length=None):
    if not isinstance(timeframe, TimeframeIndex):
        raise TypeError("timeframe must be a TimeframeIndex")
    if length is not None and timeframe.length != length:
        raise ValueError(f"TimeframeIndex length {timeframe.length} does not match input length {length}")
    if timeframe.bar_close_mask.device != device:
        raise ValueError("TimeframeIndex and input must be on the same device")


_AGGREGATIONS = {"first": 0, "max": 1, "min": 2, "last": 3, "sum": 4}
_OHLCV_AGG = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}


@triton.jit(do_not_specialize=("N", "stride_t", "stride_n", "bar_start"))
def _resample_kernel(x, closes, out, N: tl.int64, stride_t: tl.int64, stride_n: tl.int64, bar_start: tl.int64,
                     AGG: tl.constexpr, BLOCK: tl.constexpr):
    bar = tl.program_id(1).to(tl.int64) + bar_start
    col = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    start = tl.load(closes + bar - 1, bar > 0, other=-1) + 1
    stop = tl.load(closes + bar) + 1
    seen = tl.full([BLOCK], False, tl.int1)
    value = tl.full([BLOCK], 0.0, tl.float64 if AGG == 4 else tl.float32)
    for t in range(start, stop):
        item = tl.load(x + t * stride_t + col * stride_n, col < N, other=float("nan"))
        finite = tl.abs(item) < float("inf")
        if AGG == 0:
            value = tl.where(finite & ~seen, item, value)
        elif AGG == 1:
            value = tl.where(finite & (~seen | (item > value)), item, value)
        elif AGG == 2:
            value = tl.where(finite & (~seen | (item < value)), item, value)
        elif AGG == 3:
            value = tl.where(finite, item, value)
        else:
            value += tl.where(finite, item, 0.0).to(tl.float64)
        seen |= finite
    tl.store(out + bar.to(tl.int64) * N + col, tl.where(seen, value, float("nan")), col < N)


def _validate_series(x, timeframe):
    if (not isinstance(x, torch.Tensor) or not x.is_cuda or x.dtype != torch.float32
            or x.layout != torch.strided or x.ndim != 2 or not x.shape[1]):
        raise ValueError("Expected a nonempty [T, N] CUDA float32 panel")
    _validate_timeframe(timeframe, device=x.device, length=x.shape[0])


def resample_series(x, timeframe: TimeframeIndex, agg="last") -> torch.Tensor:
    """Aggregate finite values per column in each observed timeframe bucket."""
    _validate_series(x, timeframe)
    if not isinstance(agg, str) or agg not in _AGGREGATIONS:
        raise ValueError("agg must be first, max, min, last, or sum")
    n = x.shape[1]
    out = torch.empty((timeframe.num_bars, n), dtype=x.dtype, device=x.device)
    block = 128
    # CUDA grid.y is limited to 65,535 programs.
    closes = timeframe._device_closes
    with torch.cuda.device(x.device):
        for start in range(0, timeframe.num_bars, 65535):
            stop = min(start + 65535, timeframe.num_bars)
            _resample_kernel[(triton.cdiv(n, block), stop - start)](
                x, closes, out, n, *x.stride(), start, _AGGREGATIONS[agg], block,
            )
    return out


def resample_ohlcv(timeframe: TimeframeIndex, *, open=None, high=None, low=None,
                   close=None, volume=None) -> dict[str, torch.Tensor]:
    """Resample the supplied OHLCV fields to per-bucket panels."""
    if not isinstance(timeframe, TimeframeIndex):
        raise TypeError("timeframe must be a TimeframeIndex")
    fields = {name: x for name, x in zip(_OHLCV_AGG, (open, high, low, close, volume)) if x is not None}
    for x in fields.values():
        _validate_series(x, timeframe)
    if len({x.shape for x in fields.values()}) > 1:
        raise ValueError("OHLCV fields must have the same shape")
    return {name: resample_series(x, timeframe, _OHLCV_AGG[name]) for name, x in fields.items()}


def align_to_base(htf_tensor, timeframe: TimeframeIndex) -> torch.Tensor:
    """Gather only closed higher-timeframe bars onto a base or batched panel."""
    if (not isinstance(htf_tensor, torch.Tensor) or htf_tensor.ndim not in (2, 3)
            or not htf_tensor.is_floating_point() or htf_tensor.layout != torch.strided):
        raise ValueError("Expected a floating-point [T_htf, N] or [B, T_htf, N] tensor")
    _validate_timeframe(timeframe, device=htf_tensor.device)
    if htf_tensor.shape[-2] != timeframe.num_bars:
        raise ValueError("Higher-timeframe input length must match TimeframeIndex.num_bars")
    idx = timeframe.closed_bar_idx
    aligned = htf_tensor.index_select(-2, idx.clamp_min(0))
    return aligned.masked_fill_(idx[:, None] < 0, float("nan"))
