"""Standalone Triton operations used in place of host-side tensor sorts."""

import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.language.extra.cuda import libdevice

from .cross_triton import _cs_rank_radix_kernel, _sort_rank_row_radix
from .epilogue import _finish_as
from .eval import _scan_max, _scan_min


@triton.jit
def _ordered(values, valid, col, DESCENDING: tl.constexpr):
    # Sort a signed numeric key, then the original column for stable ties.
    # Canonicalize both signed zeros. The last key belongs to excluded assets.
    if values.dtype == tl.float64:
        bits64 = values.to(tl.int64, bitcast=True)
        bits64 = tl.where(values == 0, 0, bits64)
        key64 = bits64 ^ ((bits64 >> 63) & 0x7fffffffffffffff)
        if DESCENDING:
            key64 = -key64
        key64 = tl.where(valid, key64, 0x7fffffffffffffff)
        # A double and the stable ordinal cannot fit in one 64-bit word.
        # Sort the low word first, then the signed high word, preserving
        # the preceding order with the low 16 bits of each packed key.
        low = tl.sort(((key64 & 0xffffffff) << 16) | col.to(tl.int64))
        perm = (low & 0xffff).to(tl.int32)
        high = tl.gather((key64 >> 32).to(tl.int32), perm, axis=0)
        ordered64 = tl.sort((high.to(tl.int64) << 16) | col.to(tl.int64))
        original = tl.gather(perm, (ordered64 & 0xffff).to(tl.int32), axis=0)
        lower = tl.gather(key64.to(tl.int32), original, axis=0)
        return ((ordered64 >> 16) << 32) | (lower.to(tl.int64) & 0xffffffff), original
    else:
        bits = values.to(tl.int32, bitcast=True)
        bits = tl.where(values == 0, 0, bits)
        key = bits ^ ((bits >> 31) & 0x7fffffff)
        if DESCENDING:
            key = -key
        key = tl.where(valid, key, 0x7fffffff)
        packed = (key.to(tl.int64) << 16) | col.to(tl.int64)
        ordered = tl.sort(packed)
        return (ordered >> 16).to(tl.int32), (ordered & 0xffff).to(tl.int32)


@triton.jit
def _tie_bounds(keys, col, BLOCK: tl.constexpr):
    prev = tl.gather(keys, tl.maximum(col - 1, 0), axis=0)
    following = tl.gather(keys, tl.minimum(col + 1, BLOCK - 1), axis=0)
    left = tl.associative_scan(tl.where(keys != prev, col, 0), 0, _scan_max)
    right = tl.associative_scan(tl.where(keys != following, col, BLOCK - 1), 0, _scan_min, reverse=True)
    return left, right


@triton.jit
def _average(keys, col, BLOCK: tl.constexpr):
    left, right = _tie_bounds(keys, col, BLOCK)
    return (left + right).to(tl.float64) * 0.5 + 1.0


@triton.jit
def _return_order(returns, indices, bounds, N: tl.int64, BLOCK: tl.constexpr):
    """Sort each scored day once. Two 16-bit tie endpoints fit the 8192-column limit."""
    col = tl.arange(0, BLOCK)
    pos = tl.program_id(0).to(tl.int64) * N + col
    y = tl.load(returns + pos, col < N, other=float("nan"))
    keys, original = _ordered(y, tl.abs(y) < float("inf"), col, False)
    left, right = _tie_bounds(keys, col, BLOCK)
    tl.store(indices + pos, original, col < N)
    # Same layout as _factor_metrics.cache_tie_bounds on the local GPU.
    tl.store(bounds + pos, (left << 16) | right, col < N)


@gluon.jit
def _return_order_radix(returns, indices, bounds, days: gl.int64, N: gl.int64,
                        keys_buf, indices_buf, BLOCK: gl.constexpr):
    pid = gl.program_id(0)
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [gl.num_warps()], [0])
    col = gl.arange(0, BLOCK, layout=layout)
    scratch = pid * (2 * BLOCK)
    for day in range(pid.to(gl.int64), days, gl.num_programs(0)):
        pos = day * N + col
        y = gl.load(returns + pos, col < N, other=float("nan"))
        keys, original, _, _ = _sort_rank_row_radix(
            y, gl.abs(y) < float("inf"), col, keys_buf + scratch, indices_buf + scratch, BLOCK,
        )
        left, right = _tie_bounds(keys, col, BLOCK)
        gl.store(indices + pos, original, col < N)
        gl.store(bounds + pos, (left << 16) | right, col < N)


@triton.jit
def _paired_returns(x_rank, indices, bounds, out, N: tl.int64, stride: tl.int64, BLOCK: tl.constexpr):
    """The factor rank is finite exactly for stocks valid on BOTH sides."""
    day = tl.program_id(0).to(tl.int64)
    combo = tl.program_id(1).to(tl.int64)
    col = tl.arange(0, BLOCK)
    pos = day * N + col
    original = tl.load(indices + pos, col < N, other=0)
    edges = tl.load(bounds + pos, col < N, other=0)
    x = tl.load(x_rank + combo * stride + day * N + original, col < N, other=float("nan"))
    valid = tl.abs(x) < float("inf")
    count = valid.to(tl.int32)
    inclusive = tl.cumsum(count, 0)
    before = tl.gather(inclusive - count, edges >> 16, axis=0)
    # The shared sorter uses 8191 for excluded rows. On a power-of-two tile
    # this mask maps the sentinel to the final column and preserves valid indices.
    through = tl.gather(inclusive, edges & (BLOCK - 1), axis=0)
    rank = (before + through + 1).to(out.dtype.element_ty) * 0.5
    row = combo * tl.num_programs(0) + day
    tl.store(out + row * N + original, tl.where(valid, rank, float("nan")), col < N)


@triton.jit
def _rank_epilogue(out, size: tl.int64, scale: tl.float64, bias: tl.float64, flags: tl.int32,
                   BLOCK: tl.constexpr):
    col = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    index = tl.program_id(1).to(tl.int64) * size + col
    value = tl.load(out + index, col < size, other=0.)
    tl.store(out + index, _finish_as(value, scale, bias, flags, out.dtype.element_ty), col < size)


@triton.jit
def _rank(source, paired, out, T: tl.int64, N: tl.int64, scale: tl.float64, bias: tl.float64, flags: tl.int32,
          BLOCK: tl.constexpr, AVERAGE: tl.constexpr, PAIR: tl.constexpr, RETURNS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    if PAIR:
        # The first launch dimension spans just the scored days, while
        # neighboring combinations retain the full time stride.
        row += tl.program_id(1).to(tl.int64) * T + (T - tl.num_programs(0))
    daily = (row % T) * N + col
    entire = row * N + col
    x = tl.load(source + (daily if RETURNS else entire), col < N, other=float("nan"))
    valid = tl.abs(x) < float("inf") if AVERAGE else x == x
    if PAIR:
        y = tl.load(paired + (entire if RETURNS else daily), col < N, other=float("nan"))
        valid = valid & (tl.abs(y) < float("inf"))
    keys, original = _ordered(x, valid, col, False)
    count = tl.sum(valid.to(tl.int32), 0)
    dtype: tl.constexpr = out.dtype.element_ty
    if AVERAGE:
        rank = _average(keys, col, BLOCK).to(dtype)
    else:
        rank = (col + 1).to(dtype)
    if not PAIR:
        if dtype == tl.float64:
            rank = libdevice.div_rn(rank, tl.maximum(count, 1).to(dtype))
        else:
            rank = tl.div_rn(rank, tl.maximum(count, 1).to(dtype))
    value = tl.where(col < count, rank, float("nan"))
    tl.store(out + row * N + original, _finish_as(value, scale, bias, flags, dtype), original < N)


@gluon.jit
def _rank_radix(source, out, T: gl.int64, N: gl.int64, batch: gl.int64,
                scale: gl.float64, bias: gl.float64, flags: gl.int32,
                keys_buf, indices_buf, BLOCK: gl.constexpr, AVERAGE: gl.constexpr):
    # The actual width is bound after merging groups or splitting a short tail.
    _cs_rank_radix_kernel(source, out, T * batch, N, N, 1, scale, bias, flags,
                          keys_buf, indices_buf, BLOCK, AVERAGE)


@triton.jit
def _targets(factor, mask, indices, ranks, counts, T: tl.int64, N: tl.int64, start: tl.int64,
             period: tl.int64, rows: tl.int64, BLOCK: tl.constexpr, MASKED: tl.constexpr, TOP: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    day = (row % rows) * period + start
    x = tl.load(factor + ((row // rows) * T + day) * N + col, col < N, other=float("nan"))
    valid = tl.abs(x) < float("inf")
    if MASKED:
        valid = valid & (tl.load(mask + day * N + col, col < N, other=0) != 0)
    _, original = _ordered(x, valid, col, TOP)
    count = tl.sum(valid.to(tl.int32), 0)
    tl.store(counts + row, count)
    if not MASKED:
        tl.store(indices + row * N + col, original, col < N)
    tl.store(ranks + row * N + original, tl.where(col < count, col, -1), original < N)


@gluon.jit
def _targets_radix(factor, mask, indices, ranks, counts, T: gl.int64, N: gl.int64, start: gl.int64,
                   period: gl.int64, rows: gl.int64, batch: gl.int64, keys_buf, indices_buf,
                   BLOCK: gl.constexpr, MASKED: gl.constexpr, TOP: gl.constexpr):
    pid = gl.program_id(0)
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [gl.num_warps()], [0])
    col = gl.arange(0, BLOCK, layout=layout)
    scratch = pid * (2 * BLOCK)
    for row in range(pid.to(gl.int64), rows * batch, gl.num_programs(0)):
        day = (row % rows) * period + start
        x = gl.load(factor + ((row // rows) * T + day) * N + col, col < N, other=float("nan"))
        valid = gl.abs(x) < float("inf")
        if MASKED:
            valid = valid & (gl.load(mask + day * N + col, col < N, other=0) != 0)
        # Reverse only the primary key. Column order still breaks ties.
        _, original, _, _ = _sort_rank_row_radix(
            -x if TOP else x, valid, col, keys_buf + scratch, indices_buf + scratch, BLOCK,
        )
        count = gl.sum(valid.to(gl.int32), 0)
        gl.store(counts + row, count)
        if not MASKED:
            gl.store(indices + row * N + col, original, col < N)
        gl.store(ranks + row * N + original, gl.where(col < count, col, -1), original < N)


@triton.jit
def _shift(source, target, T: tl.int64, N: tl.int64, lag: tl.int64, BLOCK: tl.constexpr):
    row = tl.program_id(1).to(tl.int64)
    col = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    offset = row * T * N + col
    value = tl.load(source + offset - lag * N, (col >= lag * N) & (col < T * N), other=float("nan"))
    tl.store(target + offset, value, col < T * N)


@triton.jit
def _ic_summary(daily, bounds, output, T: tl.int64, windows: tl.int64, BLOCK: tl.constexpr):
    """Match eval._summarize_block with two FP64 passes over each time window."""
    window = tl.program_id(0).to(tl.int64)
    combo = tl.program_id(1).to(tl.int64)
    start = tl.load(bounds + 2 * window)
    end = tl.load(bounds + 2 * window + 1)
    rows = daily + combo * T
    lanes = tl.arange(0, BLOCK).to(tl.int64)
    counts = tl.zeros((BLOCK,), tl.int64)
    wins = tl.zeros((BLOCK,), tl.int64)
    sums = tl.zeros((BLOCK,), tl.float64)
    for begin in range(start, end, BLOCK):
        idx = begin + lanes
        value = tl.load(rows + idx, idx < end, other=float("nan")).to(tl.float64)
        valid = tl.abs(value) < float("inf")
        sums += tl.where(valid, value, 0.)
        counts += valid.to(tl.int64)
        wins += (value > 0.).to(tl.int64)
    count = tl.sum(counts, 0)
    mean = tl.sum(sums, 0) / tl.maximum(count, 1).to(tl.float64)
    squares = tl.zeros((BLOCK,), tl.float64)
    for begin in range(start, end, BLOCK):
        idx = begin + lanes
        value = tl.load(rows + idx, idx < end, other=float("nan")).to(tl.float64)
        diff = tl.where(tl.abs(value) < float("inf"), value - mean, 0.)
        squares += diff * diff
    std = tl.sqrt(tl.sum(squares, 0) / tl.maximum(count - 1, 1).to(tl.float64))
    ratio = mean / tl.where(std > 0., std, float("nan"))
    win_rate = tl.div_rn(tl.sum(wins, 0).to(tl.float32), tl.maximum(count, 1).to(tl.float32))
    result = output + (combo * windows + window) * 5
    tl.store(result, tl.where(count > 0, mean, float("nan")).to(tl.float32))
    tl.store(result + 1, tl.where(count > 1, std, float("nan")).to(tl.float32))
    tl.store(result + 2, ratio.to(tl.float32))
    tl.store(result + 3, tl.where(count > 0, win_rate, float("nan")))
    # Keep long-history counts exact even beyond the integer range of FP32.
    tl.store(result + 4, count.to(tl.float64))
