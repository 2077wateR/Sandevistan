"""GPU evaluation of parameter sweeps."""

from dataclasses import dataclass
from threading import Lock

import numpy as np
import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.language.extra.cuda import libdevice

from ._grid_report import SingleDeviceGridReport
from .backtest import BacktestResult, _daily_moments
from .cross_triton import (
    _FALLBACK_RANK_ELEMENTS,
    _HAS_GLUON_RANK,
    _cta_barrier,
    _RANK_TILE_LIMIT as _ROW_RANK_LIMIT,
    _average_rank_twice,
    _average_rank_twice_radix,
    _launch_rank_radix,
    _rank_bitonic_sort,
    _sort_rank_row,
    _sort_rank_row_radix,
    _use_rank_radix,
)


_IC_LOCK = Lock()
_RANK_LOCK = Lock()
_RANK_TILE_LIMIT = _ROW_RANK_LIMIT.value
# Narrow rows reuse the sorted returns across parameter combinations.
_PAIR_RANK_TILE_LIMIT = 4096


@dataclass(frozen=True)
class SliceMetrics:
    ic_mean: torch.Tensor
    ic_std: torch.Tensor
    icir: torch.Tensor
    ic_win_rate: torch.Tensor
    valid_days: torch.Tensor


@dataclass(frozen=True)
class GridSearchResult(SingleDeviceGridReport):
    daily_ic: torch.Tensor | None
    daily_rank_ic: torch.Tensor | None
    ic_slices: dict[str, SliceMetrics] | None
    rank_ic_slices: dict[str, SliceMetrics] | None
    effective_start_idx: int = 0
    chunk_size: int = 32
    portfolio: BacktestResult | None = None
    param_names: tuple[str, ...] = ()
    param_values: tuple[np.ndarray, ...] = ()
    slice_names: tuple[str, ...] = ()
    metric_names: tuple[str, ...] = ()


@triton.jit
def _load_pair(factor, returns, col, n):
    x = tl.load(factor + col, mask=col < n, other=float("nan"))
    y = tl.load(returns + col, mask=col < n, other=float("nan"))
    valid = (tl.abs(x) < float("inf")) & (tl.abs(y) < float("inf"))
    return tl.where(valid, x, 0.0).to(tl.float64), tl.where(valid, y, 0.0).to(tl.float64), valid


@triton.jit
def _center(x, y, valid, mean_x, mean_y):
    return tl.where(valid, x - mean_x, 0.0), tl.where(valid, y - mean_y, 0.0)


@triton.jit
def _correlation(cov, vx, vy, count):
    defined = (count >= 2) & (vx > 0.0) & (vy > 0.0)
    denominator = tl.sqrt(tl.where(defined, vx * vy, 1.0))
    # Triton 3.9 lowers a symmetric FP64 clamp to an unavailable LLVM
    # intrinsic for sm_90 and newer. Keep the bounds explicit.
    value = tl.minimum(tl.maximum(cov / denominator, -1.0), 1.0)
    return tl.where(defined, value, float("nan"))


@triton.jit
def _cached_row(factor, returns, n, BLOCK: tl.constexpr):
    cols = tl.arange(0, BLOCK)
    x, y, valid = _load_pair(factor, returns, cols, n)
    count = tl.sum(valid.to(tl.int32), 0)
    divisor = tl.maximum(count, 1).to(tl.float64)
    mean_x = libdevice.div_rn(tl.sum(x, 0), divisor)
    mean_y = libdevice.div_rn(tl.sum(y, 0), divisor)
    a, b = _center(x, y, valid, mean_x, mean_y)
    return _correlation(tl.sum(a * b, 0), tl.sum(a * a, 0), tl.sum(b * b, 0), count)


@triton.jit
def _tiled_row(factor, returns, n, BLOCK: tl.constexpr, TILES: tl.constexpr = 0):
    lanes = tl.arange(0, BLOCK).to(tl.int64)
    end = TILES * BLOCK if TILES else n
    unroll: tl.constexpr = TILES if TILES else 1
    sum_x = tl.zeros((BLOCK,), tl.float64)
    sum_y = tl.zeros((BLOCK,), tl.float64)
    counts = tl.zeros((BLOCK,), tl.int32)
    for start in tl.range(0, end, BLOCK, loop_unroll_factor=unroll):
        x, y, valid = _load_pair(factor, returns, start + lanes, n)
        sum_x += x
        sum_y += y
        counts += valid.to(tl.int32)
    count = tl.sum(counts, 0)
    divisor = tl.maximum(count, 1).to(tl.float64)
    mean_x = libdevice.div_rn(tl.sum(sum_x, 0), divisor)
    mean_y = libdevice.div_rn(tl.sum(sum_y, 0), divisor)
    cov = tl.zeros((BLOCK,), tl.float64)
    vx = tl.zeros((BLOCK,), tl.float64)
    vy = tl.zeros((BLOCK,), tl.float64)
    for start in tl.range(0, end, BLOCK, loop_unroll_factor=unroll):
        x, y, valid = _load_pair(factor, returns, start + lanes, n)
        a, b = _center(x, y, valid, mean_x, mean_y)
        cov += a * b
        vx += a * a
        vy += b * b
    return _correlation(tl.sum(cov, 0), tl.sum(vx, 0), tl.sum(vy, 0), count)


@triton.jit(
    do_not_specialize=("T", "N", "factor_stride", "return_stride"),
    do_not_specialize_on_alignment=("factor", "returns", "out"),
)
def _pearson_kernel(factor, returns, out, T: tl.int64, N: tl.int64,
                    factor_stride: tl.int64, return_stride: tl.int64):
    day = tl.program_id(0).to(tl.int64)
    combo = tl.program_id(1).to(tl.int64)
    x = factor + combo * factor_stride + day * N
    y = returns + combo * return_stride + day * N
    if N <= 1024:
        value = _cached_row(x, y, N, 1024)
    elif N <= 4096:
        value = _cached_row(x, y, N, 4096)
    else:
        value = _tiled_row(x, y, N, 1024)
    tl.store(out + combo * T + day, value)


@triton.jit(
    do_not_specialize=("T", "N", "factor_stride", "return_stride"),
    do_not_specialize_on_alignment=("factor", "returns", "out"),
)
def _wide_pearson_kernel(factor, returns, out, T: tl.int64, N: tl.int64,
                         factor_stride: tl.int64, return_stride: tl.int64, TILES: tl.constexpr):
    day = tl.program_id(0).to(tl.int64)
    combo = tl.program_id(1).to(tl.int64)
    x = factor + combo * factor_stride + day * N
    y = returns + combo * return_stride + day * N
    tl.store(out + combo * T + day, _tiled_row(x, y, N, 1024, TILES))


def _pearson_plan(n):
    # Bound unrolling to eight tiles. Keep the same FP64 reduction order
    # and avoid specializing kernels for each exact stock count.
    if 4096 < n <= 8192:
        return _wide_pearson_kernel, {"TILES": triton.cdiv(n, 1024)}
    return _pearson_kernel, {}


def _daily_pearson(factors: torch.Tensor, returns: torch.Tensor, out: torch.Tensor) -> None:
    batch, t, n = factors.shape
    return_stride = returns.stride(0) if returns.ndim == 3 else 0
    with _IC_LOCK, torch.cuda.device(factors.device):
        kernel, options = _pearson_plan(n)
        kernel[(t, batch)](
            factors, returns, out, t, n, factors.stride(0), return_stride,
            num_warps=8, enable_fp_fusion=False, **options,
        )


@triton.jit
def _sum_three(a, b, c, d, e, f):
    return a + d, b + e, c + f


@triton.jit
def _sum_six(count_a, x_a, y_a, xx_a, yy_a, xy_a, count_b, x_b, y_b, xx_b, yy_b, xy_b):
    return count_a + count_b, x_a + x_b, y_a + y_b, xx_a + xx_b, yy_a + yy_b, xy_a + xy_b


@triton.jit
def _min_pair(x_a, y_a, x_b, y_b):
    return tl.minimum(x_a, x_b), tl.minimum(y_a, y_b)


@triton.jit
def _store_online_ic(x, returns, mask, partials):
    y = tl.load(returns, mask=mask, other=0.0)
    inf = float("inf")
    valid = mask & (tl.abs(x) < inf) & (tl.abs(y) < inf)
    # Use observed values as origins so the shifted moments stay stable
    # when the cross-section has a large offset and a narrow spread.
    first = tl.full((1,), 0, tl.int32)
    first_is_valid = tl.sum(tl.gather(valid.to(tl.int32), first, 0), 0) != 0
    if first_is_valid:
        ox = tl.sum(tl.gather(x, first, 0), 0)
        oy = tl.sum(tl.gather(y, first, 0), 0)
    else:
        ox, oy = tl.reduce((tl.where(valid, x, inf), tl.where(valid, y, inf)), 0, _min_pair)
    ox = tl.where(ox < inf, ox, 0.0).to(tl.float64)
    oy = tl.where(oy < inf, oy, 0.0).to(tl.float64)
    dx, dy = _center(x.to(tl.float64), y.to(tl.float64), valid, ox, oy)
    count, sx, sy, sxx, syy, sxy = tl.reduce(
        (valid.to(tl.int32), dx, dy, dx * dx, dy * dy, dx * dy), 0, _sum_six,
    )
    divisor = tl.maximum(count, 1).to(tl.float64)
    inv = libdevice.rcp_rn(divisor)
    mx = sx * inv
    my = sy * inv
    # [count, mean_x, mean_y, centered M2_x, centered M2_y, centered covariance].
    lane = tl.arange(0, 8)
    moments = tl.where(lane == 0, count.to(tl.float64), ox + mx)
    moments = tl.where(lane == 2, oy + my, moments)
    moments = tl.where(lane == 3, sxx - sx * mx, moments)
    moments = tl.where(lane == 4, syy - sy * my, moments)
    moments = tl.where(lane == 5, sxy - sx * my, moments)
    tl.store(partials + lane, moments, mask=lane < 6)


@triton.jit
def _load_online_tile(partials, blocks, grid_x):
    mask = blocks < grid_x
    ptr = partials + blocks * 6
    counts = tl.load(ptr, mask=mask, other=0.0)
    means_x = tl.load(ptr + 1, mask=mask, other=0.0)
    means_y = tl.load(ptr + 2, mask=mask, other=0.0)
    m2s_x = tl.load(ptr + 3, mask=mask, other=0.0)
    m2s_y = tl.load(ptr + 4, mask=mask, other=0.0)
    covs = tl.load(ptr + 5, mask=mask, other=0.0)
    count, sum_x, sum_y = tl.reduce((counts, counts * means_x, counts * means_y), 0, _sum_three)
    divisor = tl.maximum(count, 1.0)
    mean_x = libdevice.div_rn(sum_x, divisor)
    mean_y = libdevice.div_rn(sum_y, divisor)
    dx, dy = means_x - mean_x, means_y - mean_y
    # Shift each block's centered moments to the tile's combined mean.
    m2_x, m2_y, cov = tl.reduce(
        (m2s_x + counts * dx * dx, m2s_y + counts * dy * dy, covs + counts * dx * dy),
        0, _sum_three,
    )
    return count, mean_x, mean_y, m2_x, m2_y, cov


@triton.jit(
    do_not_specialize=("T", "days", "start", "grid_x"),
    do_not_specialize_on_alignment=("partials", "out"),
)
def _online_ic_finish_kernel(partials, out, T: tl.int64, days: tl.int64,
                             start: tl.int64, grid_x: tl.int64):
    day = tl.program_id(0).to(tl.int64)
    combo = tl.program_id(1).to(tl.int64)
    row = partials + (combo * days + day) * grid_x * 6
    lanes = tl.arange(0, 32).to(tl.int64)
    count, mean_x, mean_y, m2_x, m2_y, cov = _load_online_tile(row, lanes, grid_x)
    for block in range(32, grid_x, 32):
        size, x, y, vx, vy, xy = _load_online_tile(row, block + lanes, grid_x)
        total = count + size
        weight = libdevice.div_rn(size, tl.maximum(total, 1.0))
        # Chan's merge also handles empty tiles because their count is zero.
        correction = count * weight
        dx, dy = x - mean_x, y - mean_y
        m2_x += vx + correction * dx * dx
        m2_y += vy + correction * dy * dy
        cov += xy + correction * dx * dy
        mean_x += weight * dx
        mean_y += weight * dy
        count = total
    value = _correlation(cov, m2_x, m2_y, count)
    tl.store(out + combo * T + start + day, value)


def _finish_online_ic(partials: torch.Tensor, out: torch.Tensor, start_idx: int):
    """Merge contiguous partials and write their time window into the daily IC."""
    batch, days, grid_x, _ = partials.shape
    with _IC_LOCK, torch.cuda.device(partials.device):
        return _online_ic_finish_kernel[(days, batch)](
            partials, out, out.shape[1], days, start_idx, grid_x,
            num_warps=1, enable_fp_fusion=False,
        )


@triton.jit
def _scan_max(a, b):
    return tl.maximum(a, b)


@triton.jit
def _scan_min(a, b):
    return tl.minimum(a, b)


@triton.jit
def _write_ranks(values, indices, ranks, paired, cached, source_row, target_row, n,
                 BLOCK: tl.constexpr, PAIRWISE: tl.constexpr):
    col = tl.arange(0, BLOCK)
    mask = col < n
    value = tl.load(values + source_row + col, mask=mask, other=float("inf"))
    original = tl.load(indices + source_row + col, mask=mask, other=0)
    eligible = value < float("inf")
    if PAIRWISE:
        pair = tl.load(paired + target_row + original, mask=mask, other=False)
        dropped = tl.sum((eligible & ~pair).to(tl.int32), 0)
        if dropped == 0:
            rank = tl.load(cached + source_row + col, mask=mask, other=float("nan"))
            tl.store(ranks + target_row + col, rank, mask=mask)
        else:
            prev = tl.load(values + source_row + col - 1, mask=mask & (col > 0), other=float("inf"))
            following = tl.load(values + source_row + col + 1, mask=col + 1 < n, other=float("inf"))
            eligible = eligible & pair
            ordinal = tl.cumsum(eligible.to(tl.int32), 0)
            left = tl.associative_scan(
                tl.where(value != prev, ordinal - eligible.to(tl.int32) + 1, 0), 0, _scan_max,
            )
            right = tl.associative_scan(tl.where(value != following, ordinal, BLOCK), 0, _scan_min, reverse=True)
            wr = tl.where(eligible, (left + right).to(ranks.dtype.element_ty) * 0.5, float("nan"))
            tl.store(ranks + target_row + original, wr, mask=mask)
    else:
        prev = tl.load(values + source_row + col - 1, mask=mask & (col > 0), other=float("inf"))
        following = tl.load(values + source_row + col + 1, mask=col + 1 < n, other=float("inf"))
        left = tl.associative_scan(tl.where(value != prev, col, 0), 0, _scan_max)
        right = tl.associative_scan(tl.where(value != following, col, BLOCK), 0, _scan_min, reverse=True)
        rank = tl.where(eligible, (left + right).to(ranks.dtype.element_ty) * 0.5 + 1.0, float("nan"))
        tl.store(ranks + target_row + original, rank, mask=mask)


@triton.jit(
    do_not_specialize=("N", "T"),
    do_not_specialize_on_alignment=("sorted_values", "indices", "ranks", "paired", "cached"),
)
def _rank_sorted_kernel(sorted_values, indices, ranks, paired, cached, N: tl.int64, T: tl.int64,
                        PAIRWISE: tl.constexpr, WIDE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    source_row = (row % T) * N if PAIRWISE else row * N
    target_row = row * N
    if N <= 1024:
        _write_ranks(sorted_values, indices, ranks, paired, cached, source_row, target_row, N, 1024, PAIRWISE)
    elif PAIRWISE or not WIDE or N <= 4096:
        _write_ranks(sorted_values, indices, ranks, paired, cached, source_row, target_row, N, 4096, PAIRWISE)
    else:
        _write_ranks(sorted_values, indices, ranks, paired, cached, source_row, target_row, N, 8192, PAIRWISE)


def _launch_sorted_ranks(values, indices, result, *, paired=None, cached=None):
    n = values.shape[-1]
    with _RANK_LOCK, torch.cuda.device(values.device):
        _rank_sorted_kernel[(result.numel() // n,)](
            values, indices, result, paired, cached, n, values.shape[-2],
            PAIRWISE=paired is not None, WIDE=_HAS_GLUON_RANK, num_warps=16,
        )


def _average_ranks(x: torch.Tensor) -> torch.Tensor:
    # x has +inf sentinels at the discarded positions.
    values, indices = x.sort(dim=-1)
    result = torch.empty_like(values)
    n = x.shape[-1]
    if n <= _PAIR_RANK_TILE_LIMIT or (_HAS_GLUON_RANK and n <= _RANK_TILE_LIMIT):
        _launch_sorted_ranks(values, indices, result)
        return result

    # Whole-row Triton scans would exceed the register budget on wide panels.
    cols = torch.arange(n, device=x.device, dtype=torch.int32)
    breaks = values[..., 1:] != values[..., :-1]
    edge = torch.ones_like(values[..., :1], dtype=torch.bool)
    starts = torch.where(torch.cat((edge, breaks), dim=-1), cols, 0).cummax(dim=-1).values
    ends = torch.where(torch.cat((breaks, edge), dim=-1), cols, n).flip((-1,)).cummin(dim=-1).values.flip((-1,))
    rank = ((starts + ends).to(x.dtype) * 0.5 + 1).masked_fill_(~values.isfinite(), torch.nan)
    return result.scatter_(dim=-1, index=indices, src=rank)


@dataclass(frozen=True)
class _ReturnOrder:
    values: torch.Tensor
    indices: torch.Tensor
    ranks: torch.Tensor


def _rank_percentiles(x):
    finite = x.isfinite()
    ranked = _average_ranks(x.masked_fill(~finite, torch.inf))
    return ranked / finite.sum(dim=-1, keepdim=True).clamp_min_(1)


def _prepare_return_order(returns: torch.Tensor) -> _ReturnOrder | None:
    if returns.shape[-1] > _PAIR_RANK_TILE_LIMIT:
        return None
    values, indices = returns.masked_fill(~returns.isfinite(), torch.inf).sort(dim=-1)
    ranks = torch.empty_like(values)
    _launch_sorted_ranks(values, indices, ranks)
    return _ReturnOrder(values, indices, ranks)


@gluon.jit
def _rank_pair_moments(x_rank, y_rank, valid, count):
    # Average ranks have mean (count + 1) / 2, even with ties.
    dx = gl.where(valid, x_rank - count - 1, 0)
    dy = gl.where(valid, y_rank - count - 1, 0)
    return gl.reduce(((dx * dy).to(gl.int64), (dx * dx).to(gl.int64), (dy * dy).to(gl.int64)), 0, _sum_three)


@gluon.jit(
    do_not_specialize=("T", "N", "factor_stride"),
    do_not_specialize_on_alignment=("factors", "returns", "out"),
)
def _wide_spearman_kernel(factors, returns, out, T: gl.int64, N: gl.int64,
                          factor_stride: gl.int64, LOG: gl.constexpr, KEEP_RANKS: gl.constexpr = False):
    BLOCK: gl.constexpr = 2**LOG
    layout: gl.constexpr = gl.BlockedLayout([4], [32], [gl.num_warps()], [0])
    row = gl.program_id(0).to(gl.int64)
    combo, day = row // T, row % T
    cols = gl.arange(0, BLOCK, layout=layout)
    x = gl.load(factors + combo * factor_stride + day * N + cols, cols < N, other=float("nan"))
    return_row = returns + day * N
    y = gl.load(return_row + cols, cols < N, other=float("nan"))
    valid = (gl.abs(x) < float("inf")) & (gl.abs(y) < float("inf"))
    count = gl.sum(valid.to(gl.int32), 0)

    x_keys, x_cols = _sort_rank_row(x, valid, cols, LOG)
    x_rank = _average_rank_twice(x_keys, cols, BLOCK)
    # Restore factor ranks to original column order entirely within the CTA.
    # Twice an average rank is an exact integer in [2, 2 * BLOCK].
    inverse = _rank_bitonic_sort((x_cols.to(gl.uint32) << 15) | x_rank.to(gl.uint32), cols, LOG)
    # At 8192 columns the return sort needs 64 KiB of scratch, the entire
    # per-block budget on Turing. Keep the 16-bit ranks live in registers
    # there instead of reserving a further 16 KiB across the second sort.
    restored = (inverse & 0x7fff).to(gl.int16)
    if not KEEP_RANKS:
        x_ranks = gl.allocate_shared_memory(
            gl.int16, (BLOCK,), gl.SwizzledSharedLayout(1, 1, 1, [0]), restored,
        )

    # Reload the cached return row after sorting the factor row to avoid
    # keeping both vectors resident in registers throughout the first sort.
    y = gl.load(return_row + cols, cols < N, other=float("nan"), volatile=True)
    y_keys, y_cols = _sort_rank_row(y, valid, cols, LOG)
    y_rank = _average_rank_twice(y_keys, cols, BLOCK)
    if not KEEP_RANKS:
        restored = x_ranks.load(layout)
    x_rank = gl.gather(restored, y_cols, axis=0).to(gl.int32)
    cov, vx, vy = _rank_pair_moments(x_rank, y_rank, cols < count, count)
    value = _correlation(cov.to(gl.float64), vx.to(gl.float64), vy.to(gl.float64), count)
    gl.store(out + row, value)


@gluon.jit
def _spearman_radix_ranks(source, paired, N, ranks_buf, keys_buf, indices_buf, BLOCK: gl.constexpr):
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [gl.num_warps()], [0])
    cols = gl.arange(0, BLOCK, layout=layout)
    values = gl.load(source + cols, cols < N, other=float("nan"))
    other = gl.load(paired + cols, cols < N, other=float("nan"))
    valid = (gl.abs(values) < float("inf")) & (gl.abs(other) < float("inf"))
    keys, original, sorted_keys, written = _sort_rank_row_radix(values, valid, cols, keys_buf, indices_buf, BLOCK)
    count = gl.sum((keys != 0xffffffff).to(gl.int32), 0)
    ranks = _average_rank_twice_radix(keys, sorted_keys, written, cols, BLOCK)
    ranks = gl.where(cols < count, ranks, 0).to(gl.uint16)
    gl.store(ranks_buf + original, ranks, cache_modifier=".cg")
    _cta_barrier()
    return count


@gluon.jit(noinline=True)
def _spearman_radix_correlation(ranks_buf, count, BLOCK: gl.constexpr):
    TILE: gl.constexpr = 512
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [gl.num_warps()], [0])
    cols = gl.arange(0, TILE, layout=layout)
    cov, vx, vy = gl.full((), 0, gl.int64), gl.full((), 0, gl.int64), gl.full((), 0, gl.int64)
    for start in range(0, BLOCK, TILE):
        x_rank = gl.load(ranks_buf + start + cols, volatile=True).to(gl.int32)
        y_rank = gl.load(ranks_buf + BLOCK + start + cols, volatile=True).to(gl.int32)
        c, a, b = _rank_pair_moments(x_rank, y_rank, x_rank != 0, count)
        cov += c
        vx += a
        vy += b
    return _correlation(cov.to(gl.float64), vx.to(gl.float64), vy.to(gl.float64), count)


@gluon.jit(
    do_not_specialize=("rows", "T", "N", "factor_stride"),
    do_not_specialize_on_alignment=("factors", "returns", "out"),
)
def _wide_spearman_radix_kernel(
    factors, returns, out, rows: gl.int32, T: gl.int32, N: gl.int32, factor_stride: gl.int64,
    keys_buf, indices_buf, ranks_buf, BLOCK: gl.constexpr,
):
    pid = gl.program_id(0)
    keys_buf += pid * (2 * BLOCK)
    indices_buf += pid * (2 * BLOCK)
    ranks_buf += pid * (2 * BLOCK)
    for row in range(pid, rows, gl.num_programs(0)):
        combo, day = row // T, row % T
        offset = day.to(gl.int64) * N
        factor_row = factors + combo.to(gl.int64) * factor_stride + offset
        return_row = returns + offset
        count = 0
        for operand in tl.range(0, 2, loop_unroll_factor=1):
            source = gl.where(operand == 0, factor_row, return_row)
            paired = gl.where(operand == 0, return_row, factor_row)
            count = _spearman_radix_ranks(source, paired, N, ranks_buf + operand * BLOCK, keys_buf, indices_buf, BLOCK)
        # Both ranks are in original-column order, with zero at unpaired columns.
        value = _spearman_radix_correlation(ranks_buf, count, BLOCK)
        gl.store(out + row, value)
        _cta_barrier()


def _compact_spearman(device):
    """A wide bitonic sort plus a separate 16-bit rank row uses 80 KiB."""
    props = torch.cuda.get_device_properties(device)
    limit = getattr(props, "shared_memory_per_block_optin", None)
    return props.major < 8 if limit is None else limit < 80 * 1024


def _daily_spearman(factors: torch.Tensor, returns: torch.Tensor, out: torch.Tensor, *, return_order=None) -> None:
    batch, t, n = factors.shape
    fast_rank = _HAS_GLUON_RANK and factors.dtype == returns.dtype == torch.float32
    if fast_rank and _PAIR_RANK_TILE_LIMIT < n <= _RANK_TILE_LIMIT:
        if _use_rank_radix(factors.device, n, batch * t, spearman=True):
            _launch_rank_radix(
                _wide_spearman_radix_kernel, factors, batch * t, triton.next_power_of_2(n),
                returns, out, batch * t, t, n, factors.stride(0), spearman=True,
            )
            return
        with _RANK_LOCK, torch.cuda.device(factors.device):
            _wide_spearman_kernel[(batch * t,)](
                factors, returns, out, t, n, factors.stride(0),
                KEEP_RANKS=_compact_spearman(factors.device),
                LOG=(n - 1).bit_length(), num_warps=16, enable_fp_fusion=False,
            )
        return

    if not _HAS_GLUON_RANK and _PAIR_RANK_TILE_LIMIT < n <= _RANK_TILE_LIMIT:
        # A single time series may also exceed the temporary storage budget.
        rows = max(1, _FALLBACK_RANK_ELEMENTS // n)
        for index in range(batch):
            for first in range(0, t, rows):
                days = slice(first, first + rows)
                x, y = factors[index, days], returns[days]
                valid = x.isfinite() & y.isfinite()
                xr = _average_ranks(x.masked_fill(~valid, torch.inf))
                yr = _average_ranks(y.masked_fill(~valid, torch.inf))
                _daily_pearson(xr.unsqueeze(0), yr, out[index:index + 1, days])
        return

    # Bound sort/mask workspace independently of the size of the factor chunk.
    tile = max(1, (16 * 1024 * 1024) // (t * n))
    finite_returns = returns.isfinite()
    for start in range(0, batch, tile):
        stop = min(start + tile, batch)
        panel = factors[start:stop]
        valid = panel.isfinite() & finite_returns
        ranked_factors = _average_ranks(panel.masked_fill(~valid, torch.inf))
        if return_order is None:
            ranked_returns = _average_ranks(torch.where(valid, returns, torch.inf))
        else:
            ranked_returns = torch.empty_like(ranked_factors)
            _launch_sorted_ranks(
                return_order.values, return_order.indices, ranked_returns,
                paired=valid, cached=return_order.ranks,
            )
        _daily_pearson(ranked_factors, ranked_returns, out[start:stop])


def _validate_ic_panel(value, name, *, dims):
    if (not isinstance(value, torch.Tensor) or not value.is_cuda or value.dtype != torch.float32
            or value.layout != torch.strided or value.ndim not in dims or 0 in value.shape):
        shapes = "[T, N] or [B, T, N]" if 3 in dims else "[T, N]"
        raise ValueError(f"{name} must be a nonempty CUDA float32 panel with shape {shapes}")


@torch.no_grad()
def cs_ic(x, fwd_ret, method="spearman") -> torch.Tensor:
    """Return row-wise pairwise-finite IC for one factor or a batch of factors."""
    if not isinstance(method, str) or method not in ("pearson", "spearman"):
        raise ValueError("method must be 'pearson' or 'spearman'")
    _validate_ic_panel(x, "x", dims=(2, 3))
    _validate_ic_panel(fwd_ret, "fwd_ret", dims=(2,))
    if x.shape[-2:] != fwd_ret.shape or x.device != fwd_ret.device:
        raise ValueError("fwd_ret must match the factor [T, N] shape and CUDA device")
    fwd_ret = fwd_ret.contiguous()
    unbatched = x.ndim == 2
    # The kernels accept a nontrivial batch stride, as in a lagged prefix.
    if x.stride()[-2:] != (x.shape[-1], 1):
        x = x.contiguous()
    factors = x.unsqueeze(0) if unbatched else x
    result = torch.empty(factors.shape[:2], dtype=torch.float32, device=x.device)
    order = _prepare_return_order(fwd_ret) if method == "spearman" else None
    for start in range(0, factors.shape[0], 65535):
        stop = start + 65535
        if method == "pearson":
            _daily_pearson(factors[start:stop], fwd_ret, result[start:stop])
        else:
            _daily_spearman(factors[start:stop], fwd_ret, result[start:stop], return_order=order)
    return result.squeeze(0) if unbatched else result


_SUMMARY_TILE_ELEMENTS = 2 * 1024**2


def _summarize_block(values):
    sample = values.double()
    valid = sample.isfinite()
    count = valid.sum(dim=1)
    safe_count = count.clamp_min(1)
    if sample.is_cuda and sample.numel():
        std, mean, _ = _daily_moments(sample, count=count)
    else:
        mean = torch.where(valid, sample, 0.0).sum(dim=1) / safe_count
        centered = torch.where(valid, sample - mean[:, None], 0.0)
        std = (centered.square().sum(dim=1) / (count - 1).clamp_min(1)).sqrt()
    ir = mean / std.masked_fill((count < 2) | (std == 0), torch.nan)
    wins = (valid & (sample > 0)).sum(dim=1).to(values.dtype) / safe_count
    return (mean.masked_fill(count == 0, torch.nan).to(values.dtype),
            std.masked_fill(count < 2, torch.nan).to(values.dtype), ir.to(values.dtype),
            wins.masked_fill(count == 0, torch.nan), count)


def _summarize(daily: torch.Tensor, slices: dict[str, tuple[int, int]], *,
               reduction_rows=None) -> dict[str, SliceMetrics]:
    result = {}
    for name, (start, end) in slices.items():
        values = daily[:, start:end]
        per_tile = max(1, _SUMMARY_TILE_ELEMENTS // (end - start))
        if reduction_rows is not None:
            per_tile = min(per_tile, reduction_rows)
        if values.shape[0] <= per_tile:
            result[name] = SliceMetrics(*_summarize_block(values))
        else:
            # Each reduction stays on the entire time axis for one parameter.
            blocks = [_summarize_block(block) for block in values.split(per_tile)]
            result[name] = SliceMetrics(*(torch.cat(field) for field in zip(*blocks, strict=True)))
    return result
