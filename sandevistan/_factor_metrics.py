"""Reuse the same ordering of forward returns across wide factor batches."""

from dataclasses import dataclass

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from .cross_triton import (
    _FALLBACK_RANK_ELEMENTS,
    _HAS_GLUON_RANK,
    _NEW_RANK_LAYOUT,
    _cta_barrier,
    _average_rank_twice, _launch_rank_radix, _rank_add, _rank_bitonic_sort,
    _scan_max, _scan_min, _sort_rank_row, _use_rank_radix,
)
from .eval import (
    _PAIR_RANK_TILE_LIMIT, _RANK_TILE_LIMIT, _RANK_LOCK, _average_ranks,
    _compact_spearman, _correlation, _daily_pearson, _rank_pair_moments, _spearman_radix_ranks,
)

# Bound masked inputs, temporary int64 indices and sort scratch by tiling days.
_RETURN_SORT_ELEMENTS = 1 << 20


@dataclass(frozen=True)
class WideReturnOrder:
    values: torch.Tensor
    indices: torch.Tensor
    bounds: torch.Tensor | None = None


def prepare_wide_return_order(returns: torch.Tensor) -> WideReturnOrder:
    compact = _HAS_GLUON_RANK and returns.shape[-1] <= _RANK_TILE_LIMIT
    if compact and returns.numel() > _RETURN_SORT_ELEMENTS:
        days = max(1, _RETURN_SORT_ELEMENTS // returns.shape[-1])
        values = torch.empty_like(returns)
        indices = torch.empty_like(returns, dtype=torch.int32)
        scratch = torch.empty_like(returns[:days], dtype=torch.int64)
        for first in range(0, len(returns), days):
            rows = slice(first, first + days)
            panel = returns[rows]
            order = scratch[:len(panel)]
            torch.sort(panel.masked_fill(~panel.isfinite(), torch.inf), dim=-1, out=(values[rows], order))
            indices[rows].copy_(order)
        return WideReturnOrder(values, indices)
    values, indices = returns.masked_fill(~returns.isfinite(), torch.inf).sort(dim=-1)
    if compact:
        indices = indices.to(torch.int32)
    return WideReturnOrder(values, indices)


def cache_tie_bounds(order: WideReturnOrder) -> WideReturnOrder:
    """Store the first and last sorted position of each tie, never its final rank.

    The paired universe can differ for every factor. Both positions fit into
    one int32 for rows with at most 8192 assets. Bound scan scratch by days.
    """
    y = order.values
    rows, width = y.shape
    if width > _RANK_TILE_LIMIT:
        return order
    bounds = torch.empty_like(y, dtype=torch.int32)
    cols = torch.arange(width, device=y.device, dtype=torch.int32)[None, :]
    days = max(1, _RETURN_SORT_ELEMENTS // width)
    for first in range(0, rows, days):
        tile = y[first:first + days]
        edge = torch.ones((len(tile), 1), device=y.device, dtype=torch.bool)
        change = tile[:, 1:] != tile[:, :-1]
        left = torch.where(torch.cat((edge, change), 1), cols, 0).cummax(1).values
        right = torch.where(torch.cat((change, edge), 1), cols, width - 1)
        right = right.flip((1,)).cummin(1).values.flip((1,))
        bounds[first:first + days] = (left << 16) | right
    return WideReturnOrder(y, order.indices, bounds)


@gluon.jit
def _paired_rank_twice(values, valid, cols, BLOCK: gl.constexpr):
    # Keep ties in the sorted return order while removing assets that have a
    # nonfinite factor. The compacted ordinal is only counted for valid pairs.
    previous = gl.gather(values, gl.maximum(cols - 1, 0), axis=0)
    following = gl.gather(values, gl.minimum(cols + 1, BLOCK - 1), axis=0)
    eligible = valid.to(gl.int32)
    ordinal = gl.associative_scan(eligible, 0, _rank_add)
    lo = gl.associative_scan(gl.where((cols == 0) | (values != previous), ordinal - eligible + 1, 0), 0, _scan_max)
    hi = gl.associative_scan(gl.where((cols == BLOCK - 1) | (values != following), ordinal, BLOCK),
                             0, _scan_min, reverse=True)
    return lo + hi


@gluon.jit(noinline=True)
def _ordered_pair_reduce(values, indices, ranks, N, count, BLOCK: gl.constexpr, BOUNDS: gl.constexpr):
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [gl.num_warps()], [0])
    cols = gl.arange(0, BLOCK, layout=layout)
    original = gl.load(indices + cols, cols < N, other=0)
    x_rank = gl.load(ranks + original, cols < N, other=0, volatile=True).to(gl.int32)
    valid = x_rank != 0
    if BOUNDS:
        edges = gl.load(values + cols, cols < N, other=0)
        first, last = edges >> 16, edges & 65535
        # Twice the average rank is the number of eligible observations
        # before the tie, plus the count through its end, plus one.
        ordinal = gl.associative_scan(valid.to(gl.int32), 0, _rank_add)
        before = gl.gather(ordinal, gl.maximum(first - 1, 0), axis=0)
        y_rank = gl.where(first == 0, 0, before) + gl.gather(ordinal, last, axis=0) + 1
    else:
        y = gl.load(values + cols, cols < N, other=float("inf"))
        y_rank = _paired_rank_twice(y, valid, cols, BLOCK)
    cov, vx, vy = _rank_pair_moments(x_rank, y_rank, valid, count)
    return _correlation(cov.to(gl.float64), vx.to(gl.float64), vy.to(gl.float64), count)


@gluon.jit(
    do_not_specialize=("days", "N", "batch", "stride"),
    do_not_specialize_on_alignment=("factor", "returns", "sorted_returns", "return_indices", "out"),
)
def _ordered_spearman_radix(factor, returns, sorted_returns, return_indices, out, days: gl.int64, N: gl.int64,
                            batch: gl.int64, stride: gl.int64,
                            keys_buf, indices_buf, ranks_buf, BLOCK: gl.constexpr, BOUNDS: gl.constexpr):
    pid = gl.program_id(0)
    keys_buf += pid * (2 * BLOCK)
    indices_buf += pid * (2 * BLOCK)
    ranks_buf += pid * (2 * BLOCK)
    # Keep division and remainder out of the register-heavy sort. Labels
    # are shared, but a factor can have an unscored prefix between panels.
    for combo in range(batch):
        for day in range(pid, days, gl.num_programs(0)):
            offset = day.to(gl.int64) * N
            count = _spearman_radix_ranks(factor + combo * stride + offset, returns + offset, N,
                                          ranks_buf, keys_buf, indices_buf, BLOCK)
            score = _ordered_pair_reduce(sorted_returns + offset, return_indices + offset,
                                         ranks_buf, N, count, BLOCK, BOUNDS)
            gl.store(out + combo.to(gl.int64) * days + day, score)
            _cta_barrier()


@gluon.jit(
    do_not_specialize=("N", "stride"),
    do_not_specialize_on_alignment=("factor", "returns", "sorted_returns", "return_indices", "out"),
)
def _ordered_spearman_bitonic(factor, returns, sorted_returns, return_indices, out, N: gl.int32, stride: gl.int64,
                              LOG: gl.constexpr, GROUP: gl.constexpr):
    BLOCK: gl.constexpr = 2**LOG
    layout: gl.constexpr = gl.BlockedLayout([GROUP], [32], [gl.num_warps()], [0])
    day = gl.program_id(0).to(gl.int64)
    combo = gl.program_id(1).to(gl.int64)
    cols = gl.arange(0, BLOCK, layout=layout)
    offset = day * N
    x = gl.load(factor + combo * stride + offset + cols, cols < N, other=float("nan"))
    y = gl.load(returns + offset + cols, cols < N, other=float("nan"))
    valid = (gl.abs(x) < float("inf")) & (gl.abs(y) < float("inf"))
    count = gl.sum(valid.to(gl.int32), 0)

    keys, original = _sort_rank_row(x, valid, cols, LOG)
    ranks = gl.where(cols < count, _average_rank_twice(keys, cols, BLOCK), 0)
    inverse = _rank_bitonic_sort((original.to(gl.uint32) << 15) | ranks.to(gl.uint32), cols, LOG)
    restored = gl.allocate_shared_memory(
        gl.int16, (BLOCK,), gl.SwizzledSharedLayout(1, 1, 1, [0]), (inverse & 0x7fff).to(gl.int16),
    )
    y = gl.load(sorted_returns + offset + cols, cols < N, other=float("inf"))
    original = gl.load(return_indices + offset + cols, cols < N, other=0)
    x_rank = gl.gather(restored.load(layout), original, axis=0).to(gl.int32)
    valid = (cols < N) & (x_rank != 0)
    y_rank = _paired_rank_twice(y, valid, cols, BLOCK)
    cov, vx, vy = _rank_pair_moments(x_rank, y_rank, valid, count)
    score = _correlation(cov.to(gl.float64), vx.to(gl.float64), vy.to(gl.float64), count)
    gl.store(out + combo * gl.num_programs(0) + day, score)


def _ultrawide_pairwise(factor, returns, out, order):
    _, t, n = factor.shape
    edge = torch.ones((1, 1), dtype=torch.bool, device=factor.device)
    elements = _FALLBACK_RANK_ELEMENTS if n <= _RANK_TILE_LIMIT else 1024 * 1024
    row_tile = max(1, elements // n)
    for start in range(0, t, row_tile):
        stop = start + row_tile
        rows = factor[0, start:stop]
        values, indices = order.values[start:stop], order.indices[start:stop]
        valid = rows.isfinite() & returns[start:stop].isfinite()
        eligible = valid.gather(-1, indices)
        ordinal = eligible.cumsum(-1, dtype=torch.int32)
        breaks = values[:, 1:] != values[:, :-1]
        edges = edge.expand(len(rows), 1)
        left = torch.where(torch.cat((edges, breaks), dim=-1), ordinal - eligible.int() + 1, 0).cummax(-1).values
        right = torch.where(torch.cat((breaks, edges), dim=-1), ordinal, n).flip((-1,)).cummin(-1).values.flip((-1,))
        yrank = ((left + right).float() * .5).masked_fill_(~eligible, torch.nan)
        yrank = torch.empty_like(yrank).scatter_(-1, indices, yrank)
        xrank = _average_ranks(rows.masked_fill(~valid, torch.inf))
        _daily_pearson(xrank.unsqueeze(0), yrank, out[:, start:stop])


def daily_wide_factor_spearman(factor, returns, out, order):
    """Match the existing paired average ranks using a previously sorted return panel."""
    batch, t, n = factor.shape
    if not _HAS_GLUON_RANK or not _PAIR_RANK_TILE_LIMIT < n <= _RANK_TILE_LIMIT:
        for i in range(batch):
            _ultrawide_pairwise(factor[i:i + 1], returns, out[i:i + 1], order)
        return
    if _use_rank_radix(factor.device, n, t, spearman=True):
        from ._shared_rank import try_spearman

        cached = order.bounds is not None
        if cached and try_spearman(factor, returns, order.bounds, order.indices, out):
            return
        _launch_rank_radix(_ordered_spearman_radix, factor, t, triton.next_power_of_2(n),
                           returns, order.bounds if cached else order.values, order.indices, out, t, n,
                           batch, factor.stride(0),
                           spearman=True, num_warps=16 if cached else 8, BOUNDS=cached)
    else:
        with _RANK_LOCK, torch.cuda.device(factor.device):
            # Group the 16 elements per lane to avoid register spills on
            # Turing and on the newer Gluon backends.
            group = 16 if _NEW_RANK_LAYOUT or _compact_spearman(factor.device) else 4
            _ordered_spearman_bitonic[(t, batch)](
                factor, returns, order.values, order.indices, out, n, factor.stride(0),
                LOG=(n - 1).bit_length(), GROUP=group, num_warps=16, enable_fp_fusion=False,
            )
