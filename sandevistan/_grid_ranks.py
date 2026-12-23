"""Share one stable FP64 sort between a portfolio and the paired Rank IC."""

import torch
import triton
import triton.language as tl

from . import _shared_rank as shared
from ._factor_metrics import cache_tie_bounds, prepare_wide_return_order
from ._remote_kernels import _paired_returns
from .eval import _daily_pearson, _scan_max, _scan_min


@triton.jit
def _rank_once(values, indices, labels, mask, x, ranks, counts, N: tl.int64, TOP: tl.constexpr, BLOCK: tl.constexpr):
    day = tl.program_id(0).to(tl.int64)
    row = tl.program_id(1).to(tl.int64) * tl.num_programs(0) + day
    col = tl.arange(0, BLOCK)
    live = col < N
    pos = row * N + col
    asset = tl.load(indices + pos, live, 0)
    value = tl.load(values + pos, live, float("nan"))
    valid = tl.abs(value) < float("inf")
    eligible = valid & tl.load(mask + day * N + asset, live, 0).to(tl.int1)
    ordinal = tl.cumsum(eligible.to(tl.int32), 0) - 1
    tl.store(ranks + row * N + asset, tl.where(eligible, ordinal, -1), live)
    tl.store(counts + row, tl.sum(eligible.to(tl.int32), 0))

    # A missing next price excludes the asset only from the correlation.
    # It must never influence that day's eligibility or break a scoring tie.
    y = tl.load(labels + day * N + asset, live, float("nan"))
    pair = valid & (tl.abs(y) < float("inf"))
    prev = tl.load(values + pos - 1, live & (col > 0), float("nan"))
    following = tl.load(values + pos + 1, col + 1 < N, float("nan"))
    ordinal = tl.cumsum(pair.to(tl.int32), 0)
    left = tl.associative_scan(tl.where(value != prev, ordinal - pair.to(tl.int32), 0), 0, _scan_max)
    right = tl.associative_scan(tl.where(value != following, ordinal, BLOCK), 0, _scan_min, reverse=True)
    twice = left + right + 1
    if TOP:
        twice = 2 * (tl.sum(pair.to(tl.int32), 0) + 1) - twice
    rank = twice.to(tl.float64) * .5
    tl.store(x + row * N + asset, tl.where(pair, rank, float("nan")), live)


class WideRanks:
    @classmethod
    def prepare(cls, returns):
        width = returns.shape[-1]
        kernel = shared._local_kernel(returns.unsqueeze(0), "return_order64")
        if kernel is None and not 4096 < width <= 8192:
            return None
        return cls(returns, kernel)

    def __init__(self, returns, kernel):
        panel = returns.unsqueeze(0)
        self.portfolio = shared._local_kernel(panel, "pair_portfolio_order64") if kernel is not None else None
        if kernel is None:
            order = cache_tie_bounds(prepare_wide_return_order(returns))
            self.indices, self.bounds = order.indices, order.bounds
        else:
            self.indices = torch.empty_like(returns, dtype=torch.int32)
            self.bounds = torch.empty_like(self.indices)
            time, width = returns.shape
            shared._launch(kernel, time, (panel, self.indices, self.bounds), (width,))
        self.options = {"BLOCK": triton.next_power_of_2(returns.shape[-1]), "num_warps": 16, "enable_fp_fusion": False}

    def paired(self, scores, labels, mask, first, top, ric, *, period=1):
        size, length, n = scores.shape
        grid = length, size
        begin = -first % period
        labels = labels.contiguous()
        mask = mask.to(torch.bool).contiguous()
        x = torch.empty_like(scores, memory_format=torch.contiguous_format)
        if self.portfolio is not None and not top:
            rows = len(range(begin, length, period))
            counts = torch.empty((size, rows), device=scores.device, dtype=torch.int32)
            ranks = counts.new_empty((size, rows, n))
            shared._launch(self.portfolio, length, (scores.contiguous(), labels, mask, x, ranks, counts),
                           (length, n, begin, period, rows))
        else:
            counts = torch.empty((size, length), device=scores.device, dtype=torch.int32)
            ranks = counts.new_empty(scores.shape)
            values, indices = shared.sorted_scores(scores, top)
            _rank_once[grid](values, indices, labels, mask, x, ranks, counts, n, TOP=top, **self.options)
            del values, indices
            if period > 1:
                counts, ranks = (v[:, begin::period].contiguous() for v in (counts, ranks))
        y = torch.empty_like(x)
        _paired_returns[grid](x, self.indices[first:], self.bounds[first:], y, n, length * n, **self.options)
        _daily_pearson(x, y, ric)
        return counts, ranks
