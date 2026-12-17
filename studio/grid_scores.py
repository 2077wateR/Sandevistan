"""Share scoring work within one Studio claim and one immutable market window."""

import torch

from sandevistan import runtime as rt
from sandevistan._factor_metrics import (
    _RETURN_SORT_ELEMENTS,
    cache_tie_bounds,
    daily_wide_factor_spearman,
    prepare_wide_return_order,
)


def _capacity(fwd, portfolio, masked):
    t, n = fwd.shape
    room = rt._device_room(fwd.device, rt._grid_memory(fwd.device))
    # Account for both the live factors and their contiguous scoring copy,
    # ordered returns, sort scratch and summaries. Leave room for the plans
    # themselves, which still go through the usual automatic chunk planner.
    order = 16 * t * n + 48 * min(_RETURN_SORT_ELEMENTS, t * n)
    per_row = 4 * t * n * (2 + rt._rank_ic_scratch_planes(n, True)) + 128 * t
    for cap in (32, 16, 8, 4, 2, 1):
        workspace = rt._portfolio_workspace_bytes(n, portfolio, masked=masked, tile_scale=4 if cap >= 16 else 1)
        if order + cap * per_row + workspace <= room // 2:
            return cap
    return 0


class WindowScores:
    def __init__(self, fwd, mask, start, portfolio, fixed_ranks):
        self.fwd = fwd
        self.labels = fwd[start:]
        self.mask = mask
        self.start = start
        self.portfolio = portfolio
        self.fixed_ranks = fixed_ranks
        # An existing vector can contain 32 rows. Only merge smaller ones up
        # to 16, so a full vector can still skip its unreported IC prefix.
        self.capacity = _capacity(fwd, portfolio, mask is not None)
        self.limit = min(16, self.capacity)
        self.first = True
        self.order = self.wide = None
        self.version = None

    def bundles(self, groups):
        # Never fetch the next claim while the current IDs are unreported.
        # Preserve original reduction sizes, including a short last group.
        pending = []
        for group in groups:
            size = len(group[1])
            if pending and (size != len(pending[0][1]) or (len(pending) + 1) * size > self.limit):
                yield pending
                pending = []
            pending.append(group)
            if self.first or size >= self.limit:
                self.first = False
                yield pending
                pending = []
        if pending:
            yield pending

    @torch.no_grad()
    def run(self, tasks, metrics):
        if sum(len(ids) for _, ids, _ in tasks) > self.capacity:
            return None
        try:
            result = self._score(tasks, metrics)
            if result is not None:
                return result
        except (torch.OutOfMemoryError, MemoryError):
            # Leave the handler before retrying so its traceback holds no factors.
            pass
        # No results have been emitted yet. Re-evaluate with the normal chunk
        # planner and avoid repeatedly attempting the larger batch this window.
        self.capacity = self.limit = 0
        self.order = self.wide = None
        if self.fixed_ranks is not None:
            self.fixed_ranks.clear()
        return None

    def _score(self, tasks, metrics):
        parts = []
        for expr, ids, vectors in tasks:
            factor = rt._grid_search(
                expr, vectors or {"combination": ids}, self.fwd, metrics=metrics,
                warmup_bars=self.start, portfolio_config=self.portfolio, tradable_mask=self.mask,
                fixed_ranks=self.fixed_ranks, capture_param_metadata=False, defer_scores=True,
            )
            if factor is None:
                return None
            parts.append(factor[:, self.start:])
        scores = torch.cat(parts) if len(parts) > 1 else parts[0]
        del parts, factor
        size, days, n = scores.shape
        ic = scores.new_empty((size, days), dtype=torch.float32)
        ric = torch.empty_like(ic)
        rt._daily_pearson(scores, self.labels, ic)
        version = None if self.labels.is_inference() else self.labels._version
        if version is None or version != self.version:
            self.order = self.wide = None
            self.version = version
        if (rt.cross_triton._HAS_GLUON_RANK
                and rt.grid_eval._PAIR_RANK_TILE_LIMIT < n <= rt.grid_eval._RANK_TILE_LIMIT):
            if self.wide is None:
                self.wide = prepare_wide_return_order(self.labels)
                if rt.cross_triton._use_rank_radix(scores.device, n, days, spearman=True):
                    self.wide = cache_tie_bounds(self.wide)
            for j in range(size):
                daily_wide_factor_spearman(scores[j:j + 1], self.labels, ric[j:j + 1], self.wide)
        else:
            if self.order is None:
                self.order = rt._prepare_return_order(self.labels)
            rt._daily_spearman(scores, self.labels, ric, return_order=self.order)
        mask = self.mask[self.start:] if self.mask is not None else None
        daily, traded = rt._portfolio_series(
            scores, self.labels, self.portfolio, mask, tile_scale=4 if size >= 16 else 1,
        )

        # The common report indexes the full calendar. Only the IC suffix is
        # observable in Studio, while equity must start with the normal zeros.
        def padded(data, value):
            if not self.start:
                return data
            full = data.new_full((size, len(self.fwd)), value)
            full[:, self.start:].copy_(data)
            return full

        aligned = {"all": (self.start, len(self.fwd))}
        ic, ric = padded(ic, torch.nan), padded(ric, torch.nan)
        report = rt._portfolio_result(
            padded(daily, 0.), padded(traded, 0.), self.portfolio.annual_periods, aligned,
            reduction_rows=len(tasks[0][1]),
        )
        return rt.GridSearchResult(
            ic, ric, rt._summarize(ic, aligned), rt._summarize(ric, aligned),
            self.start, size, report, (), (), tuple(aligned), metrics,
        )
