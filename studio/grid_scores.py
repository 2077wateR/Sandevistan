"""Share scoring work within one Studio claim and one immutable market window."""

import torch

from sandevistan import _order_cache as orders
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


class _Orders:
    """One immutable grid. IDs become readable only after both CUDA stores."""

    def __init__(self, labels, count):
        self.present = set()
        days, n = labels.shape
        self.ranks = labels.new_empty((count, days, n), dtype=torch.uint16)
        self.stats = labels.new_empty((count, days, 3), dtype=torch.float32)

    def store(self, ids, scores, mask, ic, ric, top):
        from sandevistan._shared_rank import masked_kernel, masked_ranks
        from sandevistan.backtest import _rank_tile

        size, days, n = scores.shape
        compiled = masked_kernel(scores, mask)
        if compiled:
            counts, ranks = masked_ranks(compiled, scores, mask, 0, 1, days, top)
        else:
            _, counts, ranks = _rank_tile(scores, mask, descending=top)
        keys = torch.as_tensor(ids, dtype=torch.int32, device=scores.device)
        orders.save_orders[(days, size)](
            keys, self.ranks, self.stats, ranks, counts, ic, ric, days, n, BLOCK=512, num_warps=4,
        )
        self.present.update(ids)

    def load(self, ids, period):
        size, days, n = len(ids), *self.ranks.shape[1:]
        keys = torch.as_tensor(ids, dtype=torch.int32, device=self.ranks.device)
        rows = (days + period - 1) // period
        ic = self.stats.new_empty((size, days))
        ric = torch.empty_like(ic)
        counts = self.stats.new_empty((size, rows), dtype=torch.int32)
        ranks = counts.new_empty((size, rows, n))
        orders.load_orders[(days, size)](
            keys, self.ranks, self.stats, ranks, counts, ic, ric, days, n, period, rows, BLOCK=512, num_warps=4,
        )
        return ic, ric, (counts, ranks)


class WindowScores:
    def __init__(self, fwd, mask, start, portfolio, fixed_ranks, *, window=None, count=0, stats=None):
        self.fwd = fwd
        self.labels = fwd[start:]
        self.mask = mask
        self.start = start
        self.portfolio = portfolio
        self.fixed_ranks = fixed_ranks
        # An existing vector can contain 32 rows. Only merge smaller ones up
        # to 16, so a full vector can still skip its unreported IC prefix.
        self.capacity = _capacity(fwd, portfolio, mask is not None)
        self.first = True
        self.order = self.wide = None
        self.version = None
        self.cache = None
        self.window, self.stats = window, stats
        if window is not None and mask is not None:
            if self.capacity and window.orders is None:
                room = rt._device_room(fwd.device, rt._grid_memory(fwd.device))
                if orders.fits(count, *self.labels.shape, room):
                    try:
                        window.orders = _Orders(self.labels, count)
                    except (torch.OutOfMemoryError, MemoryError):
                        window.orders = False
            if window.orders:
                # Allocation can change the ordinary factor budget. A hit
                # requires only the selected ranks and portfolio workspace.
                self.capacity = _capacity(fwd, portfolio, True)
                room = rt._device_room(fwd.device, rt._grid_memory(fwd.device))
                days, n = self.labels.shape
                per = (4 * n + 4) * ((days - 1) // portfolio.rebalance_every + 1) + 16 * n + 256 * len(fwd)
                self.hot_limit = min(32, max(self.capacity, room // (2 * per)))
                if self.capacity:
                    self.cache = window.orders
                    self.stats["factorBytes"] = orders.order_bytes(count, *self.labels.shape)
                else:
                    window.orders = False
        self.limit = min(16, self.capacity)

    def bundles(self, groups):
        # Never fetch the next claim while the current IDs are unreported.
        # Preserve original reduction sizes, including a short last group.
        if self.cache is not None:
            hits, misses = [], []
            for group in groups:
                (hits if all(i in self.cache.present for i in group[1]) else misses).append(group)
            # All axes in a cacheable formula are static, so each group
            # corresponds to one ID. Keep the normal 32-row wire bound.
            for i in range(0, len(hits), self.hot_limit):
                yield hits[i:i + self.hot_limit]
            groups = misses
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

    def has_orders(self, tasks):
        return self.cache is not None and all(i in self.cache.present for _, ids, _ in tasks for i in ids)

    @torch.no_grad()
    def run(self, tasks, metrics):
        size = sum(len(ids) for _, ids, _ in tasks)
        hot = self.has_orders(tasks)
        if size > (self.hot_limit if hot else self.capacity):
            return None
        try:
            result = self._score(tasks, metrics, hot)
            if result is not None:
                if self.cache is not None:
                    self.stats["factorHits" if hot else "factorStores"] += size
                return result
        except (torch.OutOfMemoryError, MemoryError):
            # Leave the handler before retrying so its traceback holds no factors.
            pass
        # No results have been emitted yet. Re-evaluate with the normal chunk
        # planner and avoid repeatedly attempting the larger batch this window.
        self.capacity = self.limit = 0
        if self.cache is not None:
            self.window.orders = False
            self.stats.pop("factorBytes", None)
            self.cache = None
        self.order = self.wide = None
        if self.fixed_ranks is not None:
            self.fixed_ranks.clear()
        return None

    def _factors(self, tasks, metrics):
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
            daily_wide_factor_spearman(scores, self.labels, ric, self.wide)
        else:
            if self.order is None:
                self.order = rt._prepare_return_order(self.labels)
            rt._daily_spearman(scores, self.labels, ric, return_order=self.order)
        return scores, ic, ric

    def _score(self, tasks, metrics, hot):
        ids = [i for _, group, _ in tasks for i in group]
        size = len(ids)
        mask = self.mask[self.start:] if self.mask is not None else None
        if self.cache is not None:
            if not hot:
                factors = self._factors(tasks, metrics)
                if factors is None:
                    return None
                scores, ic, ric = factors
                self.cache.store(ids, scores, mask, ic, ric, self.portfolio.mode == "top_k")
                del factors, scores
            ic, ric, targets = self.cache.load(ids, min(len(self.labels), self.portfolio.rebalance_every))
            daily, traded = rt._portfolio_series(None, self.labels, self.portfolio, mask, orders=targets)
        else:
            factors = self._factors(tasks, metrics)
            if factors is None:
                return None
            scores, ic, ric = factors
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
