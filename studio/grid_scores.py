"""Score 32 trading days at a time with one persistent portfolio per parameter."""

import torch

from sandevistan import _backtest_triton as bt
from sandevistan import _order_cache as orders
from sandevistan import runtime as rt
from sandevistan._fixed_ranks import FixedRanks
from sandevistan._grid_ranks import WideRanks
from sandevistan._grid_tiles import DAY_BLOCK, PARAM_BATCH, FactorTiles, day_blocks
from sandevistan.backtest import (
    _TRITON_MASK_MAX_WIDTH,
    _rank_parameters,
    _rank_tile,
    _wide_masked_block,
    _wide_masked_tile,
)


def _capacity(fwd, portfolio, masked):
    t, n = fwd.shape
    room = rt._device_room(fwd.device, rt._grid_memory(fwd.device))
    # Sort scratch, score copies and paired FP64 ranks all live for one tile.
    per_row = 128 * min(t, DAY_BLOCK) * n + 16 * n + 128 * t
    return min(PARAM_BATCH, max(0, room // (2 * per_row)))


class _Orders:
    """Publish a cached parameter only after all of its tiles have been stored."""

    def __init__(self, labels, count):
        self.present = set()
        days, n = labels.shape
        self.ranks = labels.new_empty((count, days, n), dtype=torch.uint16)
        self.stats = labels.new_empty((count, days, 3), dtype=torch.float64)

    def store(self, ids, scores, mask, ic, ric, top, first=0, *, ordered=None):
        size, length, n = scores.shape
        if ordered is None:
            _, counts, ranks = _rank_tile(scores, mask, descending=top)
        else:
            counts, ranks = ordered
        keys = torch.as_tensor(ids, dtype=torch.int32, device=scores.device)
        orders.save_orders[(length, size)](
            keys, self.ranks, self.stats, ranks, counts, ic, ric, self.ranks.shape[1], n, first,
            BLOCK=512, num_warps=4,
        )
        if first + length == self.ranks.shape[1]:
            self.present.update(ids)

    def load(self, ids, period, first=0, stop=None):
        size, days, n = len(ids), *self.ranks.shape[1:]
        length = (days if stop is None else stop) - first
        keys = torch.as_tensor(ids, dtype=torch.int32, device=self.ranks.device)
        rows = len(range(-first % period, length, period))
        ic = self.stats.new_empty((size, length))
        ric = torch.empty_like(ic)
        counts = self.stats.new_empty((size, rows), dtype=torch.int32)
        ranks = counts.new_empty((size, rows, n))
        orders.load_orders[(length, size)](
            keys, self.ranks, self.stats, ranks, counts, ic, ric, days, n, period, rows, first,
            BLOCK=512, num_warps=4,
        )
        return ic, ric, (counts, ranks)


class _Portfolio:
    """Apply only new rebalance rows. A holding interval may cross tile boundaries."""

    def __init__(self, labels, mask, config, size):
        self.labels, self.mask, self.config = labels, mask, config
        self.period = min(len(labels), config.rebalance_every)
        days, width = labels.shape
        self.top = config.mode == "top_k"
        self.wide = width > _TRITON_MASK_MAX_WIDTH
        groups = 2 if self.wide and not self.top else 1
        self.state = labels.new_zeros((size, groups, width))
        self.gross = labels.new_empty((size, days))
        self.turnover = torch.empty_like(self.gross)
        self.parameters = _rank_parameters(config, width)

    def apply(self, first, counts, ranks):
        if counts.shape[1] == 0:
            return
        day = first + (-first % self.period)
        if self.wide and self.period > 1 and self.config.return_mode == "daily":
            width = self.labels.shape[1]
            dims = width, len(self.labels), self.period, day, counts.shape[1]
            days = min(len(self.labels) - day, self.period * counts.shape[1])
            # Reuse the allocator's just-released rank scratch. Allocation
            # failure is safe to handle here, before any state has changed.
            try:
                weights = self.labels.new_empty(ranks.shape)
            except torch.OutOfMemoryError:
                weights = None
            if weights is not None:
                opts = {"BLOCK": _wide_masked_block(), "num_warps": 8, "enable_fp_fusion": False}
                bt._wide_weights[(1, len(counts))](
                    ranks, counts, self.mask, self.state, weights, self.turnover,
                    *dims, *self.parameters, *self.mask.stride(), COMBINED=not self.top, **opts,
                )
                bt._wide_daily_returns[(days, len(counts))](
                    weights, self.labels, self.gross, self.turnover, *dims, *self.labels.stride(), **opts,
                )
                return
        if self.wide:
            _wide_masked_tile(ranks, counts, self.labels, self.mask, self.state, self.gross, self.turnover,
                              day, self.period, self.config, self.parameters)
        else:
            bt._masked_portfolio[(1, len(counts))](
                ranks, counts, self.labels, self.mask, self.state, self.gross, self.turnover,
                self.labels.shape[1], len(self.labels), self.period, day, counts.shape[1], 1,
                *self.parameters, 0, *self.labels.stride(), *self.mask.stride(), COMBINED=not self.top,
                num_warps=8, enable_fp_fusion=False,
            )

    def finish(self):
        return self.gross.add_(self.turnover, alpha=-float(self.config.fee_rate)), self.turnover


class WindowScores:
    def __init__(self, fwd, mask, start, portfolio, fixed_ranks=None, *, window=None, count=0, stats=None):
        self.fixed = fixed_ranks
        if self.fixed is None and count > 1:
            self.fixed = FixedRanks()
        self.source = fwd
        self.fwd = fwd.double()
        self.labels = self.fwd[start:]
        self.mask = mask if mask is not None else torch.ones_like(fwd, dtype=torch.bool)
        self.start, self.portfolio = start, portfolio
        self.capacity = _capacity(fwd, portfolio, True)
        self.first = True
        self.order = self.version = self.cache = None
        self.period_plan = None
        self.window, self.stats = window, stats
        if window is not None:
            if self.capacity and window.orders is None:
                room = rt._device_room(fwd.device, rt._grid_memory(fwd.device))
                if orders.fits(count, *self.labels.shape, room):
                    try:
                        window.orders = _Orders(self.labels, count)
                    except (torch.OutOfMemoryError, MemoryError):
                        window.orders = False
            if window.orders:
                self.capacity = _capacity(fwd, portfolio, True)
                if self.capacity:
                    self.cache = window.orders
                    self.stats["factorBytes"] = orders.order_bytes(count, *self.labels.shape)
                else:
                    window.orders = False

    def bundles(self, groups):
        # Never fetch the next claim until this claim's results have been emitted.
        limit = max(1, self.capacity)
        if self.cache is not None:
            hits, misses = [], []
            for group in groups:
                (hits if all(i in self.cache.present for i in group[1]) else misses).append(group)
            for i in range(0, len(hits), limit):
                yield hits[i:i + limit]
            groups = misses
        pending = []
        for group in groups:
            size = len(group[1])
            if pending and (size != len(pending[0][1]) or (len(pending) + 1) * size > limit):
                yield pending
                pending = []
            pending.append(group)
            if self.first or size >= limit:
                self.first = False
                yield pending
                pending = []
        if pending:
            yield pending

    def has_orders(self, tasks):
        return self.cache is not None and all(i in self.cache.present for _, ids, _ in tasks for i in ids)

    def _factors(self, tasks, metrics):
        plans = []
        for expr, ids, vectors in tasks:
            params = vectors or {"combination": ids}
            if self.period_plan is not None:
                plan = self.period_plan.local(expr, self.fixed if self.capacity else None, vectors=vectors)
            elif self.capacity:
                plan = rt._grid_search(expr, params, self.fwd, metrics=metrics, defer_scores=True,
                                       fixed_ranks=self.fixed)
                if plan is None:
                    raise MemoryError("Factor batch does not fit")
            else:
                plan = FactorTiles.prepare(expr, params)
            plans.append(plan)
        return plans

    def _metrics(self, scores, first, stop, mask, top):
        labels = self.labels[first:stop]
        ic = scores.new_empty(scores.shape[:2])
        ric = torch.empty_like(ic)
        rt._daily_pearson(scores, labels, ic)
        order = self.order
        if isinstance(order, WideRanks):
            targets = order.paired(scores, labels, mask, first, top, ric)
            return ic, ric, targets
        if order is not None:
            order = rt.grid_eval._ReturnOrder(order.values[first:stop], order.indices[first:stop], order.ranks[first:stop])
        rt._daily_spearman(scores, labels, ric, return_order=order)
        return ic, ric, None

    def _score(self, tasks, metrics, hot):
        ids = [i for _, group, _ in tasks for i in group]
        size, days = len(ids), len(self.labels)
        mask = self.mask[self.start:]
        account = _Portfolio(self.labels, mask, self.portfolio, size)
        ic = self.labels.new_empty((size, days))
        ric = torch.empty_like(ic)
        if not hot:
            plans = self._factors(tasks, metrics)
            version = None if self.source.is_inference() else self.source._version
            if self.capacity and (version is None or version != self.version):
                if 4096 < self.labels.shape[1] <= 8192:
                    self.order = WideRanks(self.labels)
                else:
                    self.order = rt._prepare_return_order(self.labels)
                self.version = version

        for left, right in day_blocks(len(self.fwd), self.start):
            first, stop = left - self.start, right - self.start
            if not hot:
                parts = [plan.block(left, right) for plan in plans]
                if first < 0:
                    del parts
                    continue
                scores = torch.cat(parts) if len(parts) > 1 else parts[0]
                del parts
                x, y, ordered = self._metrics(scores, first, stop, mask[first:stop], account.top)
                if self.cache is not None:
                    self.cache.store(ids, scores, mask[first:stop], x, y, account.top, first, ordered=ordered)
                else:
                    begin = -first % account.period
                    if begin < stop - first:
                        if ordered is None:
                            target = scores[:, begin::account.period]
                            eligible = mask[first + begin:stop:account.period]
                            _, counts, ranks = _rank_tile(target, eligible, descending=account.top)
                            del _, target
                        else:
                            counts, ranks = (v[:, begin::account.period].contiguous() for v in ordered)
                        account.apply(first, counts, ranks)
                        del counts, ranks
                del scores, ordered
            elif first < 0:
                continue
            if self.cache is not None:
                x, y, targets = self.cache.load(ids, account.period, first, stop)
                account.apply(first, *targets)
                del targets
            ic[:, first:stop], ric[:, first:stop] = x, y
        if self.cache is not None:
            self.stats["factorHits" if hot else "factorStores"] += size
        return ic, ric, *account.finish()

    def _discard_cache(self):
        if self.fixed is not None:
            self.fixed.clear()
        self.capacity = 0
        self.order = self.version = None
        if self.cache is not None:
            self.window.orders = False
            self.stats.pop("factorBytes", None)
            self.cache = None

    def _pieces(self, tasks, metrics, hot):
        size = sum(len(ids) for _, ids, _ in tasks)
        limit = self.capacity or PARAM_BATCH
        if size <= limit:
            try:
                return [self._score(tasks, metrics, hot)]
            except (torch.OutOfMemoryError, MemoryError):
                # Leave the exception scope before allocating a fresh portfolio.
                if not self.capacity and size == 1:
                    raise
                self._discard_cache()
                if hot:
                    return None
                limit = max(1, size // 2)
        pieces = []
        for expr, ids, vectors in tasks:
            for first in range(0, len(ids), limit):
                part = slice(first, first + limit)
                subset = (expr, ids[part], {k: v[part] for k, v in vectors.items()})
                result = self._pieces([subset], metrics, hot)
                if result is None:
                    return None
                pieces.extend(result)
        return pieces

    @torch.no_grad()
    def run(self, tasks, metrics):
        if self.source is not self.fwd and (self.source.is_inference() or self.source._version != self.version):
            self.fwd.copy_(self.source)
        pieces = self._pieces(tasks, metrics, self.has_orders(tasks))
        if pieces is None:  # An evicted cache needs the original expressions rebuilt.
            return None
        ic, ric, daily, traded = (torch.cat(data) if len(data) > 1 else data[0] for data in zip(*pieces, strict=True))
        size = len(daily)

        def padded(data, value):
            if not self.start:
                return data
            full = data.new_full((size, len(self.fwd)), value)
            full[:, self.start:].copy_(data)
            return full

        aligned = {"all": (self.start, len(self.fwd))}
        ic, ric = padded(ic, torch.nan), padded(ric, torch.nan)
        # CUDA uses per-portfolio scans and a fixed per-row moment tree.
        # Summarize the full batch in one launch even for short parameter vectors.
        width = None if self.fwd.is_cuda else len(tasks[0][1])
        report = rt._portfolio_result(
            padded(daily, 0.), padded(traded, 0.), self.portfolio.annual_periods, aligned,
            reduction_rows=width,
        )
        return rt.GridSearchResult(
            ic, ric, rt._summarize(ic, aligned, reduction_rows=width),
            rt._summarize(ric, aligned, reduction_rows=width),
            self.start, min(PARAM_BATCH, size), report, (), (), tuple(aligned), metrics,
        )
