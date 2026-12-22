"""Lower Studio FP64 date blocks into a native CUDA worker launch sequence."""

from dataclasses import replace
from os import getenv
from types import SimpleNamespace

import numpy as np
import torch
import triton
import triton.language as tl

from . import _backtest_triton as bt
from . import _window_prefix
from . import eval as evaluation
from ._grid_tiles import DAY_BLOCK, FactorTiles, day_blocks, history_rows
from ._order_cache import load_orders, save_orders
from ._remote_kernels import _paired_returns, _rank, _return_order, _targets
from ._remote_plan import _batch, _fixed_window, _fused, _rank_width, _Rows, _standalone
from ._remote_program import Program, ResidentPrograms, ReturnOrder
from ._runtime_period import RuntimePeriod, period_bound
from ._shared_rank import shared_rank
from .backtest import (
    _TRITON_MASK_MAX_WIDTH,
    PortfolioConfig,
    _rank_parameters,
    _wide_masked_block,
)
from .codegen import _tile_states
from .epilogue import IDENTITY_EPILOGUE
from .ir import OpCategory
from .partition import (
    CompileConfig,
    FusedStage,
    RollingMeanStdStage,
    RollingWindowStage,
    StandaloneStage,
)
from .runtime import _parameter_vectors


def _at(buf, index):
    return replace(buf, offset=buf.offset + index * buf.dtype.itemsize)


@triton.jit
def _copy(src, dst, size: tl.int64, src_stride: tl.int64, dst_stride: tl.int64, BLOCK: tl.constexpr):
    batch = tl.program_id(1).to(tl.int64)
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(src + batch * src_stride + i, i < size, 0.)
    tl.store(dst + batch * dst_stride + i, value, i < size)


def _copy_batch(program, src, dst, size, src_stride, dst_stride, batches=_batch):
    program.add(_copy, (triton.cdiv(size, 256), batches), src, dst, size, src_stride, dst_stride, BLOCK=256)


class _Factors:
    """Unroll time, reusing the same allocations at every launch boundary."""

    def __init__(self, program, plan, prepared, split, config, bindings, optimize, day_block):
        (self.t, self.n), self.device, _, _ = prepared
        self.program, self.config, self.bindings = program, config, bindings
        self.root = plan.root_gids[0]
        self.batched = plan.batched_gids
        self.limit = min(day_block, self.t)
        self.buffers = {}
        stages, panels = split
        self.panels = {gid: program.panel(value) for gid, value in panels.items()}
        self.stages = []
        # Only immutable, parameter-independent features may be reused
        # across grids. Never put the final score in this cache.
        needed, cached = set(), set()
        for stage in reversed(stages):
            period_args = getattr(stage, "attrs", {}).values()
            if any(isinstance(arg, RuntimePeriod) for arg in period_args):
                # A scalar slot can change at every launch. Keep the panel
                # shape fixed by scanning the full axis before date tiling.
                needed.update(stage.output_gids)
            if isinstance(stage, RollingWindowStage):
                # Even without reuse, decay needs the uninterrupted time axis.
                needed.update(stage.output_gids)
                if optimize:
                    cached.update(stage.output_gids)
            if optimize and self.root not in stage.output_gids and self.batched.isdisjoint(stage.output_gids):
                op = getattr(stage, "op", None)
                # A tiled delay of an intermediate would allocate a new history
                # layout at each lag. Keep the fixed producer and shift on the
                # whole time axis so the worker can reuse a single layout.
                if (op == "shift" and not plan.param_slots and
                        (stage.input_gids[0] not in self.panels or period_bound(stage.attrs["periods"]) > day_block)):
                    needed.update(stage.output_gids)
                # A mean feeding an already cached rank needs no second slot.
                if op == "cs_rank" or (op in ("rolling_mean", "rolling_std") and needed.isdisjoint(stage.output_gids)):
                    cached.update(stage.output_gids)
                if plan.param_slots or not cached.isdisjoint(stage.output_gids):
                    needed.update(stage.output_gids)
            if not needed.isdisjoint(stage.output_gids):
                needed.update(stage.input_gids)
        remaining = _window_prefix.MAX_BYTES if optimize and not plan.param_slots else 0
        for stage in stages:
            if needed.isdisjoint(stage.output_gids):
                self.stages.append(stage)
                continue
            inputs = [self.panels[g] for g in stage.input_gids]
            outputs = [program.array(self.t * self.n, np.float64, fixed=True) for _ in stage.output_gids]
            before = len(program._launches)
            spec = _window_prefix.describe(stage) if remaining else None
            scratch = ()
            if spec is not None and self.t * self.n * spec.planes * 8 <= remaining:
                state = program.array(self.t * self.n * spec.planes, np.float64, fixed=True)
                remaining -= state.size
                scratch = (state,)
                args = spec.args(self.panels, outputs[0], state, self.t, self.n)
                grid = (self.t * triton.cdiv(self.n, self.config.block_n), 1)
                program.add(_window_prefix.extend, grid, *args, 0, KIND=spec.kind, BLOCK=self.config.block_n)
            else:
                self._launch(stage, inputs, outputs, self.t)
            rank = getattr(stage, "op", None) == "cs_rank"
            program.mark_fixed(before, inputs, outputs, rank=rank, scratch=scratch)
            if scratch and before in program._stages:
                program._prefixes[before] = spec.window, len(args)
            if not cached.isdisjoint(stage.output_gids) and before in program._stages:
                program.cache_inputs.update((b.id, b) for b in outputs)
            self.panels.update(zip(stage.output_gids, outputs, strict=True))

    def _launch(self, stage, inputs, outputs, length, carry=()):
        shape = length, self.n
        if isinstance(stage, RollingWindowStage):
            _fixed_window(self.program, stage, inputs, outputs, shape, self.config.block_n)
        elif isinstance(stage, FusedStage):
            _fused(self.program, stage, inputs, outputs, self.bindings, self.config, shape, self.device, carry=carry)
        else:
            _standalone(self.program, stage, inputs, outputs, shape, self.config)

    def _buffer(self, key, rows, batched):
        if key not in self.buffers:
            self.buffers[key] = self.program.array(rows * self.n, np.float64, fixed=not batched)
        return self.buffers[key]

    def _history(self, stage, gid, value, first, length, keep, prefix):
        n = self.n
        if gid in self.panels:
            return _at(self.panels[gid], (first - prefix) * n)
        key = id(stage), gid
        batched = gid in self.batched
        batches = _batch if batched else 1
        tail = self._buffer(("tail", key), keep, batched)
        total = (prefix + length) * n
        if prefix:
            src = self._buffer(("input", key), keep + self.limit, batched)
            _copy_batch(self.program, tail, src, prefix * n, keep * n, total, batches)
            _copy_batch(self.program, value, _at(src, prefix * n), length * n, length * n, total, batches)
        else:
            src = value
        retained = min(keep * n, total)
        _copy_batch(self.program, _at(src, total - retained), tail, retained, total, keep * n, batches)
        return src

    def block(self, first, stop, *, merge=False):
        n, length = self.n, stop - first
        env = {gid: _at(buf, first * n) for gid, buf in self.panels.items()}
        for stage in self.stages:
            keep = min(history_rows(stage), self.t)
            prefix = min(first, keep)
            inputs = [env[g] for g in stage.input_gids]
            if keep:
                inputs = [self._history(stage, g, env[g], first, length, keep, prefix) for g in stage.input_gids]
            outputs = []
            for gid in stage.output_gids:
                if merge and gid == self.root:
                    # Other groups may overwrite every scratch buffer before
                    # the shared final score launch. Protect the last tile.
                    output = self.program.array(length * n, np.float64)
                    self.program.score_factor = output
                else:
                    output = self._buffer(("out", gid), self.limit, gid in self.batched)
                outputs.append(output)
            carry = ()
            if isinstance(stage, FusedStage) and stage.lowered.is_stateful:
                graph = stage.lowered
                state = self._buffer(("state", id(stage)), len(_tile_states(graph)), graph.is_batched)
                carry = state, int(first != 0)
            if not prefix:
                self._launch(stage, inputs, outputs, length, carry)
            elif isinstance(stage, RollingMeanStdStage) or stage.op in ("rolling_mean", "rolling_std"):
                _standalone(self.program, stage, inputs, outputs, (prefix + length, n), self.config,
                            output_rows=length)
            elif stage.op == "shift" and prefix == stage.attrs["periods"]:
                _copy_batch(self.program, inputs[0], outputs[0], length * n, (prefix + length) * n, length * n,
                            _batch if stage.is_batched else 1)
            else:
                joined = [self._buffer(("extended", g), self.limit + keep, g in self.batched)
                          for g in stage.output_gids]
                self._launch(stage, inputs, joined, prefix + length)
                for gid, src, dst in zip(stage.output_gids, joined, outputs, strict=True):
                    _copy_batch(self.program, _at(src, prefix * n), dst, length * n, (prefix + length) * n,
                                length * n, _batch if gid in self.batched else 1)
            env.update(zip(stage.output_gids, outputs, strict=True))
        return env[self.root]


class _ControllerFactors:
    """Stream fallback factor outputs straight into a single worker buffer."""

    def __init__(self, program, plan, config, prepared, vectors, origin):
        self.plan, self.config, self.prepared = plan, config, prepared
        self.vectors, self.origin, self.next_row = vectors, origin, 0
        self.root = plan.root_gids[0]
        self.batched = {self.root}
        self.t, n = prepared[0]
        self.buffer = program.array(min(DAY_BLOCK, self.t) * n, np.float64)
        self.launches, self.blocks = program._launches, {}
        program.before_launch = self.upload

    def block(self, first, stop, *, merge=False):
        if first >= self.origin:
            self.blocks[len(self.launches)] = first, stop
        return self.buffer

    def upload(self, target, launch, count):
        if launch not in self.blocks:
            return
        first, stop = self.blocks[launch]
        if first == self.origin:
            # Start with the same vector width as the worker, including any
            # last partial batch forced by its available memory.
            sl = slice(self.next_row, self.next_row + count)
            vectors = {k: v[sl] for k, v in self.vectors.items()}
            size, params, _ = _parameter_vectors(self.plan, vectors, self.prepared[1], self.config)
            if size != count:
                raise ValueError("Controller and worker batch sizes differ")
            self.next_row += count
            self.tiles = FactorTiles(self.plan, self.config, self.prepared, params, count)
            for begin, end in day_blocks(self.origin, 0):
                self.tiles.block(begin, end)
        tile = self.tiles.block(first, stop)
        target.upload_tile(Program._batch(self.buffer, count), tile)


class _Scores:
    """Only the small result series and the portfolio state span all score blocks."""

    def __init__(self, program, data, start, config, optimize, slots, day_block=DAY_BLOCK):
        self.p, self.config = program, config
        t, n = data.fwd_ret.shape
        days = t - start
        self.days, self.n = days, n
        self.period = min(days, config.rebalance_every)
        self.combined = config.mode == "long_short"
        self.groups = 2 if self.combined and n > _TRITON_MASK_MAX_WIDTH else 1
        self.rank_block, self.warps = _rank_width(n)
        self.day_block = day_block
        length = min(days, day_block)
        self.returns = _at(program.panel(data.fwd_ret), start * n)
        self.mask = _at(program.panel(data.tradable_mask), start * n)
        self.results = {name: program.array(days, np.float64) for name in ("ic", "rank_ic", "gross", "turnover")}
        self.weights = program.array(self.groups * n, np.float64, clear=True)
        self.x = program.array(length * n, np.float64)
        self.y = program.array(length * n, np.float64)
        self.ranks = program.array(length * n, np.int32)
        self.counts = program.array(length, np.int32)
        self.pair_rank = shared_rank(program.worker.sm, n, "pair_rank64")
        self.targets = (shared_rank(program.worker.sm, n, "portfolio_order64")
                        if self.mask.dtype in (np.bool_, np.uint8) else None)
        self.pair_portfolio = (shared_rank(program.worker.sm, n, "pair_portfolio_order64")
                               if self.combined and not slots and self.pair_rank and self.targets else None)
        self.order = None
        if optimize:
            order = program.array(days * n, np.int32, fixed=True)
            bounds = program.array(days * n, np.int32, fixed=True)
            before = len(program._launches)
            if kernel := shared_rank(program.worker.sm, n, "return_order64"):
                program.add_shared(kernel, (days, 1), self.returns, order, bounds, n)
            else:
                program.add(_return_order, (days, 1), self.returns, order, bounds, n,
                            BLOCK=self.rank_block, warps=self.warps)
            program.mark_fixed(before, [self.returns], [order, bounds])
            program.return_order = ReturnOrder(before, order.size + bounds.size, 0)
            self.order = order, bounds
            program.score_paths = (*self.results.values(), self.weights)
        self.cache = None
        if slots:
            program.order_keys = program.array(1, np.int32)
            saved = program.array(slots * days * n, np.uint16, fixed=True)
            stats = program.array(slots * days * 3, np.float64, fixed=True)
            self.ic = program.array(length, np.float64)
            self.ric = program.array(length, np.float64)
            self.cache = (program.order_keys, saved, stats, self.ranks, self.counts, self.ic, self.ric, days, n)

    def _settle(self, first, rows):
        if not rows:
            return
        n = self.n
        day = first + (-first % self.period)
        args = (self.ranks, self.counts, self.returns, self.mask, self.weights, self.results["gross"],
                self.results["turnover"], n, self.days, self.period, day, rows, 1)
        params = (*_rank_parameters(self.config, n), int(self.config.return_mode == "rebalance"), n, 1, n, 1)
        if n <= _TRITON_MASK_MAX_WIDTH:
            self.p.add(bt._masked_portfolio, (1, _batch), *args, *params, COMBINED=self.combined, warps=8)
        else:
            # The historical worker uses 512 columns. Matching the controller
            # is opt-in because changing a sum tree can change the last bit.
            block = _wide_masked_block() if getenv("SDV_STUDIO_MATCH_LOCAL_REDUCTION") == "1" else 512
            if self.period > 1 and self.config.return_mode == "daily":
                # Paired Rank IC has consumed x. Reuse it for one vector of
                # net weights per rebalance, with no extra worker allocation.
                dims = n, self.days, self.period, day, rows
                days = min(self.days - day, self.period * rows)
                self.p.add(bt._wide_weights, (1, _batch), self.ranks, self.counts, self.mask,
                           self.weights, self.x, self.results["turnover"], *dims, *_rank_parameters(self.config, n),
                           n, 1, COMBINED=self.combined, BLOCK=block, warps=8)
                self.p.add(bt._wide_daily_returns, (days, _batch), self.x, self.returns,
                           self.results["gross"], self.results["turnover"], *dims, n, 1, BLOCK=block, warps=8)
            else:
                self.p.add(bt._wide_masked_portfolio, (1, _batch), *args, self.groups, *params,
                           COMBINED=self.combined, BLOCK=block, warps=8)

    def _rank_pair(self, factor, labels, out, length, *, reverse):
        grid = length, _batch
        if self.pair_rank:
            self.p.add_shared(self.pair_rank, grid, factor, labels, out, length, self.n, int(reverse))
        else:
            x, y = (labels, factor) if reverse else (factor, labels)
            self.p.add(_rank, grid, x, y, out, length, self.n, *IDENTITY_EPILOGUE, RETURNS=reverse,
                       BLOCK=self.rank_block, AVERAGE=True, PAIR=True, warps=self.warps)

    def block(self, factor, first, length):
        p, n = self.p, self.n
        labels = _at(self.returns, first * n)
        ic, ric, stride = _at(self.results["ic"], first), _at(self.results["rank_ic"], first), self.days
        if self.cache:
            ic, ric, stride = self.ic, self.ric, length
        pearson, options = evaluation._pearson_plan(n)
        grid = length, _batch
        p.add(pearson, grid, factor, labels, ic, stride, n, length * n, 0, warps=8, **options)
        period = 1 if self.cache else self.period
        begin = -first % period
        rows = len(range(begin, length, period))
        mask = _at(self.mask, first * n)
        paired = rows and self.pair_portfolio
        if paired:
            p.add_shared(paired, grid, factor, labels, mask, self.x, self.ranks, self.counts,
                         length, n, begin, period, rows)
        else:
            self._rank_pair(factor, labels, self.x, length, reverse=False)
        if self.order is not None:
            order, bounds = self.order
            p.add(_paired_returns, grid, self.x, _at(order, first * n), _at(bounds, first * n),
                  self.y, n, length * n, BLOCK=self.rank_block, warps=self.warps)
        else:
            self._rank_pair(factor, labels, self.y, length, reverse=True)
        p.add(pearson, grid, self.x, self.y, ric, stride, n, length * n, length * n, warps=8, **options)
        if rows and not paired:
            if self.targets:
                p.add_shared(self.targets, (rows, _batch), factor, mask,
                             self.ranks, self.counts, length, n, begin, period, rows, int(not self.combined))
            else:
                p.add(_targets, (_Rows(rows), 1), factor, mask, self.ranks, self.ranks,
                      self.counts, length, n, begin, period, rows, BLOCK=self.rank_block,
                      MASKED=True, TOP=not self.combined, warps=self.warps)
        if self.cache:
            p.add(save_orders, grid, *self.cache, first, BLOCK=512)
        else:
            self._settle(first, rows)

    def replay(self):
        if not self.cache:
            return
        p = self.p
        before = len(p._launches)
        for first, end in day_blocks(self.days, 0, block=self.day_block):
            length = end - first
            rows = len(range(-first % self.period, length, self.period))
            p.add(load_orders, (length, _batch), *self.cache, self.period, rows, first, BLOCK=512)
            for src, name in ((self.ic, "ic"), (self.ric, "rank_ic")):
                _copy_batch(p, src, _at(self.results[name], first), length, length, self.days)
            self._settle(first, rows)
        p.replay_count = len(p._launches) - before


def precompile_tiles(sm, widths):
    """Populate the controller cache without connecting, binding panels or launching CUDA."""
    # Use the same lowering and compiler flags as build_tiled_program. Only
    # shapes and dtypes are needed. Window and lag are runtime operands.
    worker = ResidentPrograms(SimpleNamespace(sm=sm), {})
    program = Program(worker)
    config = CompileConfig()
    stages = (
        StandaloneStage("cs_rank", OpCategory.CROSS_SECTIONAL, (0,), 1, {}),
        StandaloneStage("shift", OpCategory.STANDALONE_TS, (0,), 1, {"periods": 1}),
        StandaloneStage("rolling_mean", OpCategory.STANDALONE_TS, (0,), 1, {"window": 2}),
    )
    for n in widths:
        if not 4096 < n <= 8192:
            raise ValueError("Invalid precompile width")
        shape = DAY_BLOCK, n
        data = SimpleNamespace(
            fwd_ret=torch.empty((), dtype=torch.float64, device="cpu").expand(shape),
            tradable_mask=torch.empty((), dtype=torch.bool, device="cpu").expand(shape),
        )
        src = program.panel(data.fwd_ret)
        factor = program.array(DAY_BLOCK * n, np.float64)
        _copy_batch(program, src, factor, DAY_BLOCK * n, 0, DAY_BLOCK * n)
        for stage in stages:
            _standalone(program, stage, [src], [factor], shape, config)
        for mode in ("long_short", "top_k"):
            scores = _Scores(program, data, 0, PortfolioConfig(mode=mode), optimize=True, slots=0)
            scores.block(factor, 0, DAY_BLOCK)
    return len(worker.pending)


def _signals(program, factors, data, start, bindings):
    from .signals import _BLOCK, _STATS, STATE_ROWS, _execute_signals, _signal_totals

    t, n = data.close.shape
    tiles = triton.cdiv(n, _BLOCK)
    size = 2 * (t - start) + _STATS
    partials = program.array(size * tiles, np.float64)
    totals = program.array(size, np.float64)
    rules = bindings["rules"] = program.array(4, np.float64)
    state = program.array(STATE_ROWS * n, np.float64)
    close, terminal, mask = map(program.panel, (data.close, data.terminal, data.tradable_mask))
    origin = start - data.lag
    for first, stop in day_blocks(t - data.lag, origin):
        action = factors.block(first, stop)
        if first >= origin:
            stride = (stop - first) * n if factors.root in factors.batched else 0
            program.add(_execute_signals, (tiles, _batch), action, close, terminal, mask, rules, partials, mask,
                        t, n, start, data.lag, tiles, stride, state, first - origin, stop - origin,
                        BLOCK=_BLOCK, CAPTURE=False, TILED=True)
    program.add(_signal_totals, (_Rows(size), 1), partials, totals, tiles,
                WIDTH=triton.next_power_of_2(tiles), warps=1)
    return {"totals": totals}


def build_tiled_program(worker, plan, prepared, split, config, data, start, portfolio, *,
                        optimize_scores=False, order_slots=0, controller=None, day_block=DAY_BLOCK):
    if day_block != DAY_BLOCK and (portfolio is None or controller is not None or not optimize_scores):
        raise ValueError("Extended date blocks require a native score pipeline")
    program = Program(worker)
    if (config.compute_dtype != "float64" or any(x.dtype != torch.float64 for x in split[1].values())
            or any(x.dtype != torch.float64 for x in (
                (data.close, data.terminal) if portfolio is None else (data.fwd_ret,)))):
        raise TypeError("Studio native panels must be FP64")
    if controller is None:
        bindings = {slot: program.array(1, np.int64 if slot.is_period else np.float64) for slot in plan.param_slots}
        factors = _Factors(program, plan, prepared, split, config, bindings,
                           optimize_scores and not order_slots, day_block)
    else:
        if optimize_scores or order_slots:
            raise ValueError("Streaming factors cannot use a fixed-factor cache")
        bindings = {}
        origin = start - data.lag if portfolio is None else start
        factors = _ControllerFactors(program, plan, config, prepared, controller, origin)
    if portfolio is None:
        results = _signals(program, factors, data, start, bindings)
    else:
        scores = _Scores(program, data, start, portfolio, optimize_scores, order_slots, day_block)
        for first, stop in day_blocks(factors.t, start, block=day_block):
            factor = factors.block(first, stop, merge=optimize_scores and stop == factors.t)
            if first >= start:
                before = len(program._launches)
                scores.block(factor, first - start, stop - first)
        scores.replay()
        if program.score_factor is not None:
            program.score_count = len(program._launches) - before
        results = scores.results
    return program, bindings, results
