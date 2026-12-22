"""Lower a parameterized Sandevistan plan to a native CUDA worker program."""

from dataclasses import dataclass, replace
from os import getenv
from typing import NamedTuple

import numpy as np
import torch
import triton

from . import _backtest_triton as bt
from . import cross_triton as cross
from . import eval as evaluation
from . import ops_triton, rolling_triton
from ._factor_metrics import _ordered_spearman_radix
from ._launch import launch_warps, online_width
from ._remote_kernels import (
    _ic_summary,
    _paired_returns,
    _rank,
    _rank_epilogue,
    _rank_radix,
    _return_order,
    _return_order_radix,
    _shift,
    _targets,
    _targets_radix,
)
from ._remote_program import BATCH, Program, ReturnOrder
from ._runtime_period import period_bound
from ._shared_rank import factor_options, shared_rank
from .backtest import _TRITON_MASK_MAX_WIDTH, _rank_parameters
from .codegen import _get_kernel
from .epilogue import IDENTITY_EPILOGUE
from .partition import FusedStage, ParamSlot, RollingMeanStdStage, RollingWindowStage
from .runtime import _execute_stage


class UnsupportedRemoteStage(ValueError):
    """A factor stage has no native implementation on the remote worker."""


def _batch(count):
    return count


@dataclass(frozen=True)
class _Rows:
    days: int

    def __call__(self, count):
        return count * self.days


def _rank_width(n):
    if n > 8192:
        raise ValueError("RemoteGPU requires at most 8192 assets for rank and portfolio operations")
    block = max(128, triton.next_power_of_2(n))
    return block, min(16, max(4, block // 256))


class _RankWorkspace(NamedTuple):
    slots: int
    buffers: tuple

    @property
    def sort_buffers(self):
        return self.buffers[:2]


def _rank_workspace(program, days, n):
    """One scratch slot per persistent CTA, independent of the grid size."""
    sms = getattr(program.worker, "sms", 0)
    if (not cross._HAS_GLUON_RANK or not sms or program.worker.sm < 75 or not 4096 < n <= 8192
            or days < 64 or getenv("SANDEVISTAN_RANK_ALGO") == "bitonic"):
        return None
    block, _ = _rank_width(n)
    slots = min(sms * 2, cross._RANK_RADIX_WORKSPACE_LIMIT // (16 * block))
    buffers = tuple(program.array(slots * 2 * block, dtype, fixed=True)
                    for dtype in (np.uint32, np.uint16, np.uint16))
    return _RankWorkspace(slots, buffers)


def split_plan(plan, prepared, config, metrics, portfolio, *, single=False, native_inputs=False,
               storage_dtype=torch.float32, fixed_windows=False, allow_window_root=False):
    """Compute parameter-independent stages once. Send only required operands."""
    (t, n), device, inputs, _ = prepared
    if "rank_ic" in metrics or portfolio is not None:
        _rank_width(n)
    static = dict(inputs)
    dynamic = []
    needed = set()
    for stage, dependencies in zip(plan.stages, plan.stage_params, strict=True):
        if not dependencies and not native_inputs:
            outputs = _execute_stage(stage, static, (t, n), device, config,
                                     storage_dtype=storage_dtype)
            static.update(zip(stage.output_gids, outputs, strict=True))
            continue
        fixed = fixed_windows and single and native_inputs and not plan.param_slots
        if fixed and isinstance(stage, RollingWindowStage):
            if (stage.is_batched or period_bound(stage.window) > t or not all(isinstance(v, int) for v in stage.operands)
                    or (not allow_window_root and plan.root_gids[0] in stage.output_gids)):
                raise UnsupportedRemoteStage("Native FP64 windows require fixed panel operands before the root")
        elif fixed and getattr(stage, "op", None) == "cs_scale":
            if stage.is_batched or isinstance(stage.attrs["a"], ParamSlot):
                raise UnsupportedRemoteStage("Native FP64 scale requires a fixed coefficient")
        elif not isinstance(stage, (FusedStage, RollingMeanStdStage)):
            op = getattr(stage, "op", type(stage).__name__)
            if op not in ("shift", "rolling_mean", "rolling_std", "cs_rank", "cs_demean", "cs_zscore"):
                raise UnsupportedRemoteStage(f"RemoteGPU does not support parameter-dependent {op}")
            if op == "cs_rank":
                _rank_width(n)
        if getattr(stage, "scalar_input", None) is not None:
            raise UnsupportedRemoteStage("RemoteGPU requires panel inputs for standalone stages")
        if period_bound(getattr(stage, "attrs", {}).get("lag", 0)) > t:
            raise UnsupportedRemoteStage("RemoteGPU rolling lag exceeds the panel length")
        dynamic.append(stage)
        needed.update(gid for gid in stage.input_gids if gid in static)
    if native_inputs and (single or plan.root_gids[0] in plan.batched_gids):
        return dynamic, static
    if not dynamic or plan.root_gids[0] not in plan.batched_gids:
        if single and plan.root_gids[0] in static:
            # A single fixed expression still needs GPU IC and portfolio kernels.
            root = plan.root_gids[0]
            return [], {root: static[root]}
        raise ValueError("RemoteGPU requires a parameter-dependent expression")
    return dynamic, {gid: static[gid] for gid in sorted(needed)}


def _fused(program, stage, inputs, outputs, bindings, config, shape, device, online=False, carry=()):
    t, n = shape
    graph = stage.lowered
    fn = _get_kernel(graph, online_ic=online, carry=bool(carry)).kernel_fn
    bound = [bindings[value] if isinstance(value, ParamSlot) else value for value in graph.param_values]
    clocks = [program.panel(tf.bar_close_mask) for tf in graph.timeframes]
    if online:
        width = online_width(device, config.block_n, stage)
        blocks = triton.cdiv(n, width)
        grid_x = blocks if graph.is_stateful else blocks * t
        dims = (t, n, BATCH, 0, t, blocks)
        block = {"BLOCK_N": width}
    elif graph.is_stateful or graph.has_shifted_inputs:
        width = config.block_n
        blocks = triton.cdiv(n, width)
        grid_x = blocks if graph.is_stateful else blocks * t
        dims = (t, n, BATCH) if graph.is_stateful else (t, n, blocks, BATCH)
        block = {"BLOCK_N": width}
    else:
        width = config.pointwise_block
        grid_x, dims, block = triton.cdiv(t * n, width), (t * n, BATCH), {"BLOCK_SIZE": width}
    if not graph.is_batched and not online:
        dims = dims[:-1]
    program.add(fn, (grid_x, _batch if graph.is_batched or online else 1), *inputs, *outputs, *dims, *bound, *clocks, *carry,
                warps=launch_warps(device, width, stage, online=online, target_sm=program.worker.sm),
                fp_fusion=config.compute_dtype == "float32", **block)


def _fixed_window(program, stage, inputs, outputs, shape, block):
    """Mirror rolling_triton.execute on one contiguous, full FP64 panel."""
    t, n = shape
    blocks = triton.cdiv(n, block)
    grid = (blocks * t, 1)
    dims = t, n, stage.window
    strides = 0, n, 1
    epilogues = stage.epilogues or (IDENTITY_EPILOGUE,) * len(outputs)
    op = stage.operations[0]
    args = dict(zip(stage.input_gids, inputs, strict=True))
    x = args[stage.operands[0]]
    if op == "rolling_sum" or op in rolling_triton._STREAMING or op in rolling_triton._SCANNING:
        if op == "rolling_sum":
            kernel = rolling_triton._double_sum
        elif op in rolling_triton._STREAMING:
            kernel = rolling_triton._STREAMING[op]
            grid = (blocks, 1)
        else:
            kernel = rolling_triton._SCANNING[op]
        program.add(kernel, grid, x, outputs[0], *dims, *strides, *epilogues[0], BLOCK=block)
        return
    extrema = op in rolling_triton._EXTREMA_OPS
    names = rolling_triton._EXTREMA_OPS if extrema else rolling_triton._PAIR_WINDOW_OPS
    flags, pointers, scalars = rolling_triton._output_bindings(names, stage.operations, outputs, epilogues)
    if extrema:
        program.add(rolling_triton._rolling_extrema_kernel, grid, x, *pointers, *dims, *strides, *scalars,
                    BLOCK=block, OUTPUTS=flags)
    else:
        program.add(rolling_triton._rolling_pair_kernel, grid, x, args[stage.operands[1]], *pointers,
                    *dims, stage.ddof, *strides, *strides, *scalars, BLOCK=block, OUTPUTS=flags)


def _standalone(program, stage, inputs, outputs, shape, config, radix=None, *, output_rows=None,
                shared_only=False):
    t, n = shape
    attrs = stage.attrs
    epilogues = stage.epilogues or (IDENTITY_EPILOGUE,) * len(outputs)
    both = isinstance(stage, RollingMeanStdStage)
    batches = _batch if stage.is_batched else 1
    rows = _Rows(t) if stage.is_batched else t
    if both or stage.op in ("rolling_mean", "rolling_std"):
        width = config.block_n
        times = (output_rows or t) if outputs[-1].dtype == np.float64 else 1
        program.add(ops_triton._rolling_kernel, (times * triton.cdiv(n, width), batches),
                    inputs[0], outputs[-1], outputs[0], t, n, attrs["window"],
                    attrs.get("ddof", 0), attrs.get("lag", 0), *epilogues[-1], *epilogues[0],
                    BLOCK_N=width, STD=both or stage.op == "rolling_std", BOTH=both)
    elif stage.op == "cs_scale":
        program.add(cross._cs_scale_kernel, (t, 1), inputs[0], inputs[0], outputs[0], n, t,
                    attrs["a"], 0, *epilogues[0], BLOCK=1024, PARAMETER=False, warps=8)
    elif stage.op == "shift":
        program.add(_shift, (triton.cdiv(t * n, 256), batches),
                    inputs[0], outputs[0], t, n, attrs["periods"], BLOCK=256)
    elif stage.op == "cs_rank":
        block, warps = _rank_width(n)
        average = attrs.get("ties") == "average"
        options = factor_options(average, epilogues[0], fp64=inputs[0].dtype == np.float64)
        if shared_only:
            kernel = shared_rank(program.worker.sm, n, "factor_rank64", required=True)
            program.add_shared(kernel, (t, batches), inputs[0], outputs[0], t, n, *(options or (int(average), 0)))
            if options is None:
                program.add(_rank_epilogue, (triton.cdiv(t * n, 256), batches), outputs[0], t * n,
                            *epilogues[0], BLOCK=256)
            return ()
        kernel = None
        if options and inputs[0].dtype == outputs[0].dtype == np.float64:
            kernel = shared_rank(program.worker.sm, n, "factor_rank64")
        elif radix and options and inputs[0].dtype == outputs[0].dtype == np.float32:
            kernel = shared_rank(program.worker.sm, n, "factor_rank")
        if kernel:
            program.add_shared(kernel, (t, batches), inputs[0], outputs[0], t, n, *options)
        elif radix:
            program.add(_rank_radix, (radix.slots, 1), inputs[0], outputs[0], t, n, BATCH if stage.is_batched else 1,
                        *epilogues[0], *radix.sort_buffers, BLOCK=block, AVERAGE=average,
                        warps=8 if cross._NEW_RANK_LAYOUT else 16)
            return radix.sort_buffers
        else:
            program.add(_rank, (rows, 1), inputs[0], inputs[0], outputs[0], t, n, *epilogues[0],
                        BLOCK=block, AVERAGE=average, PAIR=False, RETURNS=False, warps=warps)
    else:
        for src, dst, epilogue in zip(inputs, outputs, epilogues, strict=True):
            program.add(ops_triton._cross_section_kernel, (rows, 1), src, dst, n, *epilogue,
                        BLOCK_N=1024, BATCHED=False, ZSCORE=stage.op == "cs_zscore",
                        DOUBLE=src.dtype == np.float64, warps=8)
    return ()


def _portfolio(program, factor, returns, mask, shape, start, config, radix=None, *, cache=None):
    t, n = shape
    days = t - start
    period = min(days, int(config.rebalance_every))
    # A later job may rebalance on any day. Rank every day on a miss,
    # then gather only the selected dates into the usual portfolio layout.
    stride = 1 if cache else period
    rows = triton.cdiv(days, stride)
    combined = config.mode == "long_short"
    block, warps = _rank_width(n)
    ranks = program.array(rows * n, np.int32)
    counts = program.array(rows, np.int32)
    indices = ranks if mask is not None else program.array(rows * n, np.int32)
    args = (factor, mask or returns, indices, ranks, counts, t, n, start, stride, rows)
    kernel = None
    if radix and factor.dtype == np.float32 and (mask is None or mask.dtype in (np.bool_, np.uint8)):
        kernel = shared_rank(program.worker.sm, n, "portfolio_order")
    if kernel:
        program.add_shared(kernel, (rows, _batch), *args, int(mask is not None), int(config.mode == "top_k"))
    elif radix:
        program.add(_targets_radix, (radix.slots, 1), *args, BATCH, *radix.sort_buffers, BLOCK=block,
                    MASKED=mask is not None, TOP=config.mode == "top_k", warps=16)
    else:
        program.add(_targets, (_Rows(rows), 1), *args, BLOCK=block, MASKED=mask is not None,
                    TOP=config.mode == "top_k", warps=warps)
    if cache:
        from ._order_cache import load_orders, save_orders

        slots, ic, ric = cache
        saved = program.array(slots * days * n, np.uint16, fixed=True)
        stats = program.array(slots * days * 3, np.float32, fixed=True)
        program.order_keys = program.array(1, np.int32)
        io = (program.order_keys, saved, stats, ranks, counts, ic, ric, days, n)
        program.add(save_orders, (days, _batch), *io, 0, BLOCK=512)
        replay_at = len(program._launches)
        rows = triton.cdiv(days, period)
        program.add(load_orders, (days, _batch), *io, period, rows, 0, BLOCK=512)
    gross, traded = program.array(days, np.float64), program.array(days, np.float64)
    labels = replace(returns, offset=start * n * returns.dtype.itemsize)
    params = (*_rank_parameters(config, n), int(config.return_mode == "rebalance"), n, 1)
    if mask is None:
        program.add(bt._steady_portfolio, (days, 1, _batch), indices, counts, ranks, labels, gross, traded,
                    n, days, period, 0, 0, rows, 1, *params, COMBINED=combined, BLOCK=256)
    else:
        groups = 2 if combined and n > _TRITON_MASK_MAX_WIDTH else 1
        state = program.array(groups * n, np.float64, clear=True)
        args = (ranks, counts, labels, replace(mask, offset=start * n * mask.dtype.itemsize),
                state, gross, traded, n, days, period, 0, rows, 1)
        if n <= _TRITON_MASK_MAX_WIDTH:
            program.add(bt._masked_portfolio, (1, _batch), *args, *params, n, 1, COMBINED=combined, warps=8)
        else:
            program.add(bt._wide_masked_portfolio, (1, _batch), *args, groups, *params, n, 1,
                        COMBINED=combined, BLOCK=512, warps=8)
    if cache:
        program.replay_count = len(program._launches) - replay_at
    return {"gross": gross, "turnover": traded}


def _signals(program, factor, batched, data, start, shape, bindings):
    """Keep position paths on the worker. Only daily totals and trade statistics travel back."""
    from .signals import _BLOCK, _STATS, _execute_signals, _signal_totals

    t, n = shape
    tiles = triton.cdiv(n, _BLOCK)
    size = 2 * (t - start) + _STATS
    partials = program.array(size * tiles, np.float64)
    totals = program.array(size, np.float64)
    rules = bindings["rules"] = program.array(4, np.float64)
    mask = program.panel(data.tradable_mask)
    program.add(_execute_signals, (tiles, _batch), factor, program.panel(data.close),
                program.panel(data.terminal), mask, rules, partials, mask, t, n, start,
                data.lag, tiles, t * n if batched else 0, mask, 0, t - start, BLOCK=_BLOCK, CAPTURE=False, TILED=False)
    program.add(_signal_totals, (_Rows(size), 1), partials, totals, tiles,
                WIDTH=triton.next_power_of_2(tiles), warps=1)
    return {"totals": totals}


def build_program(worker, plan, prepared, split, config, data, metrics, start, portfolio, online, aligned,
                  *, daily=False, score_suffix=False, optimize_scores=False, order_slots=0):
    program = Program(worker)
    shape, device, _, _ = prepared
    t, n = shape
    if score_suffix and (online or not daily or not 0 <= start < t):
        raise ValueError("Scoring a suffix requires daily offline metrics and a valid warmup")
    if optimize_scores and (not score_suffix or "rank_ic" not in metrics):
        raise ValueError("Combined scoring requires daily offline Rank IC")
    skip = start if score_suffix else 0
    days = t - skip

    def scored(buf):
        return replace(buf, offset=buf.offset + skip * n * buf.dtype.itemsize) if skip else buf

    stages, panels = split
    env = {gid: program.panel(tensor) for gid, tensor in panels.items()}
    returns = None if metrics == ("signals",) else program.panel(data.fwd_ret)
    bindings = {}
    for slot in plan.param_slots:
        dtype = np.float64 if slot.force_fp64 or config.compute_dtype == "float64" else np.float32
        bindings[slot] = program.array(1, np.int64 if slot.is_period else dtype)
    results = {}
    if online:
        stage = stages[0]
        blocks = triton.cdiv(n, online_width(device, config.block_n, stage))
        partials = program.array(t * blocks * 6, np.float64)
        inputs = [env[gid] for gid in stage.input_gids]
        _fused(program, stage, inputs, (returns, partials), bindings, config, shape, device, online=True)
        results["ic"] = program.array(t)
        program.add(evaluation._online_ic_finish_kernel, (t, _batch),
                    partials, results["ic"], t, t, 0, blocks, warps=1)
    else:
        root = plan.root_gids[0]
        batched = plan.batched_gids
        if optimize_scores:
            # A fixed-only expression produces one row. Give its final
            # output a separate slice when it shares a scoring batch.
            batched = set(batched) | {root}
        fixed_ranks = {}
        radix = _rank_workspace(program, days, n) if optimize_scores else None
        for stage in stages:
            inputs = [env[gid] for gid in stage.input_gids]
            outputs = [program.array(t * n, fixed=gid not in batched) for gid in stage.output_gids]
            if optimize_scores and any(b.id not in program._fixed for b in outputs):
                program.cache_inputs.update((b.id, b) for b in inputs if b.id in program._fixed)
            first = len(program._launches)
            scratch = ()
            if isinstance(stage, FusedStage):
                _fused(program, stage, inputs, outputs, bindings, config, shape, device)
            else:
                scratch = _standalone(program, stage, inputs, outputs, shape, config, radix)
            rank = getattr(stage, "op", None) == "cs_rank"
            program.mark_fixed(first, inputs, outputs, rank=rank, scratch=scratch)
            if optimize_scores and rank and first in program._stages:
                fixed_ranks.update((b.id, b) for b in outputs)
            env.update(zip(stage.output_gids, outputs, strict=True))
        # With fixed scalar parameters, the last intermediate can already
        # mix several axes. Cache the independent ranks before that mix.
        if root not in plan.batched_gids and fixed_ranks:
            program.cache_inputs = fixed_ranks
        factor = env[root]
        if metrics == ("signals",):
            results = _signals(program, factor, plan.root_gids[0] in plan.batched_gids,
                               data, start, shape, bindings)
            return program, bindings, results
        if optimize_scores:
            block, warps = _rank_width(n)
            order = program.array(days * n, np.int32, fixed=True)
            bounds = program.array(days * n, np.int32, fixed=True)
            extra = order.size + bounds.size
            saved = skip * n * returns.dtype.itemsize
            first = len(program._launches)
            if radix:
                # The fused reduction needs neither full-sized rank panel.
                extra += sum(b.size for b in radix.buffers)
                saved = 2 * t * n * np.dtype(np.float32).itemsize
                program.add(_return_order_radix, (min(days, radix.slots), 1), scored(returns), order, bounds,
                            days, n, *radix.sort_buffers, BLOCK=block, warps=16)
            else:
                program.add(_return_order, (days, 1), scored(returns), order, bounds, n, BLOCK=block, warps=warps)
            program.return_order = ReturnOrder(first, extra, saved)
            program.mark_fixed(first, [returns], [order, bounds], scratch=radix.sort_buffers if radix else ())
        score_start = len(program._launches)
        if "ic" in metrics:
            results["ic"] = program.array(days)
            pearson, options = evaluation._pearson_plan(n)
            program.add(pearson, (days, _batch), scored(factor), scored(returns), results["ic"],
                        days, n, t * n, 0, warps=8, **options)
        if radix:
            results["rank_ic"] = program.array(days)
            args = (scored(factor), scored(returns), bounds, order, results["rank_ic"], days, n)
            kernel = shared_rank(program.worker.sm, n) if factor.dtype == returns.dtype == np.float32 else None
            if kernel:
                program.add_shared(kernel, (days, _batch), *args, t * n)
            else:
                program.add(_ordered_spearman_radix, (min(days, radix.slots), 1), *args, BATCH, t * n,
                            *radix.buffers, BLOCK=block, BOUNDS=True, warps=16)
        elif "rank_ic" in metrics:
            block, warps = _rank_width(n)
            x = program.array(t * n)
            program.add(_rank, (days, _batch), factor, returns, x, t, n, *IDENTITY_EPILOGUE,
                        BLOCK=block, AVERAGE=True, PAIR=True, RETURNS=False, warps=warps)
            if optimize_scores:
                y = program.array(days * n)
                program.add(_paired_returns, (days, _batch), scored(x), order, bounds, y, n, t * n,
                            BLOCK=block, warps=warps)
            else:
                y = program.array(t * n)
                program.add(_rank, (days, _batch), returns, factor, y, t, n, *IDENTITY_EPILOGUE,
                            BLOCK=block, AVERAGE=True, PAIR=True, RETURNS=True, warps=warps)
            results["rank_ic"] = program.array(days)
            program.add(evaluation._pearson_kernel, (days, _batch), scored(x), y if optimize_scores else scored(y),
                        results["rank_ic"], days, n, t * n, (days if optimize_scores else t) * n, warps=8)
        if portfolio is not None:
            mask = None if data.tradable_mask is None else program.panel(data.tradable_mask)
            cache = None
            if order_slots:
                if not optimize_scores or mask is None or plan.param_slots or "ic" not in results:
                    raise ValueError("Cached orders require a masked static factor and both daily IC series")
                cache = order_slots, results["ic"], results["rank_ic"]
                # The full downstream order supersedes the smaller partial-stage cache.
                program.cache_inputs.clear()
            results.update(_portfolio(program, factor, returns, mask, shape, start, portfolio, radix, cache=cache))
        if optimize_scores and root not in panels:
            program.score_factor = factor
            program.score_count = len(program._launches) - score_start
    # Send per-window statistics whenever this is smaller than daily IC.
    if not daily and 10 * len(aligned) < t and ("ic" in results or "rank_ic" in results):
        bounds = program.panel(torch.tensor(list(aligned.values()), dtype=torch.int64, device="cpu"))
        for name in ("ic", "rank_ic"):
            if name in results:
                reduced = program.array(5 * len(aligned), np.float64)
                program.add(_ic_summary, (len(aligned), _batch), results.pop(name), bounds,
                            reduced, t, len(aligned), BLOCK=256)
                results[name + "_summary"] = reduced
    return program, bindings, results
