"""CUDA tensor validation and asynchronous kernel launch."""

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from functools import partial
from typing import Literal

import numpy as np
import torch
import triton

from . import _cuda_graph, cross_triton, ops_triton, rolling_triton
from . import eval as grid_eval
from ._grid_report import SingleDeviceGridReport
from ._slices import _resolve_slices
from ._labels import label_of
from .backtest import BacktestMetrics, BacktestResult, PortfolioConfig, _portfolio_result, _portfolio_series, _portfolio_workspace_bytes
from .codegen import _get_kernel
from .epilogue import IDENTITY_EPILOGUE
from .eval import GridSearchResult, SliceMetrics, _daily_pearson, _daily_spearman, _prepare_return_order, _summarize
from .ir import Expr, OpCategory, _PREPROCESS_OPS
from ._device_model import MIB as _MIB, device_profile, memory_fraction, memory_headroom, wave_batch_size
from ._launch import launch_warps, online_width
from .lookback import _max_lookback, _read_periods
from .ops_torch import STANDALONE_OPS
from .partition import (
    BatchedStandaloneStage, CompileConfig, Exprs, FusedStage, ParamSlot, Plan, RollingMeanStdStage, Stage, StandaloneStage,
    RollingExtremaStage, RollingWindowStage, _partition,
)
from .timeframe import _validate_timeframe


def _validate_inputs(plan: Plan):
    tensors = plan.inputs
    first = next(iter(tensors.values()))
    shape, device = first.shape[-2:], first.device
    batches = set()
    for gid, tensor in tensors.items():
        if not tensor.is_cuda:
            raise ValueError("All input tensors must be on CUDA")
        if tensor.device != device:
            raise ValueError("All input tensors must be on the same CUDA device")
        if tensor.layout != torch.strided:
            raise ValueError("All input tensors must have a strided layout")
        prebatched = plan.graph[gid].attrs.get("batched_input", False)
        if tensor.ndim != (3 if prebatched else 2) or 0 in tensor.shape:
            raise ValueError("Each input tensor must have a nonempty [T, N] or cross-sectional [B, T, N] shape")
        if tensor.shape[-2:] != shape:
            raise ValueError("All input tensors must have the same [T, N] shape")
        if prebatched:
            batches.add(tensor.shape[0])
    if len(batches) > 1:
        raise ValueError("Prebatched cross-sectional inputs must have the same batch size")
    return shape, device, next(iter(batches), None)


def _execute_stage(stage: Stage, env, shape, device, config: CompileConfig, *, batch=1, params=None,
                   scalar_args=None, clock_args=None, batch_maps=None, storage_dtype=torch.float32, carry=(),
                   output_rows=None):
    if isinstance(stage, BatchedStandaloneStage):
        inputs = tuple(env[gid] for gid in stage.input_gids)
        if stage.is_batched:
            flattened = tuple(x.contiguous().view(-1, shape[1]) for x in inputs)
            outputs = ops_triton.cross_sectional(flattened, zscore=stage.op == "cs_zscore", epilogues=stage.epilogues)
            return tuple(x.view(batch, *shape) for x in outputs)
        return ops_triton.cross_sectional(inputs, zscore=stage.op == "cs_zscore", epilogues=stage.epilogues)

    if isinstance(stage, RollingWindowStage):
        operands = []
        for value in stage.operands:
            if isinstance(value, ParamSlot):
                tensor = params[value].to(storage_dtype).view(batch, 1, 1).expand(batch, *shape)
            elif isinstance(value, float):
                tensor = torch.full((), value, dtype=storage_dtype, device=device).expand(shape)
            else:
                tensor = env[value]
            operands.append(tensor)
        output_shape = (batch, *shape) if stage.is_batched else shape
        return rolling_triton.execute(stage.operations, operands, output_shape, stage.window,
                                      stage.ddof, block_n=config.block_n, epilogues=stage.epilogues,
                                      dtype=storage_dtype, output_rows=output_rows, state=carry[0] if carry else None)

    if isinstance(stage, (StandaloneStage, RollingMeanStdStage)):
        if stage.scalar_input is None:
            x = env[stage.input_gids[0]]
        elif isinstance(stage.scalar_input, ParamSlot):
            x = params[stage.scalar_input].to(storage_dtype).view(batch, 1, 1).expand(batch, *shape).contiguous()
        else:
            x = torch.full((), stage.scalar_input, dtype=storage_dtype, device=device).expand(shape)
        if isinstance(stage, RollingMeanStdStage):
            return ops_triton.rolling_mean_std(x.contiguous(), **stage.attrs, block_n=config.block_n,
                                              epilogues=stage.epilogues, output_rows=output_rows)
        epilogue = stage.epilogues[0] if stage.epilogues else IDENTITY_EPILOGUE
        if stage.op in _PREPROCESS_OPS:
            x = x.contiguous()
            if stage.op == "cs_winsorize":
                return (cross_triton.winsorize(x, **stage.attrs),)
            if stage.op == "cs_group_demean":
                return (cross_triton.group_demean(x, stage.attrs["group_id"]),)
            if stage.op == "cs_neutralize":
                attrs = {"compute_dtype": config.compute_dtype} | dict(stage.attrs)
                return (cross_triton.neutralize(x, **attrs),)
            coefficient = stage.attrs["a"]
            a = params[coefficient] if isinstance(coefficient, ParamSlot) else coefficient
            return (cross_triton.scale(x, a, epilogue=epilogue),)
        if stage.op in ("cs_demean", "cs_zscore"):
            rows = x.contiguous().view(-1, shape[1])
            (output,) = ops_triton.cross_sectional((rows,), zscore=stage.op == "cs_zscore", epilogues=stage.epilogues)
            return (output.view(x.shape),)
        if stage.op == "cs_rank":
            rows = x.reshape(-1, shape[1])
            return (cross_triton.rank(rows, ties=stage.attrs.get("ties", "first"), epilogue=epilogue).view(x.shape),)
        if stage.op == "rolling_mean":
            return (ops_triton.rolling_mean(x.contiguous(), **stage.attrs, block_n=config.block_n,
                                            epilogue=epilogue, output_rows=output_rows),)
        if stage.op == "rolling_std":
            return (ops_triton.rolling_std(x.contiguous(), **stage.attrs, block_n=config.block_n,
                                            epilogue=epilogue, output_rows=output_rows),)
        return (STANDALONE_OPS[stage.op](x, **stage.attrs).contiguous(),)

    t, n = shape
    output_shape = (batch, *shape) if stage.lowered.is_batched else shape
    outputs = tuple(torch.empty(output_shape, dtype=storage_dtype, device=device) for _ in stage.output_gids)
    inputs = tuple(env[gid] for gid in stage.input_gids)
    entry = _get_kernel(stage.lowered, scalar_buffer=scalar_args is not None,
                        batch_maps=tuple(batch_maps) if batch_maps else (), carry=bool(carry))
    if stage.lowered.is_stateful or stage.lowered.has_shifted_inputs:
        span = n
        dimensions = (t, n)
        block = {"BLOCK_N": config.block_n}
        block_width = config.block_n
    else:
        span = t * n
        dimensions = (span,)
        block = {"BLOCK_SIZE": config.pointwise_block}
        block_width = config.pointwise_block
    tiles = triton.cdiv(span, block_width)
    grid = (tiles,)
    if stage.lowered.has_shifted_inputs and not stage.lowered.is_stateful:
        # Flatten rows into x to allow time axes longer than CUDA's y-grid limit.
        grid = (tiles * t,)
        dimensions += (tiles,)
    bound = stage.lowered.param_values if scalar_args is None else scalar_args
    if stage.lowered.is_batched:
        grid += (batch,)
        dimensions += (batch,)
        bound = tuple(params[slot] if isinstance(slot, ParamSlot) else slot for slot in bound)
    clocks = tuple(tf.bar_close_mask for tf in stage.lowered.timeframes) if clock_args is None else clock_args
    # A launch can compile and populate Triton's cache before enqueueing GPU work.
    with entry.launch_lock, torch.cuda.device(device):
        binary = entry.kernel_fn[grid](
            *inputs, *outputs, *dimensions, *bound, *clocks, *(batch_maps.values() if batch_maps else ()), *carry,
            num_warps=launch_warps(device, block_width, stage),
            enable_fp_fusion=config.compute_dtype == "float32", **block,
        )
    entry.record_binary(binary)
    return outputs


@torch.no_grad()
def compute(
    exprs: Exprs | None = None,
    block_n: int = 128,
    *,
    config: CompileConfig | None = None,
    expr: Expr | None = None,
    use_cuda_graph: bool | None = None,
) -> torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...] | dict[str, torch.Tensor]:
    """Evaluate factors together and return float32 CUDA tensors in input order.

    When supplied, `config` takes precedence over the legacy `block_n` argument.
    Use CUDA Graph replay for compatible plans with stable shapes. The returned
    tensors own their values across subsequent calls.
    """
    if config is None:
        config = CompileConfig(block_n=block_n)
    plan = _partition(exprs, config, expr=expr)
    if plan.param_slots:
        raise ValueError("Parameterized expressions require compute_grid() or grid_search()")
    if use_cuda_graph is not None and not isinstance(use_cuda_graph, bool):
        raise TypeError("use_cuda_graph must be bool or None")
    validated = _validate_plan_inputs(plan)
    enabled = config.use_cuda_graph if use_cuda_graph is None else use_cuda_graph
    if enabled:
        result = _cuda_graph.run(plan, config, validated, _execute_plan, _execute_stage)
        if result is not None:
            return result
    prepared = _prepare_inputs(plan, validated)
    batch = prepared[3]
    launch = _execute_stage if batch is None else partial(_execute_stage, batch=batch)
    return _execute_plan(plan, config, launch, prepared=prepared)


def _validate_plan_inputs(plan: Plan, *, validated=None):
    shape, device, batch = _validate_inputs(plan) if validated is None else validated
    timeframes = {tf for stage in plan.stages if isinstance(stage, FusedStage) for tf in stage.lowered.timeframes}
    for tf in timeframes:
        _validate_timeframe(tf, device=device, length=shape[0])
    for stage in plan.stages:
        if isinstance(stage, StandaloneStage):
            for name in ("group_id", "exposures"):
                aux = stage.attrs.get(name)
                if aux is not None and (aux.device != device or aux.shape[:2] != shape):
                    raise ValueError(f"{name} must be on the input CUDA device with matching [T, N]")
    return shape, device, batch


def _prepare_inputs(plan: Plan, validated=None, *, storage_dtype=torch.float32):
    shape, device, batch = _validate_plan_inputs(plan) if validated is None else validated
    inputs = {
        gid: tensor.to(dtype=storage_dtype, memory_format=torch.contiguous_format).contiguous()
        for gid, tensor in plan.inputs.items()
    }
    return shape, device, inputs, batch


def _stage_use_counts(plan):
    return Counter(gid for stage in plan.stages for gid in stage.input_gids if gid not in plan.inputs)


def _execute_plan(plan: Plan, config: CompileConfig, execute_stage, *, prepared=None, storage_dtype=torch.float32):
    shape, device, inputs, _ = _prepare_inputs(plan) if prepared is None else prepared
    env = dict(inputs)
    remaining = _stage_use_counts(plan)
    root_gids = set(plan.root_gids)
    for stage in plan.stages:
        env.update(zip(stage.output_gids, execute_stage(stage, env, shape, device, config)))
        for gid in stage.input_gids:
            if gid in remaining:
                remaining[gid] -= 1
                if remaining[gid] == 0 and gid not in root_gids:
                    del env[gid]
    for gid, scalar in plan.root_literals.items():
        env[gid] = torch.full(shape, scalar, dtype=storage_dtype, device=device)
    values = tuple(env[gid] for gid in plan.root_gids)
    if plan.output_type is Expr:
        return values[0]
    if plan.output_type is dict:
        return dict(zip(plan.output_keys, values))
    if plan.output_type is list:
        return list(values)
    return values


def _validate_parameter_vectors(plan, params):
    if not isinstance(params, Mapping):
        raise TypeError("params must be a mapping of parameter names to vectors")
    if not params:
        raise ValueError("params must not be empty")
    needed = {slot.name for slot in plan.param_slots}
    missing = needed.difference(params)
    if missing:
        raise KeyError(f"Missing parameters: {', '.join(sorted(missing))}")
    vectors = {}
    periods = {}
    period_names = {slot.name for slot in plan.param_slots if slot.is_period}
    deviations = {node.attrs["name"] for node in plan.graph if node.attrs.get("band_deviation")}
    scales = {slot.name for slot in plan.param_slots if slot.force_fp64}
    length = None
    for name, value in params.items():
        if not isinstance(name, str):
            raise TypeError("parameter names must be strings")
        if name in period_names:
            vector = _read_periods(value, name)
            periods[name] = vector
        else:
            vector = value.detach() if isinstance(value, torch.Tensor) else torch.as_tensor(value, dtype=torch.float64)
        if name in deviations or name in scales:
            label = "nbdev" if name in deviations else "scale"
            if (isinstance(value, Sequence) and any(isinstance(v, bool) for v in value)
                    or vector.dtype == torch.bool or vector.is_complex()):
                raise TypeError(f"{label} parameter {name!r} must contain real numbers")
            # Immediate value validation uses the small host-side parameter vector.
            if not bool(vector.to(device="cpu").isfinite().all()):
                raise ValueError(f"{label} parameter {name!r} must be finite")
        if vector.ndim != 1 or not vector.numel():
            raise ValueError(f"Parameter {name!r} must be a nonempty 1D vector")
        if vector.dtype == torch.bool or vector.is_complex() or vector.layout != torch.strided:
            raise TypeError(f"Parameter {name!r} must contain real numbers")
        if length is not None and vector.numel() != length:
            raise ValueError("All parameter vectors must have the same length")
        length = vector.numel()
        vectors[name] = vector
    return length, vectors, _max_lookback(plan.graph, plan.root_gids, periods)


def _bind_parameter_vectors(plan, vectors, device, config):
    bound = {}
    value_dtype = torch.float64 if config.compute_dtype == "float64" else torch.float32
    for slot in plan.param_slots:
        vector = vectors[slot.name]
        dtype = torch.int64 if slot.is_period else torch.float64 if slot.force_fp64 else value_dtype
        bound[slot] = vector.to(device=device, dtype=dtype, non_blocking=True).contiguous()
    return bound


def _parameter_vectors(plan, params, device, config):
    length, vectors, lookback = _validate_parameter_vectors(plan, params)
    return length, _bind_parameter_vectors(plan, vectors, device, config), lookback


def _grid_plan(expr, config, *, prepare=True, storage_dtype=torch.float32):
    if not isinstance(expr, Expr):
        raise TypeError("grid execution requires a single Expr")
    config = CompileConfig() if config is None else config
    plan = _partition(expr, config)
    validated = _validate_plan_inputs(plan)
    if validated[2] is not None:
        raise ValueError("Grid execution requires [T, N] inputs. Use compute() for prebatched cross-sectional panels.")
    return plan, config, _prepare_inputs(plan, validated, storage_dtype=storage_dtype) if prepare else validated


class _GridPrefixCache:
    """Keep at most one parameter row per boundary-producing stage."""

    def __init__(self):
        self._owner = None
        self.entries = {}
        self.hits = 0

    @property
    def nbytes(self):
        return sum(size for _, _, size in self.entries.values())

    def bind(self, expr, config, device, vectors):
        stream = torch.cuda.current_stream(device)
        dtypes = {name: vector.dtype for name, vector in vectors.items()}
        if (self._owner is None or self._owner[0] is not expr
                or self._owner[1:] != (config, stream, dtypes)):
            self.clear()
            self._owner = expr, config, stream, dtypes

    def clear(self):
        self.entries.clear()
        self._owner = None


@dataclass(eq=False)
class _GridRows:
    representatives: np.ndarray
    inverse: np.ndarray


def _cpu_parameter_bits(vectors, names):
    if any(vectors[name].device.type != "cpu" for name in names):
        return None
    # Compare the incoming representations as bytes, including signed zeros
    # and NaN payloads. This also works for types NumPy cannot represent.
    bits = {}
    for name in names:
        vector = vectors[name].resolve_neg()
        if vector.stride(0) != 1:
            vector = vector.clone(memory_format=torch.contiguous_format)
        bits[name] = vector.view(torch.uint8).numpy().reshape(vector.numel(), vector.element_size())
    return bits


def _unique_grid_rows(columns):
    joined = np.column_stack(columns)
    records = joined.view(np.dtype((np.void, joined.shape[1]))).ravel()
    _, first, inverse = np.unique(records, return_index=True, return_inverse=True)
    if len(first) == len(records):
        return None
    order = np.argsort(first)
    stable = np.empty(len(order), dtype=np.int32)
    stable[order] = np.arange(len(order), dtype=np.int32)
    return _GridRows(first[order].astype(np.int32), stable[inverse])


class _GridReuse:
    def __init__(self, plan, signatures, bits, length, device, cache, next_bits, workspace, memory_limits):
        self.plan = plan
        self.signatures = signatures
        self.bits = bits
        self.length = length
        self.device = device
        self.cache = cache
        self.next_bits = next_bits
        self.workspace = workspace
        self.memory_limits = memory_limits
        consumed = _stage_use_counts(plan).keys() - set(plan.root_gids)
        self.boundaries = {
            index for index, stage in enumerate(plan.stages)
            if signatures[index] is not None and set(stage.output_gids) <= consumed
        } if cache is not None else set()

    def _key(self, names, row, bits):
        return tuple(bits[name][row].tobytes() for name in names)

    def _cache_priority(self, index):
        stage = self.plan.stages[index]
        if isinstance(stage, StandaloneStage) and stage.op == "cs_rank":
            return 3, index
        if not isinstance(stage, FusedStage):
            return 2, index
        return int(stage.lowered.is_stateful), index

    def _headroom(self, batch):
        margin, peak = self.memory_limits
        available = _device_room(self.device, _grid_memory(self.device), margin, peak)
        return available - self.workspace(batch)

    def chunk(self, start, stop):
        batch = stop - start
        groups = {
            names: _unique_grid_rows([self.bits[name][start:stop] for name in names])
            for names in dict.fromkeys(self.signatures) if names and batch > 1
        }
        keys = {}
        keep = set()
        if self.boundaries:
            if stop < self.length:
                next_bits, next_row, next_stop = self.bits, stop, min(stop + batch, self.length)
            else:
                next_bits, next_row = self.next_bits, 0
                next_stop = len(next(iter(next_bits.values()))) if next_bits else 1
            for index in self.boundaries:
                names = self.signatures[index]
                group = groups.get(names)
                if not names or batch == 1 or (group is not None and len(group.representatives) == 1):
                    keys[index] = key = self._key(names, start, self.bits)
                    if next_bits is not None and key == self._key(names, next_row, next_bits) and all(
                        np.all(next_bits[name][next_row + 1:next_stop] == next_bits[name][next_row])
                        for name in names if next_row + 1 < next_stop
                    ):
                        keep.add(index)
            for index, (key, _, _) in tuple(self.cache.entries.items()):
                if keys.get(index) != key:
                    del self.cache.entries[index]

        if not keep and not (self.cache is not None and self.cache.entries) and not any(groups.values()):
            return None
        return groups, keys, keep

    def execute(self, config, prepared, params, start, stop, chunk):
        groups, keys, keep = chunk
        batch = stop - start
        shape, device, _, _ = prepared
        plane = int(np.prod(shape)) * 4
        cache = self.cache
        gids = {}
        root = self.plan.root_gids[0]
        extra_planes = 0
        for stage, names in zip(self.plan.stages, self.signatures):
            group = groups.get(names)
            if not isinstance(stage, FusedStage):
                # A standalone alignment can temporarily keep the compact
                # producer alongside a dense input and the stage scratch.
                width = len(group.representatives) if group is not None else batch
                extra_planes = max(extra_planes, sum(
                    max(0, (len(gids[gid].representatives) if gids[gid] is not None else batch) + width - batch)
                    for gid in stage.input_gids if gid in gids and gids[gid] is not group
                ))
            gids.update((gid, group) for gid in stage.output_gids if gid in self.plan.batched_gids)
        root_group = gids.get(root)
        if root_group is not None:
            extra_planes = max(extra_planes, len(root_group.representatives))
        extra_bytes = extra_planes * plane
        budget = self._headroom(batch) if extra_bytes or keep or (cache is not None and cache.entries) else 0
        if extra_bytes > budget and cache is not None and cache.entries:
            cache.entries.clear()
            budget = self._headroom(batch)
        if extra_bytes > budget:
            return None
        budget -= extra_bytes
        if cache is not None:
            selected = set()
            available = budget
            for index in sorted(keep, key=self._cache_priority, reverse=True):
                if index in cache.entries:
                    selected.add(index)
                    continue
                size = plane * len(self.plan.stages[index].output_gids)
                if size <= available:
                    selected.add(index)
                    available -= size
            keep = selected

        positions = iter(enumerate(self.plan.stages))
        group_bindings = {}
        maps = {}
        kept_bytes = 0

        def row_map(source, target):
            pair = source, target
            if pair not in maps:
                if source is None:
                    indices = target.representatives
                else:
                    rows = slice(None) if target is None else target.representatives
                    indices = source.inverse[rows]
                counts_match = len(indices) == (batch if source is None else len(source.representatives))
                maps[pair] = None if counts_match and np.array_equal(indices, np.arange(len(indices))) else (
                    torch.from_numpy(indices).to(device=device, non_blocking=True)
                )
            return maps[pair]

        def execute(stage, env, shape, device, config):
            nonlocal kept_bytes
            index, _ = next(positions)
            cached = cache.entries.get(index) if cache is not None else None
            if cached is not None:
                cache.hits += 1
                if index not in keep:
                    del cache.entries[index]
                return cached[1]
            group = groups.get(self.signatures[index])
            width = batch if group is None else len(group.representatives)
            mappings = {}
            aligned_env = env
            for i, gid in enumerate(stage.input_gids):
                if env[gid].ndim == 3 and gids.get(gid) is not group:
                    mapping = row_map(gids.get(gid), group)
                    if mapping is not None:
                        if isinstance(stage, FusedStage):
                            mappings[i] = mapping
                        else:
                            if aligned_env is env:
                                aligned_env = dict(env)
                            aligned_env[gid] = env[gid].index_select(0, mapping)
            bindings = params
            if group is not None:
                if group not in group_bindings:
                    row_indices = torch.from_numpy(group.representatives).to(device=device, non_blocking=True)
                    names = self.signatures[index]
                    group_bindings[group] = {
                        slot: vector.index_select(0, row_indices) for slot, vector in params.items() if slot.name in names
                    }
                bindings = group_bindings[group]
            output = _execute_stage(stage, aligned_env, shape, device, config, batch=width,
                                    params=bindings, batch_maps=mappings)
            if index in keep:
                size = sum(x.untyped_storage().nbytes() for x in output)
                if size <= budget - kept_bytes:
                    cache.entries[index] = keys[index], output, size
                    kept_bytes += size
            return output

        factor = _execute_plan(self.plan, config, execute, prepared=prepared)
        if factor.ndim == 2:
            return factor.unsqueeze(0).expand(batch, *factor.shape)
        if (group := gids.get(root)) is not None:
            return factor.index_select(0, row_map(group, None))
        return factor


def _batch_sensitive_stage(stage):
    # OLS may share a factorization across neighboring batch rows. Wide group
    # demeaning uses atomic reductions whose order can depend on launch shape.
    return (isinstance(stage, StandaloneStage) and stage.is_batched
            and stage.op in ("cs_neutralize", "cs_group_demean"))


def _grid_reuse(plan, config, device, length, vectors, *, cache=None, next_params=None,
                workspace, memory_limits=(None, None)):
    if not config.reuse_param_subgraphs:
        return None
    all_params = frozenset(vectors)
    dense = set()
    signatures = []
    for stage, names in zip(plan.stages, plan.stage_params):
        if _batch_sensitive_stage(stage) or not dense.isdisjoint(stage.input_gids):
            dense.update(stage.output_gids)
            signatures.append(None)
        else:
            signatures.append(tuple(sorted(names)) if names < all_params else None)
    names = {name for signature in signatures if signature for name in signature}
    if not names and (cache is None or () not in signatures):
        return None
    bits = _cpu_parameter_bits(vectors, names)
    if bits is None:
        return None
    next_bits = None
    if next_params is not None:
        _, next_vectors, _ = _validate_parameter_vectors(plan, next_params)
        next_bits = _cpu_parameter_bits(next_vectors, names)
        if next_bits is not None and any(vectors[name].dtype != next_vectors[name].dtype for name in names):
            next_bits = None
    return _GridReuse(plan, signatures, bits, length, device, cache, next_bits, workspace, memory_limits)


def _grid_chunk(plan, config, prepared, params, start, stop, *, reuse=None):
    batch = stop - start
    bindings = {slot: vec[start:stop] for slot, vec in params.items()}
    if reuse is not None and (chunk := reuse.chunk(start, stop)) is not None:
        factor = reuse.execute(config, prepared, bindings, start, stop, chunk)
        if factor is not None:
            return factor
    execute = partial(_execute_stage, batch=batch, params=bindings)
    factor = _execute_plan(plan, config, execute, prepared=prepared)
    if plan.root_gids[0] not in plan.batched_gids:
        factor = factor.unsqueeze(0).expand(batch, *factor.shape)
    return factor


def _online_ic_stage(plan, metrics):
    if tuple(metrics) == ("ic",) and len(plan.stages) == 1:
        stage = plan.stages[0]
        if isinstance(stage, FusedStage) and stage.output_gids == plan.root_gids:
            return stage
    return None


_ONLINE_IC_MOMENTS = 6


def _run_online_ic(stage, config, prepared, params, start, stop, returns, out):
    (t, n), device, inputs, _ = prepared
    batch = stop - start
    graph = stage.lowered
    width = online_width(device, config.block_n, stage)
    blocks = triton.cdiv(n, width)
    partials = torch.empty((batch, t, blocks, _ONLINE_IC_MOMENTS), dtype=torch.float64, device=device)
    entry = _get_kernel(graph, online_ic=True)
    bound = tuple(params[value][start:stop] if isinstance(value, ParamSlot) else value for value in graph.param_values)
    operands = tuple(inputs[gid] for gid in stage.input_gids)
    clocks = tuple(tf.bar_close_mask for tf in graph.timeframes)
    grid = (blocks if graph.is_stateful else blocks * t, batch)
    with entry.launch_lock, torch.cuda.device(device):
        binary = entry.kernel_fn[grid](
            *operands, returns, partials, t, n, batch, 0, t, blocks, *bound, *clocks,
            BLOCK_N=width, num_warps=launch_warps(device, width, stage, online=True),
            enable_fp_fusion=config.compute_dtype == "float32",
        )
    entry.record_binary(binary)
    grid_eval._finish_online_ic(partials, out, 0)


@torch.no_grad()
def compute_grid(expr, params, *, config=None) -> torch.Tensor:
    """Materialize the factor for a small grid as a [P, T, N] CUDA tensor."""
    plan, config, prepared = _grid_plan(expr, config)
    shape, device, _, _ = prepared
    p, vectors, _ = _validate_parameter_vectors(plan, params)
    if p > 65535 and plan.param_slots:
        raise ValueError("compute_grid accepts at most 65535 combinations; use grid_search for large grids")
    bindings = _bind_parameter_vectors(plan, vectors, device, config)
    workspace = partial(_grid_reuse_workspace, plan, shape)
    reuse = _grid_reuse(plan, config, device, p, vectors, workspace=workspace)
    return _grid_chunk(plan, config, prepared, bindings, 0, p, reuse=reuse)


def _batch_stage_scratch(stage, n):
    # Standalone PyTorch operations can allocate tensors in addition to their outputs.
    if isinstance(stage, RollingMeanStdStage):
        return int(isinstance(stage.scalar_input, ParamSlot))
    if not isinstance(stage, StandaloneStage):
        return 0
    scalar = int(isinstance(stage.scalar_input, ParamSlot))
    if stage.op == "cs_group_demean":
        return scalar + (20 if n > 4096 else 8)
    if stage.op == "cs_neutralize":
        columns = stage.attrs["exposures"].shape[2] + int(stage.attrs["add_intercept"])
        # Account for FP64 design copies, normal equations and residuals. The
        # actual solver tiles both time and batch and skips degenerate systems.
        return scalar + (1 if columns == 0 else 0 if columns >= n else 12 + 6 * columns)
    if stage.op == "cs_rank":
        if n <= cross_triton._RANK_TILE_LIMIT.value:
            return scalar
        average = stage.attrs.get("ties") == "average"
        return scalar + (24 if average else 8)
    if stage.op == "cs_winsorize" and stage.attrs["method"] == "mad" and n > 4096:
        return scalar + 16
    return scalar


def _grid_peak_planes(plan, n, *, batch_planes, static_planes):
    """Count live FP32-equivalent planes before releasing each stage's inputs."""
    remaining = _stage_use_counts(plan)
    roots, live = set(plan.root_gids), {}
    peak, live_planes = batch_planes, 0
    for stage in plan.stages:
        is_batched = stage.lowered.is_batched if isinstance(stage, FusedStage) else stage.is_batched
        weight = batch_planes if is_batched else static_planes
        if weight:
            live.update(dict.fromkeys(stage.output_gids, weight))
            live_planes += len(stage.output_gids) * weight
            peak = max(peak, live_planes + weight * _batch_stage_scratch(stage, n))
        for gid in stage.input_gids:
            if gid in remaining:
                remaining[gid] -= 1
                if remaining[gid] == 0 and gid not in roots:
                    live_planes -= live.pop(gid, 0)
    return peak


def _rank_ic_scratch_planes(n, rank_ic):
    if rank_ic and n <= grid_eval._PAIR_RANK_TILE_LIMIT:
        return 8  # Cached-order path also holds masks and factor ranks.
    if rank_ic and n > grid_eval._RANK_TILE_LIMIT:
        return 24  # Bound the fallback tile conservatively.
    return 0


def _grid_tensor_multiplier(plan, n, *, rank_ic, batched=True):
    """Conservatively count live FP32-equivalent planes of one batch class."""
    peak = _grid_peak_planes(plan, n, batch_planes=int(batched), static_planes=int(not batched))
    return peak + _rank_ic_scratch_planes(n, rank_ic)


def _rank_workspace_bytes(plan, n, rank_ic):
    if n > cross_triton._RANK_TILE_LIMIT.value:
        return 0
    needs_workspace = not cross_triton._HAS_GLUON_RANK or n >= cross_triton._RANK_RADIX_MIN_WIDTH
    rank_stage = needs_workspace and any(
        isinstance(stage, StandaloneStage) and stage.op == "cs_rank" for stage in plan.stages
    )
    wide_spearman = rank_ic and n > grid_eval._PAIR_RANK_TILE_LIMIT
    return cross_triton._RANK_RADIX_WORKSPACE_LIMIT if rank_stage or wide_spearman else 0


def _grid_reuse_workspace(plan, shape, batch, *, rank_ic=False, portfolio_config=None, masked=False,
                          portfolio_output_bytes=0):
    t, n = shape
    planes = _grid_peak_planes(plan, n, batch_planes=batch, static_planes=1)
    planes += batch * _rank_ic_scratch_planes(n, rank_ic)
    extrema = max((rolling_triton.extrema_scratch_bytes((batch, t, n) if stage.is_batched else shape,
                                                        stage.window, stage.operations)
                   for stage in plan.stages if isinstance(stage, RollingExtremaStage)), default=0)
    portfolio_bytes = 0
    if portfolio_config is not None:
        portfolio_bytes = _portfolio_workspace_bytes(n, portfolio_config, masked=masked) + batch * 2 * 8 * t
    rank_workspace = _rank_workspace_bytes(plan, n, rank_ic)
    return max(portfolio_output_bytes, planes * t * n * 4 + extrema + portfolio_bytes + rank_workspace)


def resolve_auto_chunk_size(shape, param_count, *, block_n, num_sms, free_cuda,
                            reserved=0, allocated=0, tensor_multiplier=1, fixed_bytes=0,
                            bytes_per_param=None, sm_arch=None, online=False, complex_workload=False,
                            vram_safety_margin_mb=None, peak_vram_mb=None, total_cuda=None,
                            blocks_per_sm=4, process_memory_fraction=1.0):
    """Choose a chunk from a CUDA memory snapshot and an estimated CTA wave.

    Callers supplying only free memory retain the original conservative
    heuristic. The runtime supplies total memory for the proportional model.
    """
    t, n = shape
    effective_free = free_cuda + max(0, reserved - allocated)
    peak = None if peak_vram_mb is None else int(peak_vram_mb * _MIB)
    if total_cuda is None:
        available = (55 * effective_free // 100 if vram_safety_margin_mb is None else
                     effective_free - vram_safety_margin_mb * _MIB)
        if peak is not None:
            available = min(available, peak - allocated)
    else:
        available = memory_headroom((free_cuda, total_cuda, reserved, allocated),
                                    margin_mb=vram_safety_margin_mb, peak_bytes=peak,
                                    fraction=process_memory_fraction)
    budget = max(0, available - fixed_bytes)
    per_param = max(1, tensor_multiplier) * t * n * 4 if bytes_per_param is None else bytes_per_param
    if online:
        # Keep most headroom available beyond this chunk's moment buffers.
        # A single parameter may need a larger share when the full time axis fits.
        budget = min(budget, max(per_param, budget // 4))
    memory_chunk = budget // per_param
    if memory_chunk < 1:
        raise MemoryError(f"grid_search needs {per_param:,} bytes for one parameter, but the automatic chunk "
                          f"budget is {budget:,} bytes ({effective_free:,} effective free bytes)")
    waves = 8 if online or complex_workload else 4
    wave_chunk = wave_batch_size(n, block_n, num_sms, blocks_per_sm, waves)
    return min(param_count, memory_chunk, wave_chunk, 65535)


def _grid_memory(device):
    free, total = torch.cuda.mem_get_info(device)
    return free, total, torch.cuda.memory_reserved(device), torch.cuda.memory_allocated(device)


def _device_room(device, memory, margin=None, peak=None):
    return memory_headroom(memory, margin_mb=margin, peak_bytes=None if peak is None else int(peak * _MIB),
                           fraction=memory_fraction(device))


def _grid_resident_blocks(profile, plan, config, width, device, online):
    stage = online or max((stage for stage in plan.stages if isinstance(stage, FusedStage)),
                          key=lambda stage: stage.state_regs, default=None)
    if stage is None:
        return min(4, profile.resident_blocks(4, 48))
    if stage.lowered.is_stateful or online is not None:
        tile = width
    else:
        tile = config.block_n if stage.lowered.has_shifted_inputs else config.pointwise_block
    warps = launch_warps(device, tile, stage, online=online is not None)
    lanes = warps * profile.warp_size
    registers = 24 + (2 if config.compute_dtype == "float64" else 1) * (
        4 + stage.state_regs * triton.cdiv(tile, lanes)
    )
    # Four resident CTAs are enough for this bandwidth target. Additional
    # theoretical occupancy does not warrant materializing larger panels.
    occupancy = profile.resident_blocks(warps, registers)
    if online is not None and config.compute_dtype == "float64":
        from ._autotune import cached_profile

        launch = cached_profile(device).get("launch")
        ratio = launch.get("fp64_fp32_ratio") if isinstance(launch, dict) else None
        if isinstance(ratio, (float, int)) and 0 < ratio < 1 / 16:
            # On devices with low FP64 issue rates, smaller online chunks
            # avoid enlarging the FP64 reduction scratch for limited gain.
            return max(1, min(2, occupancy))
    return max(1, min(4, occupancy))


def _online_bytes(shape, block_n):
    t, n = shape
    return t * triton.cdiv(n, block_n) * _ONLINE_IC_MOMENTS * 8


def _auto_grid_chunk(plan, config, shape, device, p, returns, metrics, *, online, memory,
                     portfolio_config, mask, cluster=False, vram_safety_margin_mb=None, peak_vram_mb=None):
    t, n = shape
    rank_ic = "rank_ic" in metrics
    profile = device_profile(device)
    free, total, reserved, allocated = memory
    # Budget for storage created after preflight and shared by all chunks.
    fixed_bytes = sum(4 * x.numel() for x in plan.inputs.values()
                      if x.dtype != torch.float32 or not x.is_contiguous())
    fixed_bytes += 4 * returns.numel() * (not returns.is_contiguous())
    output_bytes = 8 * len(plan.param_slots) + 4 * t * sum(name in metrics for name in ("ic", "rank_ic"))
    portfolio_series_bytes = 0
    if portfolio_config is not None:
        if mask is not None and (mask.device != device or not mask.is_contiguous()):
            fixed_bytes += mask.numel()
        fixed_bytes += _portfolio_workspace_bytes(n, portfolio_config, masked=mask is not None)
        # Net returns, turnover, compounded equity, and cumulative PnL.
        output_bytes += 4 * 8 * t
        portfolio_series_bytes = 2 * 8 * t
    if not cluster:
        fixed_bytes += p * output_bytes
    # A standalone stage owns one reused suffix tile rather than one suffix
    # plane per parameter. The widest feasible batch provides an upper bound.
    fixed_bytes += max((rolling_triton.extrema_scratch_bytes((min(p, 65535), t, n) if stage.is_batched else shape,
                                                            stage.window, stage.operations)
                        for stage in plan.stages if isinstance(stage, RollingExtremaStage)), default=0)
    if rank_ic and n <= grid_eval._PAIR_RANK_TILE_LIMIT:
        fixed_bytes += 24 * t * n  # Return ordering, indices and ranks.
    width = config.block_n if online is None else online_width(device, config.block_n, online)
    if online is None:
        fixed_bytes += _rank_workspace_bytes(plan, n, rank_ic)
        bytes_per_param = 4 * t * n * _grid_tensor_multiplier(plan, n, rank_ic=rank_ic)
        fixed_bytes += 4 * t * n * _grid_tensor_multiplier(plan, n, rank_ic=False, batched=False)
    else:
        bytes_per_param = _online_bytes(shape, width)
    bytes_per_param += portfolio_series_bytes + (output_bytes if cluster else 0)
    complex_workload = portfolio_config is not None or rank_ic or sum(
        isinstance(stage, StandaloneStage) and stage.op == "cs_rank" for stage in plan.stages
    ) > 1
    return resolve_auto_chunk_size(
        shape, p, block_n=width, num_sms=profile.sm_count, free_cuda=free, total_cuda=total,
        reserved=reserved, allocated=allocated, fixed_bytes=fixed_bytes, bytes_per_param=bytes_per_param,
        online=online is not None, complex_workload=complex_workload,
        vram_safety_margin_mb=vram_safety_margin_mb, peak_vram_mb=peak_vram_mb,
        blocks_per_sm=_grid_resident_blocks(profile, plan, config, width, device, online),
        process_memory_fraction=memory_fraction(device),
    )


_PORTFOLIO_METRICS = ("portfolio", "long_short", "top_k")


def _configure_grid_portfolio(metrics, config, mask, forward_returns):
    active = tuple(name for name in _PORTFOLIO_METRICS if name in metrics)
    if not active:
        if config is not None or mask is not None:
            raise ValueError("portfolio_config and tradable_mask require a portfolio metric")
        return None
    if len(active) != 1:
        raise ValueError("Select one portfolio metric: 'portfolio', 'long_short' or 'top_k'")
    if config is not None and not isinstance(config, PortfolioConfig):
        raise TypeError("portfolio_config must be a PortfolioConfig")
    config = config or PortfolioConfig()
    label_of(forward_returns).check_portfolio(config.return_mode, config.rebalance_every)
    if active[0] == "portfolio":
        mode = "long_short" if config.mode == "quantiles" else config.mode
    else:
        mode = active[0]
    return config if config.mode == mode else replace(config, mode=mode)


def _grid_metrics(metrics):
    if not isinstance(metrics, (tuple, list)) or not metrics or any(
        name not in ("ic", "rank_ic", *_PORTFOLIO_METRICS) for name in metrics
    ):
        raise ValueError("metrics must contain 'ic', 'rank_ic' or a portfolio metric")


def _grid_online_mode(config, fuse_online_ic):
    mode = config.fuse_online_ic if fuse_online_ic is None else fuse_online_ic
    if not (isinstance(mode, bool) or isinstance(mode, str) and mode == "auto"):
        raise ValueError("fuse_online_ic must be True, False, or 'auto'")
    return mode


def _validate_forward_returns(forward_returns, shape, device):
    if (not isinstance(forward_returns, torch.Tensor) or forward_returns.device != device
            or forward_returns.shape != shape or forward_returns.dtype != torch.float32
            or forward_returns.layout != torch.strided):
        raise ValueError("forward_returns must be a CUDA float32 tensor of the input shape and device")


def _grid_mask(tradable_mask, shape):
    if tradable_mask is None:
        return None
    mask = tradable_mask if isinstance(tradable_mask, torch.Tensor) else torch.tensor(tradable_mask)
    if mask.shape != shape or mask.dtype != torch.bool or mask.layout != torch.strided:
        raise ValueError("tradable_mask must be a bool panel with the shape of the input")
    return mask


def resolve_cluster_micro_batch(expr, forward_returns, param_count, *, metrics=("ic",), config=None,
                                fuse_online_ic=None, portfolio_config=None, tradable_mask=None,
                                vram_safety_margin_mb=None, peak_vram_mb=None):
    """Choose a micro-batch on the device that already holds the market and labels."""
    if isinstance(param_count, bool) or not isinstance(param_count, int) or param_count < 1:
        raise ValueError("param_count must be a positive integer")
    if vram_safety_margin_mb is not None and (
        isinstance(vram_safety_margin_mb, bool) or not isinstance(vram_safety_margin_mb, int)
        or vram_safety_margin_mb < 0
    ):
        raise ValueError("vram_safety_margin_mb must be a nonnegative integer or None")
    if peak_vram_mb is not None and (
        isinstance(peak_vram_mb, bool) or not isinstance(peak_vram_mb, int) or peak_vram_mb <= 0
    ):
        raise ValueError("peak_vram_mb must be a positive integer or None")
    _grid_metrics(metrics)
    portfolio_config = _configure_grid_portfolio(metrics, portfolio_config, tradable_mask, forward_returns)
    plan, config, (shape, device, _) = _grid_plan(expr, config, prepare=False)
    _validate_forward_returns(forward_returns, shape, device)
    mask = _grid_mask(tradable_mask, shape)
    mode = _grid_online_mode(config, fuse_online_ic)
    # Auto routing may change with the final chunk size. Its online path only
    # activates when it needs less memory, so plan for the materialized path.
    online = _online_ic_stage(plan, metrics) if mode is True else None
    return _auto_grid_chunk(
        plan, config, shape, device, param_count, forward_returns, metrics, online=online,
        memory=_grid_memory(device), portfolio_config=portfolio_config, mask=mask, cluster=True,
        vram_safety_margin_mb=vram_safety_margin_mb, peak_vram_mb=peak_vram_mb,
    )


def _host_grid_parameter(value):
    if value.is_quantized:
        value = value.dequantize()
    dtype = value.dtype
    if value.is_floating_point() and dtype not in (torch.float16, torch.float32, torch.float64):
        dtype = torch.float32
    return value.to(device="cpu", dtype=dtype, copy=True).resolve_neg().numpy()


class _GridRankCache:
    """One immutable return panel, shared by grid calls in the same window."""

    def __init__(self, combinations):
        self.combinations = combinations
        self.returns = self.order = None

    def clear(self):
        self.returns = self.order = None
        # Avoid repeating an unsuccessful allocation on each fixed-window batch.
        self.combinations = 0

    def prepare(self, returns, workspace, margin, peak):
        from ._factor_metrics import _RETURN_SORT_ELEMENTS, prepare_wide_return_order

        if self.returns is returns:
            return self.order
        device = returns.device
        room = _device_room(device, _grid_memory(device), margin, peak)
        # Float values and int32 indices survive the sort. Only one tile of
        # masked inputs, int64 indices and temporary sort buffers is live.
        scratch = 32 * min(_RETURN_SORT_ELEMENTS, returns.numel())
        if room < workspace + 8 * returns.numel() + scratch:
            self.clear()
            return None
        try:
            self.order = prepare_wide_return_order(returns)
        except torch.OutOfMemoryError:
            self.clear()
            return None
        self.returns = returns
        return self.order


def grid_search(expr, params, forward_returns, *, metrics=("ic",), slices=None,
                param_chunk_size: int | Literal["auto"] = "auto", config=None, warmup_bars=None,
                fuse_online_ic: bool | Literal["auto"] | None = None,
                portfolio_config: PortfolioConfig | None = None, tradable_mask=None,
                aligned_params: bool = False, dates: np.ndarray | None = None) -> GridSearchResult:
    """Evaluate bounded chunks and summarize each slice after its hard lookback.

    By default the execution plan, available CUDA memory and SM count determine
    the chunk size. Pass a positive integer to set the limit explicitly.
    Pearson-only single-stage grids switch to online reduction under memory
    pressure. Pass ``fuse_online_ic=True`` or ``False`` to override routing.
    Vectors represent one combination per row. ``aligned_params=True`` lets
    distributed callers explicitly declare this existing input convention.
    Pass ``dates`` to use date string pairs in ``slices``. Calendar day end
    bounds include all bars on that day.

    A portfolio metric stores one strategy per parameter in ``result.portfolio``.
    ``portfolio`` follows the supplied configuration, using the spread for
    quantiles. ``long_short`` and ``top_k`` explicitly select the strategy.
    The first trade is at the shared grid warmup boundary. Earlier output
    bars have zero return and turnover and are excluded from the summaries.
    """
    return _grid_search(
        expr, params, forward_returns, metrics=metrics, slices=slices, param_chunk_size=param_chunk_size,
        config=config, warmup_bars=warmup_bars, fuse_online_ic=fuse_online_ic,
        portfolio_config=portfolio_config, tradable_mask=tradable_mask, aligned_params=aligned_params, dates=dates,
    )


@torch.no_grad()
def _grid_search(expr, params, forward_returns, *, metrics=("ic",), slices=None, param_chunk_size="auto",
                 config=None, warmup_bars=None, fuse_online_ic=None, portfolio_config=None, tradable_mask=None,
                 aligned_params=False, prefix_cache=None, next_params=None,
                 vram_safety_margin_mb=None, peak_vram_mb=None, dates=None, capture_param_metadata=True,
                 rank_cache=None, fixed_ranks=None, defer_scores=False):
    if defer_scores:
        # Studio consumes one date tile at a time. Never enter the dense
        # public grid planner, including on a low-memory retry.
        from ._grid_tiles import FactorTiles

        if forward_returns.dtype != torch.float64:
            raise TypeError("Studio forward returns must be float64")
        return FactorTiles.prepare(expr, params, fixed_ranks=fixed_ranks)
    auto = isinstance(param_chunk_size, str) and param_chunk_size == "auto"
    if not auto and (isinstance(param_chunk_size, bool) or not isinstance(param_chunk_size, int)
                     or param_chunk_size < 1):
        raise ValueError("param_chunk_size must be a positive integer or 'auto'")
    if not isinstance(aligned_params, bool):
        raise TypeError("aligned_params must be a bool")
    _grid_metrics(metrics)
    portfolio_config = _configure_grid_portfolio(metrics, portfolio_config, tradable_mask, forward_returns)
    plan, config, validated = _grid_plan(expr, config, prepare=False)
    mode = _grid_online_mode(config, fuse_online_ic)
    shape, device, _ = validated
    _validate_forward_returns(forward_returns, shape, device)
    t, _ = shape
    windows = _resolve_slices(slices, t, dates)
    p, vectors, lookback = _validate_parameter_vectors(plan, params)
    if warmup_bars is not None and (
        isinstance(warmup_bars, bool) or not isinstance(warmup_bars, int) or warmup_bars < 0
    ):
        raise ValueError("warmup_bars must be a nonnegative integer")
    start_idx = lookback if warmup_bars is None else warmup_bars
    if t <= start_idx:
        raise ValueError(f"Input has {t} bars and cannot pass the warmup of {start_idx} bars")
    aligned = {}
    for name, (start, end) in windows.items():
        if end <= start_idx:
            raise ValueError(f"Slice {name!r} ends within the warmup of {start_idx} bars")
        aligned[name] = (max(start, start_idx), end)

    mask = _grid_mask(tradable_mask, shape)
    online = _online_ic_stage(plan, metrics) if mode is not False else None
    if mode == "auto" and online is not None and online.lowered.has_shifted_inputs:
        # Shift lowering alone should not change the default IC reduction order.
        online = None
    memory = _grid_memory(device) if auto or (online is not None and mode == "auto") else None
    if online is not None and mode == "auto":
        room = _device_room(device, memory, vram_safety_margin_mb, peak_vram_mb)
        per_combo = t * shape[1] * 4
        profile = device_profile(device)
        blocks = _grid_resident_blocks(profile, plan, config, config.block_n, device, None)
        target = (wave_batch_size(shape[1], config.block_n, profile.sm_count, blocks, 4)
                  if auto else param_chunk_size)
        pressured = min(p, target, 65535) * per_combo > room
        width = online_width(device, config.block_n, online)
        if _online_bytes(shape, width) >= per_combo or not (pressured or p * per_combo >= room):
            online = None
    if auto:
        choose_chunk = partial(_auto_grid_chunk, plan, config, shape, device, p, forward_returns, metrics,
                               online=online, portfolio_config=portfolio_config, mask=mask,
                               vram_safety_margin_mb=vram_safety_margin_mb, peak_vram_mb=peak_vram_mb)
        try:
            chunk = choose_chunk(memory=memory)
        except MemoryError:
            # A window may retain both fixed factor ranks and sorted returns.
            # Release every optional allocation before the single retry.
            if not ((fixed_ranks is not None and fixed_ranks.entries)
                    or (rank_cache is not None and rank_cache.order is not None)
                    or (prefix_cache is not None and prefix_cache.entries)):
                raise
            if fixed_ranks is not None:
                fixed_ranks.clear()
            if rank_cache is not None:
                rank_cache.clear()
            if prefix_cache is not None:
                prefix_cache.clear()
            chunk = choose_chunk(memory=_grid_memory(device))
    else:
        chunk = min(param_chunk_size, p, 65535)
    prepared = _prepare_inputs(plan, validated)
    returns = forward_returns.contiguous()
    bindings = _bind_parameter_vectors(plan, vectors, device, config)
    ic = torch.empty((p, t), device=device, dtype=torch.float32) if "ic" in metrics else None
    rank_ic = torch.empty((p, t), device=device, dtype=torch.float32) if "rank_ic" in metrics else None
    return_order = _prepare_return_order(returns) if rank_ic is not None else None
    if portfolio_config is not None:
        if mask is not None:
            mask = mask.to(device=device, memory_format=torch.contiguous_format).contiguous()[start_idx:]
        net = torch.zeros((p, t), device=device, dtype=torch.float64)
        turnover = torch.zeros_like(net)
    wide_order = workspace = None
    if (rank_ic is not None and cross_triton._HAS_GLUON_RANK
            and grid_eval._PAIR_RANK_TILE_LIMIT < shape[1] <= grid_eval._RANK_TILE_LIMIT
            and (p if rank_cache is None else rank_cache.combinations) >= 4):
        from ._factor_metrics import daily_wide_factor_spearman

        if rank_cache is None:
            rank_cache = _GridRankCache(p)
        workspace = _grid_reuse_workspace(
            plan, shape, chunk, rank_ic=True, portfolio_config=portfolio_config,
            masked=mask is not None, portfolio_output_bytes=32 * p * t if portfolio_config else 0,
        )
        wide_order = rank_cache.prepare(returns, workspace, vram_safety_margin_mb, peak_vram_mb)
    if fixed_ranks is not None and online is None:
        workspace = workspace or _grid_reuse_workspace(
            plan, shape, chunk, rank_ic=rank_ic is not None, portfolio_config=portfolio_config,
            masked=mask is not None, portfolio_output_bytes=32 * p * t if portfolio_config else 0,
        )
        plan, prepared = fixed_ranks.apply(plan, config, prepared, workspace,
                                           vram_safety_margin_mb, peak_vram_mb)
    cache = prefix_cache
    reuse = None
    finished = False
    try:
        if online is None and config.reuse_param_subgraphs:
            if cache is None and p > chunk:
                cache = _GridPrefixCache()
            if cache is not None and cache is prefix_cache:
                cache.bind(expr, config, device, vectors)
            post_bytes = 4 * 8 * p * t if portfolio_config is not None else 0
            workspace = partial(_grid_reuse_workspace, plan, shape, rank_ic=rank_ic is not None,
                                portfolio_config=portfolio_config, masked=mask is not None,
                                portfolio_output_bytes=post_bytes)
            reuse = _grid_reuse(plan, config, device, p, vectors, cache=cache, next_params=next_params,
                                workspace=workspace, memory_limits=(vram_safety_margin_mb, peak_vram_mb))
        if reuse is None and cache is not None:
            cache.clear()
        for start in range(0, p, chunk):
            stop = min(start + chunk, p)
            if online is not None:
                _run_online_ic(online, config, prepared, bindings, start, stop, returns, ic[start:stop])
                continue
            factor = _grid_chunk(plan, config, prepared, bindings, start, stop, reuse=reuse)
            if ic is not None:
                _daily_pearson(factor, returns, ic[start:stop])
            if wide_order is not None:
                daily_wide_factor_spearman(factor, returns, rank_ic[start:stop], wide_order)
            elif rank_ic is not None:
                _daily_spearman(factor, returns, rank_ic[start:stop], return_order=return_order)
            if portfolio_config is not None:
                daily, traded = _portfolio_series(factor[:, start_idx:], returns[start_idx:], portfolio_config, mask)
                net[start:stop, start_idx:].copy_(daily)
                turnover[start:stop, start_idx:].copy_(traded)
                del daily, traded
            del factor
        finished = True
    finally:
        if cache is not None and (cache is not prefix_cache or not finished):
            cache.clear()
    portfolio = None
    if portfolio_config is not None:
        portfolio = _portfolio_result(net, turnover, portfolio_config.annual_periods, {"all": (start_idx, t)} | aligned)
    # A caller can reuse or mutate its input vectors after evaluation.
    host_vectors = tuple(_host_grid_parameter(value) for value in vectors.values()) if capture_param_metadata else ()
    return GridSearchResult(
        ic, rank_ic,
        _summarize(ic, aligned) if ic is not None else None,
        _summarize(rank_ic, aligned) if rank_ic is not None else None,
        start_idx, chunk, portfolio,
        tuple(vectors) if capture_param_metadata else (), host_vectors, tuple(aligned), tuple(metrics),
    )


@dataclass(frozen=True)
class EvalFactorsResult(SingleDeviceGridReport):
    """Single-GPU factor scores indexed by the caller's factor names."""

    names: tuple[str, ...]
    ic: torch.Tensor | None
    rank_ic: torch.Tensor | None
    ic_slices: dict[str, SliceMetrics] | None
    rank_ic_slices: dict[str, SliceMetrics] | None
    portfolio: BacktestResult | None
    summary: torch.Tensor
    slice_names: tuple[str, ...]
    metric_names: tuple[str, ...]
    effective_start_indices: tuple[int, ...]
    cache_stats: dict[str, int | float]

    @property
    def param_names(self) -> tuple[str, ...]:
        return ("factor",)

    @property
    def param_values(self) -> tuple[tuple[str, ...], ...]:
        return (self.names,)

    @property
    def daily_ic(self) -> torch.Tensor | None:
        return self.ic

    @property
    def daily_rank_ic(self) -> torch.Tensor | None:
        return self.rank_ic


def _factor_tensors(plan):
    yield from plan.inputs.values()
    for stage in plan.stages:
        if isinstance(stage, FusedStage):
            yield from (clock.bar_close_mask for clock in stage.lowered.timeframes)
        elif isinstance(stage, StandaloneStage):
            for name in ("group_id", "exposures"):
                if name in stage.attrs:
                    yield stage.attrs[name]


def _prepare_factor_plans(factors, data, returns, config, warmup, slices):
    from ._factor_cse import tensor_identity_token

    built = tuple(value(data) if callable(value) else value for value in factors.values())
    plans, prepared, starts, guards = [], [], [], []
    normalized, versions = {}, {}
    shape, device = tuple(returns.shape), returns.device
    for name, expr in zip(factors, built, strict=True):
        if not isinstance(expr, Expr):
            raise TypeError(f"Factor {name!r} must be an Expr or a callable returning an Expr")
        plan = _partition(expr, config)
        if plan.param_slots:
            raise ValueError(f"Factor {name!r} is parameterized; use grid_search()")
        actual_shape, actual_device, batch = _validate_plan_inputs(plan)
        if actual_shape != shape or actual_device != device or batch is not None:
            raise ValueError(f"Factor {name!r} must match the single CUDA [T, N] forward_returns panel")
        start = _max_lookback(plan.graph, plan.root_gids, {}) if warmup is None else warmup
        if start >= shape[0]:
            raise ValueError(f"Factor {name!r} cannot pass the warmup of {start} bars")
        for label, (_, end) in slices.items():
            if end <= start:
                raise ValueError(f"Slice {label!r} for factor {name!r} ends within the warmup of {start} bars")
        views = {}
        for gid, tensor in plan.inputs.items():
            token = tensor_identity_token(tensor)
            if token not in normalized:
                normalized[token] = tensor.to(dtype=torch.float32, memory_format=torch.contiguous_format).contiguous()
            views[gid] = normalized[token]
        current = {}
        for tensor in _factor_tensors(plan):
            identity = id(tensor)
            if identity not in versions:
                try:
                    versions[identity] = tensor._version
                except RuntimeError:  # Inference tensors do not expose a version counter.
                    versions[identity] = None
            if versions[identity] is not None:
                current[identity] = (tensor, versions[identity])
        plans.append(plan)
        prepared.append((shape, device, views, None))
        starts.append(start)
        guards.append(tuple(current.values()))
    return plans, prepared, tuple(starts), guards


def _execute_factor_plan(plan, config, prepared, stage_keys, cache):
    if cache is None:
        return _execute_plan(plan, config, _execute_stage, prepared=prepared)
    keys_iter = iter(stage_keys)

    def execute(stage, env, shape, device, config):
        keys = next(keys_iter)
        outputs = cache.lookup(keys)
        if outputs is None:
            outputs = _execute_stage(stage, env, shape, device, config)
            cache.admit(keys, outputs)
        return outputs

    return _execute_plan(plan, config, execute, prepared=prepared)


_RECURSIVE_FACTOR_OPS = frozenset({
    "ema", "ewm_mean", "ewm_var", "rsi", "atr", "ffill", "cummax", "drawdown",
})
_PREFIX_SENSITIVE_FACTOR_OPS = frozenset({
    "rolling_mean", "rolling_std", "mean_projection", "std_projection", "rolling_sum", "decay_linear",
})


def _factor_chunk_axis(plan):
    if any(node.op in _RECURSIVE_FACTOR_OPS for node in plan.graph):
        return None, "a recursive operator requires complete history"
    if any("timeframe" in node.attrs or node.op in _PREPROCESS_OPS for node in plan.graph):
        return None, "timeframe and cross-sectional preprocessing require full-panel execution"
    uses_prefix = any(
        node.op == "trange"
        or (node.op in _PREFIX_SENSITIVE_FACTOR_OPS and node.attrs["window"] > 1)
        or (node.op in ("rolling_cov", "rolling_corr") and node.attrs["window"] >= rolling_triton._LARGE_WINDOW)
        for node in plan.graph
    )
    if uses_prefix:
        # Sliding accumulators can round differently when seeded at a new row.
        # A column-separable graph can retain the original time axis instead.
        if any(node.category == OpCategory.CROSS_SECTIONAL for node in plan.graph):
            return None, "rolling accumulators require complete history and the graph couples asset columns"
        return "columns", None
    return "time", None


def _factor_scores(factor, returns, ic, rank_ic, order):
    from ._factor_metrics import daily_wide_factor_spearman, prepare_wide_return_order

    factor = factor.unsqueeze(0)
    if ic is not None:
        _daily_pearson(factor, returns, ic)
    if rank_ic is not None:
        if returns.shape[1] <= grid_eval._PAIR_RANK_TILE_LIMIT:
            _daily_spearman(factor, returns, rank_ic, return_order=order)
        else:
            if order is None:
                order = prepare_wide_return_order(returns)
            daily_wide_factor_spearman(factor, returns, rank_ic, order)


def _factor_order_slice(order, start, stop):
    if order is None:
        return None
    return type(order)(*(getattr(order, field.name)[start:stop] for field in fields(order)))


def _factor_chunk_length(total, room, workspace):
    low, high = 64, total - 1
    while low <= high:
        middle = (low + high) // 2
        if workspace(middle) <= room:
            low = middle + 1
        else:
            high = middle - 1
    return high if high >= 64 else 0


def _score_factor_in_chunks(plan, config, prepared, returns, ic, rank_ic, order, room, name):
    shape, device, inputs, _ = prepared
    t, n = shape
    panel = t * n * 4
    axis, reason = _factor_chunk_axis(plan)
    error = f"Insufficient CUDA memory for factor {name!r}"
    if axis is None:
        raise torch.OutOfMemoryError(f"{error}: {reason}")
    safe = room * 7 // 10
    needs_rank = rank_ic is not None
    rank_sort_planes = 5 if needs_rank and order is None else 0
    if axis == "time":
        halo = _max_lookback(plan.graph, plan.root_gids, {})

        def workspace(rows):
            return (_grid_reuse_workspace(plan, (min(t, rows + halo), n), 1, rank_ic=needs_rank)
                    + (2 * min(t, rows + halo) + rank_sort_planes * rows) * n * 4)

        chunk = _factor_chunk_length(t, safe, workspace)
        if not chunk:
            raise torch.OutOfMemoryError(f"{error}: a 64-row block plus {halo} rows of lookback cannot fit")
        for start in range(0, t, chunk):
            stop = min(start + chunk, t)
            lo = max(0, start - halo)
            sliced = {gid: tensor[lo:stop] for gid, tensor in inputs.items()}
            factor = _execute_plan(plan, config, _execute_stage, prepared=((stop - lo, n), device, sliced, None))
            _factor_scores(factor[start - lo:], returns[start:stop],
                           None if ic is None else ic[:, start:stop],
                           None if rank_ic is None else rank_ic[:, start:stop],
                           _factor_order_slice(order, start, stop))
            del factor
        return axis

    def workspace(columns):
        return (_grid_reuse_workspace(plan, (t, columns), 1)
                + len(inputs) * t * columns * 4 + panel)

    chunk = _factor_chunk_length(n, safe, workspace)
    # Rolling kernels can replay an entire lane block in compensated mode.
    # Preserve that grouping across every asset tile boundary.
    alignment = max(config.block_n, rolling_triton._LARGE_BLOCK)
    chunk -= chunk % alignment
    if not chunk:
        raise torch.OutOfMemoryError(
            f"{error}: a {max(64, alignment)}-column block with complete history cannot fit"
        )
    metric_row_bytes = (1 + _rank_ic_scratch_planes(n, needs_rank) + rank_sort_planes) * n * 4
    metric_rows = min(t, (safe - panel - _rank_workspace_bytes(plan, n, needs_rank)) // metric_row_bytes)
    if metric_rows < 1:
        raise torch.OutOfMemoryError(f"{error}: complete cross-sectional metric workspace cannot fit")
    factor = torch.empty_like(returns)
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        sliced = {gid: tensor[:, start:stop].contiguous() for gid, tensor in inputs.items()}
        result = _execute_plan(plan, config, _execute_stage, prepared=((t, stop - start), device, sliced, None))
        factor[:, start:stop].copy_(result)
        del result, sliced
    _score_factor_rows(factor, returns, ic, rank_ic, order, metric_rows)
    return axis


def _score_factor_rows(factor, returns, ic, rank_ic, order, rows):
    for start in range(0, len(returns), rows):
        stop = min(start + rows, len(returns))
        _factor_scores(factor[start:stop], returns[start:stop],
                       None if ic is None else ic[:, start:stop],
                       None if rank_ic is None else rank_ic[:, start:stop],
                       _factor_order_slice(order, start, stop))


def _factor_window_groups(starts, device):
    grouped = {}
    for index, start in enumerate(starts):
        grouped.setdefault(start, []).append(index)
    if len(grouped) == 1:
        return ((next(iter(grouped)), None),)
    return tuple((start, torch.tensor(indices, device=device)) for start, indices in grouped.items())


def _factor_aligned_windows(windows, warmup):
    return {name: (max(start, warmup), end) for name, (start, end) in windows.items()}


def _merge_factor_fields(groups, results, size, kind):
    outputs = []
    for field in fields(kind):
        first = getattr(results[0], field.name)
        merged = first.new_empty((size, *first.shape[1:]))
        for (_, indices), result in zip(groups, results, strict=True):
            merged.index_copy_(0, indices, getattr(result, field.name))
        outputs.append(merged)
    return kind(*outputs)


def _factor_slice_summaries(daily, windows, groups):
    if daily is None:
        return None
    if len(groups) == 1:
        return _summarize(daily, _factor_aligned_windows(windows, groups[0][0]))
    summary = [_summarize(daily.index_select(0, indices), _factor_aligned_windows(windows, start))
               for start, indices in groups]
    return {name: _merge_factor_fields(groups, [result[name] for result in summary], len(daily), SliceMetrics)
            for name in windows}


def _factor_portfolio_summary(net, turnover, annual_periods, windows, groups):
    def summarize(returns, traded, start):
        aligned = {"all": (start, net.shape[1])} | _factor_aligned_windows(windows, start)
        return _portfolio_result(returns, traded, annual_periods, aligned)

    if len(groups) == 1:
        return summarize(net, turnover, groups[0][0])
    results = [summarize(net.index_select(0, indices), turnover.index_select(0, indices), start)
               for start, indices in groups]
    equity, cum_pnl = torch.empty_like(net), torch.empty_like(net)
    for (_, indices), result in zip(groups, results, strict=True):
        equity.index_copy_(0, indices, result.equity_curve)
        cum_pnl.index_copy_(0, indices, result.cum_pnl)
    summary = {name: _merge_factor_fields(groups, [result.summary[name] for result in results],
                                          len(net), BacktestMetrics)
               for name in results[0].summary}
    return BacktestResult(equity, cum_pnl, net, turnover, summary)


def _factor_summary(names, metrics, windows, ic_slices, rank_ic_slices, portfolio, returns):
    if not windows:
        return returns.new_empty((len(names), 0, len(metrics)))
    scores = []
    for name in windows:
        columns = []
        for metric in metrics:
            if metric == "ic":
                columns.append(ic_slices[name].ic_mean)
            elif metric == "rank_ic":
                columns.append(rank_ic_slices[name].ic_mean)
            else:
                columns.append(portfolio.summary[name].sharpe)
        scores.append(torch.stack(columns, dim=-1))
    return torch.stack(scores, dim=1)


_UNSET_RANK_ORDER = object()


def _prepare_factor_rank_order(returns: torch.Tensor, *, margin: int | None, required: bool):
    from ._factor_metrics import prepare_wide_return_order

    device = returns.device
    if not required and 5 * returns.nbytes > _device_room(device, _grid_memory(device), margin):
        return None
    try:
        return (_prepare_return_order(returns) if returns.shape[1] <= grid_eval._PAIR_RANK_TILE_LIMIT
                else prepare_wide_return_order(returns))
    except torch.OutOfMemoryError:
        if required:
            raise
    torch.cuda.empty_cache()
    return None


@torch.no_grad()
def eval_factors(
    factors: Mapping[str, Expr | Callable[..., Expr]],
    forward_returns: torch.Tensor,
    *,
    data=None,
    metrics: Sequence[str] = ("ic", "rank_ic"),
    slices: Mapping[str, slice | tuple[int, int] | tuple[str, str]] | None = None,
    dates: np.ndarray | None = None,
    warmup_bars: int | None = None,
    config: CompileConfig | None = None,
    portfolio_config: PortfolioConfig | None = None,
    tradable_mask: torch.Tensor | None = None,
    reuse_factor_stages: bool | Literal["auto"] = "auto",
    cache_vram_mb: int | None = None,
    vram_safety_margin_mb: int | None = None,
    _rank_order=_UNSET_RANK_ORDER,
) -> EvalFactorsResult:
    """Evaluate named factors sequentially on one CUDA device.

    Builders receive `data`. Daily scores retain the full time axis. Slice
    summaries and portfolio accounting start after each factor's own lookback
    unless `warmup_bars` overrides it. The compact summary axes are factor,
    slice and metric, in caller order. Portfolio summary columns contain Sharpe.
    Date slices use explicit `dates` or the calendar from `data`.
    Stage reuse is scoped to this call. Keep input tensors unchanged until the
    evaluation's CUDA work has completed.
    """
    from ._factor_cse import FactorStageCache, schedule_factor_order, stage_output_costs, stage_output_keys

    if not isinstance(factors, Mapping) or not factors or any(not isinstance(name, str) or not name for name in factors):
        raise ValueError("factors must be a nonempty mapping with nonempty string names")
    if not isinstance(reuse_factor_stages, bool) and reuse_factor_stages != "auto":
        raise ValueError("reuse_factor_stages must be True, False, or 'auto'")
    for value, name in ((warmup_bars, "warmup_bars"), (cache_vram_mb, "cache_vram_mb"),
                        (vram_safety_margin_mb, "vram_safety_margin_mb")):
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if not isinstance(metrics, Sequence) or isinstance(metrics, str):
        raise ValueError("metrics must be a sequence of metric names")
    metrics = tuple(metrics)
    _grid_metrics(metrics)
    if not (isinstance(forward_returns, torch.Tensor) and forward_returns.is_cuda and forward_returns.ndim == 2
            and forward_returns.dtype == torch.float32 and forward_returns.layout == torch.strided and
            all(forward_returns.shape)):
        raise ValueError("forward_returns must be a nonempty CUDA float32 [T, N] panel")
    config = CompileConfig() if config is None else config
    if not isinstance(config, CompileConfig):
        raise TypeError("config must be a CompileConfig")
    names = tuple(factors)
    returns = forward_returns.contiguous()
    shape, device = tuple(returns.shape), returns.device
    def load_dates():
        return data.get("dates") if isinstance(data, Mapping) else getattr(data, "dates", None)

    windows = _resolve_slices(slices, shape[0], dates, load_dates=load_dates)
    portfolio_config = _configure_grid_portfolio(metrics, portfolio_config, tradable_mask, forward_returns)
    mask = _grid_mask(tradable_mask, shape)
    if mask is not None:
        mask = mask.to(device=device, memory_format=torch.contiguous_format).contiguous()
    plans, prepared, starts, guards = _prepare_factor_plans(factors, data, returns, config, warmup_bars, windows)

    daily_shape = (len(names), shape[0])
    ic = returns.new_empty(daily_shape) if "ic" in metrics else None
    rank_ic = returns.new_empty(daily_shape) if "rank_ic" in metrics else None
    if rank_ic is None:
        rank_order = None
    elif _rank_order is not _UNSET_RANK_ORDER:
        rank_order = _rank_order
    else:
        rank_order = _prepare_factor_rank_order(
            returns, margin=vram_safety_margin_mb, required=portfolio_config is not None,
        )
    net = turnover = None
    if portfolio_config is not None:
        net = torch.zeros(daily_shape, device=device, dtype=torch.float64)
        turnover = torch.zeros_like(net)
    groups = _factor_window_groups(starts, device)

    # Leave room for uncached factor execution and metric scratch even when
    # all retained stage outputs are live at the same time.
    cache = None
    order = range(len(names))
    grouped_keys = flat_keys = ()
    memory_retries = 0
    chunked = Counter()
    enabled = reuse_factor_stages is not False and cache_vram_mb != 0 and len(names) > 1
    margin = vram_safety_margin_mb
    workspaces = tuple(
        _grid_reuse_workspace(plan, shape, 1, rank_ic=rank_ic is not None,
                              portfolio_config=portfolio_config, masked=mask is not None)
        for plan in plans
    )
    workspace = max(workspaces)
    memory = _grid_memory(device)
    available = _device_room(device, memory, margin)
    if enabled:
        room = max(0, available - workspace)
        budget = (min(45 * room // 100, 35 * memory[1] // 100) if cache_vram_mb is None else
                  min(cache_vram_mb * _MIB, room))
        if budget:
            tokens = {}
            grouped_keys = tuple(stage_output_keys(plan, config, tokens) for plan in plans)
            flat_keys = tuple(frozenset(key for stage in factor for key in stage) for factor in grouped_keys)
            uses = Counter(key for factor in flat_keys for key in factor)
            costs = {key: cost for plan, factor in zip(plans, grouped_keys, strict=True)
                     for stage, row in zip(factor, stage_output_costs(plan), strict=True)
                     for key, cost in zip(stage, row, strict=True) if uses[key] > 1}
            order = schedule_factor_order(flat_keys, costs, grouped_keys)
            cache = FactorStageCache(uses, budget, costs, future_factors=(flat_keys[index] for index in order))
    try:
        for position, index in enumerate(order):
            if any(tensor._version != version for tensor, version in guards[index]):
                raise RuntimeError(f"Inputs for factor {names[index]!r} changed during evaluation")
            keys = grouped_keys[index] if cache is not None else ()
            if position and position % 16 == 0:
                available = _device_room(device, _grid_memory(device), margin)
                if cache is not None:
                    cache.trim(min(budget, max(0, available + cache.current_bytes - workspace)))

            plan, inputs = plans[index], prepared[index]
            ic_out = None if ic is None else ic[index:index + 1]
            rank_ic_out = None if rank_ic is None else rank_ic[index:index + 1]

            def score_full():
                factor = _execute_factor_plan(plan, config, inputs, keys, cache)
                if rank_ic_out is not None and rank_order is None:
                    rank_bytes = max(0, _device_room(device, _grid_memory(device), margin)
                                     - _rank_workspace_bytes(plan, shape[1], True))
                    row_bytes = (5 + _rank_ic_scratch_planes(shape[1], True)) * shape[1] * 4
                    rows = min(max(1, shape[0] // 2), max(1, rank_bytes // row_bytes))
                    _score_factor_rows(factor, returns, ic_out, rank_ic_out, None, rows)
                else:
                    _factor_scores(factor, returns, ic_out, rank_ic_out, rank_order)
                if portfolio_config is not None:
                    start = starts[index]
                    eligible = None if mask is None else mask[start:]
                    daily, traded = _portfolio_series(
                        factor[None, start:], returns[start:], portfolio_config, eligible,
                    )
                    net[index, start:].copy_(daily[0])
                    turnover[index, start:].copy_(traded[0])

            over_budget = workspaces[index] > available
            fallback = portfolio_config is None and over_budget
            if fallback and _factor_chunk_axis(plan)[0] is None:
                # The estimate is conservative. Give the original kernel a
                # chance to fit when it cannot be safely divided.
                fallback = False
            if not fallback:
                had_cache = False
                try:
                    score_full()
                except torch.OutOfMemoryError:
                    had_cache = cache is not None and cache.current_bytes > 0
                    if portfolio_config is not None and not had_cache:
                        raise
                    fallback = True
                    memory_retries += 1
                if fallback and had_cache:
                    cache.trim(0)
                    torch.cuda.empty_cache()
                    try:
                        score_full()
                    except torch.OutOfMemoryError:
                        if portfolio_config is not None:
                            raise
                        memory_retries += 1
                    else:
                        fallback = False
            if fallback:
                if cache is not None:
                    cache.trim(0)
                if memory_retries:
                    torch.cuda.empty_cache()
                available = _device_room(device, _grid_memory(device), margin)
                axis = _score_factor_in_chunks(
                    plan, config, inputs, returns, ic_out, rank_ic_out, rank_order,
                    available, names[index],
                )
                chunked[axis] += 1
            if cache is not None:
                cache.finish_factor(flat_keys[index])
        stats = (cache.stats() if cache is not None else
                 {"stages_total": sum(len(plan.stages) for plan in plans), "stages_skipped": 0,
                  "stage_outputs_reused": 0, "hit_ratio": 0.0, "peak_cache_mb": 0.0,
                  "peak_cache_bytes": 0, "cache_evictions": 0, "evictions": 0, "budget_bytes": 0})
        stats.update(enabled=cache is not None, memory_retries=memory_retries,
                     shared_return_order=rank_order is not None,
                     time_chunked_factors=chunked["time"], column_chunked_factors=chunked["columns"])
    finally:
        if cache is not None:
            cache.clear()
    ic_slices = _factor_slice_summaries(ic, windows, groups)
    rank_ic_slices = _factor_slice_summaries(rank_ic, windows, groups)
    portfolio = None if portfolio_config is None else _factor_portfolio_summary(
        net, turnover, portfolio_config.annual_periods, windows, groups)
    summary = _factor_summary(names, metrics, windows, ic_slices, rank_ic_slices, portfolio, returns)
    return EvalFactorsResult(names, ic, rank_ic, ic_slices, rank_ic_slices, portfolio,
                             summary, tuple(windows), metrics, starts, stats)
