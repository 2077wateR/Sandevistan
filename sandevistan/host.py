"""Evaluate CUDA factor graphs and export their results to host tensors."""

from functools import partial

import torch

from . import _cuda_graph
from .ir import Expr
from .partition import CompileConfig, Exprs, _normalize_roots, _partition
from .runtime import _execute_plan, _execute_stage, _prepare_inputs, _validate_plan_inputs


def _plan_groups(roots, batch_size, config):
    plans = [
        _partition(roots[start:start + batch_size], config, allow_inputless=True)
        for start in range(0, len(roots), batch_size)
    ]
    if any(plan.param_slots for plan in plans):
        raise ValueError("Parameterized expressions require compute_grid() or grid_search()")
    metadata = [_validate_plan_inputs(plan) if plan.inputs else None for plan in plans]
    supplied = [info for info in metadata if info is not None]
    if not supplied:
        raise ValueError("An expression must reference at least one input tensor")
    shape, device, _ = supplied[0]
    if any(info[1] != device for info in supplied):
        raise ValueError("All input tensors must be on the same CUDA device")
    if any(info[0] != shape for info in supplied):
        raise ValueError("All input tensors must have the same [T, N] shape")
    if len({info[2] for info in supplied if info[2] is not None}) > 1:
        raise ValueError("Prebatched cross-sectional inputs must have the same batch size")
    # An input-free group of roots uses the same panel shape as the input-bearing roots.
    metadata = [
        info if info is not None else _validate_plan_inputs(plan, validated=(shape, device, None))
        for plan, info in zip(plans, metadata)
    ]
    return plans, metadata, device


def _execute_group(plan, config, metadata):
    prepared = _prepare_inputs(plan, metadata)
    batch = metadata[2]
    launch = _execute_stage if batch is None else partial(_execute_stage, batch=batch)
    return _execute_plan(plan, config, launch, prepared=prepared)


def _copy_async(groups, config, device):
    compute_stream = torch.cuda.current_stream(device)
    copy_stream = torch.cuda.Stream(device=device)
    previous = None
    try:
        for plan, metadata, buffers in groups:
            outputs = _execute_group(plan, config, metadata)
            ready = compute_stream.record_event()
            # Two groups suffice for overlap. Retire the older D2H before queuing
            # this one so a fast submitter cannot accumulate GPU staging buffers.
            if previous is not None:
                previous.synchronize()
            copy_stream.wait_event(ready)
            with torch.cuda.stream(copy_stream):
                for target, value in zip(buffers, outputs):
                    value.record_stream(copy_stream)
                    target.copy_(value, non_blocking=True)
            del value, outputs
            previous = copy_stream.record_event()
    finally:
        # Keep all pinned destinations alive through DMA even if a launch fails.
        copy_stream.synchronize()


def _copy_graph(groups, config, device, non_blocking):
    # Consume the static outputs before the graph can be replayed or evicted.
    # Copies share the current stream so the cache's completion event covers DMA.
    try:
        for plan, info, buffers in groups:
            def consume(values):
                for target, value in zip(buffers, values, strict=True):
                    target.copy_(value, non_blocking=non_blocking)
                return buffers

            if _cuda_graph.run(plan, config, info, _execute_plan, _execute_stage, consume=consume) is None:
                consume(_execute_group(plan, config, info))
    finally:
        if non_blocking:
            torch.cuda.current_stream(device).synchronize()


@torch.no_grad()
def compute_to_host(
    exprs: Exprs,
    *,
    pin_memory: bool = True,
    async_copy: bool = True,
    config: CompileConfig | None = None,
    batch_size: int | None = None,
) -> torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...] | dict[str, torch.Tensor]:
    """Evaluate factors on the current CUDA stream and return ready CPU tensors.

    The default evaluates all roots together to share common subexpressions.
    Set ``batch_size`` to limit the number of roots per graph, or to 1 for
    sequential evaluation. With pinned memory and asynchronous copies enabled,
    each group can transfer on a dedicated stream during the next computation.
    With pageable memory, copies are synchronous. CPU memory for all returned
    float32 tensors is allocated up front, including when execution is batched.
    The return structure and order match :func:`compute`.

    With CUDA Graphs enabled, copy captured outputs on the current stream so
    replay can safely reuse the same device addresses.
    """
    if not isinstance(pin_memory, bool) or not isinstance(async_copy, bool):
        raise TypeError("pin_memory and async_copy must be bool")
    if batch_size is not None and (isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1):
        raise ValueError("batch_size must be a positive integer or None")
    roots, output_type, keys = _normalize_roots(exprs)
    config = CompileConfig() if config is None else config
    plans, metadata, device = _plan_groups(roots, batch_size or len(roots), config)

    with torch.cuda.device(device):
        groups = []
        for plan, info in zip(plans, metadata):
            shape, _, batch = info
            buffers = tuple(
                torch.empty((batch, *shape) if gid in plan.batched_gids else shape,
                            dtype=torch.float32, device="cpu", pin_memory=pin_memory)
                for gid in plan.root_gids
            )
            groups.append((plan, info, buffers))
        if config.use_cuda_graph:
            _copy_graph(groups, config, device, pin_memory and async_copy)
        elif pin_memory and async_copy:
            _copy_async(groups, config, device)
        else:
            for plan, info, buffers in groups:
                outputs = _execute_group(plan, config, info)
                for target, value in zip(buffers, outputs):
                    target.copy_(value)
                del value, outputs

    values = tuple(buffer for _, _, buffers in groups for buffer in buffers)
    if output_type is Expr:
        return values[0]
    if output_type is dict:
        return dict(zip(keys, values))
    if output_type is list:
        return list(values)
    return values
