"""Streaming FP64 factor plans for Studio, with state scoped to a parameter batch."""

from functools import partial

import torch

from . import runtime as rt
from .codegen import _tile_states
from .partition import CompileConfig, FusedStage, RollingWindowStage

PARAM_BATCH = 16
DAY_BLOCK = 32


def day_blocks(length, start, *, block=None):
    """Warm up separately so the first score tile starts on the first trade day."""
    if block is None:
        block = DAY_BLOCK
    for first in range(0, start, block):
        yield first, min(start, first + block)
    for first in range(start, length, block):
        yield first, min(length, first + block)


def history_rows(stage):
    if isinstance(stage, RollingWindowStage):
        return stage.window if stage.operations[0] == "decay_linear" else stage.window - 1
    attrs = getattr(stage, "attrs", {})
    if getattr(stage, "op", None) == "shift":
        return attrs["periods"]
    return attrs.get("window", 1) - 1 + attrs.get("lag", 0)


def _factor_plan(expr):
    # Tiled evaluation carries history across blocks at standalone shift stages.
    return rt._grid_plan(expr, CompileConfig(fuse_shifts=False), storage_dtype=torch.float64)


class FactorTiles:
    """Keep just recurrence registers and the trailing inputs of finite windows."""

    def __init__(self, plan, config, prepared, params, batch):
        if not 1 <= batch <= PARAM_BATCH or config.compute_dtype != "float64":
            raise ValueError("Studio requires FP64 batches of at most 16 combinations")
        self.plan, self.config, self.batch = plan, config, batch
        (self.days, self.width), self.device, self.inputs, _ = prepared
        self.states = {}
        self.history = {}
        self.launch = partial(rt._execute_stage, batch=batch, params=params, storage_dtype=torch.float64)
        for stage in plan.stages:
            if isinstance(stage, RollingWindowStage) and stage.operations[0] == "decay_linear":
                self.states[id(stage)] = torch.zeros(
                    (batch if stage.is_batched else 1, 7, self.width), dtype=torch.float64, device=self.device,
                )
            if isinstance(stage, FusedStage) and stage.lowered.is_stateful:
                rows = batch if stage.lowered.is_batched else 1
                self.states[id(stage)] = torch.empty(
                    (rows, len(_tile_states(stage.lowered)), self.width), dtype=torch.float64, device=self.device,
                )

    @classmethod
    def prepare(cls, expr, vectors, *, fixed_ranks=None):
        plan, config, prepared = _factor_plan(expr)
        batch, params, _ = rt._parameter_vectors(plan, vectors, prepared[1], config)
        if fixed_ranks is not None:
            plan, prepared = fixed_ranks.apply(plan, config, prepared, storage_dtype=torch.float64)
        return cls(plan, config, prepared, params, batch)

    def _stage(self, first, stage, env, shape, device, config):
        state = self.states.get(id(stage))
        keep = history_rows(stage)
        if not keep:
            carry = (state, int(first != 0)) if state is not None else ()
            return self.launch(stage, env, shape, device, config, carry=carry)

        length, width = shape
        prefix = min(first, keep)
        extended = {}
        for gid in stage.input_gids:
            if gid in self.inputs:
                extended[gid] = self.inputs[gid][first - prefix:first + length]
            else:
                key = id(stage), gid
                value = env[gid]
                if prefix:
                    value = torch.cat((self.history[key], value), dim=-2)
                # Own the suffix. A narrow view would pin the entire previous block.
                self.history[key] = value[..., -keep:, :].clone(memory_format=torch.contiguous_format)
                extended[gid] = value
        if getattr(stage, "op", None) == "shift":
            value = extended[stage.input_gids[0]]
            if prefix == keep:
                return (value[..., :length, :].contiguous(),)
            shifted = value.new_full((*value.shape[:-2], length, width), torch.nan)
            gap = min(length, keep - prefix)
            if gap < length:
                shifted[..., gap:, :].copy_(value[..., :length - gap, :])
            return (shifted,)
        carry = (state,) if state is not None else ()
        return self.launch(stage, extended, (prefix + length, width), device, config, output_rows=length, carry=carry)

    def block(self, first, stop):
        if not 0 <= first < stop <= self.days or stop - first > DAY_BLOCK:
            raise ValueError("Invalid Studio date block")
        panels = {gid: value[first:stop] for gid, value in self.inputs.items()}
        prepared = ((stop - first, self.width), self.device, panels, None)
        factor = rt._execute_plan(self.plan, self.config, partial(self._stage, first),
                                  prepared=prepared, storage_dtype=torch.float64)
        if factor.dtype != torch.float64:
            raise TypeError("Studio factor lost FP64 precision")
        if factor.ndim == 2:
            factor = factor.unsqueeze(0).expand(self.batch, -1, -1)
        return factor
