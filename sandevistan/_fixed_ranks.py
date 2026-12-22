"""Bounded reuse of identical rank and rolling stages in one market window."""

from collections import OrderedDict
from dataclasses import replace
from functools import partial

import torch

from . import _window_prefix
from ._factor_cse import stage_output_keys, tensor_identity_token
from .partition import RollingWindowStage


def _needed(plan, roots, inputs):
    """Prune only entire stages. Never re-lower an expression across a rank."""
    needed = set(roots) - inputs.keys()
    result = []
    for idx in reversed(range(len(plan.stages))):
        stage = plan.stages[idx]
        if not needed.isdisjoint(stage.output_gids):
            result.append(idx)
            needed.update(set(stage.input_gids) - inputs.keys())
    return replace(plan, stages=tuple(plan.stages[i] for i in reversed(result)),
                   stage_params=tuple(plan.stage_params[i] for i in reversed(result)), inputs=inputs)


class FixedRanks:
    """One immutable set of inputs, one CUDA stream, no cross-job tensor ownership."""

    def __init__(self):
        self.entries = OrderedDict()
        self.hits = 0
        self.prefixes = _window_prefix.Prefixes()

    def clear(self):
        self.entries.clear()
        self.prefixes.clear()

    def apply(self, plan, config, prepared, workspace=0, margin=None, peak=None, *, storage_dtype=torch.float32):
        from .runtime import _device_room, _execute_plan, _execute_stage, _grid_memory

        shape, device, panels, batch = prepared
        if batch is not None or not config.reuse_param_subgraphs or any(x.is_inference() for x in plan.inputs.values()):
            return plan, prepared
        static = []
        available = set(plan.inputs)
        fp64 = storage_dtype == torch.float64
        operations = ("cs_rank", "rolling_mean", "rolling_std") if fp64 else ("cs_rank",)
        # A long delay can directly slice a materialized input. Otherwise
        # every tile of every period has to copy the entire trailing history.
        from ._grid_tiles import DAY_BLOCK

        delayed = {stage.input_gids[0] for stage in plan.stages
                   if fp64 and getattr(stage, "op", None) == "shift" and not stage.is_batched
                   and stage.attrs["periods"] > DAY_BLOCK}
        candidates = []
        for stage, names in zip(plan.stages, plan.stage_params, strict=True):
            if names or not available.issuperset(stage.input_gids):
                continue
            window = fp64 and (isinstance(stage, RollingWindowStage) or not delayed.isdisjoint(stage.output_gids))
            if (window or (getattr(stage, "op", None) in operations and len(stage.output_gids) == 1)) and (
                not fp64 or set(plan.root_gids).isdisjoint(stage.output_gids)
            ):
                candidates.extend((len(static), j, gid) for j, gid in enumerate(stage.output_gids))
            static.append(stage)
            available.update(stage.output_gids)
        if not candidates:
            return plan, prepared
        # Limit retained panels separately from this call's transient workspace.
        # Under pressure, release entries and use the normal execution path.
        size = shape[0] * shape[1] * storage_dtype.itemsize
        room = _device_room(device, _grid_memory(device), margin, peak) - workspace
        panels_max, bytes_max = (48, 1 << 30) if fp64 else (24, 256 << 20)
        limit = min(panels_max, bytes_max // size, (room // size + len(self.entries)) // 4)
        if limit < len(candidates) or room < size * len(candidates):
            self.clear()
            return plan, prepared
        while len(self.entries) > limit:
            self.entries.popitem(last=False)
        # Stage keys include tensor versions, exact scalar bits, fusion partners,
        # kernel layout and epilogues. Dynamic weight stages never enter this map.
        keys = stage_output_keys(replace(plan, stages=tuple(static)), config)
        inputs = panels.copy()
        missing = {}
        for index, output, gid in candidates:
            key = storage_dtype, keys[index][output]
            if key in self.entries:
                self.entries.move_to_end(key)
                inputs[gid] = self.entries[key]
                self.hits += 1
            else:
                missing[gid] = key
        if missing:
            prefix = replace(_needed(plan, missing, inputs), root_gids=tuple(missing),
                             output_type=tuple, root_literals={})
            try:
                launch = partial(_execute_stage, storage_dtype=storage_dtype)
                if fp64:
                    launch = self._scan_launcher(static, keys, plan.inputs, room, launch)
                computed = _execute_plan(prefix, config, launch, prepared=(shape, device, inputs, batch),
                                         storage_dtype=storage_dtype)
            except torch.OutOfMemoryError:
                self.clear()
                return plan, prepared
            for (gid, key), value in zip(missing.items(), computed, strict=True):
                inputs[gid] = value
                self.entries[key] = value
                if len(self.entries) > limit:
                    self.entries.popitem(last=False)
        remaining = _needed(plan, plan.root_gids, inputs)
        if fp64:
            # A score bundle can hold up to sixteen plans. Keep just the
            # materialized boundary, not every ancestor evicted from the LRU.
            live = set(plan.root_gids)
            for stage in remaining.stages:
                live.update(stage.input_gids)
            inputs = {gid: value for gid, value in inputs.items() if gid in live}
            remaining = replace(remaining, inputs=inputs)
        return remaining, (shape, device, inputs, batch)

    def _scan_launcher(self, stages, keys, inputs, room, launch):
        sources = {gid: tensor_identity_token(value) for gid, value in inputs.items()}
        indices = {}
        for index, stage in enumerate(stages):
            indices[id(stage)] = index
            sources.update(zip(stage.output_gids, keys[index], strict=True))

        def run(stage, env, shape, device, config):
            spec = _window_prefix.describe(stage)
            if spec is not None:
                result = self.prefixes.run(indices[id(stage)], spec, sources, env, shape, config.block_n, room)
                if result is not None:
                    return result
            return launch(stage, env, shape, device, config)

        return run
