"""Bounded reuse of identical, already-lowered rank stages in one market window."""

from collections import OrderedDict
from dataclasses import replace

import torch

from ._factor_cse import stage_output_keys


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

    def clear(self):
        self.entries.clear()

    def apply(self, plan, config, prepared, workspace=0, margin=None, peak=None):
        from .runtime import _device_room, _execute_plan, _execute_stage, _grid_memory

        shape, device, panels, batch = prepared
        if batch is not None or not config.reuse_param_subgraphs or any(x.is_inference() for x in plan.inputs.values()):
            return plan, prepared
        static = []
        available = set(plan.inputs)
        ranks = []
        for stage, names in zip(plan.stages, plan.stage_params, strict=True):
            if names or not available.issuperset(stage.input_gids):
                continue
            if getattr(stage, "op", None) == "cs_rank" and len(stage.output_gids) == 1:
                ranks.append((len(static), stage.output_gids[0]))
            static.append(stage)
            available.update(stage.output_gids)
        if not ranks:
            return plan, prepared
        # Limit retained FP32 panels separately from this call's transient workspace.
        # Under pressure, release entries and use the normal execution path.
        size = shape[0] * shape[1] * 4
        room = _device_room(device, _grid_memory(device), margin, peak) - workspace
        limit = min(24, (256 << 20) // size, (room // size + len(self.entries)) // 4)
        if limit < len(ranks) or room < size * len(ranks):
            self.clear()
            return plan, prepared
        while len(self.entries) > limit:
            self.entries.popitem(last=False)
        # Stage keys include tensor versions, exact scalar bits, fusion partners,
        # kernel layout and epilogues. Dynamic weight stages never enter this map.
        keys = stage_output_keys(replace(plan, stages=tuple(static)), config)
        inputs = panels.copy()
        missing = {}
        for index, gid in ranks:
            key = keys[index][0]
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
                computed = _execute_plan(prefix, config, _execute_stage,
                                         prepared=(shape, device, inputs, batch))
            except torch.OutOfMemoryError:
                self.clear()
                return plan, prepared
            for (gid, key), value in zip(missing.items(), computed, strict=True):
                inputs[gid] = value
                self.entries[key] = value
                if len(self.entries) > limit:
                    self.entries.popitem(last=False)
        return _needed(plan, plan.root_gids, inputs), (shape, device, inputs, batch)
