"""Bind scalar periods to one native FP64 program per market window."""

from copy import copy
from dataclasses import replace
from types import SimpleNamespace

import torch

from ._grid_tiles import PARAM_BATCH
from ._remote_plan import split_plan
from ._remote_program import RuntimeArgument
from ._remote_tiles import build_tiled_program
from ._runtime_period import RuntimePeriod


class RemotePeriodGrid:
    """Retain the compiled plan and substitute only launch-time integers.

    The Studio queue still owns order and result IDs. Each submitted row
    gets its own scalar arguments and cache signatures.
    """

    def __init__(self, resident, template, fwd, mask, start, portfolio):
        plan, config, prepared = template.plan, template.config, template.prepared
        self.period_plan = template
        self.resident = resident
        metrics = ("ic", "rank_ic", portfolio.mode)
        split = split_plan(plan, prepared, config, metrics, portfolio, single=True, native_inputs=True,
                           fixed_windows=True, allow_window_root=True, storage_dtype=torch.float64)
        data = SimpleNamespace(fwd_ret=fwd.contiguous(), tradable_mask=mask.contiguous())
        day_block = min(512, len(fwd) - start)
        program, slots, outputs = build_tiled_program(
            resident, plan, prepared, split, config, data, start, portfolio,
            optimize_scores=True, day_block=day_block,
        )
        if slots or not resident.fits(program, PARAM_BATCH):
            raise ValueError("The experimental scalar grid requires space for one native score batch")
        self.modules = tuple(resident.pending)
        resident.pending.clear()
        self.template, self.outputs = program, outputs
        self.locations = {
            index: tuple((place, arg) for place, arg in enumerate(launch.args)
                         if isinstance(arg, RuntimeArgument))
            for index, launch in enumerate(program._launches)
            if any(isinstance(arg, RuntimeArgument) for arg in launch.args)
        }
        actual = {arg.slot.name: arg.slot for locations in self.locations.values() for _, arg in locations}
        if actual != template.periods:
            raise ValueError("Some runtime periods did not reach a native launch")
        resident.stats["periodProgramBuilds"] = resident.stats.get("periodProgramBuilds", 0) + 1

    def bind(self, values):
        if self.resident.pending:
            raise RuntimeError("Cannot bind a scalar while another layout is pending")
        bound = self.period_plan.values(values)
        template = self.template
        program = copy(template)
        program._buffers = template._buffers.copy()
        program._launches = template._launches.copy()
        program._stages = template._stages.copy()
        for index, locations in self.locations.items():
            launch = template._launches[index]
            args = list(launch.args)
            for place, runtime_arg in locations:
                args[place] = runtime_arg.bits(bound[runtime_arg.slot.name])
            updated = replace(launch, args=tuple(args))
            program._launches[index] = updated
            if index in program._stages:
                _, inputs, outputs, rank = program._stages[index]
                program._stages[index] = updated, inputs, outputs, rank
        program._prefixes = {
            index: (bound[window.name] if isinstance(window, RuntimePeriod) else window, pos)
            for index, (window, pos) in template._prefixes.items()
        }
        self.resident.pending.extend(self.modules)
        self.period_plan.record_binding()
        return program, {}, self.outputs
