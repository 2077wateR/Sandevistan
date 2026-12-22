"""Compile an FP64 plan for runtime windows and optional parameter vectors."""

from dataclasses import replace

import torch

from . import runtime
from ._grid_tiles import FactorTiles
from ._runtime_period import RUNTIME_VALUES, RuntimePeriod
from .partition import FusedStage, RollingWindowStage


class PeriodGridPlan:
    def __init__(self, expr, periods, stats):
        self.periods = {p.name: p for p in periods}
        if not self.periods or len(self.periods) != len(periods):
            raise ValueError("A scalar period grid requires distinct, named slots")
        self.plan, self.config, self.prepared = runtime._grid_plan(expr, None, storage_dtype=torch.float64)
        plan = self.plan
        if len(plan.root_gids) != 1 or self.periods.keys() & {slot.name for slot in plan.param_slots}:
            raise ValueError("The period grid requires one factor and disjoint scalar and vector slots")
        declared = {value for node in plan.graph for value in node.attrs.values()
                    if isinstance(value, RUNTIME_VALUES)}
        if declared != set(self.periods.values()):
            raise ValueError("Runtime period declarations do not match the factor graph")
        self.stats = stats
        self.stats["periodPlanBuilds"] = self.stats.get("periodPlanBuilds", 0) + 1
        self.period_stages = self._period_stages(plan.stages)
        self.scalar_stages = {
            index: tuple((position, value.name) for position, value in enumerate(stage.lowered.param_values)
                         if isinstance(value, RUNTIME_VALUES))
            for index, stage in enumerate(plan.stages)
            if isinstance(stage, FusedStage) and any(isinstance(value, RUNTIME_VALUES)
                                                    for value in stage.lowered.param_values)
        }

    @staticmethod
    def _period_stages(stages):
        locations = {}
        for index, stage in enumerate(stages):
            attrs = {name: value for name, value in getattr(stage, "attrs", {}).items()
                     if isinstance(value, RuntimePeriod)}
            if attrs:
                locations[index] = attrs
            elif isinstance(stage, RollingWindowStage) and isinstance(stage.window, RuntimePeriod):
                locations[index] = {"window": stage.window}
        return locations

    def values(self, arguments):
        if arguments.keys() != self.periods.keys():
            raise ValueError("Scalar period binding does not match the plan")
        return {name: slot.bind(arguments[name]) for name, slot in self.periods.items()}

    def record_binding(self):
        self.stats["periodBinds"] = self.stats.get("periodBinds", 0) + 1

    def local(self, arguments, fixed_ranks, *, vectors=None):
        values = self.values(arguments)
        stages = list(self.plan.stages)
        for index, locations in self.period_stages.items():
            stage = stages[index]
            attrs = {name: values[slot.name] for name, slot in locations.items()}
            if isinstance(stage, RollingWindowStage):
                stages[index] = replace(stage, **attrs)
            else:
                stages[index] = replace(stage, attrs={**stage.attrs, **attrs})
        for index, locations in self.scalar_stages.items():
            stage = stages[index]
            params = list(stage.lowered.param_values)
            for position, name in locations:
                params[position] = float(values[name])
            stages[index] = replace(stage, lowered=replace(stage.lowered, param_values=tuple(params)))
        plan, prepared = replace(self.plan, stages=tuple(stages)), self.prepared
        if fixed_ranks is not None:
            plan, prepared = fixed_ranks.apply(plan, self.config, prepared, storage_dtype=torch.float64)
        if vectors:
            batch, params, _ = runtime._parameter_vectors(plan, vectors, prepared[1], self.config)
        elif plan.param_slots:
            raise ValueError("Missing vector parameters for the period grid")
        else:
            batch, params = 1, {}
        self.record_binding()
        return FactorTiles(plan, self.config, prepared, params, batch)
