"""Compile a bounded FP64 scalar-period template once per scoring window."""

from dataclasses import replace

import torch

from . import runtime
from ._grid_tiles import FactorTiles
from ._runtime_period import RuntimePeriod
from .partition import RollingWindowStage


class PeriodGridPlan:
    def __init__(self, expr, periods, stats):
        self.periods = {p.name: p for p in periods}
        if not self.periods or len(self.periods) != len(periods):
            raise ValueError("A scalar period grid requires distinct, named slots")
        self.plan, self.config, self.prepared = runtime._grid_plan(expr, None, storage_dtype=torch.float64)
        plan = self.plan
        if plan.param_slots or len(plan.root_gids) != 1 or plan.root_gids[0] in plan.batched_gids:
            raise ValueError("The scalar period grid requires one unbatched factor")
        declared = {value for node in plan.graph for value in node.attrs.values()
                    if isinstance(value, RuntimePeriod)}
        if declared != set(self.periods.values()):
            raise ValueError("Runtime period declarations do not match the factor graph")
        self.stats = stats
        self.stats["periodPlanBuilds"] = self.stats.get("periodPlanBuilds", 0) + 1
        self.period_stages = self._period_stages(plan.stages)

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

    def local(self, arguments, fixed_ranks):
        values = self.values(arguments)
        stages = list(self.plan.stages)
        for index, locations in self.period_stages.items():
            stage = stages[index]
            attrs = {name: values[slot.name] for name, slot in locations.items()}
            if isinstance(stage, RollingWindowStage):
                stages[index] = replace(stage, **attrs)
            else:
                stages[index] = replace(stage, attrs={**stage.attrs, **attrs})
        plan, prepared = replace(self.plan, stages=tuple(stages)), self.prepared
        if fixed_ranks is not None:
            plan, prepared = fixed_ranks.apply(plan, self.config, prepared, storage_dtype=torch.float64)
        self.record_binding()
        return FactorTiles(plan, self.config, prepared, {}, 1)
