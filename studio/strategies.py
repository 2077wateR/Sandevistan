"""Named Studio strategies with validated, independently editable grids."""

from dataclasses import dataclass

from .templates import default_config
from .world_alpha import WORLD_ALPHA


@dataclass(frozen=True)
class Strategy:
    id: str
    code: str
    axes: tuple

    def check_grid(self, params):
        # Cartesian IDs are part of Studio's storage and resume contract.
        if tuple(params) != tuple(name for name, _ in self.axes):
            raise ValueError(f"{self.id} 的参数轴与策略库不一致")
        for name, allowed in self.axes:
            low, high = min(allowed), max(allowed)
            if not all(low <= value <= high for value in params[name]):
                raise ValueError(f"{name} 超出 {self.id} 已登记的范围 [{low}, {high}]")


_STRATEGIES = {
    key: Strategy(key, code.lstrip("\n"), tuple(axes.items())) for key, (code, axes) in WORLD_ALPHA.items()
}


def strategy_ids():
    return tuple(_STRATEGIES)


def get_strategy(identifier):
    if not isinstance(identifier, str) or identifier.lower() not in _STRATEGIES:
        raise ValueError(f"未找到策略库条目 {identifier!r}")
    return _STRATEGIES[identifier.lower()]


def strategy_settings(identifier, *, axes=None, config=None):
    """Make a Studio configuration from a strategy ID and optional axis overrides."""
    strategy = get_strategy(identifier)
    axes = {} if axes is None else dict(axes)
    config = {} if config is None else dict(config)
    if unknown := axes.keys() - dict(strategy.axes).keys():
        raise ValueError(f"未知参数轴 {', '.join(sorted(unknown))}")
    if config.keys() & {"strategyId", "code", "axes"}:
        raise ValueError("策略公式和参数轴由策略库提供")
    grid = [{"name": name, "values": list(axes.get(name, values))} for name, values in strategy.axes]
    return default_config() | {
        "name": f"Alpha{strategy.id[5:]}",
        "runtimePeriods": bool(grid),
        "warmupBars": 257,
    } | config | {"strategyId": strategy.id, "code": strategy.code, "axes": grid}


def strategy_templates():
    keys = ("name", "strategyId", "code", "axes", "runtimePeriods", "warmupBars")
    return [
        {key: settings[key] for key in keys} | {"description": "World Alpha"}
        for settings in map(strategy_settings, strategy_ids())
    ]
