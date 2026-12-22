import pytest

from sandevistan._runtime_period import RuntimePeriod, RuntimeScalar
from studio.engine import validate
from studio.jobs import Scheduler
from studio.strategies import strategy_ids, strategy_settings


def test_builtin_world_alpha_catalog_validates_every_grid():
    assert len(strategy_ids()) == 82
    for identifier in strategy_ids():
        cfg = strategy_settings(identifier)
        formula = validate(cfg, stream=True)
        if identifier in {"alpha033", "alpha042"}:
            assert formula.period_slots is None and len(formula.combos) == 1
        else:
            assert len(formula.combos) == 2000
            assert {slot.name for slot in formula.period_slots} == formula.params.keys()
            assert formula.static == formula.params.keys()
    assert isinstance(validate(strategy_settings("alpha041"), stream=True).period_slots[0], RuntimeScalar)
    assert validate(strategy_settings("alpha004"), stream=True).period_slots == (RuntimePeriod("low_rank", 2, 2001),)


def test_catalog_config_preserves_parameter_order_and_rejects_conflicts():
    cfg = strategy_settings("Alpha031", axes={"momentum_lag": [11, 10], "volume_mean": [20], "corr": [12]})
    formula = validate(cfg, stream=True)
    assert cfg["strategyId"] == "alpha031"
    assert tuple(formula.combos[0]) == ("volume_mean", "corr", "momentum_lag")
    assert formula.combos[0] == {"volume_mean": 20, "corr": 12, "momentum_lag": 11}
    assert formula.combos[1]["momentum_lag"] == 10
    assert len(validate(strategy_settings("alpha031"), stream=True).combos) == 2000

    with pytest.raises(ValueError, match="超出"):
        validate(strategy_settings("alpha031", axes={"momentum_lag": [21]}), stream=True)
    with pytest.raises(ValueError, match="登记的公式"):
        validate(cfg | {"code": "score = close"}, stream=True)
    with pytest.raises(ValueError, match="未知参数轴"):
        strategy_settings("alpha031", axes={"unknown": [1]})


def test_submit_strategy_uses_studio_streaming_job(monkeypatch):
    scheduler = Scheduler()
    choices = [{"ordinal": 0}, {"ordinal": 0, "node": "configured-remote"}]
    monkeypatch.setattr(scheduler, "submit", lambda payload: payload)
    result = scheduler.submit_strategy("Alpha031", devices=choices, config={"feeBps": 2})
    assert result["devices"] == choices
    assert result["config"]["strategyId"] == "alpha031"
    assert result["config"]["feeBps"] == 2
    assert result["config"]["runtimePeriods"] is True
    assert result["stream"] is True
