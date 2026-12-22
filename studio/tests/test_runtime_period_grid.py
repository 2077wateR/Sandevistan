"""Check the three runtime periods used by the Alpha031 prototype."""

import pytest
import torch

import sandevistan as sdv
from sandevistan import runtime
from sandevistan._fixed_ranks import FixedRanks
from sandevistan._grid_tiles import FactorTiles, day_blocks
from sandevistan._period_grid import PeriodGridPlan
from sandevistan._remote_program import RuntimeArgument
from sandevistan._runtime_period import RuntimePeriod, RuntimeScalar
from studio.engine import validate
from studio.templates import default_config

PERIODS = (
    RuntimePeriod("momentum_lag", 1, 20),
    RuntimePeriod("volume_mean", 15, 24),
    RuntimePeriod("corr", 7, 16),
)


def factor(close, low, volume, lag, mean, corr):
    fixed = sdv.cs_rank(close - sdv.delay(close, 10), ties="average")
    momentum = sdv.cs_rank(close - sdv.delay(close, lag), ties="average")
    correlation = sdv.rolling_corr(sdv.rolling_mean(volume, mean), low, corr)
    return sdv.delay(fixed + momentum + sdv.sign(sdv.cs_scale(correlation)), 1)


def test_period_slots_stay_distinct_from_equal_literal_and_validate_bounds():
    close, low, volume = torch.empty((3, 91, 61), dtype=torch.float64)
    expr = factor(close, low, volume, *PERIODS)
    plan = runtime._partition(expr)
    shifts = [stage.attrs["periods"] for stage in plan.stages if getattr(stage, "op", None) == "shift"]
    assert 10 in shifts and PERIODS[0] in shifts
    assert sdv.infer_lookback(expr) == 39
    assert PERIODS[0].bind(10) == 10
    for invalid in (0, 21, 10.0, True):
        with pytest.raises(ValueError, match="momentum_lag"):
            PERIODS[0].bind(invalid)


def test_stream_submission_opt_in_binds_only_supported_period_positions():
    code = ("v = rolling_mean(volume, volume_mean)\n"
            "r = finite_or_zero(rolling_corr(v, low, corr))\n"
            "fixed = cs_rank_avg(close - delay(close, 10))\n"
            "score = decay_linear(fixed, 10) + delay(close, momentum_lag) + sign(cs_scale(r))\n")
    axes = [{"name": p.name, "values": [p.minimum, p.maximum]} for p in PERIODS]
    cfg = default_config() | {"code": code, "axes": axes, "runtimePeriods": True, "warmupBars": 257}
    assert validate(cfg, stream=True).period_slots == PERIODS
    assert validate(cfg | {"runtimePeriods": False}, stream=True).period_slots is None
    with pytest.raises(ValueError, match="流式"):
        validate(cfg, stream=False)
    with pytest.raises(ValueError, match="窗口位置"):
        validate(cfg | {"code": code.replace("decay_linear(fixed, 10)", "decay_linear(fixed, momentum_lag)")},
                 stream=True)
    with pytest.raises(ValueError, match="整数"):
        validate(cfg | {"axes": [axes[0] | {"values": [1.0, 20.0]}, *axes[1:]]}, stream=True)


def test_native_runtime_abi_for_period_and_fp64_scalar():
    period = RuntimePeriod("d", 2, 20)
    scalar = RuntimeScalar("threshold", -1.0, 1.0)
    assert RuntimeArgument(period, "i64").bits(10) == 10
    assert RuntimeArgument(period, "fp64").bits(10) == 0x4024000000000000
    assert RuntimeArgument(scalar, "fp64").bits(-0.0) == 1 << 63
    with pytest.raises(ValueError, match="threshold"):
        scalar.bind(float("nan"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_same_period_drives_integer_window_and_fp64_division(monkeypatch):
    gen = torch.Generator(device="cuda").manual_seed(187)
    x = torch.randn(83, 75, dtype=torch.float64, device="cuda", generator=gen)
    x[9, 7:12] = torch.nan
    period = RuntimePeriod("window", 2, 12)
    scalar = RuntimeScalar("cutoff", -0.25, 0.125)

    def factor(window, cutoff):
        slow = sdv.rolling_sum(x, window) / window
        return sdv.where(slow < cutoff, sdv.rolling_std(x, window), sdv.decay_linear(x, window))

    def collect(tiles):
        return torch.cat([tiles.block(first, end) for first, end in day_blocks(tiles.days, 23)], dim=1)

    cases = [(2, -0.25), (12, 0.125), (5, 0.0), (12, -0.25), (2, -0.25)]
    reference = [collect(FactorTiles.prepare(factor(*values), {"i": [0]})) for values in cases]
    expr = factor(period, scalar)
    builds = []
    original = runtime._partition

    def counted(*args, **kwargs):
        builds.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(runtime, "_partition", counted)
    stats = {}
    plan = PeriodGridPlan(expr, (period, scalar), stats)
    cache = FixedRanks()
    for (window, cutoff), expected in zip(cases, reference, strict=True):
        actual = collect(plan.local({"window": window, "cutoff": cutoff}, cache))
        assert actual.dtype == expected.dtype == torch.float64
        assert torch.equal(actual.view(torch.int64), expected.view(torch.int64))
    assert builds == [expr]
    assert stats == {"periodPlanBuilds": 1, "periodBinds": len(cases)}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_bound_periods_reuse_one_local_plan_without_stale_cache(monkeypatch):
    gen = torch.Generator(device="cuda").manual_seed(62)
    close, low, volume = torch.randn(3, 107, 79, device="cuda", dtype=torch.float64, generator=gen)
    close[17, 3:5] = torch.nan
    volume[21, 1] = torch.inf
    expr = factor(close, low, volume, *PERIODS)
    original = runtime._partition
    builds = []

    def counted(*args, **kwargs):
        builds.append(args[0])
        return original(*args, **kwargs)

    def collect(tiles):
        return torch.cat([tiles.block(first, stop) for first, stop in day_blocks(tiles.days, 44)], dim=1)

    cases = [(9, 15, 7), (10, 24, 16), (11, 24, 7), (1, 15, 16), (20, 15, 16), (10, 24, 16)]
    expected = [collect(FactorTiles.prepare(factor(close, low, volume, *case), {"i": [0]}))
                for case in cases]
    monkeypatch.setattr(runtime, "_partition", counted)
    stats = {}
    plan, cache = PeriodGridPlan(expr, PERIODS, stats), FixedRanks()
    for case, reference in zip(cases, expected, strict=True):
        args = {period.name: value for period, value in zip(PERIODS, case, strict=True)}
        actual = collect(plan.local(args, cache))
        assert actual.dtype == reference.dtype == torch.float64
        assert torch.equal(actual.view(torch.int64), reference.view(torch.int64))
    assert builds == [expr]
    assert stats == {"periodPlanBuilds": 1, "periodBinds": len(cases)}
