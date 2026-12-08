"""Acceptance tests for v0.9 stateful exponential and path operators."""

import re

import numpy as np
import pandas as pd
import pytest
import torch
import triton

import sandevistan as sdv
from sandevistan import ops_triton
from sandevistan.codegen import _KERNEL_CACHE
from sandevistan.partition import FusedStage, _partition


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")


def _close(x, ref):
    np.testing.assert_allclose(x.cpu().numpy(), ref, atol=1e-5, rtol=1e-5, equal_nan=True)


@pytest.fixture(scope="module")
def market_panel():
    rng = np.random.default_rng(8249)
    x = rng.normal(200, 30, (2000, 512)).astype(np.float32)
    x[rng.random(x.shape) < 0.13] = np.nan
    x[:75, ::11] = np.nan
    x[511:583, ::7] = np.nan
    x[:, 0] = 7
    x[50:180, 0] = np.nan
    x[:, 2] = np.nan
    return torch.from_numpy(x).cuda(), pd.DataFrame(x)


@pytest.mark.parametrize("adjust", [True, False])
@pytest.mark.parametrize("ignore_na", [True, False])
@pytest.mark.parametrize("min_periods", [1, 40])
def test_ewm_pandas_matrix(market_panel, adjust, ignore_na, min_periods):
    x, reference = market_panel
    settings = dict(span=40, adjust=adjust, ignore_na=ignore_na, min_periods=min_periods)
    exprs = (sdv.ewm_mean(x, **settings), sdv.ewm_var(x, **settings), sdv.ewm_std(x, **settings),
             sdv.ewm_var(x, bias=True, **settings), sdv.ewm_std(x, bias=True, **settings))
    expected = reference.ewm(**settings)
    for actual, value in zip(sdv.compute(exprs), (expected.mean(), expected.var(), expected.std(),
                                                 expected.var(bias=True), expected.std(bias=True))):
        _close(actual, value.to_numpy())


@pytest.mark.parametrize("ignore_na", [True, False])
@pytest.mark.parametrize("alpha", [0.13, 1.0])
def test_alpha_and_gap_edges(ignore_na, alpha):
    values = np.array([np.nan, 5, np.nan, 9, np.nan, np.nan, 7, np.nan, 0, 3], np.float32)
    x = torch.from_numpy(values[:, None]).cuda()
    for adjust in (True, False):
        args = dict(alpha=alpha, adjust=adjust, ignore_na=ignore_na, min_periods=0)
        ref = pd.DataFrame(values).ewm(**args)
        observed = sdv.compute((sdv.ewm_mean(x, **args), sdv.ewm_std(x, **args), sdv.ewm_var(x, bias=True, **args)))
        for actual, expected in zip(observed, (ref.mean(), ref.std(), ref.var(bias=True))):
            _close(actual, expected.to_numpy())


def test_path_operators_and_fusion():
    values = np.array([[np.nan, -5, 0], [2, -4, np.nan], [np.nan, -6, 1],
                       [np.nan, np.nan, 0], [np.nan, -3, 0], [1, -4, 1], [4, -2, 0]], np.float32)
    x = torch.from_numpy(values).cuda()
    expected = pd.DataFrame(values)
    peak = sdv.cummax(x)
    exprs = (sdv.ffill(x), sdv.ffill(x, limit=2), peak, sdv.drawdown(x), sdv.diff(x), sdv.pct_change(x))
    (stage,) = _partition(exprs).stages
    assert isinstance(stage, FusedStage)
    assert sum(op == "cummax" for op, *_ in stage.lowered.nodes) == 1
    refs = (expected.ffill(), expected.ffill(limit=2), expected.cummax(),
            expected / expected.cummax().replace(0, np.nan) - 1, expected.diff(), expected.pct_change(fill_method=None))
    for actual, ref in zip(sdv.compute(exprs), refs):
        _close(actual, ref.to_numpy())
    for n in (2, 8):
        for actual, ref in zip(sdv.compute((sdv.diff(x, n), sdv.pct_change(x, n))),
                               (expected.diff(n), expected.pct_change(n, fill_method=None))):
            _close(actual, ref.to_numpy())


def test_scalar_and_shape_changes_do_not_recompile(monkeypatch):
    sdv.clear_cache()
    calls = []
    monkeypatch.setattr(triton.knobs.runtime, "jit_cache_hook", lambda fn, **kw: calls.append(fn.name))
    dtype = sdv.CompileConfig()
    for span, minimum, limit, t, n in [(10, 1, None, 48, 127), (40, 5, 1, 53, 131), (120, 17, 4, 58, 8)]:
        x = torch.rand((t + 1, n), device="cuda")[1:]
        expr = sdv.ewm_std(sdv.ffill(x, limit), span=span, min_periods=minimum)
        result = expr.compute(config=dtype)
        assert result.shape == (t, n)
        assert len(calls) == 1
        assert len(_KERNEL_CACHE) == 1
    assert next(iter(_KERNEL_CACHE.values())).compile_count == 1


def test_recursive_mean_reuses_kernel_when_minimum_crosses_one(monkeypatch):
    sdv.clear_cache()
    calls = []
    monkeypatch.setattr(triton.knobs.runtime, "jit_cache_hook", lambda fn, **kw: calls.append(fn.name))
    x = torch.arange(100, dtype=torch.float32, device="cuda").reshape(50, 2)
    x[1:4, 0] = torch.nan
    reference = pd.DataFrame(x.cpu().numpy())
    for minimum, span in ((1, 10), (40, 40), (1, 120)):
        expr = sdv.ewm_mean(x, span=span, adjust=False, min_periods=minimum)
        if minimum == 1:
            assert expr.op == "ema"
        _close(expr.compute(), reference.ewm(span=span, adjust=False, min_periods=minimum).mean().to_numpy())
    assert len(calls) == 1
    assert len(_KERNEL_CACHE) == 1


@pytest.mark.parametrize("compute_dtype", ["float64", "float32"])
def test_budget_cse_and_no_spills(compute_dtype):
    config = sdv.CompileConfig(compute_dtype=compute_dtype)
    x = torch.rand((160, 512), device="cuda")
    mean = sdv.ewm_mean(x, span=40, min_periods=2)
    std = sdv.ewm_std(x, span=40, min_periods=9)
    outputs = (mean, std, sdv.ewm_var(x, span=40, bias=True))
    (stage,) = _partition(outputs, config).stages
    assert stage.state_regs == 9
    assert len(re.findall(r"^    ewm_count_\d+ = ", sdv.inspect_code(outputs, config=config), re.MULTILINE)) == 1
    sdv.clear_cache()
    expr = x
    spans = [2 + i for i in range(8)]
    for span in spans:
        expr = sdv.ewm_std(expr, span=span)
    stages = _partition(expr, config).stages
    assert len(stages) == 2
    assert all(0 < stage.state_regs <= 48 for stage in stages)
    actual = expr.compute(config=config)
    expected = pd.DataFrame(x.cpu().numpy())
    for span in spans:
        expected = expected.ewm(span=span).std()
    _close(actual, expected.to_numpy())
    binaries = [b for entry in _KERNEL_CACHE.values() for b in entry.binaries]
    assert len(binaries) == 2
    assert all(b.n_spills == 0 for b in binaries)
    assert all(re.search(r"\b(?:st|ld)\.local\b", b.asm["ptx"]) is None for b in binaries)


def test_two_kernel_end_to_end_factor(monkeypatch):
    x = torch.arange(1, 1 + 128 * 33, device="cuda", dtype=torch.float32).view(128, 33)
    expr = -(x / sdv.shift(x, 1).rolling_mean(20)).ewm_std(span=40)
    plan = _partition(expr)
    assert len(plan.stages) == 2 and plan.stages[0].op == "rolling_mean"
    assert len(plan.stages[1].output_gids) == 1
    assert sdv.infer_lookback(expr) == 21
    calls = []
    launch = ops_triton._rolling_kernel.run

    def record(*args, **kwargs):
        calls.append("rolling_mean")
        return launch(*args, **kwargs)
    monkeypatch.setattr(ops_triton._rolling_kernel, "run", record)
    ref = pd.DataFrame(x.cpu().numpy())
    _close(expr.compute(), (-(ref / ref.shift(1).rolling(20).mean()).ewm(span=40).std()).to_numpy())
    assert calls == ["rolling_mean"]


def test_validation_and_grid_lookback():
    x = torch.rand((25, 9), device="cuda")
    for args in ({}, {"span": 2, "alpha": 0.2}, {"span": 0.5}, {"span": True}, {"span": np.inf},
                 {"alpha": 0.0}, {"alpha": 1.001}, {"alpha": np.nan}, {"adjust": 1},
                 {"min_periods": -1}, {"min_periods": True}, {"ignore_na": None}):
        with pytest.raises((TypeError, ValueError)):
            sdv.ewm_mean(x, **args)
    for build in (sdv.ffill, sdv.diff, sdv.pct_change):
        for arg in (0, -1, 1.5, True):
            with pytest.raises((TypeError, ValueError)):
                build(x, arg)
    factor = sdv.ewm_std(sdv.diff(x) * sdv.param("scale"), span=3.5, min_periods=3)
    result = sdv.grid_search(factor, {"scale": [1, 2]}, x, param_chunk_size=1)
    assert result.effective_start_idx == 3
    assert result.daily_ic.shape == (2, 25)
    assert result.daily_ic[:, :3].isnan().all()
    torch.testing.assert_close(result.daily_ic[0], result.daily_ic[1], equal_nan=True)
