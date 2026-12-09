from dataclasses import fields, replace
import gc

import numpy as np
import pytest
import torch

import sandevistan as sdv
from benchmarks.stress.fuzz_ast import Node, _expression, generate_case, make_panels
from benchmarks.stress.run_factor_zoo import FAMILIES, launched_kernels, libraries, oracle_panels
from sandevistan import runtime
from sandevistan.partition import _partition


GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
SLICES = {"all": slice(None), "train": (0, 128), "oos": slice(128, None)}


def _assert_bits(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    # Reinterpret bytes to include signed zero, NaN masks and NaN bit patterns.
    assert torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))


def _assert_slices(actual, expected, row=None):
    assert actual.keys() == expected.keys()
    for name in expected:
        for field in fields(expected[name]):
            current = getattr(actual[name], field.name)
            if row is not None:
                current = current[row:row + 1]
            _assert_bits(current, getattr(expected[name], field.name))


def _assert_results(actual, expected):
    assert actual.names == expected.names
    for prefix in ("ic", "rank_ic"):
        current = getattr(actual, prefix)
        reference = getattr(expected, prefix)
        if current is None or reference is None:
            assert current is reference is None
            continue
        _assert_bits(current, reference)
        _assert_slices(getattr(actual, f"{prefix}_slices"), getattr(expected, f"{prefix}_slices"))
    _assert_bits(actual.summary, expected.summary)


def _test_data(shape=(72, 64), seed=1801):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    panel = torch.randn(shape, generator=generator, device="cuda")
    returns = (torch.randn(shape, generator=generator, device="cuda") + panel) / 100
    return panel, returns


@pytest.fixture(scope="module")
def zoo():
    panels = {name: torch.from_numpy(panel).cuda() for name, panel in oracle_panels().items()}
    factors = {f"{family}.{name}": builder
               for family, registry, _, _ in libraries(FAMILIES) for name, builder in registry.items()}
    assert len(factors) == 435
    return factors, panels


@GPU
@pytest.mark.parametrize("dtype", ("float64", "float32"))
def test_all_435_factors_match_bitwise(zoo, dtype):
    factors, panels = zoo
    kwargs = dict(data=panels, slices=SLICES, warmup_bars=0, config=sdv.CompileConfig(compute_dtype=dtype))
    expected = sdv.eval_factors(factors, panels["returns"], reuse_factor_stages=False, **kwargs)
    actual = sdv.eval_factors(factors, panels["returns"], reuse_factor_stages=True, **kwargs)

    assert actual.names == tuple(factors)
    assert actual.ic.shape == actual.rank_ic.shape == (435, 256)
    assert actual.summary.shape == (435, 3, 2)
    assert actual.cache_stats["stages_skipped"] > 0
    assert expected.cache_stats["stages_skipped"] == 0
    _assert_results(actual, expected)


@GPU
def test_twenty_cross_family_factors_match_single_grid_search(zoo):
    registry, panels = zoo
    picked = ["alpha101.alpha001", "alpha101.alpha048", "alpha158.CORR20", "alpha191.alpha_009"]
    rng = np.random.default_rng(1802)
    for family, count in zip(FAMILIES, (5, 4, 7), strict=True):
        pool = [name for name in registry if name.startswith(f"{family}.") and name not in picked]
        picked.extend(rng.choice(pool, count, replace=False).tolist())
    factors = {name: registry[name](panels) for name in picked}
    assert len(factors) == 20
    returns = panels["returns"]

    actual = sdv.eval_factors(factors, returns, slices=SLICES, warmup_bars=0, reuse_factor_stages=True)

    for index, expr in enumerate(factors.values()):
        expected = sdv.grid_search(expr, {"unused": (0,)}, returns, metrics=("ic", "rank_ic"),
                                   slices=SLICES, warmup_bars=0, fuse_online_ic=False)
        _assert_bits(actual.ic[index:index + 1], expected.daily_ic)
        _assert_bits(actual.rank_ic[index:index + 1], expected.daily_rank_ic)
        _assert_slices(actual.ic_slices, expected.ic_slices, index)
        _assert_slices(actual.rank_ic_slices, expected.rank_ic_slices, index)


@GPU
@pytest.mark.parametrize(("width", "algorithm"), ((4097, "bitonic"), (5718, "radix")))
def test_wide_shared_return_order_matches_grid_with_nonfinite_pairs_and_ties(monkeypatch, width, algorithm):
    monkeypatch.setenv("SANDEVISTAN_RANK_ALGO", algorithm)
    generator = torch.Generator(device="cuda").manual_seed(1803)
    panel = torch.randint(-4, 5, (19, width), generator=generator, device="cuda").float()
    returns = torch.randint(-6, 7, panel.shape, generator=generator, device="cuda").float()
    panel[::2, ::13] = torch.nan
    panel[::3, ::5] = torch.inf
    returns[::2, ::11] = -torch.inf
    returns[::3, ::7] = torch.nan
    panel[::4, 1::9] = -0.0
    returns[1::3, 2::9] = -0.0
    panel[8, 1:] = torch.nan
    panel[8, 0] = -0.0
    returns[8, 0] = 0.0
    returns[11] = torch.nan
    factors = {"source": sdv.shift(panel, 0), "lagged": sdv.shift(panel, 1), "repeat": sdv.shift(panel, 1)}
    kwargs = dict(metrics=("rank_ic",), slices={"all": slice(None), "tail": (7, 19)}, warmup_bars=0)

    with launched_kernels() as kernels:
        actual = sdv.eval_factors(factors, returns, reuse_factor_stages=True, **kwargs)
    assert actual.cache_stats["shared_return_order"] and actual.cache_stats["stages_skipped"] > 0
    assert kernels and not {binary.name: binary.n_spills for binary in kernels if binary.n_spills}
    assert torch.isnan(actual.rank_ic[0, 8]) and torch.isnan(actual.rank_ic[:, 11]).all()
    for index, expr in enumerate(factors.values()):
        expected = sdv.grid_search(expr, {"unused": (0,)}, returns, **kwargs)
        _assert_bits(actual.rank_ic[index:index + 1], expected.daily_rank_ic)
        _assert_slices(actual.rank_ic_slices, expected.rank_ic_slices, index)


@GPU
def test_folded_epilogue_and_compile_boundaries_have_distinct_keys():
    from sandevistan._factor_cse import stage_output_keys

    panel, returns = _test_data()
    mean = sdv.rolling_mean(panel, 5)
    fp64 = sdv.CompileConfig(compute_dtype="float64")
    fp32 = sdv.CompileConfig(compute_dtype="float32")
    split = sdv.CompileConfig(compute_dtype="float64", max_fused_nodes=1)

    def root_key(expr, config):
        plan = _partition(expr, config)
        stage_keys = stage_output_keys(plan, config)
        return plan, {gid: key for stage, keys in zip(plan.stages, stage_keys, strict=True)
                      for gid, key in zip(stage.output_gids, keys, strict=True)}[plan.root_gids[0]]

    folded_plan, folded_key = root_key(-mean, fp64)
    assert any(stage.epilogues for stage in folded_plan.stages if hasattr(stage, "epilogues"))
    assert folded_key != root_key(mean, fp64)[1]
    assert folded_key != root_key(-mean, fp32)[1]
    cancellation = (sdv.shift(panel, 0) + 2**26) - 2**26
    assert root_key(cancellation, fp64)[1] != root_key(cancellation, split)[1]

    factors = {"naked": mean, "folded": -mean, "folded_repeat": -mean, "naked_repeat": mean}
    for config in (fp64, fp32, split):
        actual = sdv.eval_factors(factors, returns, config=config, reuse_factor_stages=True)
        expected = sdv.eval_factors(factors, returns, config=config, reuse_factor_stages=False)
        assert not torch.equal(actual.ic[0, 4:], actual.ic[1, 4:])
        assert actual.cache_stats["stages_skipped"] > 0
        _assert_results(actual, expected)


@GPU
def test_inferred_warmup_is_per_factor_and_return_order_is_shared(monkeypatch):
    panel, returns = _test_data((128, 64))
    lagged = sdv.shift(panel, 1)
    source = sdv.shift(panel, 0)
    # The unlagged branch supplies valid daily IC before either warmup ends.
    short = sdv.where(source > 0, sdv.rolling_mean(lagged, 5), source)
    long = sdv.where(source > 0, sdv.rolling_mean(lagged, 60), source)
    factors = {"short": short, "long": long}
    slices = {"all": (0, 128), "tail": slice(72, None)}
    calls = []
    prepare_order = runtime._prepare_return_order

    def record_order(values, *args, **kwargs):
        calls.append(values.shape)
        return prepare_order(values, *args, **kwargs)

    monkeypatch.setattr(runtime, "_prepare_return_order", record_order)
    actual = sdv.eval_factors(factors, returns, slices=slices, reuse_factor_stages=True)

    assert calls == [returns.shape]
    assert actual.ic_slices["all"].valid_days[0] > actual.ic_slices["all"].valid_days[1]
    for index, expr in enumerate(factors.values()):
        expected = sdv.grid_search(expr, {"unused": (0,)}, returns, metrics=("ic", "rank_ic"), slices=slices)
        _assert_bits(actual.ic[index:index + 1], expected.daily_ic)
        _assert_slices(actual.ic_slices, expected.ic_slices, index)
        _assert_slices(actual.rank_ic_slices, expected.rank_ic_slices, index)


@GPU
def test_cached_stages_are_read_only_and_nan_inf_are_isolated(monkeypatch):
    from sandevistan._factor_cse import FactorStageCache

    panel, returns = _test_data()
    rank = sdv.cs_rank(sdv.rolling_mean(panel, 5), ties="average")
    factors = {"rank_plus": rank + 2, "nan": rank / 0 - rank / 0,
               "inf": rank / 0, "rank_minus": rank - 2}
    hit_snapshots = []
    lookup = FactorStageCache.lookup

    def record_lookup(cache, keys):
        values = lookup(cache, keys)
        if values is not None:
            for value in values:
                hit_snapshots.append((value, value._version, value.clone()))
        return values

    monkeypatch.setattr(FactorStageCache, "lookup", record_lookup)
    original_version, original = panel._version, panel.clone()
    actual = sdv.eval_factors(factors, returns, warmup_bars=0, reuse_factor_stages=True)
    expected = sdv.eval_factors(factors, returns, warmup_bars=0, reuse_factor_stages=False)

    _assert_results(actual, expected)
    assert hit_snapshots and actual.cache_stats["stages_skipped"] > 0
    assert torch.isnan(actual.ic[1:3]).all() and torch.isnan(actual.rank_ic[1:3]).all()
    assert torch.isfinite(actual.ic[0, 4:]).all() and torch.isfinite(actual.ic[3, 4:]).all()
    assert panel._version == original_version
    _assert_bits(panel, original)
    for value, version, before in hit_snapshots:
        assert value._version == version
        _assert_bits(value, before)


@GPU
@pytest.mark.parametrize("budget_mb", (1, 64))
def test_tight_cache_budgets_are_hard_limits(budget_mb):
    # At 2 MiB per panel, all outputs are ineligible at 1 MiB. At 64 MiB,
    # more than 32 shared stages compete with a more expensive stage.
    panel, returns = _test_data((256, 2048))
    shared = sdv.shift(panel, 1)
    for _ in range(37):
        shared = sdv.shift(sdv.abs(shared), 1)
    strong = sdv.cs_rank(sdv.rolling_mean(shared, 5), ties="average")
    x = sdv.shift(panel, 0)
    factors = {f"mix_{i}": strong + i * x for i in (1, 2, 3)}
    kwargs = dict(metrics=("ic",), warmup_bars=0)

    actual = sdv.eval_factors(factors, returns, reuse_factor_stages=True, cache_vram_mb=budget_mb, **kwargs)
    expected = sdv.eval_factors(factors, returns, reuse_factor_stages=False, **kwargs)

    _assert_results(actual, expected)
    assert actual.cache_stats["peak_cache_bytes"] <= budget_mb * 1024**2
    if budget_mb == 1:
        assert actual.cache_stats["stages_skipped"] == 0
    else:
        assert actual.cache_stats["stages_skipped"] > 0
        assert actual.cache_stats["evictions"] > 0


@GPU
def test_repeated_calls_release_cache_and_observe_mutated_inputs():
    panel, returns = _test_data()
    shared = sdv.cs_rank(sdv.rolling_mean(panel, 5), ties="average")
    factors = {"rank_plus": shared + 2, "rank_minus": shared - 2, "rank": shared}
    kwargs = dict(warmup_bars=0, reuse_factor_stages=True)
    first = sdv.eval_factors(factors, returns, **kwargs)
    assert first.cache_stats["stages_skipped"] > 0
    first_ic = first.ic.cpu()
    del first
    gc.collect()
    torch.cuda.synchronize(panel.device)
    baseline = torch.cuda.memory_allocated(panel.device)

    panel.mul_(-1)
    expected = sdv.eval_factors(factors, returns, warmup_bars=0, reuse_factor_stages=False)
    expected_ic = expected.ic.cpu()
    del expected
    assert not torch.equal(first_ic[:, 4:], expected_ic[:, 4:])
    for _ in range(3):
        result = sdv.eval_factors(factors, returns, **kwargs)
        _assert_bits(result.ic.cpu(), expected_ic)
        del result
        torch.cuda.synchronize(panel.device)
        assert torch.cuda.memory_allocated(panel.device) == baseline


@GPU
def test_cache_is_cleared_when_metric_evaluation_raises(monkeypatch):
    from sandevistan._factor_cse import FactorStageCache

    panel, returns = _test_data()
    shared = sdv.rolling_mean(panel, 5)
    factors = {"short": -shared, "long": shared, "repeat": shared}
    states = []
    daily_pearson = runtime._daily_pearson
    admit = FactorStageCache.admit

    def observe_admission(cache, *args, **kwargs):
        result = admit(cache, *args, **kwargs)
        if cache.entries:
            states.append(cache)
        return result

    def fail_after_admission(*args, **kwargs):
        if states:
            raise RuntimeError("test metric failure")
        return daily_pearson(*args, **kwargs)

    monkeypatch.setattr(FactorStageCache, "admit", observe_admission)
    monkeypatch.setattr(runtime, "_daily_pearson", fail_after_admission)
    with pytest.raises(RuntimeError, match="test metric failure"):
        sdv.eval_factors(factors, returns, metrics=("ic",), reuse_factor_stages=True)
    assert states and all(not cache.entries for cache in states)


@GPU
def test_portfolio_and_tradable_mask_match_without_reuse():
    panel, returns = _test_data()
    mask = torch.ones_like(panel, dtype=torch.bool)
    mask[6:16, ::5] = False
    shared = sdv.rolling_mean(panel, 5)
    factors = {"long": shared * 2, "short": -shared, "repeat": shared * 2}
    kwargs = dict(metrics=("ic", "long_short"), tradable_mask=mask, warmup_bars=0,
                  slices={"all": slice(None), "mid": (8, 53)},
                  portfolio_config=sdv.PortfolioConfig(mode="long_short", rebalance_every=3))
    actual = sdv.eval_factors(factors, returns, reuse_factor_stages=True, **kwargs)
    expected = sdv.eval_factors(factors, returns, reuse_factor_stages=False, **kwargs)

    _assert_results(actual, expected)
    assert actual.rank_ic is None and actual.portfolio is not None
    for field in fields(expected.portfolio):
        current, reference = getattr(actual.portfolio, field.name), getattr(expected.portfolio, field.name)
        if field.name == "summary":
            _assert_slices(current, reference)
        else:
            _assert_bits(current, reference)


@GPU
@pytest.mark.parametrize("batch", range(10))
def test_twenty_fuzz_factors_per_batch_match_and_have_no_kernel_spills(batch):
    seed = 1810
    cases = [generate_case(seed, index) for index in range(10 * batch, 10 * (batch + 1))]
    panel = make_panels(replace(cases[0], shape=(48, 64)), replay=0)
    tensors = {name: torch.from_numpy(values).cuda() for name, values in panel.items()}
    shared = sdv.rolling_mean(tensors["x"], 5)
    factors = {}
    for case in cases:
        params = dict(case.params)
        nodes = [Node("literal", options=(params[node.options[0]][0],)) if node.op == "param" else node
                 for node in case.nodes]
        factor = _expression(nodes, tensors)
        factors[f"fuzz_{case.index}_plus"] = factor + shared
        factors[f"fuzz_{case.index}_minus"] = factor - shared
    assert len(factors) == 20

    with launched_kernels() as baseline_kernels:
        expected = sdv.eval_factors(factors, tensors["returns"], warmup_bars=0, reuse_factor_stages=False)
    with launched_kernels() as cached_kernels:
        actual = sdv.eval_factors(factors, tensors["returns"], warmup_bars=0, reuse_factor_stages=True)

    _assert_results(actual, expected)
    assert actual.cache_stats["stages_skipped"] > 0
    assert cached_kernels and cached_kernels <= baseline_kernels
    assert not {binary.name: binary.n_spills for binary in baseline_kernels if binary.n_spills}
