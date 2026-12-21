from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import triton

import sandevistan as sdv
from sandevistan import _cuda_graph, _launch, cross_triton, partition, rolling_triton, runtime
from sandevistan.partition import _partition


CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")


def test_static_launch_profile_reserves_lanes_for_heavy_state(monkeypatch):
    monkeypatch.setattr(_launch, "_profile", lambda device: (256, 4, 2, 4))
    light = SimpleNamespace(state_regs=12, lowered=SimpleNamespace(compute_dtype="float64"))
    heavy = SimpleNamespace(state_regs=43, lowered=light.lowered)
    assert _launch.online_width(None, 128, light) == 256
    assert _launch.online_width(None, 128, heavy) == 128
    assert _launch.launch_warps(None, 128, heavy, online=True) == 2


@CUDA
def test_cuda_graph_replays_new_inputs_and_scalars_without_mutating_old_results(monkeypatch):
    sdv.clear_cache()
    calls = []
    monkeypatch.setattr(triton.knobs.runtime, "jit_cache_hook", lambda fn, **_: calls.append(fn.name))
    config = sdv.CompileConfig()
    stream = torch.cuda.Stream()
    torch.cuda.synchronize()
    with torch.cuda.stream(stream):
        panels = [torch.randn((73, 137), device="cuda") for _ in range(3)]

        def factor(x, period, scale):
            return sdv.rolling_mean(sdv.ema(x, period) * scale, 4)

        first = sdv.compute(factor(panels[0], 3, 2.0), config=config, use_cuda_graph=True)
        snapshot = first.clone()
        device = first.device
        capture = _cuda_graph._GRAPHS[device][1]
        warm = list(calls)
        later = [sdv.compute(factor(x, period, scale), config=config, use_cuda_graph=True)
                 for x, period, scale in zip(panels[1:], (7, 11), (0.25, -1.5), strict=True)]
        assert _cuda_graph._GRAPHS[device][1] is capture
        assert warm and calls == warm
        for j, (x, period, scale) in enumerate(zip(panels, (3, 7, 11), (2.0, 0.25, -1.5), strict=True)):
            expected = sdv.compute(factor(x, period, scale), config=config)
            actual = [first, *later][j]
            torch.testing.assert_close(actual, expected, equal_nan=True, rtol=0, atol=0)
        torch.testing.assert_close(first, snapshot, equal_nan=True, rtol=0, atol=0)
    stream.synchronize()
    sdv.clear_cache()


@CUDA
def test_cuda_graph_neutralize_uses_regular_execution():
    sdv.clear_cache()
    x = torch.randn((16, 31), device="cuda")
    exposure = torch.randn((16, 31, 3), device="cuda")
    expr = sdv.cs_neutralize(x, exposure)
    expected = sdv.compute(expr)
    actual = sdv.compute(expr, config=sdv.CompileConfig(use_cuda_graph=True))
    assert x.device not in _cuda_graph._GRAPHS
    torch.testing.assert_close(actual, expected, equal_nan=True, rtol=0, atol=0)


@CUDA
def test_online_ic_auto_respects_effective_memory_and_force_flags(monkeypatch):
    x = torch.rand((96, 4096), device="cuda")
    params = {"p": [4, 7, 11] * 10}
    expr = sdv.ema(x, sdv.param("p"))
    counters = {"online": 0, "two-stage": 0}

    def observe(name, launch):
        def run(*args, **kwargs):
            counters[name] += 1
            return launch(*args, **kwargs)
        return run

    monkeypatch.setattr(runtime, "_run_online_ic", observe("online", runtime._run_online_ic))
    monkeypatch.setattr(runtime, "_grid_chunk", observe("two-stage", runtime._grid_chunk))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)
    free = 20 * 1024**3
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free, 20 * 1024**3))
    faster = sdv.grid_search(expr, params, x, param_chunk_size=16)
    assert counters == {"online": 0, "two-stage": 2}
    free = 24 * 1024**2
    smaller = sdv.grid_search(expr, params, x, param_chunk_size=16)
    assert counters == {"online": 2, "two-stage": 2}
    forced = sdv.grid_search(expr, params, x, param_chunk_size=16, fuse_online_ic=False)
    assert counters == {"online": 2, "two-stage": 4}
    torch.testing.assert_close(faster.daily_ic, smaller.daily_ic, equal_nan=True, rtol=0, atol=1e-7)
    torch.testing.assert_close(faster.daily_ic, forced.daily_ic, equal_nan=True, rtol=0, atol=0)



def _v14_rolling_reference(x, y, d, ddof):
    refs = [np.full(x.shape, np.nan, dtype=np.float64) for _ in range(6)]
    for first in range(0, x.shape[1], 128):
        cols = slice(first, first + 128)
        a, b = (np.lib.stride_tricks.sliding_window_view(v[:, cols].astype(np.float64), d, axis=0)
                for v in (x, y))
        a_ok = np.isfinite(a).all(axis=-1)
        pair_ok = a_ok & np.isfinite(b).all(axis=-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            a_centered = a - a.mean(axis=-1, keepdims=True)
            b_centered = b - b.mean(axis=-1, keepdims=True)
            xx = (a_centered * a_centered).sum(axis=-1)
            yy = (b_centered * b_centered).sum(axis=-1)
            xy = (a_centered * b_centered).sum(axis=-1)
            corr = np.where((xx > d * 1e-15) & (yy > d * 1e-15), xy / np.sqrt(xx * yy), np.nan)
            ref = (a.max(axis=-1), a.min(axis=-1), a.argmax(axis=-1), a.argmin(axis=-1), xy / (d - ddof), corr)
        for idx, values in enumerate(ref):
            refs[idx][d - 1:, cols] = np.where(a_ok if idx < 4 else pair_ok, values, np.nan)
    return refs


def _v14_rolling_expressions(x, y, d, ddof):
    roots = [getattr(sdv, op)(x, d) for op in ("rolling_max", "rolling_min", "ts_argmax", "ts_argmin")]
    roots.append(sdv.rolling_cov(x, y, d, ddof))
    if d > 1:
        roots.append(sdv.rolling_corr(x, y, d))
    return roots


@CUDA
@pytest.mark.parametrize("d", [1, 2, 15, 16, 20, 60, 128, 250])
@pytest.mark.parametrize("n", [1, 127, 1025, 4096])
def test_v14_rolling_window_matrix(d, n):
    rng = np.random.default_rng(647 + d)
    x = rng.integers(-2, 3, size=(d + 25, n)).astype(np.float32)
    y = rng.normal(size=x.shape).astype(np.float32)
    x[:, -1] = np.float32(1e6 + 0.1)
    for row, value in ((2, np.nan), (4, np.inf), (6, -np.inf)):
        x[row, ::13] = value
        y[row + 1, ::7] = value
    ddof = int(d > 1 and n % 2)
    expected = _v14_rolling_reference(x, y, d, ddof)
    roots = _v14_rolling_expressions(torch.from_numpy(x).cuda(), torch.from_numpy(y).cuda(), d, ddof)
    plan = partition._partition(roots)
    assert sorted(len(stage.output_gids) for stage in plan.stages) == [len(roots) - 4, 4]
    for i, (actual, target) in enumerate(zip(sdv.compute(roots), expected)):
        if i < 4:
            np.testing.assert_array_equal(actual.cpu().numpy(), target)
        else:
            np.testing.assert_allclose(actual.cpu().numpy(), target, rtol=1e-5, atol=1e-5)


@CUDA
@pytest.mark.parametrize("ddof", [0, 1])
def test_v14_rolling_pair_reanchors_after_outliers(ddof):
    rng = np.random.default_rng(27)
    x, y = 1e6 + 0.05 * rng.standard_normal((2, 5000, 5))
    x[:, 1] = 1e6 + 0.1
    x[477, 0] = 1e12
    y[477, 0] = -3e11
    y[1036, 2] = np.nan
    x[2057, 3] = -np.inf
    y[3179, 4] = np.inf
    x, y = x.astype(np.float32), y.astype(np.float32)
    d = 250
    expected = _v14_rolling_reference(x, y, d, ddof)[4:]
    roots = _v14_rolling_expressions(torch.from_numpy(x).cuda(), torch.from_numpy(y).cuda(), d, ddof)[4:]
    for actual, target in zip(sdv.compute(roots), expected):
        np.testing.assert_allclose(actual.cpu().numpy(), target, rtol=1e-5, atol=1e-5)


@CUDA
def test_v14_rolling_algorithm_binaries_are_reused(monkeypatch):
    kernel_names = ("_rolling_pair_incremental_kernel", "_rolling_extrema_van_herk_kernel")
    for name in kernel_names:
        getattr(rolling_triton, name).device_caches.clear()
    calls = []
    monkeypatch.setattr(triton.knobs.runtime, "jit_cache_hook", lambda fn, **_: calls.append(fn.name))
    for t, n, b, d in ((31, 1, 1, 16), (69, 127, 2, 20), (160, 1025, 1, 128), (281, 4096, 3, 250)):
        x = torch.rand((b, t, n), device="cuda")
        y = torch.rand((t, n), device="cuda")
        for names, operands in ((("rolling_cov", "rolling_corr"), (x, y)),
                                (("rolling_max", "rolling_min", "ts_argmax", "ts_argmin"), (x,))):
            shape = (b, t, n)
            out = rolling_triton.execute(names, operands, shape, d, 1, block_n=64)
            assert all(z.shape == shape for z in out)
    for name in kernel_names:
        assert calls.count(name) == 1
        kernel = getattr(rolling_triton, name)
        binaries = [binary for cache, *_ in kernel.device_caches.values() for binary in cache.values()]
        assert len(binaries) == 1 and binaries[0].n_spills == 0


def test_neutralize_precision_override():
    x = torch.empty((9, 127), device="meta")
    exposures = torch.empty((9, 127, 4), device="meta")
    default = sdv.cs_neutralize(x, exposures)
    assert "compute_dtype" not in default.attrs
    explicit = default.cs_neutralize(exposures, compute_dtype="float32")
    assert explicit.attrs["compute_dtype"] == "float32"
    with pytest.raises(ValueError, match="compute_dtype"):
        sdv.cs_neutralize(x, exposures, compute_dtype="float16")


@CUDA
def test_neutralize_reuses_shared_rows_in_a_mixed_tile(monkeypatch):
    generator = torch.Generator(device="cuda").manual_seed(32)
    x = torch.randn((4, 9, 127), generator=generator, device="cuda")
    exposures = torch.randn((9, 127, 4), generator=generator, device="cuda")
    x[1, 2] = torch.nan
    x[2:, 4, :13] = torch.inf
    x[3, 6, 12:] = -torch.inf
    exposures[7, 10, :] = torch.nan
    x[1, 7, 10] = torch.nan  # Factor validity here cannot distinguish the effective masks.
    reference = cross_triton.neutralize(x, exposures, 1e-6, True, reuse_gram=False)

    solve = cross_triton._residuals
    solves = []

    def record(e, y, count, ridge):
        solves.append((e.shape, y.shape))
        return solve(e, y, count, ridge)

    monkeypatch.setattr(cross_triton, "_residuals", record)
    actual = cross_triton.neutralize(x, exposures, 1e-6, True)
    assert ((6, 127, 5), (6, 127, 4)) in solves
    assert ((4, 3, 127, 5), (4, 3, 127, 1)) in solves
    torch.testing.assert_close(actual, reference, atol=1e-6, rtol=0, equal_nan=True)


@CUDA
def test_neutralize_fp32_matches_fp64_at_ridge_floor_on_collinear_rows():
    generator = torch.Generator(device="cuda").manual_seed(91)
    exposures = torch.randn((11, 1025, 5), generator=generator, device="cuda")
    exposures[::2, :, 4] = exposures[::2, :, 1]
    exposures[3, :, 3] = 1.0  # Duplicate the intercept.
    exposures[4, ::7] = torch.inf
    x = (torch.randn((11, 1025), generator=generator, device="cuda")
         + 2.5 * exposures[..., 0])
    x[5, 6:] = torch.nan  # Insufficient observations after including the intercept.
    x[7, ::11] = -torch.inf

    matmul = torch.backends.cuda.matmul
    precision_attr = "fp32_precision" if hasattr(matmul, "fp32_precision") else "allow_tf32"
    previous = getattr(matmul, precision_attr)
    result = cross_triton.neutralize(x, exposures, 0.0, True, compute_dtype="float32")
    assert getattr(matmul, precision_attr) == previous
    reference = cross_triton.neutralize(x, exposures, 1e-5, True)
    assert result.isfinite().sum() == reference.isfinite().sum()
    torch.testing.assert_close(result, reference, atol=1e-3, rtol=0, equal_nan=True)


def _locality_alpha_exprs(device):
    shape = (315, 67)
    fields = ("open", "high", "low", "close", "volume", "vwap", "returns", "cap")
    classes = ("sector", "industry", "subindustry")
    if device == "meta":
        data = {name: torch.empty(shape, device=device) for name in fields}
        data.update({name: torch.empty(shape, device=device, dtype=torch.int32) for name in classes})
    else:
        rng = torch.Generator(device=device).manual_seed(1406)
        data = {name: torch.rand(shape, device=device, generator=rng) + 1 for name in fields}
        data["returns"][59:63, 4::10] = torch.nan
        data.update({name: torch.randint(0, k, shape, device=device, generator=rng)
                     for k, name in enumerate(classes, start=2)})
    return {name: build(data) for name, build in sdv.ALPHA101.items()}


def _locality_peak_live_panels(plan):
    """Count materialized panels before each launch frees its last-use inputs."""
    remaining = Counter(gid for stage in plan.stages for gid in stage.input_gids if gid not in plan.inputs)
    roots = set(plan.root_gids)
    live = set()
    peak = 0
    for stage in plan.stages:
        assert all(gid in live or gid in plan.inputs for gid in stage.input_gids)
        live.update(stage.output_gids)
        peak = max(peak, len(live))
        for gid in stage.input_gids:
            if gid in remaining:
                remaining[gid] -= 1
                if remaining[gid] == 0 and gid not in roots:
                    live.remove(gid)
    assert roots <= live | set(plan.inputs) | set(plan.root_literals)
    return peak


def test_locality_schedule_reduces_full_alpha101_live_panels():
    exprs = _locality_alpha_exprs("meta")
    config = sdv.CompileConfig(pointwise_block=512, max_fused_nodes=32, max_stage_outputs=8)
    local = _partition(exprs, config)
    breadth = _partition(exprs, replace(config, locality_first=False))
    assert local.output_keys == breadth.output_keys == tuple(sdv.ALPHA101)
    assert local.root_gids == breadth.root_gids
    # Cap transient tensors at 15 additional FP32 panels above the 101 result panels.
    local_peak = _locality_peak_live_panels(local)
    assert local_peak <= 116
    assert local_peak < 0.6 * _locality_peak_live_panels(breadth)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_locality_schedule_preserves_all_results_and_repeated_roots():
    exprs = _locality_alpha_exprs("cuda")
    exprs["again"] = exprs["alpha101"]
    config = sdv.CompileConfig(pointwise_block=512, max_fused_nodes=32, max_stage_outputs=8)
    breadth = sdv.compute(exprs, config=replace(config, locality_first=False))
    local = sdv.compute(exprs, config=config)
    assert tuple(local) == tuple(breadth)
    assert local["alpha101"] is local["again"]
    for name in exprs:
        torch.testing.assert_close(local[name], breadth[name], rtol=0, atol=0, equal_nan=True, msg=name)


@CUDA
def test_v14_near_orthogonal_pair_keeps_direct_scan_rank():
    # The overlapping Alpha094 windows have identical paired samples and
    # exactly zero covariance, regardless of the first-sample anchor.
    x = torch.tensor(
        [6, 6, 14, 4, 2, 13, 1, 10, 10, 3, 3, 17, 6, 4, 18, 3, 17, 13, 6],
        device="cuda", dtype=torch.float32,
    )[:, None] / 19
    y = torch.tensor(
        [4, 2, 1, 1, 2, 1, 1, 3, 1, 1, 3, 2, 1, 1, 2, 1, 1, 2, 4],
        device="cuda", dtype=torch.float32,
    )[:, None] / 4
    direct, = rolling_triton.execute(("rolling_corr",), (x, y), x.shape, 18, 0, block_n=128, incremental=False)
    expected = sdv.ts_rank(direct, 2).compute()
    actual = sdv.ts_rank(sdv.rolling_corr(x, y, 18), 2).compute()
    torch.testing.assert_close(direct[-2:, 0], torch.zeros_like(direct[-2:, 0]), rtol=0, atol=0)
    assert expected[-1, 0].item() == 0.75
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
