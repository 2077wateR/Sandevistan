import pytest
import torch
import triton

import sandevistan as sdv
from sandevistan import codegen, eval, runtime


GIB = 1024**3
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")


def _macd(x, p):
    expr = sdv.macd(x, sdv.param("fast"), sdv.param("slow"), sdv.param("signal"))[2]
    params = {"fast": [5 + i % 16 for i in range(p)], "slow": [24 + i // 16 for i in range(p)],
              "signal": [5] * p}
    return expr, params


@pytest.mark.parametrize("n,p,sms,free,block_n,expected", [
    (4096, 256, 24, 6, 128, 12),
    (64, 256, 24, 6, 128, 256),
    (4096, 256, 108, 60, 128, 54),
    (4096, 256, 24, 6, 256, 24),
    (65, 256, 24, 6, 64, 192),
])
def test_auto_chunk_device_profiles(n, p, sms, free, block_n, expected):
    assert runtime.resolve_auto_chunk_size((2000, n), p, block_n=block_n, num_sms=sms,
                                           free_cuda=free * GIB) == expected


def test_auto_chunk_counts_reusable_allocator_memory():
    options = {"block_n": 128, "num_sms": 24, "free_cuda": GIB // 4}
    assert runtime.resolve_auto_chunk_size((2000, 4096), 256, **options) == 4
    assert runtime.resolve_auto_chunk_size((2000, 4096), 256, reserved=GIB, allocated=GIB // 4,
                                           **options) == 12


def test_auto_chunk_liveness_and_rank_workspace_reduce_memory_cap():
    x = torch.empty(16, 4096)
    macd, _ = _macd(x, 1)
    simple = runtime._partition(macd, sdv.CompileConfig())
    branch = sdv.cs_zscore(macd)
    complex_expr = sdv.cs_demean(branch) + sdv.shift(branch, 1)
    complex_plan = runtime._partition(complex_expr, sdv.CompileConfig())
    simple_peak = runtime._grid_tensor_multiplier(simple, 4096, rank_ic=False)
    complex_peak = runtime._grid_tensor_multiplier(complex_plan, 4096, rank_ic=False)
    rank_peak = runtime._grid_tensor_multiplier(complex_plan, 4096, rank_ic=True)
    assert simple_peak == 1
    assert complex_peak == 3
    assert rank_peak > complex_peak
    opts = {"block_n": 128, "num_sms": 24, "free_cuda": GIB}
    chunks = [runtime.resolve_auto_chunk_size((2000, 4096), 256, tensor_multiplier=m, **opts)
              for m in (simple_peak, complex_peak, rank_peak)]
    assert chunks[0] > chunks[1] > chunks[2]


@pytest.mark.parametrize("barrier", ["group_demean", "neutralize"])
def test_auto_chunk_accounts_for_barrier_scratch(barrier):
    x = torch.empty(8, 32)
    expr = sdv.ema(x, sdv.param("p"))
    if barrier == "group_demean":
        expr = sdv.cs_demean(expr, torch.zeros_like(x, dtype=torch.int32))
    else:
        expr = sdv.cs_neutralize(expr, torch.zeros(8, 32, 3))
    plan = runtime._partition(expr, sdv.CompileConfig())
    assert runtime._grid_tensor_multiplier(plan, 32, rank_ic=False) > 2


@pytest.mark.parametrize("value", [0, -1, True, 16.0, "invalid", None])
def test_invalid_chunk_size_fails_before_grid_setup(value):
    with pytest.raises((ValueError, TypeError), match="param_chunk_size"):
        sdv.grid_search(None, {}, None, param_chunk_size=value)


@CUDA
def test_low_memory_rejected_before_preparation_or_launch(monkeypatch):
    x = torch.empty((64, 128), device="cuda", dtype=torch.float64).T
    returns = torch.empty_like(x, dtype=torch.float32)
    expr, params = _macd(x, 1)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (0, GIB))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)

    def forbidden(*args, **kwargs):
        pytest.fail("CUDA preparation or evaluation happened before preflight")

    for name in ("_prepare_inputs", "_bind_parameter_vectors", "_prepare_return_order", "_execute_stage"):
        monkeypatch.setattr(runtime, name, forbidden)
    with pytest.raises(MemoryError, match=r"bytes for one parameter.*budget.*bytes"):
        sdv.grid_search(expr, params, returns, metrics=("rank_ic",), param_chunk_size="auto")


@CUDA
def test_auto_chunk_matches_fixed_without_extra_cuda_binaries(monkeypatch):
    sdv.clear_cache()
    eval._pearson_kernel.device_caches.clear()
    shapes = ((2000, 64, 256), (2000, 1024, 113))
    calls = []
    generator = torch.Generator(device="cuda").manual_seed(121)
    config = sdv.CompileConfig(fuse_online_ic=False)
    monkeypatch.setattr(triton.knobs.runtime, "jit_cache_hook", lambda fn, **_: calls.append(fn.name))
    for t, n, p in shapes:
        x = torch.randn((t, n), device="cuda", generator=generator)
        returns = torch.randn((t, n), device=x.device, generator=generator)
        expr, params = _macd(x, p)
        auto = sdv.grid_search(expr, params, returns, param_chunk_size="auto", config=config)
        fixed = sdv.grid_search(expr, params, returns, param_chunk_size=16, config=config)
        assert auto.chunk_size == min(p, triton.cdiv(16 * torch.cuda.get_device_properties(x.device).multi_processor_count,
                                                    triton.cdiv(n, 128)))
        assert fixed.chunk_size == 16
        with pytest.raises(AttributeError):
            auto.chunk_size = 16
        torch.testing.assert_close(auto.daily_ic, fixed.daily_ic, equal_nan=True, rtol=0, atol=1e-6)
        for name in ("ic_mean", "ic_std", "icir", "ic_win_rate", "valid_days"):
            torch.testing.assert_close(getattr(auto.ic_slices["all"], name), getattr(fixed.ic_slices["all"], name),
                                       equal_nan=True, rtol=0, atol=1e-6)
    assert len(calls) == 2 and sum(name.startswith("fused_kernel_") for name in calls) == 1
    assert calls.count("_pearson_kernel") == 1
    (entry,) = codegen._KERNEL_CACHE.values()
    assert entry.compile_count == 1
    (factor_kernel,) = entry.binaries
    (pearson_kernel,) = eval._pearson_kernel.device_caches[torch.cuda.current_device()][0].values()
    assert factor_kernel.n_spills == pearson_kernel.n_spills == 0


@CUDA
def test_default_is_auto_and_explicit_size_bypasses_device_queries(monkeypatch):
    x = torch.randn((64, 12), device="cuda")
    expr, params = _macd(x, 6)
    default = sdv.grid_search(expr, params, x)
    assert default.chunk_size == 6

    def forbidden(*args, **kwargs):
        pytest.fail("Explicit chunks should bypass auto scheduling")

    monkeypatch.setattr(torch.cuda, "mem_get_info", forbidden)
    fixed = sdv.grid_search(expr, params, x, param_chunk_size=99, fuse_online_ic=False)
    assert fixed.chunk_size == 6
    torch.testing.assert_close(default.daily_ic, fixed.daily_ic, equal_nan=True, rtol=0, atol=0)


@CUDA
def test_auto_chunk_mixed_metrics_reuse_kernels_across_panel_widths(monkeypatch):
    sdv.clear_cache()
    eval._pearson_kernel.device_caches.clear()
    eval._rank_sorted_kernel.device_caches.clear()
    calls = []
    monkeypatch.setattr(triton.knobs.runtime, "jit_cache_hook", lambda fn, **_: calls.append(fn.name))
    generator = torch.Generator(device="cuda").manual_seed(122)
    for n in (64, 4096):
        x = torch.randn((64, n), device="cuda", generator=generator)
        returns = torch.randn((64, n), device=x.device, generator=generator)
        returns[19, ::11] = torch.nan
        expr, params = _macd(x, 33)
        metrics = ("ic", "rank_ic")
        auto = sdv.grid_search(expr, params, returns, metrics=metrics)
        fixed = sdv.grid_search(expr, params, returns, metrics=metrics, param_chunk_size=7)
        assert auto.chunk_size > 0 and auto.chunk_size != fixed.chunk_size
        for daily in ("daily_ic", "daily_rank_ic"):
            torch.testing.assert_close(getattr(auto, daily), getattr(fixed, daily), equal_nan=True, rtol=0, atol=1e-6)
    assert sum(name.startswith("fused_kernel_") for name in calls) == 1
    assert calls.count("_pearson_kernel") == 1
    assert calls.count("_rank_sorted_kernel") == 2
    assert len(calls) == 4
