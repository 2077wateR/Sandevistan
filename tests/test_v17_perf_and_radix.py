"""Numerical and resource acceptance for v1.7 performance paths."""

from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import sandevistan as sdv
from sandevistan.cluster import LazyParamChunker


GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")


def test_cluster_slow_axes_follow_stage_dependencies():
    from sandevistan.cluster import _param_axis_order

    stages = (
        SimpleNamespace(input_gids=(0,), output_gids=(1,), op="pointwise"),
        SimpleNamespace(input_gids=(1,), output_gids=(2,), op="cs_rank"),
        SimpleNamespace(input_gids=(1, 2), output_gids=(3,), op="pointwise"),
    )
    upstream = frozenset({"min_volume", "tilt"})
    names = ("exclude", "min_volume", "tilt")
    plan = SimpleNamespace(stages=stages, stage_params=(upstream, upstream, frozenset(names)))
    assert _param_axis_order(plan, names) == (("min_volume", "tilt", "exclude"), True)


def test_reordered_chunk_maps_back_to_original_axes_without_a_full_permutation():
    names = ("month", "side", "threshold")
    values = (np.arange(2), np.arange(3), np.arange(5))
    chunker = LazyParamChunker(("side", "month", "threshold"), (values[1], values[0], values[2]), 7)
    params = chunker.block(4, 7)
    offsets = chunker.output_indices(names, 4, 7)
    assert len(offsets) == 7
    np.testing.assert_array_equal(offsets, np.ravel_multi_index(tuple(params[name] for name in names), (2, 3, 5)))
    np.testing.assert_array_equal(chunker.block(11, 1)["threshold"], [1])


def test_scheduler_aligns_batches_without_splitting_a_prefix_between_workers():
    from sandevistan.cluster import _chunk_geometry

    assert _chunk_geometry(13, 5, 70, 2) == (10, 10)
    assert _chunk_geometry(3, 8, 48, 2) == (3, 8)
    assert _chunk_geometry(3, 8, 8, 2) == (3, 3)


def _rank_input(n, device):
    rng = np.random.default_rng(1701)
    rows = rng.integers(-8, 9, (7, n), dtype=np.int32).astype(np.float32)
    rows[0, :] = np.nan
    rows[1, :] = 1
    rows[2, ::2], rows[2, 1::2] = -0.0, 0.0
    rows[3, ::5], rows[3, 1::5], rows[3, 2::5] = -np.inf, np.inf, np.nan
    spaced = torch.empty((7, 2 * n), device=device, dtype=torch.float32)
    spaced[:, ::2].copy_(torch.from_numpy(rows))
    return rows, spaced[:, ::2]


def _same_float_bits(left, right):
    assert left.shape == right.shape and left.dtype == right.dtype
    assert torch.equal(left.contiguous().view(torch.int32), right.contiguous().view(torch.int32))


@GPU
@pytest.mark.parametrize("n", (1, 2, 3, 64, 1024, 2048, 4096, 4097, 5718, 8192, 8193))
@pytest.mark.parametrize("ties", ("first", "average"))
def test_rank_algorithms_match_on_strided_rows_and_special_values(n, ties, monkeypatch):
    import pandas as pd
    from sandevistan.cross_triton import rank
    from sandevistan.epilogue import ADD, FP32, MULTIPLY, Epilogue

    host, values = _rank_input(n, "cuda")
    if ties == "average":
        host[~np.isfinite(host)] = np.nan
    expected = pd.DataFrame(host).rank(axis=1, method=ties, pct=True).to_numpy(dtype=np.float32)
    epilogue = Epilogue(-0.75, 0.125, FP32 | MULTIPLY | ADD)
    monkeypatch.setenv("SANDEVISTAN_RANK_ALGO", "bitonic")
    bitonic = rank(values, ties=ties)
    fused = rank(values, ties=ties, epilogue=epilogue)
    monkeypatch.setenv("SANDEVISTAN_RANK_ALGO", "radix")
    actual = rank(values, ties=ties)
    np.testing.assert_allclose(actual.cpu(), expected, atol=1e-6, rtol=0, equal_nan=True)
    _same_float_bits(actual, bitonic)
    _same_float_bits(rank(values, ties=ties, epilogue=epilogue), fused)


def _reference_ic(x, y):
    import pandas as pd

    a, b = x.cpu().numpy(), y.cpu().numpy()
    valid = np.isfinite(a) & np.isfinite(b)
    x_rank = pd.DataFrame(np.where(valid, a, np.nan)).rank(axis=1)
    y_rank = pd.DataFrame(np.where(valid, b, np.nan)).rank(axis=1)
    return x_rank.corrwith(y_rank, axis=1).to_numpy()


@GPU
def test_wide_rank_and_spearman_spills_and_bounded_workspace(monkeypatch):
    from sandevistan import cross_triton, eval as grid_eval

    for index in range(torch.cuda.device_count()):
        device = torch.device("cuda", index)
        with torch.cuda.device(device):
            for n in (2048, 4096, 4097, 5718, 8192):
                _, values = _rank_input(n, device)
                monkeypatch.setenv("SANDEVISTAN_RANK_ALGO", "radix")
                for mode in ("first", "average"):
                    cross_triton.rank(values, ties=mode)
                if n > 4096:
                    returns = values.roll(1, dims=0).flip(-1)
                    radix = sdv.cs_ic(values, returns, method="spearman")
                    monkeypatch.setenv("SANDEVISTAN_RANK_ALGO", "bitonic")
                    bitonic = sdv.cs_ic(values, returns, method="spearman")
                    torch.testing.assert_close(radix, bitonic, atol=1e-6, rtol=0, equal_nan=True)
            torch.cuda.synchronize()
            if not cross_triton._HAS_GLUON_RANK:
                # Check the kernels actually used by the tiled fallback. This
                # backend has no persistent radix allocation, so measure peak
                # transient storage directly, including both rank panels.
                for kernel in (cross_triton._cs_rank_scatter_kernel, grid_eval._pearson_kernel):
                    compiled = tuple(kernel.device_caches[index][0].values())
                    assert compiled and all(binary.n_spills == 0 for binary in compiled)
                assert device not in cross_triton._RANK_RADIX_WORKSPACES
                x = values.repeat(12, 1)
                y = x.roll(1, dims=-1)
                torch.cuda.synchronize()
                before = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                actual = sdv.cs_ic(x, y)
                torch.cuda.synchronize()
                assert torch.cuda.max_memory_allocated() - before <= 32 * 1024**2
                np.testing.assert_allclose(actual.cpu(), _reference_ic(x, y), atol=1e-6, rtol=0, equal_nan=True)
                continue
            if torch.cuda.get_device_capability(device) < (8, 0):
                # Turing always uses bitonic, including when radix is requested.
                # Verify the kernels that actually ran and the smaller SM75 limit.
                assert device not in cross_triton._RANK_RADIX_WORKSPACES
                for kernel in (cross_triton._cs_rank_kernel, grid_eval._wide_spearman_kernel):
                    compiled = tuple(kernel.device_caches[index][0].values())
                    assert compiled and all(b.n_spills == 0 and b.metadata.shared <= 64 * 1024 for b in compiled)
                np.testing.assert_allclose(bitonic.cpu(), _reference_ic(values, returns),
                                           atol=1e-6, rtol=0, equal_nan=True)
                continue
            for kernel in (cross_triton._cs_rank_radix_kernel, grid_eval._wide_spearman_radix_kernel):
                compiled = tuple(kernel.device_caches[index][0].values())
                assert compiled and all(binary.n_spills == 0 for binary in compiled)
            workspace = cross_triton._RANK_RADIX_WORKSPACES[device]
            tensors = (workspace.keys, workspace.indices, workspace.ranks)
            assert sum(x.nbytes for x in tensors) <= 32 * 1024**2


def _reversal(close):
    signal = (close / sdv.delay(close, 3) - 1.0) + close * sdv.param("tilt")
    liquid = sdv.where(sdv.ge(close, sdv.param("min_volume")), signal, float("nan"))
    rank = sdv.cs_rank(liquid, ties="average")
    return -sdv.cs_rank(sdv.where(rank > sdv.param("exclude"), liquid, float("nan")), ties="average")


def _aligned_params(axes):
    columns = zip(*product(*axes.values()), strict=True)
    return {name: np.asarray(values) for name, values in zip(axes, columns, strict=True)}


def _prices(t=96, n=127):
    generator = torch.Generator(device="cuda").manual_seed(1731)
    return torch.rand((t, n), generator=generator, device="cuda") + 1.0


@GPU
@pytest.mark.parametrize("chunk", (1, 8))
def test_param_reuse_is_bitwise_and_reduces_rank_rows(chunk, monkeypatch):
    from sandevistan import cross_triton

    calls = []
    original = cross_triton.rank

    def count_rows(x, **options):
        calls.append(x.shape[0])
        return original(x, **options)

    monkeypatch.setattr(cross_triton, "rank", count_rows)
    close = _prices()
    expr = _reversal(close)
    params = _aligned_params({"min_volume": (1.08, 1.19), "tilt": (0.01, 0.02), "exclude": (0.06, 0.13, 0.2, 0.27)})

    def run(reuse):
        config = sdv.CompileConfig(compute_dtype="float32", reuse_param_subgraphs=reuse, fuse_online_ic=False)
        return sdv.grid_search(expr, params, close, config=config, aligned_params=True, param_chunk_size=chunk)

    reference = run(False)
    baseline = sum(calls)
    calls.clear()
    if chunk == 1:
        torch.cuda.synchronize()
        used = torch.cuda.memory_allocated()
    actual = run(True)
    _same_float_bits(actual.daily_ic, reference.daily_ic)
    assert sum(calls) <= baseline * 0.75
    if chunk == 1:
        del actual
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == used


@GPU
@pytest.mark.parametrize("strategy", ("macd", "bbands", "coupled"))
def test_param_reuse_compute_grid_bitwise_for_existing_factor_types(strategy, monkeypatch):
    from sandevistan import runtime

    stateful_batches = []
    execute_stage = runtime._execute_stage

    def record_stage(stage, *args, **kwargs):
        if getattr(stage, "stateful_count", 0):
            stateful_batches.append(kwargs.get("batch", 1))
        return execute_stage(stage, *args, **kwargs)

    monkeypatch.setattr(runtime, "_execute_stage", record_stage)
    close = _prices()
    if strategy == "macd":
        expr = sdv.macd(close, sdv.param("fast"), sdv.param("slow"), sdv.param("signal"))[2]
        axes = {"signal": (3, 5), "fast": (4, 8), "slow": (12, 17)}
    elif strategy == "bbands":
        upper, _, lower = sdv.bbands(close, period=7, nbdevup=sdv.param("up"), nbdevdn=sdv.param("down"))
        expr = upper - lower
        axes = {"down": (0.8, 1.2), "up": (1.5, 2.0, 2.5)}
    else:
        expr = close * (sdv.param("scale") * sdv.param("gain"))
        axes = {"gain": (-0.0, 0.0, 0.5), "scale": (1.0, 1.5)}
    params = _aligned_params(axes)
    off = sdv.CompileConfig(reuse_param_subgraphs=False, max_stateful_ops=2)
    on = sdv.CompileConfig(reuse_param_subgraphs=True, max_stateful_ops=2)
    baseline = sdv.compute_grid(expr, params, config=off)
    original_batches = tuple(stateful_batches)
    stateful_batches.clear()
    optimized = sdv.compute_grid(expr, params, config=on)
    _same_float_bits(optimized, baseline)
    if strategy == "macd":
        assert original_batches == (8, 8)
        assert stateful_batches == [4, 8]


@GPU
def test_neutralization_preserves_the_existing_solve_batches():
    from sandevistan.cluster import _param_axis_order
    from sandevistan.runtime import _grid_plan

    generator = torch.Generator(device="cuda").manual_seed(2)
    values = torch.randn((17, 347), generator=generator, device="cuda")
    exposures = torch.randn((*values.shape, 11), generator=generator, device="cuda")
    expr = sdv.cs_neutralize(values * sdv.param("loading"), exposures) * sdv.param("scale")
    params = {"scale": [1] * 16, "loading": [3] * 6 + [8] * 6 + [13] * 4}
    on = sdv.CompileConfig(compute_dtype="float32")
    off = sdv.CompileConfig(compute_dtype="float32", reuse_param_subgraphs=False)
    plan, _, _ = _grid_plan(expr, on, prepare=False)
    assert _param_axis_order(plan, tuple(params)) == (tuple(params), False)
    _same_float_bits(sdv.compute_grid(expr, params, config=on), sdv.compute_grid(expr, params, config=off))


@GPU
def test_param_reuse_accepts_singleton_strided_cpu_parameter_vectors():
    close = _prices()
    expr = sdv.cs_rank(close + sdv.param("early")) + sdv.param("late")
    vector = torch.tensor([-0.0, 1.0, 0.0, 2.0])[::2][:1]
    assert vector.stride() == (2,)
    params = {"early": vector, "late": [2.0]}
    expected = sdv.compute_grid(expr, params, config=sdv.CompileConfig(reuse_param_subgraphs=False))
    _same_float_bits(sdv.compute_grid(expr, params), expected)


@GPU
def test_prefix_cache_evicts_a_warm_slot_when_peak_budget_shrinks():
    from sandevistan.runtime import _GridPrefixCache, _grid_search

    close = _prices()
    expr = sdv.cs_rank(close * sdv.param("scale")) * sdv.param("adjustment")
    initial = {"scale": [1], "adjustment": [2]}
    following = {"scale": [1], "adjustment": [3]}
    cache = _GridPrefixCache()
    _grid_search(expr, initial, close, prefix_cache=cache, next_params=following)
    assert cache.nbytes > 0
    capacity_mb = torch.cuda.get_device_properties(close.device).total_memory // 1024**2
    result = _grid_search(expr, following, close, prefix_cache=cache, next_params=following,
                          param_chunk_size=1, vram_safety_margin_mb=capacity_mb + 1)
    assert cache.nbytes == 0 and cache.hits == 0
    expected = sdv.grid_search(expr, following, close, config=sdv.CompileConfig(reuse_param_subgraphs=False))
    _same_float_bits(result.daily_ic, expected.daily_ic)


@GPU
def test_cluster_restores_permuted_axes_and_reuses_adjacent_prefixes(tmp_path):
    pytest.importorskip("ray")
    shape = (96, 127)
    close = _prices(*shape).cpu().numpy()
    source = {"inputs": {"close": close}, "fwd_ret": close}
    params = {"exclude": (0.01, 0.02, 0.15), "min_volume": (1.08, 1.19), "tilt": (0.01, 0.02)}

    def builder(data):
        close = data["close"]
        signal = close + sdv.param("tilt") * sdv.delay(close, 3)
        eligible = sdv.where(close > sdv.param("min_volume"), signal, float("nan"))
        rank = sdv.cs_rank(eligible, ties="average")
        return sdv.where(rank > sdv.param("exclude"), rank, float("nan"))

    def run(enabled, **kwargs):
        return sdv.cluster_grid_search(builder, params, source, num_gpus=min(2, torch.cuda.device_count()),
                                       micro_batch_size=1, warmup_bars=3,
                                       config=sdv.CompileConfig(reuse_param_subgraphs=enabled), **kwargs)

    baseline = run(False)
    result = run(True, out_memmap_path=str(tmp_path / "grid.npy"))
    assert result.param_names == tuple(params) and result.param_values == tuple(params.values())
    assert result.summary.shape == (3, 2, 2, 1, 1)
    np.testing.assert_array_equal(result.summary.view(np.uint64), baseline.summary.view(np.uint64))
    assert sum(worker["prefix_cache_hits"] for worker in result.worker_stats) >= 4
    assert sum(worker["combos_done"] for worker in result.worker_stats) == 12


@GPU
@pytest.mark.parametrize("dtype,torch_dtype", ((np.float32, torch.float32), (np.float64, torch.float64),
                                              (np.int64, torch.int64), (np.bool_, torch.bool)))
def test_double_buffer_upload_preserves_typed_64_mib_tails(tmp_path, dtype, torch_dtype):
    from sandevistan.cluster import _panel, _upload, _UploadBuffers

    itemsize = np.dtype(dtype).itemsize
    width = 257
    rows = (128 * 1024**2) // (width * itemsize) + 17
    path = tmp_path / "data.npy"
    data = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=(rows, width))
    columns = np.arange(width)
    for start in range(0, rows, 2048):
        stop = min(start + 2048, rows)
        positions = np.arange(start, stop)[:, None] + columns
        data[start:stop] = positions % 3 == 0 if dtype is np.bool_ else (positions + 2 * columns) % 31 - 15
    if dtype in (np.float32, np.float64):
        data[0, :4] = (-0.0, np.nan, np.inf, -np.inf)
    data.flush()
    with _UploadBuffers() as buffers:
        actual = _upload(_panel(path, tmp_path, "data"), torch_dtype, buffers)
    np.testing.assert_array_equal(actual.cpu().numpy().view(np.uint8), data.view(np.uint8))
