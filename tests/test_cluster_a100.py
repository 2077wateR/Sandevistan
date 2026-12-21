"""GPU and scheduling acceptance for bounded distributed parameter grids."""

from itertools import islice, product
import tracemalloc

import numpy as np
import pytest
import torch

import sandevistan as sdv
from sandevistan import _cuda_graph, cross_triton


GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")


def test_lazy_parameter_chunks_keep_cartesian_order_and_bound_allocations():
    from sandevistan.cluster import LazyParamChunker

    names = ("fast", "slow", "signal")
    axes = tuple(np.array(axis) for axis in ([4, 9], [21, 26, 30], [3, 7]))
    grid = LazyParamChunker(names, axes, 5)
    chunks = list(grid)
    assert [(offset, length) for offset, length, _ in chunks] == [(0, 5), (5, 5), (10, 2)]
    actual = [row for _, _, chunk in chunks for row in zip(*(chunk[name] for name in names), strict=True)]
    assert actual == list(product(*axes))

    huge = LazyParamChunker(names, (np.arange(1000),) * 3, 128)
    assert huge.total == 1_000_000_000
    [(offset, length, chunk)] = list(islice(huge, 1))
    assert (offset, length) == (0, 128)
    np.testing.assert_array_equal(chunk["signal"], np.arange(128))
    np.testing.assert_array_equal(chunk["slow"], np.zeros(128))

    tracemalloc.start()
    try:
        grid_100k = LazyParamChunker(names, (np.arange(100), np.arange(100), np.arange(10)), 256)
        assert grid_100k.total == 100_000
        summary = np.empty((100, 100, 10, 3, 2), dtype=np.float64)
        seen = 0
        for _, length, _ in grid_100k:
            seen += length
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert seen == 100_000
    assert summary.nbytes == 100_000 * 3 * 2 * 8
    assert peak_bytes < 500 * 1024**2


@GPU
@pytest.mark.parametrize("ties", ("first", "average"))
def test_cs_rank_small_and_wide_widths_match_reference_with_zero_spills(ties):
    import pandas as pd

    for n in (1, 2, 3, 64, 4096, 5718, 8192):
        rng = np.random.default_rng(1600 + n)
        arr = rng.integers(-5, 6, size=(6, n)).astype(np.float32)
        if n >= 4:
            arr[0, :] = np.nan
            arr[1, :] = 2.0
            arr[2, 0], arr[2, 1], arr[2, 2], arr[2, 3] = -0.0, 0.0, np.inf, -np.inf
            arr[3, :] = np.nan
            arr[3, n // 2] = 1.25
        panel = torch.as_tensor(arr, device="cuda")
        actual = sdv.compute(sdv.cs_rank(panel, ties=ties)).cpu().numpy()
        ref_in = arr.copy()
        if ties == "average":
            ref_in[~np.isfinite(ref_in)] = np.nan
        expected = pd.DataFrame(ref_in).rank(axis=1, pct=True, method=ties).to_numpy(dtype=np.float32)
        np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0, equal_nan=True)

    kernel = (cross_triton._cs_rank_kernel if cross_triton._HAS_GLUON_RANK
              else cross_triton._cs_rank_scatter_kernel)
    device_cache = kernel.device_caches[torch.cuda.current_device()][0]
    assert device_cache
    assert all(binary.n_spills == 0 for binary in device_cache.values())


@GPU
def test_multi_device_cuda_graph_isolated_per_gpu():
    if torch.cuda.device_count() < 2:
        pytest.skip("Requires at least 2 CUDA devices")
    sdv.clear_cuda_graph_cache()
    config = sdv.CompileConfig(compute_dtype="float32", use_cuda_graph=True)
    try:
        devices = (torch.device("cuda:0"), torch.device("cuda:1"))
        base = {dev: torch.randn((128, 256), device=dev, dtype=torch.float32) for dev in devices}
        updated = {dev: torch.randn((128, 256), device=dev, dtype=torch.float32) for dev in devices}
        for dev in devices:
            out0 = sdv.compute(sdv.ema(base[dev], 5) * 2.0, config=config, use_cuda_graph=True)
            ref0 = sdv.compute(sdv.ema(base[dev], 5) * 2.0, config=config, use_cuda_graph=False)
            torch.testing.assert_close(out0, ref0, atol=1e-6, rtol=0, equal_nan=True)
        assert set(_cuda_graph._GRAPHS) >= set(devices)
        captures = {dev: _cuda_graph._GRAPHS[dev][1] for dev in devices}
        assert captures[devices[0]] is not captures[devices[1]]
        for dev in reversed(devices):
            out1 = sdv.compute(sdv.ema(updated[dev], 7) * 3.0, config=config, use_cuda_graph=True)
            ref1 = sdv.compute(sdv.ema(updated[dev], 7) * 3.0, config=config, use_cuda_graph=False)
            torch.testing.assert_close(out1, ref1, atol=1e-6, rtol=0, equal_nan=True)
            assert _cuda_graph._GRAPHS[dev][1] is captures[dev]
    finally:
        sdv.clear_cuda_graph_cache()


@GPU
@pytest.mark.parametrize("ties", ("first", "average"))
def test_wide_rank_uses_one_output_panel_and_matches_reference(ties, record_property):
    import pandas as pd

    t, n = 2048, 5718
    gen = torch.Generator(device="cuda").manual_seed(1601)
    panel = torch.randint(-13, 21, (t, n), generator=gen, device="cuda", dtype=torch.int32).float()
    panel[::13, ::31] = torch.nan
    panel[3, 0] = torch.inf
    panel[3, 1] = -torch.inf
    sample = panel[:15].cpu().numpy()
    if ties == "average":
        sample[~np.isfinite(sample)] = np.nan
    expected = pd.DataFrame(sample).rank(axis=1, pct=True, method=ties).to_numpy(dtype=np.float32)

    # Exclude the once-per-device radix workspace from each call's allocation.
    sdv.compute(sdv.cs_rank(panel, ties=ties))
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    actual = sdv.compute(sdv.cs_rank(panel, ties=ties))
    torch.cuda.synchronize()
    extra = torch.cuda.max_memory_allocated() - baseline
    output_bytes = actual.numel() * actual.element_size()
    record_property("wide_rank_peak_allocated_bytes", extra)
    record_property("wide_rank_output_bytes", output_bytes)
    assert extra <= output_bytes + 8 * 1024**2
    np.testing.assert_allclose(actual[:15].cpu(), expected, atol=1e-6, rtol=0, equal_nan=True)


@pytest.fixture(scope="module")
def grid_panels(tmp_path_factory):
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA")
    pytest.importorskip("ray")
    full = torch.cuda.device_count() >= 2
    t, n, sides = (2000, 5718, 8) if full else (130, 127, 2)
    shape = (t, n)
    rng = np.random.default_rng(1602)
    close = 100.0 + np.cumsum(rng.standard_normal(shape, dtype=np.float32), axis=0, dtype=np.float32) * 0.15
    future = np.full(shape, np.nan, dtype=np.float32)
    future[:-1] = close[1:] / close[:-1] - 1
    future[51::13, ::71] = np.nan
    mask = np.ones(shape, dtype=bool)
    mask[40 + (125 if full else 5)::(125 if full else 5), : n // 5] = False
    folder = tmp_path_factory.mktemp("sdv-v16-acceptance")
    close_path, returns_path, mask_path = (folder / f"{name}.npy" for name in ("close", "returns", "mask"))
    for path, panel in ((close_path, close), (returns_path, future), (mask_path, mask)):
        np.save(path, panel)
    params = {"fast": np.arange(4, 4 + sides), "slow": np.arange(22, 22 + sides),
              "signal": np.arange(3, 3 + sides)}
    source = {"inputs": {"close": close_path}, "fwd_ret": returns_path, "tradable_mask": mask_path}
    return close, future, mask, params, source


@GPU
@pytest.mark.parametrize("metrics", [("ic", "rank_ic"), ("long_short",), ("top_k",)],
                         ids=("pearson-spearman", "locked-long-short", "locked-top-k"))
def test_cluster_matches_single_gpu_grid(grid_panels, tmp_path, metrics, record_property):
    def macd_signal(data):
        return sdv.macd(data["close"], *(sdv.param(name) for name in ("fast", "slow", "signal")))[2]

    close, future, mask, params, source = grid_panels
    t, _ = close.shape
    two_cards = torch.cuda.device_count() >= 2
    num_gpus = 2 if two_cards else 1
    windows = {"all": (0, t), "first": (0, t // 2), "second": (t // 2, t)}
    flattened = {name: values.ravel() for name, values in zip(
        params, np.meshgrid(*params.values(), indexing="ij"), strict=True)}
    portfolio = metrics[0] in ("long_short", "top_k")
    config = sdv.CompileConfig(compute_dtype="float32")
    options = {"metrics": metrics, "slices": windows, "warmup_bars": 40, "config": config}
    if portfolio:
        options["portfolio_config"] = sdv.PortfolioConfig(
            mode=metrics[0], top_k=23 if metrics[0] == "top_k" else None,
            rebalance_every=125 if two_cards else 5, return_mode="rebalance",
            fee_rate=0.0015,
        )

    raw = sdv.grid_search(
        macd_signal({"close": torch.as_tensor(close, device="cuda")}), flattened,
        torch.as_tensor(future, device="cuda"), aligned_params=True, param_chunk_size=32,
        tradable_mask=torch.as_tensor(mask, device="cuda") if portfolio else None, **options,
    )
    series = [raw.portfolio.summary] if portfolio else [raw.ic_slices, raw.rank_ic_slices]
    metric_field = "sharpe" if portfolio else "ic_mean"
    expected = np.stack([
        np.stack([getattr(results[name], metric_field).cpu().numpy() for results in series], axis=-1)
        for name in windows
    ], axis=1)
    del raw

    output = tmp_path / "summaries.npy"
    result = sdv.cluster_grid_search(
        macd_signal, params, source, num_gpus=num_gpus,
        micro_batch_size=32 if two_cards else 3, out_memmap_path=str(output), **options,
    )
    sizes = tuple(map(len, params.values()))
    assert result.param_names == tuple(params)
    assert result.slice_names == tuple(windows)
    assert result.metric_names == metrics
    assert result.total_combos == np.prod(sizes)
    assert result.summary.shape == (*sizes, len(windows), len(metrics))
    assert isinstance(result.summary, np.memmap) and output.is_file()
    actual = result.summary.reshape(expected.shape)
    assert np.isfinite(expected).all()
    for column, metric in enumerate(metrics):
        max_error = float(np.max(np.abs(actual[..., column] - expected[..., column])))
        record_property(f"{metric}_max_abs_error", max_error)
        assert max_error < (1e-5 if portfolio else 1e-6)
    assert len(result.worker_stats) == num_gpus
    assert all(worker["batches_done"] > 0 for worker in result.worker_stats)
    assert all(worker["batch_max"] <= worker["initial_micro_batch_size"] for worker in result.worker_stats)
    assert sum(worker["work_share_pct"] for worker in result.worker_stats) == pytest.approx(100)
    assert sum(worker["combos_done"] for worker in result.worker_stats) == result.total_combos
    assert len({worker["phys_gpu_id"] for worker in result.worker_stats}) == num_gpus
    assert len({worker["triton_cache_dir"] for worker in result.worker_stats}) == num_gpus


@GPU
def test_cluster_eval_factors_matches_single_gpu(grid_panels):
    close, future, _, _, source = grid_panels
    t, _ = close.shape
    num_gpus = 2 if torch.cuda.device_count() >= 2 else 1
    windows = {"all": (0, t), "second": (t // 2, t)}
    factors = {
        "mom5": lambda d: d["close"] / sdv.delay(d["close"], 5) - 1.0,
        "mom10": lambda d: d["close"] / sdv.delay(d["close"], 10) - 1.0,
        "rev_rank": lambda d: -sdv.cs_rank(d["close"] / sdv.delay(d["close"], 3) - 1.0, ties="average"),
        "zmean": lambda d: sdv.cs_zscore(sdv.rolling_mean(d["close"], 7)),
    }
    config = sdv.CompileConfig(compute_dtype="float32")
    result = sdv.cluster_eval_factors(
        factors, source, num_gpus=num_gpus, metrics=("ic", "rank_ic"),
        slices=windows, warmup_bars=20, config=config,
    )
    assert result.param_names == ("factor",)
    assert result.param_values == (tuple(factors),)
    assert result.summary.shape == (len(factors), len(windows), 2)

    close_gpu = torch.as_tensor(close, device="cuda")
    ret_gpu = torch.as_tensor(future, device="cuda")
    for idx, builder in enumerate(factors.values()):
        raw = sdv.grid_search(
            builder({"close": close_gpu}), {"__f__": (0,)}, ret_gpu,
            aligned_params=True, metrics=("ic", "rank_ic"),
            slices=windows, warmup_bars=20, config=config,
        )
        expected = np.stack([
            np.stack([raw.ic_slices[name].ic_mean.item(), raw.rank_ic_slices[name].ic_mean.item()])
            for name in windows
        ], axis=0)
        np.testing.assert_allclose(result.summary[idx], expected, atol=1e-6, rtol=0)
    assert sum(worker["combos_done"] for worker in result.worker_stats) == len(factors)
