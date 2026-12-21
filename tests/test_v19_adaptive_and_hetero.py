"""Adaptive GPU budgeting and distributed execution contracts."""

from dataclasses import replace
import importlib
import math

import numpy as np
import pytest
import torch

import sandevistan as sdv


MIB = 1024**2


@pytest.mark.parametrize("gib", [8, 16, 24, 32, 40, 80])
def test_device_reserve_scales_with_capacity(gib):
    model = importlib.import_module("sandevistan._device_model")
    total = gib * 1024 * MIB
    assert model.memory_reserve(total) == max(768 * MIB, math.ceil(total * 0.12))
    # Include external use, reusable allocator blocks, and a process-local cap.
    used, reusable, explicit = total // 4, 100 * MIB, total // 2
    room = model.memory_headroom((total - used, total, used, used - reusable),
                                 peak_bytes=explicit, fraction=0.4)
    assert room == min(explicit - used + reusable, int(total * 0.4) - used + reusable)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires physical CUDA")
def test_full_s15a_online_micro_batch_scales_with_device_memory(monkeypatch):
    from sandevistan import runtime

    shape = (73_104, 5_718)
    price = torch.empty((), device="cuda").expand(shape)
    returns = torch.empty((), device="cuda").expand(shape)
    hist = sdv.macd(price, sdv.param("fast"), sdv.param("slow"), sdv.param("signal"))[2]
    config = sdv.CompileConfig(block_n=128)
    profile = runtime.device_profile(price.device)
    monkeypatch.setenv("SANDEVISTAN_AUTOTUNE", "0")

    sizes = []
    for gib, sm_count in ((24, 82), (40, 108)):
        total = gib * 1024 * MIB
        used = 4 * 1024 * MIB
        current_profile = replace(profile, sm_count=sm_count, total_memory=total)
        monkeypatch.setattr(runtime, "device_profile", lambda device: current_profile)
        monkeypatch.setattr(runtime, "_grid_memory", lambda device: (total - used, total, used, used))
        sizes.append(runtime.resolve_cluster_micro_batch(
            hist, returns, 512, config=config, fuse_online_ic=True,
        ))

    assert 1 < sizes[0] < sizes[1]


def test_occupancy_and_wave_quantization_respect_resources():
    model = importlib.import_module("sandevistan._device_model")
    assert model.active_blocks(1536, 65536, 100 * 1024, threads=128,
                               registers=64, shared=32 * 1024) == 3
    assert model.wave_batch_size(4096, 128, 24, 4, 4) == 12
    assert model.wave_batch_size(2048, 128, 48, 4, 4) == 48


def test_guided_chunks_preserve_capacity_alignment_and_coverage():
    scheduler = importlib.import_module("sandevistan._cluster_schedule")
    caps, rates = [32, 7], [150, 30]
    assert scheduler.guided_size(0, 400, 0, caps, rates, fast_axis=8) == 32
    assert scheduler.guided_size(1, 400, 0, caps, rates, fast_axis=8) == 7
    cursor, covered = 0, []
    while cursor < 401:
        for worker in range(2):
            if cursor == 401:
                break
            count = scheduler.guided_size(worker, 401 - cursor, cursor, caps, rates, fast_axis=8)
            assert 0 < count <= caps[worker]
            covered.extend(range(cursor, cursor + count))
            cursor += count
    assert covered == list(range(401))
    assert scheduler.guided_size(0, 3, 398, caps, rates, fast_axis=8) < 8


def test_factor_groups_keep_locality_and_restore_indices():
    scheduler = importlib.import_module("sandevistan._cluster_schedule")
    metadata = [{bytes([index % 4]): 12, bytes([index + 10]): 2} for index in range(32)]
    groups = scheduler.factor_groups(metadata, 2)
    assert sorted(index for _, indices in groups for index in indices) == list(range(len(metadata)))
    assert any(len(indices) > 1 and len({i % 4 for i in indices}) == 1 for _, indices in groups)
    assert [cost for cost, _ in groups] == sorted((cost for cost, _ in groups), reverse=True)
    assert scheduler.earliest_worker([0, 1], [12, 4], [2, 1], 10) == 0
    assert scheduler.earliest_worker([0, 1], [40, 4], [2, 1], 10) == 1


@pytest.mark.parametrize("gpus", [1, 2])
def test_distributed_grid_and_factors_match_single_gpu_under_allocator_limit(gpus):
    if torch.cuda.device_count() < gpus:
        pytest.skip(f"Requires {gpus} physical CUDA device(s)")
    pytest.importorskip("ray")
    from sandevistan.cluster import LazyParamChunker, _summary

    rng = np.random.default_rng(199)
    panel = rng.normal(size=(512, 2049)).astype(np.float32)
    labels = rng.normal(size=panel.shape).astype(np.float32)
    source = {"inputs": {"close": panel}, "fwd_ret": labels}
    close, returns = torch.from_numpy(panel).cuda(), torch.from_numpy(labels).cuda()
    axes = {"period": np.arange(3, 15), "mix": np.linspace(0.1, 0.9, 17)}
    windows = {"all": (0, 512), "tail": (256, 512)}
    metrics = ("ic", "rank_ic")

    def grid(data):
        x = data["close"]
        return sdv.ema(x, sdv.param("period")) + sdv.param("mix") * sdv.delay(x, 1)

    options = {"slices": windows, "warmup_bars": 20, "metrics": metrics}
    chunker = LazyParamChunker(tuple(axes), tuple(axes.values()), 1)
    expected = sdv.grid_search(grid({"close": close}), chunker.block(0, chunker.total), returns, **options)
    # Keep the limited actor's process cap at 192 MiB on the smaller GPU.
    total = min(torch.cuda.get_device_properties(index).total_memory for index in range(gpus))
    fraction = min(0.2, 192 * MIB / total)
    baseline = sdv.cluster_grid_search(grid, axes, source, num_gpus=gpus, **options)
    fractions = (1,) * (gpus - 1) + (fraction,)
    result = sdv.cluster_grid_search(grid, axes, source, num_gpus=gpus, worker_memory_fractions=fractions, **options)
    np.testing.assert_array_equal(result.summary.reshape(-1, 2, 2), _summary(expected, metrics, windows))
    assert sum(worker["combos_done"] for worker in result.worker_stats) == chunker.total
    original_sizes = {worker["phys_gpu_id"]: worker["initial_micro_batch_size"] for worker in baseline.worker_stats}
    for worker in result.worker_stats:
        original = original_sizes[worker["phys_gpu_id"]]
        if worker["memory_fraction"] < 1:
            assert worker["initial_micro_batch_size"] < original
        else:
            assert worker["initial_micro_batch_size"] == original
        assert worker["oom_retries"] == 0

    factors = {
        f"factor_{index}": (lambda data, index=index:
                            sdv.cs_rank(sdv.rolling_mean(data["close"], 5), ties="average") + index)
        for index in range(20)
    }
    expected = sdv.eval_factors(factors, returns, data={"close": close}, reuse_factor_stages=False, **options)
    result = sdv.cluster_eval_factors(factors, source, num_gpus=gpus, **options)
    assert result.param_values == (tuple(factors),)
    np.testing.assert_array_equal(result.summary, expected.summary.cpu().numpy())
    assert sum(worker["combos_done"] for worker in result.worker_stats) == len(factors)
    assert sum(worker["stages_skipped"] for worker in result.worker_stats) > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires physical CUDA")
def test_calibration_profile_reloads_and_can_be_disabled(tmp_path, monkeypatch):
    tuning = importlib.import_module("sandevistan._autotune")
    monkeypatch.setenv("SANDEVISTAN_PROFILE_DIR", str(tmp_path))
    monkeypatch.setenv("SANDEVISTAN_AUTOTUNE", "0")
    assert tuning.calibrate_device(torch.device("cuda:0"), rank=False) == {}
    assert not list(tmp_path.glob("*.json"))

    monkeypatch.setenv("SANDEVISTAN_AUTOTUNE", "1")
    measured = tuning.calibrate_device(torch.device("cuda:0"), rank=False)
    if torch.cuda.get_device_capability(0) < (8, 0):
        # The experimental pre-Ampere path deliberately bypasses calibration.
        assert measured == {} and not list(tmp_path.glob("*.json"))
        assert not tuning.prefer_radix(torch.device("cuda:0"), 8192, 256, spearman=True)
        return
    assert len(list(tmp_path.glob("*.json"))) == 1
    assert measured["launch"]["fp64_fp32_ratio"] > 0
    assert all(record["spills"] == 0 for record in measured["launch"]["selected"].values())
    tuning._read_profile.cache_clear()
    tuning._loaded_profile.cache_clear()
    reloaded = tuning.calibrate_device(torch.device("cuda:0"), rank=False)
    assert measured == reloaded


@pytest.mark.parametrize(("arch", "sms", "medium_radix", "fp64_warps"), (
    ((8, 6), 68, False, 2),
    ((8, 9), 24, True, 1),
    ((12, 0), 170, False, 1),
))
def test_first_rank_selection_uses_gpu_resources(tmp_path, monkeypatch, arch, sms, medium_radix, fp64_warps):
    from sandevistan import _autotune, _launch
    from sandevistan._device_model import DeviceProfile

    device = torch.device("cuda:0")
    profile = DeviceProfile("Unlisted GPU", arch, sms, 8 * 1024 * MIB, 65536, 1536, 100 * 1024, 5 * MIB)
    monkeypatch.setattr(_autotune, "device_profile", lambda device: profile)
    monkeypatch.setattr(_launch, "device_profile", lambda device: profile)
    monkeypatch.setenv("SANDEVISTAN_PROFILE_DIR", str(tmp_path))
    monkeypatch.setenv("SANDEVISTAN_AUTOTUNE", "1")

    assert not _autotune.prefer_radix(device, 2048, 256, spearman=False)
    assert _autotune.prefer_radix(device, 4096, 64, spearman=False) is medium_radix
    assert _autotune.prefer_radix(device, 4096, 256, spearman=False)
    assert _autotune.prefer_radix(device, 5718, 64, spearman=False)
    assert not _autotune.prefer_radix(device, 4096, 64, spearman=True)
    assert _autotune.prefer_radix(device, 4097, 64, spearman=True)
    assert _launch._profile(device) == (128, 4, fp64_warps, 1)
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires physical CUDA")
def test_first_grid_search_does_not_write_a_calibration_profile(tmp_path, monkeypatch):
    monkeypatch.setenv("SANDEVISTAN_PROFILE_DIR", str(tmp_path))
    monkeypatch.setenv("SANDEVISTAN_AUTOTUNE", "1")
    rows, width = 256, 2048
    close = torch.linspace(1, 2, width, device="cuda").expand(rows, width).contiguous()
    result = sdv.grid_search(sdv.ema(close, sdv.param("period")), {"period": [5, 10]}, close,
                             warmup_bars=30, fuse_online_ic=True)

    torch.testing.assert_close(result.daily_ic[:, -1], torch.ones(2, device="cuda"))
    assert not list(tmp_path.iterdir())


def test_oom_retries_on_the_same_worker_without_losing_rows(monkeypatch):
    from sandevistan.cluster import GPUGridActor

    worker = GPUGridActor.__new__(GPUGridActor)
    worker.batch_size = 8
    worker.prefix_cache = None
    worker.oom_retries = worker.batch_min = worker.batch_max = 0
    worker.batches_done = worker.combos_done = worker.compute_sec = 0
    attempts = []

    def run_batch(params, following):
        values = params["value"]
        attempts.append(values.size)
        if values.size > 4:
            raise torch.OutOfMemoryError("allocator rejected the batch")
        return values[:, None, None]

    monkeypatch.setattr(worker, "_run_grid_batch", run_batch)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    offset, result, _, cap = worker.run_chunk(17, {"value": np.arange(8)})
    assert offset == 17 and cap == 4
    assert attempts == [8, 4, 4]
    assert worker.oom_retries == 1 and worker.combos_done == 8
    np.testing.assert_array_equal(result[:, 0, 0], np.arange(8))
