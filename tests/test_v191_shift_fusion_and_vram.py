"""GPU memory, shift lowering, and factor fallback regressions."""

import pytest
import torch

from benchmarks import bench_dual_gpu_matrix as matrix
from sandevistan import cluster


@pytest.mark.parametrize(("version", "key"), [
    ("2.8.0+cu128", "PYTORCH_CUDA_ALLOC_CONF"),
    ("2.9.1", "PYTORCH_CUDA_ALLOC_CONF"),
    ("2.10.0a0", "PYTORCH_ALLOC_CONF"),
    ("3.0.0", "PYTORCH_ALLOC_CONF"),
])
def test_ray_worker_allocator_config(monkeypatch, version, key):
    for name in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(torch, "__version__", version)
    assert cluster._worker_runtime_env() == {"env_vars": {key: "expandable_segments:True"}}

    monkeypatch.setenv(key, "expandable_segments:False")
    assert cluster._worker_runtime_env() == {"env_vars": {key: "expandable_segments:False"}}
    assert cluster._allocator_conf() == "expandable_segments:False"


def test_dual_matrix_report_includes_compute_speedup(tmp_path):
    stats = {
        "seconds": 4.0, "compute_sec_max": 1.5, "peak_physical_vram_mib": 100,
        "speedup_vs_single_e2e": 0.75, "speedup_vs_single_compute": 2.0, "pass": True,
    }
    payload = {"tests": {"G5": {"S15b": {"shape": [3, 4], "runs": {"fp64": stats}}}}}
    report = matrix._render_markdown(payload)
    assert "| 1vN E2E | 1vN Compute |" in report
    assert "| 0.75× | 2.00× |" in report
    path = tmp_path / "result.json"
    matrix.write_json(path, payload)
    output = tmp_path / "compare.md"
    assert matrix._compare_summaries([path], output) == 0
    assert "4.00s / 1.50s / 100M / 0.75×|2.00×" in output.read_text().replace(r"\|", "|")


def test_single_factor_memory_audit_separates_graph_capacity_from_runtime():
    audit = matrix._factor_memory_audit(
        {"lag": lambda data: matrix.sdv.shift(data["close"], 2)},
        {"inputs": {"close": None}}, (256, 4096), cuda_bytes=8 * matrix.MIB,
    )
    assert audit["peak_factor"] == "lag"
    assert audit["graph_exceeds_device"]
    assert "single-factor graph exceeds" in matrix._render_markdown({
        "tests": {"M3": {"example": {"memory_audit": audit, "error": "OOM"}}},
    })


def test_shift_folding_preserves_hard_lookback():
    sdv = matrix.sdv
    source = torch.zeros((8, 4))
    nested = sdv.shift(sdv.shift(source, 3), 5)
    assert nested.attrs["periods"] == 8
    assert nested.inputs[0].op == "input"
    assert sdv.infer_lookback(nested) == 8
    assert sdv.shift(nested, 0) is nested


@pytest.mark.parametrize("name", ["CORD60", "CORR60", "RANK60", "BETA60"])
def test_alpha158_has_no_standalone_shift_and_matches_baseline(name):
    from sandevistan.partition import CompileConfig, StandaloneStage, _partition
    from sandevistan.runtime import _grid_peak_planes

    sdv = matrix.sdv
    builder = matrix._pure_pv_factors(("alpha158",))[f"alpha158.{name}"]
    fields = {key: torch.full((96, 65), 1.0) for key in matrix.ALPHA158_FIELDS}
    plan = _partition(builder(fields))
    baseline = _partition(builder(fields), CompileConfig(fuse_shifts=False))
    shifts = sum(isinstance(stage, StandaloneStage) and stage.op == "shift" for stage in plan.stages)
    if name in ("CORD60", "CORR60"):
        assert shifts == 0
    else:
        assert shifts <= 6
    assert _grid_peak_planes(plan, 4096, batch_planes=1, static_planes=1) < _grid_peak_planes(
        baseline, 4096, batch_planes=1, static_planes=1,
    )
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for numerical validation")
    generator = torch.Generator(device="cuda").manual_seed(191)
    fields = {key: torch.rand((96, 65), generator=generator, device="cuda") + 1
              for key in matrix.ALPHA158_FIELDS}
    fields["close"][12, :] = torch.nan
    expr = builder(fields)
    _assert_bits(sdv.compute(expr), sdv.compute(expr, config=CompileConfig(fuse_shifts=False)))


def _assert_bits(actual, expected):
    assert torch.equal(torch.isnan(actual), torch.isnan(expected))
    finite = ~torch.isnan(expected)
    assert torch.equal(actual[finite].view(torch.int32), expected[finite].view(torch.int32))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_shift_paths_match_materialization(dtype):
    from sandevistan.partition import CompileConfig, _partition

    sdv = matrix.sdv
    x = torch.randn((71, 129), device="cuda")
    x[5] = torch.nan
    changed = (sdv.shift(x, 3) + x) / 3
    pointwise = sdv.where(changed > 0, sdv.shift(changed, 2), sdv.shift(x, 71))
    stateful = sdv.ewm_mean(sdv.shift(x, 5), span=9, ignore_na=True)
    cfg = CompileConfig(compute_dtype=dtype)
    old = CompileConfig(compute_dtype=dtype, fuse_shifts=False)
    for expr in (pointwise, stateful):
        _assert_bits(sdv.compute(expr, config=cfg), sdv.compute(expr, config=old))
    lag = sdv.shift(x, 3)
    mixed = [lag, (lag + x) * 2, sdv.rolling_std(lag, 8)]
    for out, ref in zip(sdv.compute(mixed, config=cfg), sdv.compute(mixed, config=old), strict=True):
        _assert_bits(out, ref)
    expr = sdv.shift(x, 3) * sdv.param("scale") + sdv.shift(x, 2)
    params = {"scale": [0.5, 1.0, 2.0]}
    _assert_bits(sdv.compute_grid(expr, params, config=cfg), sdv.compute_grid(expr, params, config=old))
    online = sdv.grid_search(expr, params, x, config=cfg, metrics=("ic",), fuse_online_ic=True)
    offline = sdv.grid_search(expr, params, x, config=old, metrics=("ic",), fuse_online_ic=False)
    _assert_bits(online.daily_ic, offline.daily_ic)
    assert len(_partition(expr, cfg).stages) == 1


def test_shift_lag_is_in_cse_key_but_not_kernel_structure():
    from sandevistan._factor_cse import stage_output_keys
    from sandevistan.partition import CompileConfig, _partition

    sdv = matrix.sdv
    x = torch.zeros((8, 4))
    config = CompileConfig()
    plans = [_partition(sdv.shift(x, lag) + 1, config) for lag in (1, 2, 1)]
    stages = [plan.stages[-1].lowered for plan in plans]
    assert stages[0].has_shifted_inputs
    assert len({stage.struct_hash for stage in stages}) == 1
    keys = [stage_output_keys(plan, config) for plan in plans]
    assert keys[0] == keys[2]
    assert keys[0] != keys[1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize(("rows", "width"), [(433, 97), (1200, 5500)])
def test_halo_ic_matches_full_path_under_pressure(monkeypatch, rows, width):
    from sandevistan import runtime

    x = torch.randn((rows, width), device="cuda")
    x[37] = torch.nan
    returns = torch.randn_like(x)
    sdv = matrix.sdv
    expr = sdv.cs_rank(sdv.where(sdv.gt(x, 0), sdv.shift(x, 7), sdv.shift(x, 37)), ties="average")
    options = {"metrics": ("ic", "rank_ic"), "slices": {"first": (40, 200), "last": (201, 432)}}
    expected = sdv.eval_factors({"ranked": expr}, returns, **options)
    full_workspace = runtime._grid_reuse_workspace(
        runtime._partition(expr), x.shape, 1, rank_ic=True,
    )
    monkeypatch.setattr(runtime, "_device_room", lambda *args, **kwargs: full_workspace * 9 // 10)
    actual = sdv.eval_factors({"ranked": expr}, returns, **options)
    assert actual.cache_stats["time_chunked_factors"] == 1
    _assert_bits(actual.ic, expected.ic)
    _assert_bits(actual.rank_ic, expected.rank_ic)
    torch.testing.assert_close(actual.summary, expected.summary, rtol=0, atol=0, equal_nan=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_lookback_fallback_preserves_rolling_accumulator_history(monkeypatch):
    from sandevistan import runtime

    x = torch.randn((331, 769), device="cuda")
    x[0] = 1e20
    returns = torch.randn_like(x)
    sdv = matrix.sdv
    expr = sdv.rolling_std(x + sdv.shift(x, 2), 17)
    expected = sdv.eval_factors({"rolling": expr}, returns, metrics=("ic",))
    full_workspace = runtime._grid_reuse_workspace(runtime._partition(expr), x.shape, 1)
    monkeypatch.setattr(runtime, "_device_room", lambda *args, **kwargs: full_workspace + x.nbytes // 2)
    first = runtime._execute_factor_plan
    attempts = 0

    def raise_oom_on_full(*args):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise torch.OutOfMemoryError("injected CUDA OOM")
        return first(*args)

    monkeypatch.setattr(runtime, "_execute_factor_plan", raise_oom_on_full)
    actual = sdv.eval_factors({"rolling": expr}, returns, metrics=("ic",))
    assert actual.cache_stats["column_chunked_factors"] == 1
    assert actual.cache_stats["memory_retries"] == 1
    _assert_bits(actual.ic, expected.ic)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_halo_rejects_recursive_state_after_oom(monkeypatch):
    from sandevistan import runtime

    x = torch.randn((70, 129), device="cuda")

    def oom(*args):
        raise torch.OutOfMemoryError("injected CUDA OOM")

    monkeypatch.setattr(runtime, "_execute_factor_plan", oom)
    with pytest.raises(torch.OutOfMemoryError, match="complete history"):
        matrix.sdv.eval_factors({"ewm": matrix.sdv.ema(x, 3)}, x, metrics=("ic",))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_deferred_wide_order_does_not_force_recursive_factor_tiling(monkeypatch):
    from sandevistan import _factor_metrics

    sdv = matrix.sdv
    data = torch.randn((65, 4400), device="cuda")
    returns = torch.randn_like(data)
    factors = {"ema": sdv.ema(data, 5)}
    expected = sdv.eval_factors(factors, returns)
    original = _factor_metrics.prepare_wide_return_order

    def fail_full_order(chunk):
        if chunk.shape == returns.shape:
            raise torch.OutOfMemoryError("injected wide return-order OOM")
        return original(chunk)

    monkeypatch.setattr(_factor_metrics, "prepare_wide_return_order", fail_full_order)
    got = sdv.eval_factors(factors, returns)
    _assert_bits(got.ic, expected.ic)
    _assert_bits(got.rank_ic, expected.rank_ic)
    assert not got.cache_stats["shared_return_order"]
    assert got.cache_stats["time_chunked_factors"] == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_shift_lag_updates_when_replaying_cuda_graph():
    from sandevistan import _cuda_graph

    sdv = matrix.sdv
    data = torch.randn((75, 125), device="cuda")
    sdv.clear_cache()
    try:
        for lag in (1, 3, 75):
            expr = sdv.shift(data, lag) + 2
            captured = sdv.compute(expr, use_cuda_graph=True)
            expected = sdv.compute(expr, config=sdv.CompileConfig(fuse_shifts=False))
            _assert_bits(captured, expected)
            current = _cuda_graph._GRAPHS[data.device][1]
            if lag == 1:
                capture = current
            else:
                assert current is capture
    finally:
        sdv.clear_cache()


def test_job_runtime_env_takes_precedence_for_allocator(monkeypatch):
    monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    assert cluster._worker_runtime_env({
        "env_vars": {"PYTORCH_ALLOC_CONF": "expandable_segments:False"},
    }) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_column_fallback_preserves_rolling_replay_lanes(monkeypatch):
    from sandevistan import runtime

    sdv = matrix.sdv
    source = torch.ones((100, 300), device="cuda")
    source[:6, 128] = torch.tensor([2**-53, -2**-52, -1, 2**-53, 1, 1 + 2**-23], device="cuda")
    source[:2, 129] = torch.tensor([1, -1], device="cuda")
    returns = torch.randn_like(source)
    factors = {"rolling": sdv.rolling_mean(source, 2)}
    reference = sdv.eval_factors(factors, returns, metrics=("ic",))
    monkeypatch.setattr(runtime, "_factor_chunk_length", lambda *args: 129)

    def oom(*args):
        raise torch.OutOfMemoryError("injected CUDA OOM")

    monkeypatch.setattr(runtime, "_execute_factor_plan", oom)
    actual = sdv.eval_factors(factors, returns, metrics=("ic",))
    assert actual.cache_stats["column_chunked_factors"] == 1
    _assert_bits(actual.ic, reference.ic)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_trange_chunks_keep_last_valid_close_across_gaps(monkeypatch):
    from sandevistan import runtime

    sdv = matrix.sdv
    close = torch.rand((250, 1000), device="cuda")
    high = close + 0.5
    high[::2, :21] = torch.nan
    returns = torch.randn_like(close)
    factors = {"trange": sdv.trange(high, close - 0.1, close)}
    reference = sdv.eval_factors(factors, returns, metrics=("ic",))
    execute = runtime._execute_factor_plan

    def oom_once(plan, *args):
        monkeypatch.setattr(runtime, "_execute_factor_plan", execute)
        raise torch.OutOfMemoryError("injected CUDA OOM")

    monkeypatch.setattr(runtime, "_execute_factor_plan", oom_once)
    actual = sdv.eval_factors(factors, returns, metrics=("ic",))
    assert actual.cache_stats["column_chunked_factors"] == 1
    _assert_bits(actual.ic, reference.ic)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_auto_ic_keeps_existing_reducer_when_shift_becomes_fusable(monkeypatch):
    from sandevistan import runtime

    sdv = matrix.sdv
    source = torch.randn((40, 129), device="cuda")
    expr = sdv.shift(source, 1) * sdv.param("scale")
    params = {"scale": [0.5, 1.0, 2.0, 3.0]}
    monkeypatch.setattr(runtime, "_device_room", lambda *args, **kwargs: 50_000)

    def unexpected(*args, **kwargs):
        pytest.fail("newly fused shift must retain the automatic IC reduction path")

    monkeypatch.setattr(runtime, "_run_online_ic", unexpected)
    options = {"metrics": ("ic",), "param_chunk_size": 4}
    actual = sdv.grid_search(expr, params, source, **options)
    expected = sdv.grid_search(expr, params, source, config=sdv.CompileConfig(fuse_shifts=False), **options)
    _assert_bits(actual.daily_ic, expected.daily_ic)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_batched_shift_cuda_graph_replays_lag_slots():
    from sandevistan import _cuda_graph

    sdv = matrix.sdv
    source = torch.randn((2, 20, 129), device="cuda")
    sdv.clear_cache()
    try:
        for lag in (1, 4):
            expr = -sdv.shift(sdv.cs_scale(source), lag)
            actual = sdv.compute(expr, use_cuda_graph=True)
            expected = sdv.compute(expr, config=sdv.CompileConfig(fuse_shifts=False))
            _assert_bits(actual, expected)
        assert source.device in _cuda_graph._GRAPHS
    finally:
        sdv.clear_cache()


def test_factor_groups_isolates_heavy_factors_and_packs_large_zoos():
    from sandevistan._cluster_schedule import factor_groups

    metadata = [{f"g_{i % 8}".encode(): 10, f"f_{i}".encode(): 2} for i in range(400)]
    heavy = [i in (5, 17, 99, 250) for i in range(400)]
    groups = factor_groups(metadata, 2, heavy=heavy)
    assert sorted(i for _, indices in groups for i in indices) == list(range(400))
    heavy_groups = [indices for _, indices in groups if any(heavy[i] for i in indices)]
    assert sorted(heavy_groups) == [(5,), (17,), (99,), (250,)]
    normal_groups = [indices for _, indices in groups if not any(heavy[i] for i in indices)]
    assert 4 <= len(normal_groups) <= 10


def test_alpha158_rank60_peak_planes_and_zero_shifts():
    from sandevistan.partition import StandaloneStage, _partition
    from sandevistan.runtime import _grid_peak_planes

    factors = matrix._pure_pv_factors(("alpha158",))
    fields = {key: torch.full((96, 65), 1.0) for key in matrix.ALPHA158_FIELDS}
    for name in ("CORD60", "CORR60", "RANK60", "BETA60"):
        plan = _partition(factors[f"alpha158.{name}"](fields))
        shifts = sum(isinstance(s, StandaloneStage) and s.op == "shift" for s in plan.stages)
        assert shifts == 0, f"{name} still has {shifts} standalone shifts"
    rank_plan = _partition(factors["alpha158.RANK60"](fields))
    assert _grid_peak_planes(rank_plan, 4096, batch_planes=1, static_planes=1) <= 16


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_precomputed_rank_order_avoids_resort_and_matches_bits(monkeypatch):
    from sandevistan import runtime

    sdv = matrix.sdv
    x = torch.randn((96, 129), device="cuda")
    returns = torch.randn_like(x)
    factors = {"a": sdv.shift(x, 1) + x, "b": sdv.shift(x, 3) - x}
    expected = sdv.eval_factors(factors, returns, metrics=("ic", "rank_ic"))
    order = runtime._prepare_factor_rank_order(returns, margin=None, required=False)
    assert order is not None

    def fail_prepare(*args, **kwargs):
        pytest.fail("eval_factors must reuse supplied _rank_order without re-sorting returns")

    monkeypatch.setattr(runtime, "_prepare_factor_rank_order", fail_prepare)
    actual = sdv.eval_factors(factors, returns, metrics=("ic", "rank_ic"), _rank_order=order)
    _assert_bits(actual.ic, expected.ic)
    _assert_bits(actual.rank_ic, expected.rank_ic)
