import re
import time
from concurrent.futures import ThreadPoolExecutor
from queue import SimpleQueue
from threading import Barrier

import pytest
import torch
import triton

import sandevistan as sdv
from sandevistan.codegen import _KERNEL_CACHE
from sandevistan.partition import FusedStage, StandaloneStage, _partition

from test_correctness import assert_close, branch_factor, macd, ref_branch_factor, ref_macd


cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")


def _lower_single_stage(expr):
    (stage,) = _partition(expr).stages
    assert isinstance(stage, FusedStage)
    return stage.lowered


def test_cse_uses_values_and_input_identity():
    close = torch.empty((2, 3))
    repeated = 2 * (
        (sdv.ema(close, 12) - sdv.ema(close, 26))
        - sdv.ema(sdv.ema(close, 12) - sdv.ema(close, 26), 9)
    )
    (tensor,) = _partition(repeated).inputs.values()
    assert tensor is close
    graph = _lower_single_stage(repeated)
    assert graph.struct_hash == _lower_single_stage(macd(close)).struct_hash
    assert graph.struct_hash == _lower_single_stage(macd(close.clone(), (5, 20, 7))).struct_hash
    assert graph.struct_hash != _lower_single_stage(macd(close, (5, 5, 7))).struct_hash

    source = sdv.inspect_code(repeated)
    assert source.count("tl.load(") == 1
    assert source.count("tl.store(") == 1
    assert len(re.findall(r"^    s_\d+ = tl.full", source, re.MULTILINE)) == 3
    assert _lower_single_stage(sdv.maximum(close, 1) + 1).param_values == (1.0,)
    assert len(_partition(sdv.maximum(close, close.clone())).inputs) == 2


@cuda_only
def test_runtime_parameter_changes_reuse_triton_binary(monkeypatch):
    sdv.clear_cache()
    compile_events = []

    def record_compile(**event):
        compile_events.append(event)

    monkeypatch.setattr(triton.knobs.runtime, "jit_cache_hook", record_compile)
    close = torch.rand((120, 129), device="cuda")
    first = macd(close)
    second = macd(close.clone(), (5, 20, 7))
    key = _lower_single_stage(first).struct_hash

    assert sdv.inspect_code(first) == sdv.inspect_code(second)
    assert not _KERNEL_CACHE
    assert not compile_events
    assert_close(first.compute(), ref_macd(close))
    compiled = _KERNEL_CACHE[key]
    assert compiled.compile_count == len(compile_events) == 1

    assert_close(second.compute(), ref_macd(close, (5, 20, 7)))
    dif = sdv.ema(close, 5) - sdv.ema(close, 20)
    factor_changed = -3.5 * (dif - sdv.ema(dif, 7))
    assert _lower_single_stage(factor_changed).struct_hash == key
    assert_close(factor_changed.compute(), -1.75 * ref_macd(close, (5, 20, 7)))
    assert _KERNEL_CACHE[key] is compiled
    assert compiled.compile_count == len(compile_events) == 1
    sdv.clear_cache()
    assert not _KERNEL_CACHE


@pytest.mark.parametrize("span", [0, -5, float("nan")])
def test_rejects_invalid_span(span):
    with pytest.raises(ValueError, match="span"):
        sdv.ema(torch.empty((2, 3)), span)


@pytest.mark.parametrize(
    ("span", "error"),
    [
        (True, TypeError),
        (False, TypeError),
        ("12", TypeError),
        (float("inf"), ValueError),
        (float("-inf"), ValueError),
        (float("nan"), ValueError),
        (0, ValueError),
        (-5, ValueError),
    ],
)
def test_ema_invalid_span_types_and_values(span, error):
    with pytest.raises(error, match="span"):
        sdv.ema(torch.empty((2, 3)), span)


def test_expr_bool_raises():
    close = torch.empty((2, 3))
    ema = sdv.ema(close, 12)
    for expr in (ema, close > ema):
        with pytest.raises(TypeError, match=r"sandevistan\.where\(\)"):
            bool(expr)

    with pytest.raises(TypeError, match="Truth value of an Expr"):
        if close > ema:
            pass

    with pytest.raises(TypeError, match="Truth value of an Expr"):
        ema and sdv.ema(close, 26)


@cuda_only
def test_concurrent_kernel_launch_thread_safety(monkeypatch):
    sdv.clear_cache()
    close = torch.rand((32, 129), device="cuda")
    expected = ref_macd(close)
    expr = macd(close)
    key = _lower_single_stage(expr).struct_hash
    streams = [torch.cuda.Stream(device=close.device) for _ in range(4)]
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream(close.device))
    ready = Barrier(len(streams), timeout=10)
    compile_events = SimpleQueue()

    def record_compile(**event):
        compile_events.put(event)
        # Keep the first cache miss in flight while the other threads arrive.
        time.sleep(0.05)

    def launch(stream):
        with torch.cuda.stream(stream):
            ready.wait()
            return expr.compute()

    monkeypatch.setattr(triton.knobs.runtime, "jit_cache_hook", record_compile)
    with ThreadPoolExecutor(max_workers=len(streams)) as pool:
        outputs = list(pool.map(launch, streams))

    for stream, output in zip(streams, outputs):
        stream.synchronize()
        assert_close(output, expected)
    assert compile_events.qsize() == 1
    assert _KERNEL_CACHE[key].compile_count == 1


def test_rejects_unsupported_operands_and_tensor_span():
    with pytest.raises(TypeError):
        sdv.maximum(torch.empty((2, 3)), [1, 2, 3])
    with pytest.raises(TypeError, match="span"):
        sdv.ema(torch.empty((2, 3)), torch.tensor(5))


@pytest.mark.parametrize("width", [0, 8, 48, 16.0, True])
def test_rejects_invalid_block_width(width):
    with pytest.raises(ValueError, match="block_n"):
        sdv.compute(sdv.abs(torch.empty((2, 3))), block_n=width)


def test_rejects_cpu_and_scalar_only_graphs():
    with pytest.raises(ValueError, match="CUDA"):
        sdv.abs(torch.empty((2, 3))).compute()
    constant = sdv.maximum(1, 2)
    with pytest.raises(ValueError, match="input"):
        constant.compute()
    with pytest.raises(ValueError, match="input"):
        sdv.inspect_code(constant)


@cuda_only
@pytest.mark.parametrize("shape", [(3,), (2, 3, 4), (0, 3), (3, 0)])
def test_rejects_invalid_tensor_shape(shape):
    with pytest.raises(ValueError, match="shape"):
        sdv.abs(torch.empty(shape, device="cuda")).compute()


@cuda_only
def test_rejects_mismatched_input_shapes():
    close = torch.empty((2, 3), device="cuda")
    with pytest.raises(ValueError, match="shape"):
        sdv.maximum(close, close[:, :1]).compute()


@cuda_only
def test_large_index_uses_64_bits():
    # Reuse the generated address calculation but return offsets instead of
    # allocating a panel with more than 2**31 elements.
    from sandevistan.codegen import _load_kernel

    source = sdv.inspect_code(sdv.ema(torch.empty((1, 1)), 12))
    assert source.count("mask=mask") == 2
    offset_line = next(line for line in source.splitlines() if "offset =" in line)
    probe = f"""import triton
import triton.language as tl

@triton.jit
def index_probe(out, t, N, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs_n = pid.to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
{offset_line[4:]}
    tl.store(out + offs_n, offset)
"""
    kernel = _load_kernel(probe, "index_probe")
    result = torch.empty(16, dtype=torch.int64, device="cuda")
    n = 2**20
    kernel[(1,)](result, 2**12 + 1, n, 16)
    torch.testing.assert_close(result, torch.arange(16, device="cuda") + (2**12 + 1) * n)


def test_fused_branch_materializes_once_and_preserves_stage_order():
    expr = branch_factor(torch.empty((30, 129)))
    plan = _partition(expr)
    first, rolling, division, zscore = plan.stages
    assert isinstance(first, FusedStage)
    assert isinstance(rolling, StandaloneStage) and rolling.op == "rolling_std"
    assert isinstance(division, FusedStage)
    assert isinstance(zscore, StandaloneStage) and zscore.op == "cs_zscore"
    dif, numerator = first.output_gids
    assert rolling.input_gids == (dif,)
    assert set(division.input_gids) == {numerator, rolling.output_gid}
    assert zscore.input_gids == division.output_gids
    assert (zscore.output_gid,) == plan.root_gids

    view = sdv.inspect_plan(expr)
    first_source, next_source = sdv.inspect_code(expr).split("\n\n# Fused stage ", maxsplit=1)
    assert view.count("@triton.jit(") == 2
    assert first_source.count("tl.load(") == 1
    assert first_source.count("tl.store(") == 2
    assert len(re.findall(r"^    s_\d+ = tl.full", first_source, re.MULTILINE)) == 3
    assert "out0_ptr" in first_source and "out1_ptr" in first_source
    assert next_source.count("tl.load(") == 2


def test_global_cse_deduplicates_equal_barriers_and_keeps_different_attributes():
    close = torch.empty((30, 129))
    expr = sdv.rolling_std(close, 10, 0) + sdv.rolling_std(close, 10, 0) + sdv.rolling_std(close, 10, 1)
    plan = _partition(expr)
    stages = [stage for stage in plan.stages if isinstance(stage, StandaloneStage)]
    assert [stage.attrs["ddof"] for stage in stages] == [0, 1]
    assert sdv.inspect_code(sdv.shift(close, 1)) == ""
    assert "shift" in sdv.inspect_plan(sdv.shift(close, 1))


@cuda_only
def test_mixed_factor_reuses_each_fused_binary(monkeypatch):
    sdv.clear_cache()
    compile_events = []

    def record_fused_compile(fn, **event):
        if fn.name.startswith(("fused_kernel_", "pointwise_kernel_")):
            compile_events.append(event)

    monkeypatch.setattr(triton.knobs.runtime, "jit_cache_hook", record_fused_compile)
    generator = torch.Generator(device="cuda").manual_seed(22)
    close = torch.randn((48, 129), device="cuda", generator=generator)
    initial_params = (12, 26, 9, 20)
    changed_params = (5, 20, 7, 10)
    first = branch_factor(close, initial_params)
    second = branch_factor(close.clone(), changed_params)
    hashes = [stage.lowered.struct_hash for stage in _partition(first).stages if isinstance(stage, FusedStage)]
    assert hashes == [stage.lowered.struct_hash for stage in _partition(second).stages if isinstance(stage, FusedStage)]
    assert sdv.inspect_code(first) == sdv.inspect_code(second)
    assert_close(first.compute(), ref_branch_factor(close, initial_params))
    assert len(compile_events) == 2
    entries = [_KERNEL_CACHE[key] for key in hashes]
    assert [entry.compile_count for entry in entries] == [1, 1]

    assert_close(second.compute(), ref_branch_factor(close, changed_params))
    assert len(compile_events) == 2
    assert all(_KERNEL_CACHE[key] is entry for key, entry in zip(hashes, entries))
    assert [entry.compile_count for entry in entries] == [1, 1]
    sdv.clear_cache()


@pytest.mark.parametrize(
    ("op", "args", "error"),
    [
        ("shift", (-1,), ValueError),
        ("delay", (False,), TypeError),
        ("shift", (2.0,), TypeError),
        ("rolling_mean", (True,), TypeError),
        ("rolling_mean", (0,), ValueError),
        ("rolling_std", (1, 1), ValueError),
        ("rolling_std", (3, -1), ValueError),
        ("rolling_std", (3, True), TypeError),
        ("rolling_std", (3, 1.5), TypeError),
        ("rolling_std", (3.0, 1), TypeError),
    ],
)
def test_new_operator_parameter_validation(op, args, error):
    with pytest.raises(error):
        getattr(sdv, op)(torch.empty((30, 129)), *args)


@cuda_only
@pytest.mark.parametrize("fuse_shifts", [True, False])
def test_intermediates_are_released_after_their_last_stage(monkeypatch, fuse_shifts):
    import weakref

    import sandevistan.runtime as runtime

    close = torch.randn((8, 17), device="cuda")
    fused = sdv.abs(close)
    expr = sdv.cs_demean(sdv.shift(fused, 1) + sdv.rolling_mean(fused, 2) + fused)
    config = sdv.CompileConfig(fuse_shifts=fuse_shifts)
    plan = _partition(expr, config)
    prefix, *consumers, final = plan.stages
    assert len(consumers) == (2 if fuse_shifts else 3)
    (shared_gid,) = prefix.output_gids
    released = {shared_gid, *(gid for stage in consumers[:-1] for gid in stage.output_gids)}
    refs = {}
    original = runtime._execute_stage

    def observe(stage, env, shape, device, block_n):
        if stage.input_gids and shared_gid in stage.input_gids:
            assert refs[shared_gid]() is env[shared_gid]
        if stage.output_gids == final.output_gids:
            for gid in released:
                assert gid not in env
                assert refs[gid]() is None
        outputs = original(stage, env, shape, device, block_n)
        refs.update((gid, weakref.ref(value)) for gid, value in zip(stage.output_gids, outputs))
        return outputs

    monkeypatch.setattr(runtime, "_execute_stage", observe)
    result = expr.compute(config=config)
    (root_gid,) = plan.root_gids
    assert result is refs[root_gid]()
    assert all(ref() is None for gid, ref in refs.items() if gid != root_gid)
