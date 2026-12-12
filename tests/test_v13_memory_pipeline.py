from types import MappingProxyType

import numpy as np
import pytest
import torch
import triton
from triton.runtime.jit import JITFunction

import sandevistan as sdv
from sandevistan import codegen, eval as grid_eval, runtime
from sandevistan.alpha101 import alpha001
from sandevistan.partition import FusedStage, _partition


CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")


def _parameters(kind, p):
    if kind == "macd":
        return {"fast": [2 + i % 7 for i in range(p)], "slow": [10 + i % 4 for i in range(p)],
                "signal": [3 + i % 5 for i in range(p)]}
    return {"period": [2 + i % 5 for i in range(p)]}


def _factor(kind, close, high=None, low=None):
    if kind == "macd":
        return sdv.macd(close, *(sdv.param(name) for name in ("fast", "slow", "signal")))[2]
    period = sdv.param("period")
    if kind == "ema":
        return sdv.ema(close, period)
    if kind == "rsi":
        return sdv.rsi(close, period)
    if kind == "atr":
        return sdv.atr(high, low, close, period)
    if kind == "pointwise":
        return close * period
    axis = sdv.build_timeframe_index(np.arange(close.shape[0]) * 60, "5m")
    return sdv.ema(close, period) - sdv.ema(close, period, timeframe=axis, mtf_mode="live")


def _numpy_pairwise_pearson(factors, returns):
    scores = np.empty(factors.shape[:2], dtype=np.float64)
    y64 = np.asarray(returns, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        for i, factor in enumerate(factors):
            valid = np.isfinite(factor) & np.isfinite(y64)
            x = np.where(valid, factor, 0).astype(np.float64)
            y = np.where(valid, y64, 0)
            count = valid.sum(1, keepdims=True)
            xc = np.where(valid, x - x.sum(1, keepdims=True) / count, 0)
            yc = np.where(valid, y - y.sum(1, keepdims=True) / count, 0)
            numerator = (xc * yc).sum(1)
            denominator = np.sqrt((xc * xc).sum(1) * (yc * yc).sum(1))
            scores[i] = np.where((count[:, 0] >= 2) & (denominator > 0), numerator / denominator, np.nan)
    return scores


@CUDA
@pytest.mark.parametrize("kind", ("macd", "ema", "rsi", "atr", "mtf"))
@pytest.mark.parametrize("n,p", ((1, 1), (127, 16), (1025, 64), (4096, 16)))
@pytest.mark.parametrize("dtype", ("float64", "float32"))
def test_online_ic_matches_materialized_and_numpy(kind, n, p, dtype, monkeypatch):
    rng = torch.Generator(device="cuda").manual_seed(130)
    shape = 52, n
    close = 200 + torch.randn(shape, device="cuda", generator=rng).cumsum(0)
    high, low = close + 1.25, close - 0.75
    returns = torch.randn(shape, device="cuda", generator=rng)
    close[2, ::4] = torch.nan
    close[16, ::7] = torch.inf
    returns[6, ::3] = -torch.inf
    returns[21, ::5] = torch.nan
    returns[44].fill_(20_000_000)
    returns[49].fill_(torch.nan)
    config = sdv.CompileConfig(compute_dtype=dtype)
    expr = _factor(kind, close, high, low)
    params = _parameters(kind, p)
    (stage,) = runtime._partition(expr, config).stages
    assert stage.lowered.is_stateful
    reference = sdv.compute_grid(expr, params, config=config)
    expected = sdv.cs_ic(reference, returns, method="pearson")

    def materialization(*args, **kwargs):
        pytest.fail("A simple Pearson-only factor used the materialized grid")

    monkeypatch.setattr(runtime, "_grid_chunk", materialization)
    actual = sdv.grid_search(expr, params, returns, param_chunk_size=7, config=config, warmup_bars=28,
                             fuse_online_ic=True)
    torch.testing.assert_close(actual.daily_ic, expected, equal_nan=True, rtol=0, atol=1e-7 if dtype == "float64" else 1e-6)
    np.testing.assert_allclose(actual.daily_ic.cpu().numpy(), _numpy_pairwise_pearson(reference.cpu().numpy(), returns.cpu().numpy()),
                               equal_nan=True, rtol=0, atol=1e-7 if dtype == "float64" else 1e-6)
    binaries = codegen._get_kernel(stage.lowered, online_ic=True).binaries
    assert len(binaries) == 1 and all(binary.n_spills == 0 for binary in binaries)


@CUDA
def test_online_pointwise_preserves_large_offset_variation():
    n = 4096
    values = (torch.arange(n, device="cuda") % 21).float().repeat(4, 1)
    close = 80_000_000 + 8 * values
    returns = 160_000_000 + 16 * values
    returns[0, ::7] = torch.nan
    returns[1].fill_(160_000_016)
    close[2].fill_(80_000_024)
    result = sdv.grid_search(_factor("pointwise", close), {"period": [1, -1]}, returns, fuse_online_ic=True)
    expected = close.new_tensor([[1, torch.nan, torch.nan, 1], [-1, torch.nan, torch.nan, -1]])
    torch.testing.assert_close(result.daily_ic, expected, equal_nan=True, rtol=0, atol=0)


@CUDA
def test_online_fp64_matches_talib_macd():
    talib = pytest.importorskip("talib", reason="Optional native TA-Lib reference")
    rng = np.random.default_rng(1301)
    close = (100 + rng.standard_normal((63, 127)).cumsum(axis=0)).astype(np.float32)
    returns = rng.standard_normal(close.shape).astype(np.float32)
    returns[31, ::7] = np.nan
    params = {"fast": [3, 5], "slow": [7, 10], "signal": [3, 4]}
    histograms = np.stack([
        np.column_stack([talib.MACD(np.ascontiguousarray(column, dtype=np.float64), f, s, signal)[2]
                         for column in close.T]).astype(np.float32)
        for f, s, signal in zip(*params.values(), strict=True)
    ])
    expr = _factor("macd", torch.from_numpy(close).cuda())
    out = sdv.grid_search(expr, params, torch.from_numpy(returns).cuda(), param_chunk_size=1, fuse_online_ic=True)
    # Compare to the rounded TA-Lib factor because the grid API emits FP32 IC.
    expected = _numpy_pairwise_pearson(histograms, returns).astype(np.float32)
    np.testing.assert_allclose(out.daily_ic.cpu().numpy(), expected, equal_nan=True, rtol=0, atol=1e-8)


@CUDA
def test_online_auto_chunk_uses_partial_bytes_under_memory_pressure(monkeypatch):
    close = torch.rand((200, 4096), device="cuda")
    expr = _factor("ema", close)
    params = _parameters("ema", 16)
    from sandevistan._device_model import memory_reserve

    total = torch.cuda.get_device_properties(close.device).total_memory
    # Leave 8 MiB of usable space above the proportional safety reserve.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (memory_reserve(total) + 8 * 1024**2, total))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 0)
    fixed = sdv.grid_search(expr, params, close, config=sdv.CompileConfig(fuse_online_ic=False))
    online = sdv.grid_search(expr, params, close)
    assert fixed.chunk_size == 2
    assert online.chunk_size >= fixed.chunk_size
    assert online.chunk_size > fixed.chunk_size or torch.cuda.get_device_properties(close.device).multi_processor_count <= 4
    torch.testing.assert_close(online.daily_ic, fixed.daily_ic, equal_nan=True, rtol=0, atol=1e-8)


@CUDA
@pytest.mark.parametrize("reason", ("rank_ic", "standalone"))
def test_online_ic_routes_rank_and_intermediate_stages_to_materialized(reason, monkeypatch):
    close = torch.randn((32, 127), device="cuda")
    expr = _factor("ema", close)
    metrics = ("ic",)
    if reason == "rank_ic":
        metrics += ("rank_ic",)
    else:
        expr = sdv.rolling_mean(expr, 3)

    original = runtime._grid_chunk
    visited = []

    def materialized(*args, **kwargs):
        visited.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(runtime, "_grid_chunk", materialized)
    result = sdv.grid_search(expr, _parameters("ema", 4), close, param_chunk_size=3, metrics=metrics)
    assert len(visited) == 2 and result.daily_ic.shape == (4, 32)


@CUDA
def test_online_ic_reuses_two_binaries_across_shapes_and_saves_memory(monkeypatch):
    sdv.clear_cache()
    grid_eval._online_ic_finish_kernel.device_caches.clear()
    calls = []
    monkeypatch.setattr(triton.knobs.runtime, "jit_cache_hook", lambda fn, **_: calls.append(fn.name))
    for t, n, p, chunk in ((48, 127, 1, 1), (53, 1025, 17, 7), (320, 4096, 24, 16)):
        close = torch.rand((t, n), device="cuda")
        returns = torch.rand_like(close)
        expr = _factor("macd", close)
        params = _parameters("macd", p)
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        result = sdv.grid_search(expr, params, returns, param_chunk_size=chunk, fuse_online_ic=True)
        torch.cuda.synchronize()
        online_peak = torch.cuda.max_memory_allocated() - before
    assert len(calls) == 2
    (entry,) = codegen._KERNEL_CACHE.values()
    assert entry.compile_count == 1
    (binary,) = entry.binaries
    (finish,) = grid_eval._online_ic_finish_kernel.device_caches[torch.cuda.current_device()][0].values()
    assert binary.n_spills == finish.n_spills == 0
    with monkeypatch.context() as m:
        m.setattr(triton.knobs.runtime, "jit_cache_hook", None)
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        fixed = sdv.grid_search(expr, params, returns, param_chunk_size=chunk,
                                config=sdv.CompileConfig(fuse_online_ic=False))
        torch.cuda.synchronize()
        materialized_peak = torch.cuda.max_memory_allocated() - before
    assert online_peak < materialized_peak / 6
    torch.testing.assert_close(result.daily_ic, fixed.daily_ic, equal_nan=True, rtol=0, atol=1e-8)


@CUDA
def test_online_chan_merge_5000_columns_with_empty_blocks_and_constant_rows():
    values = (torch.arange(5000, device="cuda") % 23).float().repeat(5, 1)
    x = 80_000_000 + 8 * values
    y = 160_000_000 + 16 * values
    x[0, 128:1536] = torch.nan
    y[0, 4096:4608] = torch.inf
    x[1].fill_(-torch.inf)
    y[2].fill_(160_000_016)
    x[3].fill_(80_000_024)
    y[4, 1:] = torch.nan
    expr = x * sdv.param("scale")
    params = {"scale": [1, -1]}
    online = sdv.grid_search(expr, params, y, fuse_online_ic=True)
    fallback = sdv.grid_search(expr, params, y, fuse_online_ic=False)
    expected = x.new_tensor([[1, torch.nan, torch.nan, torch.nan, torch.nan],
                             [-1, torch.nan, torch.nan, torch.nan, torch.nan]])
    torch.testing.assert_close(online.daily_ic, expected, equal_nan=True, rtol=0, atol=1e-7)
    torch.testing.assert_close(online.daily_ic, fallback.daily_ic, equal_nan=True, rtol=0, atol=1e-7)


def _host_values(output):
    if isinstance(output, dict):
        return output.values()
    if isinstance(output, torch.Tensor):
        return (output,)
    return output


@CUDA
@pytest.mark.parametrize("container", [dict, MappingProxyType, list, tuple, None])
@pytest.mark.parametrize("batch_size", [None, 1, 2])
def test_host_export_preserves_order_and_bits(container, batch_size):
    close = torch.arange(24 * 17, device="cuda", dtype=torch.float32).reshape(24, 17)
    close[8, 2] = torch.nan
    close[11, 3] = torch.inf
    items = [("third", sdv.ema(close, 5)), ("first", sdv.cs_rank(close)),
             ("second", sdv.ts_argmax(close, 3) + 1), ("constant", sdv.Expr("const", attrs={"val": -0.0}))]
    roots = [expr for _, expr in items]
    if container is None:
        exprs = roots[0]
    elif container in (dict, MappingProxyType):
        exprs = container(dict(items))
    else:
        exprs = container(roots)
    expected = sdv.compute(exprs)
    actual = sdv.compute_to_host(exprs, batch_size=batch_size)
    assert type(actual) is type(expected)
    if isinstance(expected, dict):
        assert list(actual) == [name for name, _ in items]
    for host, cuda in zip(_host_values(actual), _host_values(expected), strict=True):
        assert host.device.type == "cpu"
        assert host.dtype == torch.float32
        assert host.is_pinned()
        assert torch.equal(host.view(torch.int32), cuda.cpu().view(torch.int32))


@CUDA
@pytest.mark.parametrize("pin_memory,async_copy", [(False, False), (False, True), (True, False)])
def test_host_export_copy_options(pin_memory, async_copy):
    values = torch.arange(24, device="cuda", dtype=torch.float32).reshape(2, 3, 4)
    roots = (sdv.cs_demean(values), sdv.abs(values[0]))
    expected = sdv.compute(roots)
    actual = sdv.compute_to_host(roots, pin_memory=pin_memory, async_copy=async_copy, batch_size=1)
    for host, cuda in zip(actual, expected, strict=True):
        assert host.is_pinned() is pin_memory
        assert torch.equal(host.view(torch.int32), cuda.cpu().view(torch.int32))


@CUDA
def test_host_export_on_side_stream_releases_device_buffers():
    prices = torch.empty((128, 249), device="cuda")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        prices.fill_(1)
        factors = [sdv.abs(prices) + n for n in range(7)]
        sdv.compute_to_host(factors, batch_size=2)
        allocated = torch.cuda.memory_allocated()
        for i in range(1, 7):
            prices.fill_(i)
            result = sdv.compute_to_host(factors, batch_size=2)
            assert torch.cuda.current_stream() == stream
            assert torch.cuda.memory_allocated() == allocated
            assert [out.unique().item() for out in result] == list(range(i, i + 7))


@CUDA
def test_host_export_validates_full_input_shape_across_batches():
    first = torch.ones((9, 2), device="cuda")
    second = torch.ones((9, 3), device="cuda")
    with pytest.raises(ValueError, match="same .* shape"):
        sdv.compute_to_host([sdv.abs(first), sdv.abs(second)], batch_size=1)


@pytest.mark.parametrize("option", [{"pin_memory": 1}, {"async_copy": None}, {"batch_size": False}, {"batch_size": 0}])
def test_host_export_validates_options(option):
    with pytest.raises((TypeError, ValueError)):
        sdv.compute_to_host([], **option)


@CUDA
def test_epilogue_removes_two_alpha001_stages():
    rng = np.random.default_rng(731)
    close = rng.integers(1, 10, size=(35, 13)).astype(np.float32)
    returns = rng.normal(0.0, 0.02, close.shape).astype(np.float32)
    returns[6, 0], returns[29, -1] = np.nan, np.inf
    factor = alpha001({name: torch.from_numpy(values).cuda()
                       for name, values in {"close": close, "returns": returns}.items()})
    fused = sdv.inspect_plan(factor)
    assert fused.count("FusedStage[pointwise]") == 2
    base = sdv.CompileConfig(fuse_epilogues=False)
    assert sdv.inspect_plan(factor, config=base).count("FusedStage[pointwise]") == 4
    result = sdv.compute(factor).cpu().numpy()
    np.testing.assert_array_equal(result, sdv.compute(factor, config=base).cpu().numpy())

    ref = np.full(close.shape, np.nan, dtype=np.float32)
    selected = close.copy()
    for day in range(len(close)):
        for col in range(close.shape[1]):
            window = returns[max(0, day - 19):day + 1, col].astype(np.float64)
            today = returns[day, col]
            if not np.isfinite(today):
                selected[day, col] = np.nan
            elif today < 0:
                selected[day, col] = window.std(ddof=1) if day >= 19 and np.isfinite(window).all() else np.nan
    for day in range(4, len(close)):
        window = selected[day - 4:day + 1]
        finite = np.isfinite(window).all(axis=0)
        positions = np.argmax(window[:, finite], axis=0)
        if positions.size:
            lo = (positions[:, None] > positions).sum(axis=1)
            ties = (positions[:, None] == positions).sum(axis=1)
            rank = (lo + (ties + 1) * 0.5).astype(np.float32) / np.float32(positions.size)
            ref[day, finite] = rank.astype(np.float64) - 0.5
    np.testing.assert_array_equal(result, ref)


@CUDA
@pytest.mark.parametrize("compute_dtype", ["float64", "float32"])
def test_epilogue_preserves_intermediates_and_fusable_precision(compute_dtype):
    x = torch.tensor([[0.0, -0.0, 1e-20, 1e20], [-0.0, 0.0, 2e-20, -1e20],
                      [0.0, -0.0, 3e-20, 2.0], [0.0, -0.0, 4e-20, 3.0]],
                     device="cuda")
    shared = sdv.rolling_max(x, 2)
    moment = sdv.rolling_sum(x, 2)
    sensitive = (moment + 1e-12) - 1e-12
    stage = _partition({ "a": shared * 2, "b": shared + 3 }).stages[0]
    assert not stage.epilogues
    roots = {"a": shared, "b": -shared, "c": sensitive, "d": moment + 1e-12}
    base = sdv.CompileConfig(compute_dtype=compute_dtype, fuse_epilogues=False)
    optimized = sdv.CompileConfig(compute_dtype=compute_dtype)
    for name, output in sdv.compute(roots, config=optimized).items():
        expected = sdv.compute(roots, config=base)[name]
        assert torch.equal(output[~output.isnan()].view(torch.int32),
                           expected[~expected.isnan()].view(torch.int32))
        assert torch.equal(output.isnan(), expected.isnan())


@CUDA
def test_epilogue_reuses_binary_with_runtime_scalars(monkeypatch):
    launch = JITFunction.run
    binaries = set()

    def record(jit_fn, *args, grid, warmup, **kwargs):
        binary = launch(jit_fn, *args, grid=grid, warmup=warmup, **kwargs)
        if not warmup and binary is not None:
            binaries.add(binary)
        return binary

    monkeypatch.setattr(JITFunction, "run", record)
    x = torch.tensor([[0.0, -0.0, 1.0, float("inf")], [-0.0, 0.0, 2.0, float("nan")],
                      [0.0, -0.0, 1.0, float("-inf")]], device="cuda")
    source = sdv.rolling_max(x, 2)
    sdv.compute(source)
    candidates = (source + 0., source - 0., source * -0.0, -source,
                  sdv.sign(source * 2.125 + 7), sdv.abs(-source + 0.01))
    results = [sdv.compute(expr) for expr in candidates]
    assert all(not isinstance(stage, FusedStage) for expr in candidates for stage in _partition(expr).stages)
    assert len(binaries) == 1
    assert all(not binary.n_spills for binary in binaries)
    for expr, output in zip(candidates, results):
        expected = sdv.compute(expr, config=sdv.CompileConfig(fuse_epilogues=False))
        assert torch.equal(output[~output.isnan()].view(torch.int32),
                           expected[~expected.isnan()].view(torch.int32))
        assert torch.equal(output.isnan(), expected.isnan())
