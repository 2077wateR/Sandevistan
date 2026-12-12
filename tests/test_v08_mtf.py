import numpy as np
import pytest
import torch
import triton

import sandevistan as sdv
from sandevistan.codegen import _KERNEL_CACHE
from sandevistan.eval import _pearson_kernel
from sandevistan.partition import _partition

from test_v05_grid import reference_ic
from test_v06_talib_alignment import ema64, macd64
from test_v07_indicators import panel, reference_atr, reference_bbands, reference_rsi, reference_tr


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")


def test_irregular_timeframe():
    timestamps = np.array([0, 1, 4, 8, 9, 31])
    tf = sdv.build_timeframe_index(timestamps, 5)
    assert tf.length == 6 and tf.num_bars == 3
    assert tf.bar_close_indices.tolist() == [2, 4, 5]
    assert tf.bar_close_mask.tolist() == [False, False, True, False, True, True]
    assert tf.closed_bar_idx.tolist() == [-1, -1, 0, 0, 1, 2]
    x = torch.arange(6, device="cuda", dtype=torch.float32)[:, None]
    torch.testing.assert_close(sdv.resample_series(x, tf), x[[2, 4, 5]])
    dense = sdv.align_to_base(sdv.resample_series(x, tf), tf)
    torch.testing.assert_close(dense, x.new_tensor([np.nan, np.nan, 2, 2, 4, 5])[:, None], equal_nan=True)
    assert sdv.infer_lookback(sdv.ema(x, 2, timeframe=tf)) == 4
    assert sdv.infer_lookback(sdv.ema(x, 2, timeframe=tf, mtf_mode="live")) == 3


@pytest.mark.parametrize("mode", ["closed", "live"])
def test_ema_only_commits_on_edge(mode):
    tf = sdv.build_timeframe_index([0, 1, 2, 3, 4, 5], 2)
    x = torch.tensor([4, 6, 9, 12, 15, 18], dtype=torch.float32, device="cuda")[:, None]
    expected = [np.nan, np.nan, np.nan, 9, 9, 15] if mode == "closed" else [np.nan, np.nan, 7.5, 9, 13, 15]
    torch.testing.assert_close(
        sdv.compute(sdv.ema(x, 2, timeframe=tf, mtf_mode=mode)),
        x.new_tensor(expected)[:, None], equal_nan=True, atol=0, rtol=0,
    )


def _minutes():
    return np.r_[np.arange(3, 75), np.arange(136, 190), np.arange(362, 470), np.arange(510, 611)]


def _prices():
    h, l, c = panel(5, t=len(_minutes()))
    h[:20, 0] = l[:20, 0] = c[:20, 0] = np.nan
    h[81:115, 2] = l[81:115, 2] = c[81:115, 2] = np.nan
    h[3::19, 3], l[5::8, 3], c[1::5, 3] = np.inf, np.nan, np.nan
    return h, l, c


def _indicators(h, l, c, **axis):
    return (sdv.ema(c, 4, **axis), *sdv.macd(c, 2, 5, 3, **axis),
            sdv.rsi(c, 4, **axis), sdv.trange(h, l, c, **axis),
            sdv.atr(h, l, c, 3, **axis), sdv.atr(h, l, c, 1, **axis))


def _indicators_numpy(h, l, c):
    return (ema64(c, 4), *macd64(c, 2, 5, 3), reference_rsi(c, 4), reference_tr(h, l, c),
            reference_atr(h, l, c, 3), reference_atr(h, l, c, 1))


def _np_bucket(rows, agg):
    """Independent reference for one partially or fully observed bucket."""
    rows = np.asarray(rows, dtype=np.float64)
    finite = np.isfinite(rows)
    if agg in ("first", "last"):
        choices, valid = (rows, finite) if agg == "first" else (rows[::-1], finite[::-1])
        value = choices[valid.argmax(axis=0), np.arange(rows.shape[1])]
    elif agg == "max":
        value = np.where(finite, rows, -np.inf).max(axis=0)
    elif agg == "min":
        value = np.where(finite, rows, np.inf).min(axis=0)
    else:
        value = np.where(finite, rows, 0.0).sum(axis=0)
    return np.where(finite.any(axis=0), value, np.nan)


@pytest.mark.parametrize("freq", ["5m", "15m"])
def test_closed_matches_resampling_exactly(freq):
    h, l, c = (torch.from_numpy(x).cuda() for x in _prices())
    tf = sdv.build_timeframe_index(_minutes() * 60, freq)
    compressed = sdv.resample_ohlcv(tf, high=h, low=l, close=c)
    baseline = sdv.compute(_indicators(*(compressed[k] for k in ("high", "low", "close"))))
    actual = sdv.compute(_indicators(h, l, c, timeframe=tf))
    for fused, htf in zip(actual, baseline):
        torch.testing.assert_close(fused, sdv.align_to_base(htf, tf), atol=0, rtol=0, equal_nan=True)
    dynamic_atr = sdv.atr(h, l, c, sdv.param("p"), timeframe=tf)
    expected = torch.stack([actual[7], actual[6]])
    torch.testing.assert_close(sdv.compute_grid(dynamic_atr, {"p": [1, 3]}), expected,
                               atol=0, rtol=0, equal_nan=True)


@pytest.mark.parametrize("width", [5, 15])
def test_live_against_numpy_prefixes(width):
    prices = _prices()
    t, n = prices[0].shape
    buckets = _minutes() // width
    tf = sdv.build_timeframe_index(_minutes() * 60, f"{width}m")
    gpu = tuple(torch.from_numpy(x).cuda() for x in prices)
    actual = sdv.compute(_indicators(*gpu, timeframe=tf, mtf_mode="live"))
    reference = np.empty((len(actual), t, n), dtype=np.float64)
    history = [[] for _ in prices]
    start = 0
    for i, bucket in enumerate(buckets):
        partial = [_np_bucket(x[start:i + 1], agg) for x, agg in zip(prices, ("max", "min", "last"))]
        ref = _indicators_numpy(*(np.stack([*past, row]) for past, row in zip(history, partial)))
        reference[:, i] = [x[-1] for x in ref]
        if i + 1 == t or buckets[i + 1] != bucket:
            for past, row in zip(history, partial):
                past.append(row)
            start = i + 1
    for out, ref in zip(actual, reference):
        value = out.cpu().numpy()
        rounded = ref.astype(np.float32)
        np.testing.assert_array_equal(np.isnan(value), np.isnan(rounded))
        valid = np.isfinite(rounded)
        ulp = np.abs(np.spacing(rounded[valid]))
        np.testing.assert_array_less(np.abs(value[valid] - rounded[valid]), 2 * ulp + 1e-12)


@pytest.mark.parametrize("freq", ["5m", "15m"])
@pytest.mark.parametrize("mode", ["closed", "live"])
def test_future_prices_cannot_change_prefix(freq, mode):
    rng = np.random.default_rng(96)
    data = _prices()
    prices = tuple(torch.from_numpy(x).cuda() for x in data)
    tf = sdv.build_timeframe_index(_minutes() * 60, freq)
    settings = dict(timeframe=tf, mtf_mode=mode)
    original = sdv.compute(_indicators(*prices, **settings))
    closes = tf.bar_close_indices.tolist()
    for stop in (closes[len(closes) // 2] - 1, closes[len(closes) // 2], len(_minutes()) - 3):
        changed = tuple(torch.from_numpy(np.concatenate([
            x[:stop + 1], rng.normal(240, 20, size=x[stop + 1:].shape).astype(np.float32)
        ])).cuda() for x in data)
        outputs = sdv.compute(_indicators(*changed, **settings))
        for a, b in zip(original, outputs):
            assert torch.equal(a[:stop + 1].view(torch.int32), b[:stop + 1].view(torch.int32))
        assert not torch.equal(original[0][stop + 1:], outputs[0][stop + 1:])


def mixed_factor(h, l, c, tf5, tf15, tf60, base, fast, slow, signal, rsi, atr):
    histogram = sdv.macd(c, fast, slow, signal, timeframe=tf5, mtf_mode="live")[2]
    return (sdv.ema(c, base) + histogram + sdv.rsi(c, rsi, timeframe=tf15)
            + sdv.atr(h, l, c, atr, timeframe=tf60))


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_mixed_grid_reuses_single_spill_free_kernel(dtype, monkeypatch):
    config = sdv.CompileConfig(compute_dtype=dtype, max_stateful_ops=10, fuse_online_ic=False)
    sdv.clear_cache()
    _pearson_kernel.device_caches.clear()
    compiles = []
    monkeypatch.setattr(triton.knobs.runtime, "jit_cache_hook", lambda fn, **kw: compiles.append(fn.name))
    names = ("base", "fast", "slow", "signal", "rsi", "atr")
    for t, n, count, chunk, offset in ((385, 127, 3, 2, 0), (454, 130, 4, 3, 19)):
        h, l, c = (torch.from_numpy(x).cuda() for x in panel(n, t=t))
        ts = (np.arange(t) + offset) * 60
        axes = tuple(sdv.build_timeframe_index(ts, freq) for freq in ("5m", "15m", "60m"))
        inputs = (h, l, c, *axes)
        expr = mixed_factor(*inputs, *(sdv.param(name) for name in names))
        params = dict(zip(names, ([12] * count, [2] * count, [6] * count, [4] * count,
                                  [3] * count, list(range(1, count + 1)))))
        (stage,) = _partition(expr, config).stages
        assert stage.state_weight == 10
        assert stage.lowered.is_batched and len(stage.lowered.timeframes) == 3
        assert sdv.inspect_code(expr, config=config).count("for t in range(T)") == 1
        assert sdv.inspect_code(expr, config=config).count("tl.load(clock") == 3
        expected_start = axes[-1].bar_close_indices[count].item()
        assert sdv.infer_lookback(expr, params) == expected_start
        found = sdv.grid_search(expr, params, c, param_chunk_size=chunk, config=config)
        assert found.effective_start_idx == expected_start
        actual = sdv.compute_grid(expr, params, config=config)
        with monkeypatch.context() as m:
            m.setattr(triton.knobs.runtime, "jit_cache_hook", None)
            expected = torch.stack([mixed_factor(*inputs, *row).compute(config=config)
                                    for row in zip(*params.values())])
        torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=True)
        torch.testing.assert_close(found.daily_ic, reference_ic(expected, c), atol=2e-6, rtol=1e-5,
                                   equal_nan=True)
    assert compiles.count("_pearson_kernel") == 1
    assert sum(name.startswith("fused_kernel_") for name in compiles) == 1
    generated = [b for name, entry in _KERNEL_CACHE.items() for b in entry.binaries
                 if name == stage.lowered.struct_hash]
    assert len(generated) == 1 and generated[0].n_spills == 0
    assert all(binary.n_spills == 0 for entry in _KERNEL_CACHE.values() for binary in entry.binaries)


def test_resample_all_fields_bands_and_batched_alignment():
    minutes = np.array([1, 3, 5, 8, 9, 15, 16, 19, 21, 22, 24, 45, 49, 50, 51, 56, 59])
    ts = np.datetime64("2026-12-07") + minutes.astype("timedelta64[m]")
    tf = sdv.build_timeframe_index(ts, "5m")
    ohlcv = dict(zip(("open", "high", "low", "close", "volume"),
                     (np.arange(len(ts) * 2, dtype=np.float32).reshape(-1, 2) + off for off in range(5))))
    for x in ohlcv.values():
        x[0, 0] = x[4, 0] = x[5:8, 0] = np.nan
        x[7, 1] = np.inf
    selected = sdv.resample_ohlcv(tf, **{k: torch.from_numpy(v).cuda() for k, v in ohlcv.items()})
    buckets = minutes // 5
    expected = {}
    for (name, x), agg in zip(ohlcv.items(), ("first", "max", "min", "last", "sum")):
        expected[name] = np.stack([_np_bucket(x[buckets == b], agg) for b in np.unique(buckets)])
        np.testing.assert_array_equal(selected[name].cpu().numpy(), expected[name].astype(np.float32))
    bars = sdv.compute(sdv.bbands(selected["close"], 2))
    aligned = sdv.align_to_base(torch.stack(bars), tf)
    index = np.searchsorted(tf.bar_close_indices.numpy(), np.arange(len(ts)), side="right") - 1
    reference = np.stack(reference_bbands(expected["close"], 2))[:, index.clip(min=0)]
    reference[:, index < 0] = np.nan
    np.testing.assert_allclose(aligned.cpu().numpy(), reference, atol=5e-6, rtol=1e-7, equal_nan=True)


def test_validation_hash_topology_and_lookbacks():
    t = np.arange(210) * 60 + 1_785_600_000
    axes = [sdv.build_timeframe_index(v, "5m") for v in
            (t, t * 1_000, t * 1_000_000_000, t.astype("datetime64[s]"))]
    for tf in axes[1:]:
        assert torch.equal(tf.bar_close_mask, axes[0].bar_close_mask)
    offsets = np.array([0, 2, 4, 8, 32]) * 60
    for scale in (1, 10**3, 10**9):
        assert sdv.build_timeframe_index(offsets * scale, "5m").bar_close_indices.tolist() == [2, 3, 4]
    x = torch.ones((len(t), 2), device="cuda")
    tf, other = axes[:2]
    k = 33
    for mode, warmup in (("closed", tf.bar_close_indices[k].item()),
                         ("live", tf.bar_close_indices[k - 1].item() + 1)):
        assert sdv.infer_lookback(sdv.macd(x, timeframe=tf, mtf_mode=mode)) == warmup

    def kernel(a, b, mode):
        expr = sdv.ema(x, 2, timeframe=a) + sdv.ema(x, 3, timeframe=b, mtf_mode=mode)
        return _partition(expr).stages[0].lowered.struct_hash

    assert kernel(tf, tf, "closed") == kernel(other, other, "closed")
    assert kernel(tf, other, "closed") != kernel(tf, tf, "closed")
    assert kernel(tf, tf, "closed") != kernel(tf, tf, "live")
    assert sdv.infer_lookback(sdv.ema(x, 1, timeframe=tf, mtf_mode="live")) == 0

    for ts in ([], [[1]], [2, 1], [1.0, 2.0], np.array(["NaT"], dtype="datetime64[s]")):
        with pytest.raises(ValueError, match="timestamps"):
            sdv.build_timeframe_index(ts, "5m")
    for freq in (True, 0, -2, 1.5, "0m", "five"):
        with pytest.raises(ValueError, match="freq"):
            sdv.build_timeframe_index(t, freq)
    for mode in ("future", "live"):
        for build in (lambda: sdv.ema(x, 3, mtf_mode=mode), lambda: sdv.macd(x, mtf_mode=mode),
                      lambda: sdv.rsi(x, mtf_mode=mode), lambda: sdv.trange(x, x, x, mtf_mode=mode),
                      lambda: sdv.atr(x, x, x, mtf_mode=mode)):
            with pytest.raises(ValueError, match="mtf_mode"):
                build()
    short = sdv.build_timeframe_index(t[:20], "5m")
    with pytest.raises(ValueError, match="length"):
        sdv.compute(sdv.ema(x, 2, timeframe=short))
    with pytest.raises(ValueError, match="length"):
        sdv.resample_series(x, short)
    with pytest.raises(ValueError, match="length"):
        sdv.align_to_base(x, short)
    expr = sdv.rsi(x[:20], sdv.param("p"), timeframe=short)
    with pytest.raises(ValueError, match="insufficient"):
        sdv.infer_lookback(expr, {"p": [short.num_bars]})
    with pytest.raises(ValueError, match="insufficient"):
        sdv.grid_search(expr, {"p": [short.num_bars]}, x[:20])


def test_grid_fuses_fixed_and_parameterized_mtf_branches():
    h, l, c = (torch.from_numpy(x).cuda() for x in panel(33, t=360))
    ts = np.arange(len(c)) * 60
    axes = [sdv.build_timeframe_index(ts, freq) for freq in ("5m", "15m", "60m")]
    inputs = (h, l, c, *axes)
    expr = mixed_factor(*inputs, 12, 2, 6, 4, 3, sdv.param("atr"))
    config = sdv.CompileConfig(max_stateful_ops=10)
    (stage,) = _partition(expr, config).stages
    assert stage.lowered.is_batched and stage.state_weight == 10
    expected = torch.stack([mixed_factor(*inputs, 12, 2, 6, 4, 3, p).compute(config=config) for p in (2, 3)])
    torch.testing.assert_close(sdv.compute_grid(expr, {"atr": [2, 3]}, config=config), expected,
                               atol=0, rtol=0, equal_nan=True)
