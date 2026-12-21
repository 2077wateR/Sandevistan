import numpy as np
import pytest
import torch
import triton

import sandevistan as sdv
from sandevistan.codegen import _KERNEL_CACHE
from sandevistan.partition import FusedStage, _partition

from test_v05_grid import reference_ic
from test_v06_talib_alignment import close_enough


cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")


def _wilder(x, accept, period):
    out = np.full_like(x, np.nan)
    state = np.zeros(x.shape[1])
    count = np.zeros(x.shape[1], dtype=np.int64)
    for t in range(len(x)):
        seeded = count == period
        count += accept[t] & ~seeded
        initial = state + np.where(accept[t], x[t], 0.0)
        initial = np.where(count == period, initial / period, initial)
        updated = (state * (period - 1) + x[t]) / period
        state = np.where(accept[t], np.where(seeded, updated, initial), state)
        out[t] = np.where(count == period, state, np.nan)
    return out


def reference_rsi(x, period):
    x = x.astype(np.float64)
    previous = np.full(x.shape[1], np.nan)
    changes = np.zeros_like(x)
    accepted = np.zeros_like(x, dtype=bool)
    for t, row in enumerate(x):
        valid = np.isfinite(row)
        accepted[t] = valid & np.isfinite(previous)
        with np.errstate(invalid="ignore"):
            changes[t] = np.where(accepted[t], row - previous, 0.0)
        previous = np.where(valid, row, previous)
    gain = _wilder(np.maximum(changes, 0), accepted, period)
    loss = _wilder(np.maximum(-changes, 0), accepted, period)
    total = gain + loss
    return 100 * gain / np.where(total == 0, 1, total)


def reference_tr(high, low, close):
    rows = np.broadcast_arrays(high.astype(np.float64), low.astype(np.float64), close.astype(np.float64))
    result = np.full_like(rows[0], np.nan)
    previous = np.full(result.shape[1], np.nan)
    for i, (h, l, c) in enumerate(zip(*rows)):
        valid = np.isfinite(h) & np.isfinite(l) & np.isfinite(c)
        with np.errstate(invalid="ignore"):
            value = np.maximum(np.maximum(h - l, np.abs(h - previous)), np.abs(l - previous))
        result[i] = np.where(valid & np.isfinite(previous), value, np.nan)
        previous = np.where(valid, c, previous)
    return result


def reference_atr(high, low, close, period):
    tr = reference_tr(high, low, close)
    return _wilder(tr, np.isfinite(tr), period) if period != 1 else tr


def reference_bbands(x, period, up=2.0, down=2.0):
    windows = np.lib.stride_tricks.sliding_window_view(x.astype(np.float64), period, axis=0)
    middle = np.full(x.shape, np.nan)
    std = np.full(x.shape, np.nan)
    middle[period - 1:] = windows.mean(axis=-1)
    std[period - 1:] = windows.std(axis=-1)
    return middle + up * std, middle, middle - down * std


def panel(n, t=79, seed=71):
    rng = np.random.default_rng(seed)
    close = (100 + rng.normal(size=(t, n)) * 3).astype(np.float32)
    high = (close + rng.uniform(0.25, 2, size=close.shape)).astype(np.float32)
    low = (close - rng.uniform(0.25, 2, size=close.shape)).astype(np.float32)
    return high, low, close


@cuda_only
@pytest.mark.parametrize("n", [1, 127, 1025, 4096])
@pytest.mark.parametrize("p", [1, 2, 14, 20, 60])
def test_native_and_numpy_alignment(n, p):
    h, l, c = panel(n)
    ht, lt, ct = (torch.from_numpy(x).cuda() for x in (h, l, c))
    w = max(2, p)
    gpu = sdv.compute((sdv.rsi(ct, p), sdv.trange(ht, lt, ct), sdv.atr(ht, lt, ct, p),
                       *sdv.bbands(ct, w, -1.5, 2.7)))
    actual = tuple(value.cpu().numpy() for value in gpu)
    expected = (reference_rsi(c, p), reference_tr(h, l, c), reference_atr(h, l, c, p),
                *reference_bbands(c, w, -1.5, 2.7))
    for value, target in zip(actual, expected):
        close_enough(value, target)
    try:
        import talib
    except ImportError:
        return
    for column in sorted({0, n - 1}):
        hh, ll, cc = (x[:, column].astype(np.float64) for x in (h, l, c))
        native = (talib.RSI(cc, p) if p >= 2 else expected[0][:, column],
                  talib.TRANGE(hh, ll, cc), talib.ATR(hh, ll, cc, p),
                  *talib.BBANDS(cc, w, -1.5, 2.7))
        for value, target in zip(actual, native):
            close_enough(value[:, column], target)


@cuda_only
def test_flat_prices_and_independent_suspensions():
    h, l, c = panel(5, t=32)
    h[:, 0] = l[:, 0] = c[:, 0] = 1e6 + 0.1
    c[:4, 1] = np.nan
    h[:5, 2] = np.nan
    l[6:9, 3] = np.nan
    c[11:14, 2] = np.nan
    h[16, 4] = np.inf
    ht, lt, ct = (torch.from_numpy(x).cuda() for x in (h, l, c))
    p = 7
    result = sdv.compute((sdv.rsi(ct, p), sdv.trange(ht, lt, ct), sdv.atr(ht, lt, ct, p),
                          *sdv.bbands(ct, p)))
    expected = (reference_rsi(c, p), reference_tr(h, l, c), reference_atr(h, l, c, p), *reference_bbands(c, p))
    for value, target in zip(result, expected):
        close_enough(value.cpu().numpy(), target)
    assert (result[0][p:, 0] == 0).all()
    assert (result[2][p:, 0] == 0).all()
    assert torch.equal(result[3][p - 1:, 0], result[5][p - 1:, 0])
    assert result[1][16, 4].isnan()
    assert result[2][16, 4] == result[2][15, 4]


def test_static_validation_and_lookback():
    x = torch.empty((80, 31), device="meta")
    for p in (True, 0, -1, 1.5, float("inf"), float("nan")):
        for build in (lambda: sdv.rsi(x, p), lambda: sdv.atr(x, x, x, p)):
            with pytest.raises((ValueError, TypeError)):
                build()
    with pytest.raises((ValueError, TypeError)):
        sdv.bbands(x, sdv.param("period"))
    for value in (True, float("nan"), float("inf"), -float("inf"), "2"):
        with pytest.raises((ValueError, TypeError)):
            sdv.bbands(x, nbdevup=value)
    expr = sdv.atr(sdv.shift(x, 2), x, sdv.ema(x, 4), sdv.param("p"))
    assert sdv.infer_lookback(expr, {"p": [1, 7]}) == 10
    assert sdv.infer_lookback(sdv.trange(x, x, x)) == 1
    assert sdv.infer_lookback(sdv.bbands(sdv.rsi(x, 3), 5)) == 7


@cuda_only
def test_budget_counts_weights_and_no_spills():
    h, l, c = (torch.from_numpy(x).cuda() for x in panel(129))
    expr = sdv.rsi(c, 5) + sdv.rsi(c, 9) + sdv.atr(h, l, c, 6) + sdv.ema(c, 8) + sdv.rsi(c, 13)
    stages = [stage for stage in _partition(expr).stages if isinstance(stage, FusedStage)]
    assert len(stages) >= 2
    assert all(stage.state_weight <= 6 for stage in stages)
    sdv.clear_cache()
    expr.compute()
    assert all(binary.n_spills == 0 for entry in _KERNEL_CACHE.values() for binary in entry.binaries)


@cuda_only
def test_grid_reuse_and_one_pass_bands(monkeypatch):
    from sandevistan import ops_triton
    from sandevistan.eval import _pearson_kernel

    ops_triton._rolling_kernel.device_caches.clear()
    _pearson_kernel.device_caches.clear()
    sdv.clear_cache()
    events = []
    monkeypatch.setattr(triton.knobs.runtime, "jit_cache_hook", lambda fn, **event: events.append(fn.name))
    p, up, down = (sdv.param(name) for name in ("p", "up", "dn"))
    for t, n, periods, chunk, w in ((58, 127, [1, 3, 5], 2, 8), (70, 129, [3, 7, 11, 17], 3, 9)):
        h, l, c = panel(n, t=t)
        ht, lt, ct = (torch.from_numpy(x).cuda() for x in (h, l, c))
        rsi, atr = sdv.rsi(ct, p), sdv.atr(ht, lt, ct, p)
        hi, mid, lo = sdv.bbands(ct, w, up, down)
        assert sdv.inspect_plan((hi, mid, lo)).count("rolling_mean_std") == 1
        count = len(periods)
        params = {"p": periods, "up": [1.0 + i * 0.25 for i in range(count)], "dn": [-1.5] * count}
        expr = rsi + atr + hi
        actual = sdv.grid_search(expr, params, ct, param_chunk_size=chunk)
        assert actual.effective_start_idx == max(max(periods), w - 1)
        expected_factor = np.stack([
            reference_rsi(c, size) + reference_atr(h, l, c, size) + reference_bbands(c, w, u, -1.5)[0]
            for size, u in zip(periods, params["up"])
        ])
        expected_ic = reference_ic(torch.from_numpy(expected_factor).cuda(), ct)
        torch.testing.assert_close(actual.daily_ic, expected_ic, rtol=1e-4, atol=1e-5, equal_nan=True)
        for expr, ref in ((rsi, [reference_rsi(c, v) for v in periods]),
                          (atr, [reference_atr(h, l, c, v) for v in periods]),
                          (hi, [reference_bbands(c, w, u, -1.5)[0] for u in params["up"]])):
            close_enough(sdv.compute_grid(expr, params).cpu().numpy(), np.stack(ref))
    assert events.count("_rolling_kernel") == 1
    assert events.count("_pearson_kernel") == 1
    assert len(events) == len(set(events))


@cuda_only
def test_batched_rolling_mean_std_and_bad_dynamic_deviation(monkeypatch):
    from sandevistan import ops_triton

    ops_triton._rolling_kernel.device_caches.clear()
    compiles = []
    monkeypatch.setattr(triton.knobs.runtime, "jit_cache_hook", lambda fn, **kw: compiles.append(fn.name))
    for shape, w in (((22, 127), 6), ((2, 24, 129), 8), ((3, 23, 17), 4)):
        panel_tensor = torch.rand(shape, device="cuda")
        mean, std = ops_triton.rolling_mean_std(panel_tensor, w)
        windows = panel_tensor.unfold(-2, w, 1)
        torch.testing.assert_close(mean[..., w-1:, :], windows.mean(-1))
        torch.testing.assert_close(std[..., w-1:, :], windows.std(-1, correction=0))
    assert compiles == ["_rolling_kernel"]

    ct = torch.rand((14, 17), device="cuda")
    for value in (float("nan"), float("inf"), True):
        with pytest.raises((ValueError, TypeError), match="nbdev"):
            sdv.compute_grid(sdv.bbands(ct, 3, sdv.param("up"))[0], {"up": [value]})
    for value in (True, 0, -1, 1.5, float("nan"), float("inf")):
        for expr in (sdv.rsi(ct, sdv.param("p")), sdv.atr(ct, ct, ct, sdv.param("p"))):
            with pytest.raises((ValueError, TypeError), match="period"):
                sdv.compute_grid(expr, {"p": [3, value]})


@cuda_only
def test_combined_moments_recover_mean_after_a_large_anchor_and_infinities():
    from sandevistan import ops_triton

    x = torch.full((32, 2), 0.01, device="cuda")
    x[:6, 0] = 1e20
    x[8::2, 0] += 1e-4
    x[5, 1] = torch.inf
    x[6, 1] = -torch.inf
    x[14, 1] = torch.nan
    combined_mean, combined_std = ops_triton.rolling_mean_std(x, 5)
    torch.testing.assert_close(combined_mean, ops_triton.rolling_mean(x, 5), rtol=1e-5, atol=1e-7, equal_nan=True)
    torch.testing.assert_close(combined_std[:, 1], ops_triton.rolling_std(x, 5, 0)[:, 1], equal_nan=True)
    reference = x[:, 0].double().unfold(0, 5, 1).std(-1, correction=0).float()
    torch.testing.assert_close(combined_std[10:, 0], reference[6:], rtol=1e-5, atol=1e-7)
