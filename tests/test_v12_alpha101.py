"""WorldQuant Alpha101 CPU differentials and end-to-end CUDA acceptance."""

import re

from importlib import import_module
from operator import eq, gt, lt

import numpy as np
import pytest
import torch
import triton
from triton.runtime.jit import JITFunction

import sandevistan as sdv
from sandevistan.codegen import _KERNEL_CACHE


ALPHA_NAMES = tuple(f"alpha{i:03}" for i in range(1, 102))
REFERENCE_IDS = (1, 2, 7, 9, 21, 29, 32, 48, 58, 71, 81, 84, 92, 100, 101)
requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")


@pytest.fixture(scope="module")
def alpha_module():
    return import_module("sandevistan.alpha101")


@pytest.fixture(scope="module")
def alpha_panels():
    rng = np.random.default_rng(212)
    t, n = 320, 128
    shape = (t, n)
    close = rng.uniform(2, 14, n) * np.exp(np.cumsum(rng.normal(0, 0.025, shape), axis=0))
    # Alpha096 needs a long uninterrupted run of nonconstant three-bar ranks.
    # Give one asset a recurring price and liquidity cycle to exercise it.
    days = np.arange(t)
    cycle = np.sin(days * (6 * np.pi / 7))
    close[:, 1] = 6 + 0.08 * cycle + 0.001 * days
    open_ = close * np.exp(rng.normal(0, 0.025, shape))
    high = np.maximum(open_, close) * np.exp(rng.uniform(0.001, 0.04, shape))
    low = np.minimum(open_, close) * np.exp(rng.uniform(-0.04, -0.001, shape))
    vwap = low + rng.uniform(0.25, 0.75, shape) * (high - low)
    volume = rng.lognormal(10, 1.45, shape)
    volume[:, 1] = 200_000 * (1 + 0.25 * cycle) / vwap[:, 1]
    cap = close * rng.uniform(1e6, 1e8, n)
    panels = {
        name: values.astype(np.float32)
        for name, values in dict(open=open_, high=high, low=low, close=close,
                                 vwap=vwap, volume=volume, cap=cap).items()
    }
    # Leave enough uninterrupted history for the 250-bar factors while
    # exercising different sectors and assets through both isolated gaps.
    for values in panels.values():
        values[12:14, ::11] = np.nan
        values[287, 3::13] = np.nan
    returns = np.full(shape, np.nan, dtype=np.float32)
    observed = panels["close"].astype(np.float64)
    returns[1:] = observed[1:] / observed[:-1] - 1
    panels["returns"] = returns
    classification = np.tile(np.arange(n, dtype=np.int32), (t, 1))
    classification[201:, ::7] += 3
    panels.update(sector=classification % 4, industry=classification % 8,
                  subindustry=classification % 16)
    return panels


@pytest.fixture(scope="module")
def alpha_cuda_panels(alpha_panels):
    return {name: torch.from_numpy(values).cuda() for name, values in alpha_panels.items()}


@pytest.fixture
def launched_binaries(monkeypatch):
    # The return value is Triton's actual binary, even for a cache hit. Observe
    # every JIT launch here so standalone rolling and cross kernels count too.
    launch = JITFunction.run
    binaries = set()

    def record(jit_fn, *args, grid, warmup, **kwargs):
        binary = launch(jit_fn, *args, grid=grid, warmup=warmup, **kwargs)
        if not warmup and binary is not None:
            binaries.add(binary)
        return binary

    monkeypatch.setattr(JITFunction, "run", record)
    return binaries


def test_alpha101_registry(alpha_module):
    registry = alpha_module.ALPHA101
    assert len(registry) == 101
    assert set(registry) == set(ALPHA_NAMES)
    for name in ALPHA_NAMES:
        assert callable(registry[name])
        assert registry[name] is getattr(alpha_module, name)


@requires_cuda
@pytest.mark.parametrize("name", ALPHA_NAMES)
def test_alpha101_runs_without_infinity_or_spills(name, alpha_module, alpha_cuda_panels, launched_binaries):
    factor = alpha_module.ALPHA101[name](alpha_cuda_panels)
    output = sdv.compute(factor)
    assert output.is_cuda
    assert output.shape == alpha_cuda_panels["close"].shape
    assert torch.isfinite(output).any()
    assert not torch.isinf(output).any()
    assert launched_binaries
    spills = {binary.name: binary.n_spills for binary in launched_binaries if binary.n_spills}
    assert not spills


def _stored(values):
    """Use FP64 math with the runtime's float32 storage at operator boundaries."""
    return np.asarray(values, dtype=np.float32).astype(np.float64)


def _lag(values, days):
    out = np.full_like(values, np.nan)
    out[days:] = values[:-days]
    return out


def _windows(values, days):
    return np.lib.stride_tricks.sliding_window_view(_stored(values), days, axis=0)


def _window(values, days, reducer):
    view = _windows(values, days)
    out = np.full_like(values, np.nan, dtype=np.float64)
    out[days - 1:] = np.where(np.isfinite(view).all(axis=-1), reducer(view), np.nan)
    return _stored(out)


def _time_rank(values, days):
    def percentile(window):
        latest = window[..., -1:]
        below = (window < latest).sum(axis=-1)
        equal = (window == latest).sum(axis=-1)
        return (below + (equal + 1) / 2) / days

    return _window(values, days, percentile)


def _decay(values, days):
    weights = np.arange(1, days + 1, dtype=np.float64)
    return _window(values, days, lambda w: (w * weights).sum(axis=-1) / weights.sum())


def _correlation(left, right, days):
    x, y = (_windows(panel, days) for panel in (left, right))
    a, b = (panel - panel.mean(axis=-1, keepdims=True) for panel in (x, y))
    xx, yy = ((panel ** 2).sum(axis=-1) for panel in (a, b))
    valid = ((xx > days * 1e-15) & (yy > days * 1e-15)
             & np.isfinite(x).all(axis=-1) & np.isfinite(y).all(axis=-1))
    out = np.full_like(left, np.nan, dtype=np.float64)
    np.divide((a * b).sum(axis=-1), np.sqrt(xx * yy), out=out[days - 1:], where=valid)
    return _stored(out.clip(-1, 1))


def _rank(values):
    result = np.full_like(values, np.nan, dtype=np.float64)
    for row, out in zip(_stored(values), result):
        valid = np.isfinite(row)
        _, slots, counts = np.unique(row[valid], return_inverse=True, return_counts=True)
        if counts.size:
            average = np.cumsum(counts) - (counts - 1) / 2
            out[valid] = average[slots] / valid.sum()
    return _stored(result)


def _neutralize(values, group_ids):
    result = np.full_like(values, np.nan, dtype=np.float64)
    for row, groups, out in zip(_stored(values), group_ids, result):
        for group in np.unique(groups):
            members = (groups == group) & np.isfinite(row)
            if group >= 0 and members.any():
                out[members] = row[members] - row[members].mean()
    return _stored(result)


def _scale(values):
    values = _stored(values)
    return _stored(_divide(values, np.nansum(np.abs(values), axis=1, keepdims=True)))


def _divide(left, right):
    out = np.full(np.broadcast_shapes(np.shape(left), np.shape(right)), np.nan)
    return np.divide(left, right, out=out, where=(right != 0) & np.isfinite(right))


def _compare(a, b, comparison):
    return np.where(np.isfinite(a) & np.isfinite(b), comparison(a, b), np.nan)


def _choose(predicate, when_true, when_false):
    return np.where(np.isfinite(predicate), np.where(predicate != 0, when_true, when_false), np.nan)


@pytest.fixture(scope="module")
def alpha_references(alpha_panels):
    """Direct NumPy translations of equations in Appendix A of arXiv:1601.00991."""
    o, h, l, c, v, p, r = (alpha_panels[key].astype(np.float64) for key in
                          ("open", "high", "low", "close", "volume", "vwap", "returns"))
    sector, subindustry = alpha_panels["sector"], alpha_panels["subindustry"]

    def total(values, days):
        return _window(values, days, lambda w: w.sum(axis=-1))

    def mean(values, days):
        return _window(values, days, lambda w: w.mean(axis=-1))

    def stddev(values, days):
        return _window(values, days, lambda w: w.std(axis=-1, ddof=1))

    # #1 exercises conditional selection, signed power, and oldest argmax.
    score = _choose(_compare(r, 0, lt), stddev(r, 20), c)
    peak = _window(np.sign(score) * score ** 2, 5, lambda w: w.argmax(axis=-1)) + 1
    one = _rank(peak) - 0.5

    # The lag needs the materialized log panel. One FP32 ULP can change a
    # cross-sectional ordering, so reproduce that write before subtracting.
    log_volume = _stored(np.log(v))
    two = -_correlation(_rank(log_volume - _lag(log_volume, 2)), _rank(_divide(c - o, o)), 6)

    adv20 = mean(v * p, 20)
    change7 = c - _lag(c, 7)
    seven = _choose(_compare(adv20, v, lt), -_time_rank(np.abs(change7), 60) * np.sign(change7), -1)
    assert (seven > -1).any() and (seven == -1).any()

    daily_move = c - _lag(c, 1)
    same_up = _compare(_window(daily_move, 5, lambda w: w.min(axis=-1)), 0, gt)
    same_down = _compare(_window(daily_move, 5, lambda w: w.max(axis=-1)), 0, lt)
    nine = _choose(same_up, daily_move, _choose(same_down, daily_move, -daily_move))

    short_average = total(c, 2) / 2
    long_average = total(c, 8) / 8
    dispersion = stddev(c, 8)
    turnover = _divide(v, adv20)
    heavy_volume = _choose(_compare(turnover, 1, gt), 1, _compare(turnover, 1, eq))
    twenty_one = _choose(
        _compare(long_average + dispersion, short_average, lt), -1,
        _choose(_compare(short_average, long_average - dispersion, lt), 1, _choose(heavy_volume, 1, -1)),
    )

    close_minus_one = _stored(c - 1)
    reversed_rank = _rank(_rank(-_rank(close_minus_one - _lag(close_minus_one, 5))))
    lowest = _window(reversed_rank, 2, lambda w: w.min(axis=-1))
    ranked_log = _rank(_rank(_scale(np.log(lowest))))
    twenty_nine = _window(ranked_log, 5, lambda w: w.min(axis=-1)) + _time_rank(_lag(-r, 6), 5)

    thirty_two = _scale(total(c, 7) / 7 - c) + 20 * _scale(_correlation(p, _lag(c, 5), 230))

    price_reversal = _correlation(daily_move, _lag(daily_move, 1), 250) * daily_move
    numerator = _neutralize(_divide(price_reversal, c), subindustry)
    forty_eight = _divide(numerator, total(_divide(daily_move, _lag(c, 1)) ** 2, 250))

    sector_correlation = _correlation(_neutralize(p, sector), v, 3)
    fifty_eight = -_time_rank(_decay(sector_correlation, 7), 5)

    volume_rank = _time_rank(mean(v * p, 180), 12)
    price_rank = _time_rank(c, 3)
    lhs = _time_rank(_decay(_correlation(price_rank, volume_rank, 18), 4), 15)
    rhs = _time_rank(_decay(_rank((l + o) - (p + p)) ** 2, 16), 4)
    seventy_one = np.maximum(lhs, rhs)

    # #81 has a genuine 14-day product (the product in #29 has width one).
    volume_corr = _correlation(p, total(mean(v * p, 10), 49), 8)
    volume_product = _window(_rank(_rank(volume_corr) ** 4), 14, lambda w: w.prod(axis=-1))
    eighty_one = -_compare(_rank(np.log(volume_product)), _rank(_correlation(_rank(p), _rank(v), 5)), lt)

    magnitude = _time_rank(p - _window(p, 15, lambda w: w.max(axis=-1)), 20)
    eighty_four = np.sign(magnitude) * np.abs(magnitude) ** (c - _lag(c, 4))

    daily_condition = _compare(((h + l) / 2) + c, l + o, lt)
    a = _time_rank(_decay(daily_condition, 14), 18)
    b = _time_rank(_decay(_correlation(_rank(l), _rank(mean(v * p, 30)), 7), 6), 6)
    ninety_two = np.minimum(a, b)

    imbalance = _rank(_divide((c - l) - (h - c), h - l) * v)
    twice_neutral = _neutralize(_neutralize(imbalance, subindustry), subindustry)
    trough = _rank(_window(c, 30, lambda w: w.argmin(axis=-1)) + 1)
    adjusted = _neutralize(_correlation(c, _rank(adv20), 5) - trough, subindustry)
    one_hundred = -(1.5 * _scale(twice_neutral) - _scale(adjusted)) * _divide(v, adv20)

    hundred_one = _divide(c - o, (h - l) + 0.001)
    return dict(zip(REFERENCE_IDS, (one, two, seven, nine, twenty_one, twenty_nine,
                                    thirty_two, forty_eight, fifty_eight, seventy_one,
                                    eighty_one, eighty_four, ninety_two, one_hundred, hundred_one)))


@requires_cuda
@pytest.mark.parametrize("number", REFERENCE_IDS, ids=[f"alpha{i:03}" for i in REFERENCE_IDS])
def test_alpha101_numpy_differential(number, alpha_module, alpha_cuda_panels, alpha_references):
    expected = alpha_references[number]
    assert np.isfinite(expected).any()
    factor = getattr(alpha_module, f"alpha{number:03}")(alpha_cuda_panels)
    actual = sdv.compute(factor, config=sdv.CompileConfig(compute_dtype="float64")).cpu().numpy()
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5, equal_nan=True)


@requires_cuda
def test_alpha021_includes_equal_volume_threshold(alpha_module):
    price = torch.ones((20, 2), device="cuda")
    volume = torch.ones_like(price)
    volume[-1, 1] = 0.5
    factor = alpha_module.alpha021({"close": price, "volume": volume, "vwap": price})
    actual = sdv.compute(factor).cpu().numpy()
    assert np.isnan(actual[:-1]).all()
    np.testing.assert_array_equal(actual[-1], [1, -1])


@requires_cuda
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_v12_pointwise_numpy_and_hash(dtype):
    x = np.array([[-2, -1, -0.0, 0.0, 0.5, 2, 3.2, np.nan, np.inf, -np.inf]], dtype=np.float32)
    y = np.array([[0.5, 2, -1, 2, 0, 3, -2, 3, 1, 1]], dtype=np.float32)
    a, b = (torch.from_numpy(v).cuda() for v in (x,y))
    left, right = sdv.abs(a), sdv.abs(b)
    assert left == left and left != sdv.abs(a)
    assert {left: "identity", right: "right"}[left] == "identity"
    assert len({left, right}) == 2
    with np.errstate(invalid="ignore", divide="ignore"):
        expected = [np.abs(x), np.log(np.where((x > 0) & np.isfinite(x), x, np.nan)), np.sign(x),
                    np.power(x.astype(np.float64), y), np.sign(x) * np.power(np.abs(x).astype(np.float64), y),
                    np.maximum(x, y), np.minimum(x, y), x < y, x <= y, x > y, x >= y, x == y, x != y,
                    np.logical_and(x, y), np.logical_or(x, y), np.logical_not(x),
                    np.where((x <= y) & np.logical_not(x), x, y),
                    np.power(2.0, np.abs(x)), np.power(np.abs(x), 2.0)]
    found = (abs(left), sdv.log(a), sdv.sign(a), sdv.power(a, b), sdv.signedpower(a, b),
             sdv.maximum(a, b), sdv.minimum(a, b), sdv.lt(a, b), sdv.le(a, b),
             sdv.gt(a, b), sdv.ge(a, b), sdv.eq(a, b), sdv.ne(a, b),
             sdv.logical_and(a, b), sdv.logical_or(a, b), sdv.logical_not(a),
             sdv.where((sdv.abs(a) <= b) & ~_as_expr(a), a, b),
             2.0 ** left, left ** 2.0)
    sdv.clear_cache()
    actual = sdv.compute(found, config=sdv.CompileConfig(compute_dtype=dtype))
    for got, ref in zip(actual, expected):
        np.testing.assert_allclose(got.cpu().numpy(), ref, atol=1e-5, rtol=1e-5, equal_nan=True)
    binaries = [b for e in _KERNEL_CACHE.values() for b in e.binaries]
    assert binaries and all(binary.n_spills == 0 for binary in binaries)
    if dtype == "float32":
        assert all(not re.search(r"\b[A-Za-z]\w*\.[^\s;]*f64\b", b.asm["ptx"]) for b in binaries)
    negative = a.new_tensor([[-torch.inf, -1.0]])
    power = sdv.power(negative, 0.5).compute(config=sdv.CompileConfig(compute_dtype=dtype))
    assert power.isnan().all()



def _as_expr(x):
    return sdv.shift(x, 0)


@requires_cuda
def test_v12_batched_cache_prod_and_mean_ranks(monkeypatch):
    sdv.clear_cache()
    compiles = []
    monkeypatch.setattr(triton.knobs.runtime, "jit_cache_hook", lambda fn, **_: compiles.append(fn.name))
    p = sdv.param("p")
    for t, n, powers in ((11, 127, [1.2, 2]), (29, 129, [2, 3, 1.2])):
        x = torch.linspace(-3, 5, t * n, device="cuda").reshape(t, n)
        expr = sdv.where((_as_expr(x) > 0) | sdv.eq(x, 0), _as_expr(x) ** p, sdv.signedpower(x, p))
        expected = torch.sign(x) * x.abs().pow(torch.tensor(powers, device=x.device)[:, None, None])
        torch.testing.assert_close(sdv.compute_grid(expr, {"p": powers}), expected)
    assert len(compiles) == 1
    x = torch.tensor([[4, 3, 3, 2], [0, 2, -3, 1], [3, np.inf, 7, -2], [0, 2, -3, 1]], device="cuda",dtype=torch.float32)
    p2 = sdv.rolling_prod(x, 2).compute()
    expected = torch.cat((torch.full_like(x[:1], torch.nan), x[1:] * x[:-1]))
    torch.testing.assert_close(p2, expected.masked_fill(~expected.isfinite(), torch.nan), equal_nan=True)
    assert torch.equal(sdv.rolling_prod(x, 1).compute(), x)
    torch.testing.assert_close(sdv.cs_rank(x).compute()[0], x.new_tensor([1,0.5,0.75,0.25]))
    torch.testing.assert_close(_as_expr(x).cs_rank(ties="average").compute()[0], x.new_tensor([1,0.625,0.625,0.25]))
    assert _as_expr(x).cs_zscore().op == "cs_zscore"
    assert sdv.infer_lookback(sdv.rolling_prod(sdv.shift(x, 1), 5)) == 5
    with pytest.raises(ValueError, match="ties"):
        sdv.cs_rank(x, ties="bad")


@requires_cuda
def test_v12_neutralize_paths_and_demean_tiles(monkeypatch):
    from sandevistan.cross_triton import group_demean, neutralize
    g = torch.Generator(device="cuda").manual_seed(852)
    x = torch.randn((5, 13, 127), device="cuda", generator=g)
    exposures = torch.rand((13, 127, 4), device="cuda", generator=g)
    x[:, :, 1:4] = torch.nan
    exposures[3, 10, 0] = torch.inf
    group = torch.randint(-1, 10, (13, 127),device="cuda",generator=g) * 32_000_000_000
    with monkeypatch.context() as m:
        original = torch.linalg.cholesky_ex
        shapes = []
        def record(gram, **kwargs):
            shapes.append(gram.ndim)
            return original(gram, **kwargs)
        m.setattr(torch.linalg, "cholesky_ex", record)
        true = neutralize(x, exposures, 1e-6, True)
        assert shapes == [3]
        x[0, 2:4, 8] = torch.nan
        different = neutralize(x, exposures, 1e-6, True)
        # The second call factorizes the shared rows once and only expands
        # the two rows whose validity masks differ across parameters.
        assert shapes == [3, 3, 4]
    expected = torch.stack([neutralize(row, exposures, 1e-6, True) for row in x])
    torch.testing.assert_close(different, expected, atol=1e-6, rtol=0, equal_nan=True)
    torch.testing.assert_close(true[1:], different[1:], atol=1e-6, rtol=0, equal_nan=True)
    torch.testing.assert_close(group_demean(x, group, time_tile=3), group_demean(x, group, time_tile=13),
                               rtol=0, atol=0, equal_nan=True)
    for func, meta in ((sdv.cs_demean, group), (sdv.cs_neutralize, exposures)):
        from sandevistan.partition import _partition
        assert len(_partition((func(x, meta), func(x, meta))).stages) == 1
        assert len(_partition((func(x, meta), func(x, meta.clone()))).stages) == 2


@requires_cuda
def test_v12_group_tiles_full_panel_memory():
    from sandevistan.cross_triton import group_demean

    rng = torch.Generator(device="cuda").manual_seed(1901)
    x = torch.rand((2000, 4096), device="cuda", generator=rng)
    groups = torch.randint(-1, 30, x.shape, device="cuda", generator=rng)
    x[7::21, ::17] = torch.nan

    def measure(**kwargs):
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        result = group_demean(x, groups, **kwargs)
        torch.cuda.synchronize()
        return result, torch.cuda.max_memory_allocated() - base

    baseline, before = measure(time_tile=len(x))
    tiled, after = measure()
    assert after < 80 * 1024**2 and after * 2 < before
    torch.testing.assert_close(tiled, baseline, rtol=0, atol=0, equal_nan=True)


@requires_cuda
def test_alpha084_marks_fp32_overflow_missing():
    decline = torch.arange(80, 20, -1, dtype=torch.float32, device="cuda")[:, None].expand(-1, 2)
    close = torch.full((60, 2), 1000.0, dtype=torch.float32, device="cuda")
    close[-1, 0] = 1.0
    factor = sdv.compute(sdv.ALPHA101["alpha084"]({"close": close, "vwap": decline}))
    assert factor[-1, 0].isnan()
    assert factor[-1, 1].item() == 1.0
