"""Check wide grid Spearman reuse against the original paired sort."""

import pytest
import torch

import sandevistan as sdv
from sandevistan import _factor_metrics, runtime


@pytest.mark.skipif(not torch.cuda.is_available() or not _factor_metrics._HAS_GLUON_RANK, reason="CUDA Gluon")
@pytest.mark.parametrize("width", [4097, 5718, 8192])
def test_tie_boundaries_preserve_factor_specific_missingness(monkeypatch, width):
    gen = torch.Generator(device="cuda").manual_seed(743)
    monkeypatch.setenv("SANDEVISTAN_RANK_ALGO", "radix")
    monkeypatch.setattr(_factor_metrics, "_RETURN_SORT_ELEMENTS", 5 * width)
    labels = torch.randint(-6, 6, (23, width), generator=gen, device="cuda").float()
    labels[0] = torch.inf
    labels[1] = 0.
    labels[2, ::2] = -0.
    labels[3:, ::11] = torch.nan
    order = _factor_metrics.prepare_wide_return_order(labels)
    cached = _factor_metrics.cache_tie_bounds(order)
    assert cached.bounds.shape == labels.shape and cached.bounds.dtype == torch.int32
    assert cached.indices is order.indices
    for gap in [3, 11, 19]:
        factor = torch.randint(-8, 9, (1, *labels.shape), generator=gen, device="cuda").float()
        factor[0, :, ::gap] = -torch.inf
        factor[0, 6] = torch.nan
        expected = torch.empty((1, len(labels)), device="cuda")
        actual = torch.empty_like(expected)
        _factor_metrics.daily_wide_factor_spearman(factor, labels, expected, order)
        _factor_metrics.daily_wide_factor_spearman(factor, labels, actual, cached)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.skipif(not torch.cuda.is_available() or not _factor_metrics._HAS_GLUON_RANK, reason="CUDA Gluon")
@pytest.mark.parametrize("width", [4097, 5718, 8192])
def test_grid_reuses_wide_return_order_across_chunks(monkeypatch, width):
    g = torch.Generator(device="cuda").manual_seed(1216)
    # Force a short final tile as well as multiple parameter chunks.
    monkeypatch.setattr(_factor_metrics, "_RETURN_SORT_ELEMENTS", 8 * width)
    x = torch.randint(0, 11, (33, width), generator=g, device="cuda").float()
    y = torch.randint(-5, 5, x.shape, generator=g, device="cuda").float()
    y[0] = torch.nan
    y[1] = 1
    y[2, ::13] = torch.inf
    x[:, ::17] = torch.nan
    expr = sdv.shift(x, 0) / (sdv.shift(x, 0) - sdv.param("p"))
    opts = {"metrics": ("rank_ic",), "param_chunk_size": 2}
    params = {"p": [0, 1, 2, 3, 4]}
    expected = torch.cat([
        sdv.grid_search(expr, {"p": [i]}, y, **opts).daily_rank_ic for i in params["p"]
    ])
    calls = []
    prepare = _factor_metrics.prepare_wide_return_order

    def record(values):
        calls.append(values.shape)
        return prepare(values)

    monkeypatch.setattr(_factor_metrics, "prepare_wide_return_order", record)
    actual = sdv.grid_search(expr, params, y, **opts)
    assert calls == [y.shape]
    torch.testing.assert_close(actual.daily_rank_ic, expected, rtol=0, atol=0, equal_nan=True)
    cache = runtime._GridRankCache(5)
    for i in params["p"]:
        runtime._grid_search(expr, {"p": [i]}, y, rank_cache=cache, **opts)
    assert calls == [y.shape, y.shape]
    monkeypatch.setattr(runtime, "_device_room", lambda *args: 0)
    fallback = sdv.grid_search(expr, params, y, **opts)
    assert len(calls) == 2
    torch.testing.assert_close(fallback.daily_rank_ic, expected, rtol=0, atol=0, equal_nan=True)


def test_tiled_return_sort_bounds_temporary_indices(monkeypatch):
    monkeypatch.setattr(_factor_metrics, "_HAS_GLUON_RANK", True)
    monkeypatch.setattr(_factor_metrics, "_RETURN_SORT_ELEMENTS", 12)
    x = torch.tensor([[3., torch.nan, 1., -1., torch.inf], [7., 2., 5., 0., 1.]]).repeat(3, 1)[:-1]
    original = torch.sort
    batches = []

    def record(panel, **kw):
        batches.append(panel.shape[0])
        return original(panel, **kw)

    monkeypatch.setattr(torch, "sort", record)
    result = _factor_metrics.prepare_wide_return_order(x)
    assert batches == [2, 2, 1]
    assert result.indices.dtype == torch.int32
    masked = x.masked_fill(~x.isfinite(), torch.inf)
    assert torch.equal(result.values, masked.sort(dim=-1).values)
    assert torch.equal(result.values, masked.gather(1, result.indices.long()))


def test_optional_sort_oom_is_not_retried(monkeypatch):
    cache = runtime._GridRankCache(8)
    monkeypatch.setattr(runtime, "_device_room", lambda *args: 1 << 30)
    monkeypatch.setattr(runtime, "_grid_memory", lambda device: None)

    def oom(values):
        raise torch.OutOfMemoryError

    monkeypatch.setattr(_factor_metrics, "prepare_wide_return_order", oom)
    assert cache.prepare(torch.empty(2, 5000), 0, None, None) is None
    assert cache.order is None and cache.combinations == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_fixed_rank_stages_preserve_precision_and_ignore_changing_weight(monkeypatch):
    from sandevistan._fixed_ranks import FixedRanks

    g = torch.Generator(device="cuda").manual_seed(505)
    price = torch.rand((60, 257), device="cuda", generator=g) + 1
    volume = torch.randint(0, 10, price.shape, device="cuda", generator=g).float()
    fwd = torch.rand(price.shape, device="cuda", generator=g)
    price[1, 2::3] = torch.nan
    cache = FixedRanks()

    def check(w, p, weights):
        x = sdv.Expr("input", attrs={"tensor": price})
        y = sdv.Expr("input", attrs={"tensor": volume})
        expr = -sdv.cs_rank(sdv.pct_change(x, w)) - sdv.param("weight") * sdv.cs_rank(y / sdv.rolling_mean(y, p))
        params = {"weight": weights}
        opts = {"metrics": ("ic", "rank_ic"), "warmup_bars": 36}
        expected = sdv.grid_search(expr, params, fwd, **opts)
        actual = runtime._grid_search(expr, params, fwd, fixed_ranks=cache, **opts)
        for k in ("daily_ic", "daily_rank_ic"):
            torch.testing.assert_close(getattr(actual, k), getattr(expected, k), rtol=0, atol=0, equal_nan=True)

    check(3, 4, [.2, .4])
    assert cache.hits == 0 and len(cache.entries) == 2
    check(3, 4, [.07, .83])
    assert cache.hits == 2
    volume.mul_(2)
    check(3, 4, [.97])
    assert cache.hits == 3
    for i in range(2, 32):
        check(3, i, [.2, .4])
        assert len(cache.entries) <= 24

    old = cache.hits
    x = sdv.Expr("input", attrs={"tensor": price})
    runtime._grid_search(sdv.cs_rank(x * sdv.param("weight")), {"weight": [.1, -.2]}, fwd, fixed_ranks=cache)
    assert cache.hits == old
    monkeypatch.setattr(runtime, "_device_room", lambda *args: 0)
    plan, config, prepared = runtime._grid_plan(sdv.cs_rank(x), None)
    assert cache.apply(plan, config, prepared)[0] is plan and not cache.entries


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_fixed_rank_memory_pressure_falls_back(monkeypatch):
    from sandevistan._fixed_ranks import FixedRanks

    x = sdv.Expr("input", attrs={"tensor": torch.rand((16, 32), device="cuda")})
    plan, config, prepared = runtime._grid_plan(sdv.cs_rank(x), None)
    cache = FixedRanks()

    def oom(*args, **kw):
        raise torch.OutOfMemoryError

    monkeypatch.setattr(runtime, "_execute_plan", oom)
    returned, inputs = cache.apply(plan, config, prepared)
    assert returned is plan and inputs is prepared and not cache.entries


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_grid_releases_both_rank_caches_before_retry(monkeypatch):
    from sandevistan._fixed_ranks import FixedRanks

    prices = torch.rand((16, 64), device="cuda")
    x = sdv.Expr("input", attrs={"tensor": prices})
    ranks = FixedRanks()
    ranks.entries[b"old"] = prices.clone()
    order = runtime._GridRankCache(8)
    order.order = object()
    attempts = []

    def choose(*args, **kwargs):
        attempts.append((len(ranks.entries), order.order is not None))
        if len(attempts) == 1:
            raise MemoryError
        return 1

    monkeypatch.setattr(runtime, "_auto_grid_chunk", choose)
    runtime._grid_search(x * sdv.param("w"), {"w": [.5]}, prices, rank_cache=order, fixed_ranks=ranks)
    assert attempts == [(1, True), (0, False)]
