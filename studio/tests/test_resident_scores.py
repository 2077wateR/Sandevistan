"""Daily masked orders, memory fallback and real CUDA worker reuse without SSH."""

from contextlib import nullcontext
from itertools import islice

import numpy as np
import pytest
import torch

from sandevistan import _order_cache
from studio import engine, grid_scores, market
from studio.resident import Session, window_key
from studio.templates import ALL_TEMPLATES, default_config
from studio.tests.test_market_sync import NATIVE, package_for, run_action, source
from studio.tests.test_market_sync import fixture as fixture  # noqa: PLC0414

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def strategy(template=2, count=19):
    name = "period" if template == 4 else "window"
    return default_config() | {
        "start": "2023-01-10", "end": "2023-05-19",
        "code": ALL_TEMPLATES[template]["code"],
        "axes": [{"name": name, "values": list(range(3, count + 3))}],
    }


def stream(cfg, state, *, package=None, ids=None):
    batches = {}
    indices = iter(range(len(engine.validate(cfg, stream=True).combos)) if ids is None else ids)

    def pull(w):
        return list(islice(indices, 32))

    def emit(**event):
        for row in event.get("batch", ()):
            assert row["id"] not in batches
            batches[row["id"]] = row

    with state.request() if state else nullcontext():
        res = engine.evaluate(cfg, 0, package=package, shard=[0, 1], session=state,
                              pull=pull, emit=emit, binary_curves=True)
    assert res["completed"] == len(batches)
    return res, batches


def compare(rows, reference):
    assert rows.keys() == reference.keys()
    for i, actual in rows.items():
        other = reference[i]
        assert actual["params"] == other["params"]
        for part in ("metrics", "periods", "curves"):
            assert actual[part].keys() == other[part].keys()
            for key, val in actual[part].items():
                np.testing.assert_allclose(np.asarray(val, float), np.asarray(other[part][key], float),
                                           rtol=0, atol=1e-12, equal_nan=True, err_msg=f"{i} {part}.{key}")


def test_key_requires_all_static_axes_and_exact_input_order(monkeypatch, fixture):
    source()
    cfg = strategy()

    def key(c):
        return window_key(c, engine.validate(c, stream=True), "cuda:0", "cuda:0")

    old = key(cfg)
    assert old and old == key(cfg | {"feeBps": 27, "longPct": 1, "shortPct": 33, "rebalance": 6, "name": "A"})
    assert old != key(cfg | {"axes": [{"name": "window", "values": list(range(21, 2, -1))}]})
    for change in ({"lag": 0}, {"end": "2023-04-01"}, {"mode": "top_k"},
                   {"code": "score = rolling_mean(close, window)"}):
        assert old != key(cfg | change)
    assert key(cfg | {"extraRanges": [{"start": "2023-02-01", "end": "2023-02-16"}]}) is None
    assert key(cfg | {"code": "score = close * window"}) is None
    source(seed=11)
    assert old != key(cfg)
    monkeypatch.setenv("SDV_STUDIO_FACTOR_CACHE", "0")
    assert key(cfg) is None


def test_capacity_includes_both_statistics_and_order():
    needed = 500 * 484 * (2 * 5718 + 24)
    assert _order_cache.order_bytes(500, 484, 5718) == needed
    assert _order_cache.fits(500, 484, 5718, 2 * needed)
    assert not _order_cache.fits(500, 484, 5718, 2 * needed - 1)
    for shape in [(1, 2, 8193), (4097, 2, 8), (500, 484, 8192), (500, 0, 2)]:
        assert not _order_cache.fits(*shape, 16 << 30)


@CUDA
@pytest.mark.parametrize("version", [2, 4])
@pytest.mark.parametrize("mode", ["top_k", "long_short"])
def test_rebalance_reuses_factor_but_resets_portfolio(fixture, monkeypatch, version, mode):
    source(size=129)
    close = np.load(market.DAILY / "close.npy")
    # Ties, a completely suspended day and untradable holdings that later reopen.
    close[:, 10:16] = close[:, 9:10]
    np.save(market.DAILY / "close.npy", close)
    volume = np.load(market.DAILY / "volume.npy")
    volume[62] = 0.
    volume[78:85, 5:35] = 0.
    np.save(market.DAILY / "volume.npy", volume)
    cfg = strategy(version, 35) | {"mode": mode}
    with Session() as session:
        first, base = stream(cfg, session)
        assert first["reuse"]["factorStores"] == 35
        compare(base, stream(cfg, None)[1])
        for days in (1, 4, 252):
            changed = cfg | {"feeBps": 41, "longPct": 2, "shortPct": 37, "topK": 7, "rebalance": days}
            expected = stream(changed, None)[1]
            with monkeypatch.context() as patch:
                patch.setattr(grid_scores.WindowScores, "_factors",
                              lambda *_: pytest.fail("a cached grid recomputed the factor"))
                hot, rows = stream(changed, session)
            assert hot["reuse"]["factorHits"] == 35 and hot["reuse"]["factorStores"] == 0
            compare(rows, expected)
        changed, _ = stream(cfg | {"lag": 0}, session)
        assert not changed["reuse"]["windowReused"]
        source(size=129, seed=102)
        changed, rows = stream(cfg | {"lag": 0}, session)
        assert not changed["reuse"]["windowReused"]
        compare(rows, stream(cfg | {"lag": 0}, None)[1])
        if mode == "top_k":
            with pytest.raises(ValueError, match="持仓数"):
                stream(cfg | {"lag": 0, "topK": 130}, session)


@CUDA
@pytest.mark.parametrize("where", ["capacity", "allocation", "hit"])
def test_low_memory_has_the_same_rows(fixture, monkeypatch, where):
    source()
    cfg = strategy(count=9)
    expected = stream(cfg, None)[1]

    def fail(*args):
        raise torch.OutOfMemoryError("simulated")

    with Session() as session:
        if where == "hit":
            stream(cfg, session)
            monkeypatch.setattr(grid_scores._Orders, "load", fail)
        elif where == "allocation":
            monkeypatch.setattr(grid_scores, "_Orders", fail)
        else:
            monkeypatch.setattr(_order_cache, "fits", lambda *args: False)
        result, rows = stream(cfg, session)
        compare(rows, expected)
        assert not session.window.orders
        assert not result["reuse"]["factorHits"]


@NATIVE
@CUDA
@pytest.mark.parametrize("version", [2, 4])
def test_native_mixed_cold_and_hot_assignments(fixture, version):
    source(size=129)
    package = package_for(fixture[0])
    package["marketVersion"] = run_action(package, "sync")["version"]
    cfg = strategy(version, 22)
    with Session() as session:
        result, _ = stream(cfg, session, package=package, ids=range(0, 22, 2))
        assert result["reuse"]["factorStores"] == 11
        assert not result["reuse"]["sessionReused"]
        assert result["transfer"]["dailyBytes"] and session.alive()
        native = session.worker
        for count, period in [(11, 1), (22, 252), (22, 7)]:
            updated = cfg | {"longPct": 1, "shortPct": 47, "feeBps": 50, "rebalance": period}
            res, actual = stream(updated, session, package=package)
            assert session.worker is native
            assert res["reuse"]["sessionReused"] and res["reuse"]["windowReused"]
            assert res["reuse"]["factorHits"] == count
            assert res["reuse"]["factorStores"] == 22 - count
            assert not res["transfer"]["kernelUploaded"]
            assert not res["transfer"]["dailyBytes"]
            compare(actual, stream(updated, None, package=package)[1])
        source(size=129, seed=105)
        with pytest.raises(ValueError, match="重新同步"):
            stream(cfg, session, package=package)


@CUDA
@pytest.mark.parametrize("n", [2, 127, 511, 512, 513, 4097, 5718, 8192])
def test_cached_rank_edges_and_sparse_slot_map(n):
    from sandevistan.backtest import _rank_tile

    gen = torch.Generator(device="cuda").manual_seed(1313)
    days = 9
    scores = torch.randint(0, 25, (3, days, n), device="cuda", generator=gen).double()
    scores[:, 2, ::2] = torch.nan
    mask = torch.rand(days, n, device="cuda", generator=gen) > .1
    mask[0] = True
    mask[5] = False
    ic = torch.rand(3, days, device="cuda", generator=gen, dtype=torch.float64)
    ric = torch.rand_like(ic)
    ic[:, 5] = torch.nan
    ric[1, ::3] = torch.nan
    cache = grid_scores._Orders(mask, 7)
    cache.ranks.zero_()
    cache.stats.fill_(-1)
    for top in (False, True):
        cache.store([6, 0, 3], scores, mask, ic, ric, top)
        _, counts, ranks = _rank_tile(scores, mask, descending=top)
        assert cache.present == {0, 3, 6}
        assert torch.count_nonzero(cache.ranks[1].int()) == 0 and (cache.stats[1] == -1).all()
        for period in (1, 2, 4, days):
            x, y, (c, r) = cache.load([3, 6], period)
            torch.testing.assert_close(x, ic[[2, 0]], rtol=0, atol=0, equal_nan=True)
            torch.testing.assert_close(y, ric[[2, 0]], rtol=0, atol=0, equal_nan=True)
            assert torch.equal(c, counts[[2, 0], ::period])
            assert torch.equal(r, ranks[[2, 0], ::period])


@CUDA
def test_market_replaced_after_read_rejected_before_publish(fixture):
    source()
    cfg = strategy(count=5)
    indices = iter(range(5))

    def emit(**event):
        if "batch" in event:
            source(seed=42)

    with Session() as session, pytest.raises(ValueError, match="本机行情已变化"):
        engine.evaluate(cfg, 0, shard=[0, 1], session=session, pull=lambda _: list(indices), emit=emit)


@CUDA
def test_disabled_factor_cache_reuses_only_process(fixture, monkeypatch):
    source()
    monkeypatch.setenv("SDV_STUDIO_FACTOR_CACHE", "0")
    cfg = strategy(count=5)
    with Session() as session:
        _, first = stream(cfg, session)
        result, other = stream(cfg, session)
        assert result["reuse"]["workerReused"] and not result["reuse"]["windowReused"]
        assert result["reuse"]["factorHits"] == result["reuse"]["factorStores"] == 0
        assert session.window is None
        compare(first, other)
