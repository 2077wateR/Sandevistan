"""Studio's FP64 input, tiling and persistence contracts."""

import json
import platform
import sqlite3
import sys
import zlib
from functools import partial
from itertools import islice

import numpy as np
import pytest
import torch

import sandevistan as sdv
from sandevistan import runtime as rt
from sandevistan._grid_tiles import DAY_BLOCK, PARAM_BATCH, FactorTiles, day_blocks
from studio import devices, engine, market, market_sync, trades
from studio.templates import default_config

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _close(a, b):
    torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)


@cuda
def test_equity_follows_trading_days_across_batch_boundaries():
    from sandevistan.backtest import _portfolio_result

    raw = np.random.default_rng(42).normal(0.0001, 0.02, (17, 2521))
    raw[:, :128] = 0
    raw[1, 255] = -1
    raw[-1, 256] = -1.1
    returns = torch.as_tensor(raw, device="cuda")[:, 1:-1]
    windows = {"all": (0, 2519), "partial": (127, 331)}
    expected = np.cumprod(np.maximum(1 + raw[:, 1:-1], 0), axis=1)
    cumulative = np.cumsum(raw[:, 1:-1], axis=1)
    turnover = returns.abs()
    whole = _portfolio_result(returns, turnover, 252, windows)
    for size in (1, 4, 16, 17):
        batches = [_portfolio_result(part, part.abs(), 252, windows) for part in returns.split(size)]
        equity = torch.cat([result.equity_curve for result in batches])
        np.testing.assert_array_equal(equity.cpu().numpy(), expected)
        pnl = torch.cat([result.cum_pnl for result in batches])
        np.testing.assert_array_equal(pnl.cpu().numpy(), cumulative)
        for name, summary in whole.summary.items():
            for field, values in vars(summary).items():
                _close(torch.cat([getattr(b.summary[name], field) for b in batches]), values)
        partial = torch.cat([result.summary["partial"].max_drawdown for result in batches])
        nav = expected[:, 127:331]
        draw = 1 - nav / np.maximum.accumulate(nav, axis=1).clip(min=1)
        np.testing.assert_array_equal(partial.cpu().numpy(), draw.max(axis=1))


@cuda
def test_long_summary_ignores_missing_ic_and_preserves_zero_volatility():
    from sandevistan.backtest import _portfolio_result
    from sandevistan.eval import _summarize_block

    raw = np.random.default_rng(320).normal(0, 0.02, (17, 2496))
    raw[0] = 0.01
    returns = torch.as_tensor(raw, device="cuda")[:, 7:-1]
    rows = _portfolio_result(returns, returns.abs(), 252, {"all": (0, 2488)})
    summary = rows.summary["all"]
    assert summary.annual_vol[0].item() == summary.sharpe[0].item() == 0
    np.testing.assert_allclose(summary.annual_vol[1:].cpu().numpy(),
                               raw[1:, 7:-1].std(axis=1, ddof=1) * np.sqrt(252), rtol=1e-13)
    returns[:, ::7] = torch.nan
    returns[1] = torch.nan
    returns[2, 1:] = torch.inf
    returns[2, 0] = -0.01
    batch = _summarize_block(returns)
    singles = [_summarize_block(row) for row in returns.split(1)]
    for actual, parts in zip(batch, zip(*singles, strict=True), strict=True):
        _close(actual, torch.cat(parts))
    mean, std, ir, win, count = batch
    assert mean[0].item() == 0.01 and std[0].item() == 0 and ir[0].isnan()
    assert count[1].item() == 0 and all(t[1].isnan() for t in (mean, std, ir, win))
    assert count[2].item() == 1 and std[2].isnan() and ir[2].isnan() and win[2].item() == 0
    valid = returns[3:].cpu().numpy()
    np.testing.assert_allclose(mean[3:].cpu().numpy(), np.nanmean(valid, axis=1), atol=1e-16)
    np.testing.assert_allclose(std[3:].cpu().numpy(), np.nanstd(valid, axis=1, ddof=1), rtol=1e-13)


@cuda
def test_one_strategy_and_grid_have_identical_curves_and_calendar_returns():
    cfg = default_config("demo") | {
        "start": "2025-01-02", "end": "2025-12-31", "mode": "top_k", "topK": 20,
        "code": "score = close + weight * low",
        "axes": [{"name": "weight", "values": np.linspace(-.4, .4, 17).tolist()}],
    }
    grid = engine.evaluate(cfg, 0)
    assert len(grid["rows"]) == 17
    for i in (0, 15, 16):
        row = grid["rows"][i]
        axis = {"name": "weight", "values": [row["params"]["weight"]]}
        single = engine.evaluate(cfg | {"axes": [axis]}, 0)["rows"][0]
        assert single["curves"] == row["curves"]
        assert single["metrics"] == row["metrics"]
        assert single["periods"] == row["periods"]
        assert single["periods"]["2025"] == row["metrics"]["total"]


def _dense(tiles, params):
    _, bindings, _ = rt._parameter_vectors(tiles.plan, params, tiles.device, tiles.config)
    launch = partial(rt._execute_stage, params=bindings, batch=tiles.batch, storage_dtype=torch.float64)
    return rt._execute_plan(tiles.plan, tiles.config, launch,
                            prepared=((tiles.days, tiles.width), tiles.device, tiles.inputs, None),
                            storage_dtype=torch.float64)


def test_new_and_archived_imports_preserve_source_values(tmp_path, monkeypatch):
    monkeypatch.setattr(market, "STATE", tmp_path)
    raw = ["date,code,close,volume,amount"]
    for day in (1, 2, 3, 4):
        for i, code in enumerate(("A", "B")):
            raw.append(f"2026-01-0{day},{code},10.1234567890{day},{2**28 + i + day},123456789.12345679")
    key = market.import_csv(("\n".join(raw) + "\n").encode(), "FP64")["id"]
    path = market.csv_path(key).with_suffix(".npz")
    with np.load(path) as saved:
        original = dict(saved)
    assert all(original[k].dtype == np.float64 for k in ("close", "volume", "amount"))
    assert original["close"][0, 0] == 10.12345678901
    assert original["volume"][0, 1] == 2**28 + 2
    cfg = default_config(key) | {
        "mode": "top_k", "topK": 1, "code": "score = vwap + returns", "axes": [],
        "lag": 0, "start": "2026-01-01", "end": "2026-01-04",
    }
    formula = engine.validate(cfg)
    prior = market_sync.source_info(key)["stamp"]
    # Recreate a pre-FP64 import, with full precision still present in its .bars archive.
    np.savez(path, **{k: v if k == "dates" else v.astype(np.float32) for k, v in original.items()})
    before = path.read_bytes()
    info, panels, layout = market_sync._source(key)
    assert info["stamp"] != prior
    for name in ("close", "volume", "amount"):
        np.testing.assert_array_equal(panels[name], original[name])
        assert layout[name] == (4, 2 * 8)
    case = next(market.load_market(cfg, formula, "cpu"))
    raw, fwd, mask, baseline = engine._panels(torch, case, formula, "cpu")
    assert all(s.dtype == torch.float64 for s in (*raw.values(), fwd, baseline))
    assert mask.dtype == torch.bool
    assert fwd[0, 0] != 0.
    np.testing.assert_array_equal(fwd.numpy(), market_sync._rows(panels, "fwd", 0, 3))
    np.testing.assert_array_equal(raw["vwap"].numpy(), market_sync._rows(panels, "vwap", 0, 3))
    assert path.read_bytes() == before

    path.with_suffix(".bars").unlink()
    case = next(market.load_market(cfg, formula, "cpu"))
    raw, fwd, *_ = engine._panels(torch, case, formula, "cpu")
    assert fwd.dtype == torch.float64 and fwd[0, 0] == 0.
    assert raw["vwap"].dtype == torch.float64
    assert path.read_bytes() == before


def test_trade_decoding_preserves_old_records_and_new_prices():
    with sqlite3.connect(":memory:") as db:
        db.execute("CREATE TABLE windows(w, calendar)")
        db.execute("CREATE TABLE trades(w, i, codes, records)")
        db.execute("INSERT INTO windows VALUES(0, ?)", (json.dumps({"baseDate": "d0", "dates": ["d1"]}),))
        for i, (prefix, dtype) in enumerate(((b"", trades._LEGACY_RECORD), (trades._FP64_RECORDS, trades._RECORD))):
            record = np.array([(0, 0, 1, 2, 10.12345678901, 11.0000000001, .02)], dtype=dtype)
            blob = prefix + zlib.compress(record.tobytes())
            db.execute("INSERT INTO trades VALUES(0, ?, ?, ?)", (i, '["A"]', blob))
            codes, dates, restored = trades._read(db, 0, i)
            np.testing.assert_array_equal(restored, record)
            [trade] = trades._rows(codes, dates, restored)
            assert trade["entryPrice"] == float(record["buy"][0])
            if i:
                assert trade["entryPrice"] == 10.12345678901 and trade["markPrice"] == 11.0000000001


@cuda
def test_streamed_price_volume_ties_and_tail_groups(tmp_path, monkeypatch):
    monkeypatch.setattr(market, "DAILY", tmp_path)
    n, t = 23, 67
    dates = np.datetime64("2025-01-01") + np.arange(t)
    prices = np.ones((t, n), dtype=np.float64)
    prices[:, -1] += np.arange(t) * 1e-10
    volume = np.full_like(prices, 2**29)
    volume[:, -1] += 1
    for name, value in (("dates", dates), ("close", prices), ("volume", volume)):
        np.save(tmp_path / name, value)
    cfg = default_config() | {
        "start": str(dates[0]), "end": str(dates[-1]), "mode": "top_k", "topK": 20,
        "feeBps": 0, "lag": 0, "rebalance": 1,
        "code": "score = (volume - 536870912) * w",
        "axes": [{"name": "w", "values": [1. + i * 1e-12 for i in range(33)]}],
    }
    original = FactorTiles.block
    seen = []

    def observe(self, begin, end):
        value = original(self, begin, end)
        assert value.dtype == torch.float64
        assert all(x.dtype == torch.float64 for x in self.inputs.values())
        assert value.shape[0] <= 16 and end - begin <= 32
        seen.append(tuple(value.shape))
        if self.batch > 1:
            assert value[1, 0, -1] != value[0, 0, -1]
        return value

    monkeypatch.setattr(FactorTiles, "block", observe)
    cursor, rows = iter(range(33)), []
    result = engine.evaluate(cfg, 0, pull=lambda _: list(islice(cursor, 32)), shard=[0, 1],
                             emit=lambda **e: rows.extend(e.get("batch", ())), binary_curves=True)
    assert (PARAM_BATCH, DAY_BLOCK) == (16, 32)
    assert result["completed"] == 33 and [r["id"] for r in rows] == list(range(33))
    assert seen == [(b, d, n) for b in (16, 16, 1) for d in (32, 32, 2)]
    expected = (prices[1:, -1] / prices[:-1, -1] - 1.) * .05
    assert expected.min() > 0
    for row in rows:
        assert all(v.dtype == np.float64 for v in row["curves"].values())
        np.testing.assert_array_equal(row["curves"]["daily"], expected)


@cuda
def test_long_windows_and_recurrences_are_independent_of_block_boundaries():
    gen = torch.Generator(device="cuda").manual_seed(312)
    a = torch.rand((163, 151), device="cuda", dtype=torch.float64, generator=gen) + 1.
    b = torch.rand(a.shape, device=a.device, dtype=a.dtype, generator=gen)
    a[31:36, :7] = torch.nan
    a[74, 12] = 1e9 + 1e-5
    x = sdv.Expr("input", attrs={"tensor": a}) * sdv.param("p")
    params = {"p": [1., 1.0000000001, 3.]}
    for expr in (
        sdv.rsi(x, 9) + sdv.ema(x, 10) + sdv.pct_change(x, 1),
        sdv.delay(sdv.rolling_std(x, 44) + sdv.rolling_mean(x, 44), 37),
        sdv.macd(x, fast=5, slow=12, signal=3)[2],
        sdv.rolling_corr(x, b, 41) + sdv.rolling_sum(x, 7),
        sdv.cs_rank(sdv.rolling_max(x, 33)) + sdv.cs_zscore(sdv.rolling_min(x, 40)),
    ):
        tiles = FactorTiles.prepare(expr, params)
        expected = _dense(tiles, params)
        actual = torch.cat([tiles.block(i, j) for i, j in day_blocks(len(a), 47)], dim=1)
        assert actual.dtype == torch.float64
        _close(actual, expected)


@cuda
@pytest.mark.parametrize("mode,period", [("top_k", 3), ("long_short", 47)])
def test_wide_portfolio_carries_suspended_positions_and_does_not_use_future_prices(mode, period):
    from studio.grid_scores import WindowScores

    width, start, days = 4097, 5, 69
    gen = torch.Generator(device="cuda").manual_seed(320)
    values = torch.randint(-5, 6, (start + days, width), device="cuda", generator=gen).double()
    values[:, :4] = torch.tensor([9., 9., 9.0000000001, 9.0000000002], device="cuda", dtype=torch.float64)
    values[::11, ::7] = torch.nan
    labels = torch.randn(values.shape, dtype=values.dtype, device="cuda", generator=gen) * .02
    labels[::2, ::3] = 0.
    labels[::9, 1::3] = torch.nan
    labels[start, 3] = torch.nan  # Eligible for trading despite a missing next quote.
    mask = torch.ones_like(values, dtype=torch.bool)
    mask[start + 31:start + 51, :10] = False
    mask[start + 32] = False
    params = {"p": [1., -1.]}
    expr = sdv.Expr("input", attrs={"tensor": values}) * sdv.param("p")
    config = sdv.PortfolioConfig(mode=mode, rebalance_every=period, fee_rate=.0008,
                                 **({"top_k": 3} if mode == "top_k" else {"long_pct": .2, "short_pct": .15}))
    scores = WindowScores(labels, mask, start, config)
    result = scores.run([(expr, [0, 1], params)], ("ic", "rank_ic", mode))
    whole = _dense(FactorTiles.prepare(expr, params), params)[:, start:]
    daily, turnover = rt._portfolio_series(whole, labels[start:], config, mask[start:])
    ic, ric = torch.empty_like(daily), torch.empty_like(daily)
    rt._daily_pearson(whole, labels[start:], ic)
    rt._daily_spearman(whole, labels[start:], ric)
    for actual, expected in ((result.daily_ic, ic), (result.daily_rank_ic, ric),
                             (result.portfolio.daily_returns, daily), (result.portfolio.daily_turnover, turnover)):
        _close(actual[:, start:], expected)
    assert all(t.dtype == torch.float64 for t in (result.daily_ic, result.daily_rank_ic,
                                                  result.ic_slices["all"].ic_mean, result.rank_ic_slices["all"].ic_std))


@cuda
@pytest.mark.parametrize("lag", [0, 1])
def test_signal_account_retains_pending_exits_and_trade_state(lag):
    from sandevistan.signals import _run_signals

    start = 8
    close = torch.ones((110, 9), dtype=torch.float64, device="cuda") * 10.123456789
    actions = torch.zeros_like(close)
    actions[start + 28 - lag] = 1.
    actions[start + 32 - lag] = -1.
    actions[start + 60 - lag] = 1.
    close[start + 32:start + 36, :2] = torch.nan
    close[start + 36:, :2] += .0000000001
    mask = close.isfinite()
    mask[start + 32:start + 37, 2:5] = False
    params = {"weight": [1., 2.]}
    expr = sdv.Expr("input", attrs={"tensor": actions}) * sdv.param("weight")
    plan = FactorTiles.prepare(expr, params)
    rules = close.new_tensor([[0., 0., 0., .001], [.03, .03, 5., .002]])
    args = close, close[-1:], mask, rules, start, lag
    dense = _run_signals(_dense(plan, params), *args, capture=True)
    tiled = _run_signals(plan, *args, capture=True)
    assert tiled.events[0, 36, 0] == 2 and tiled.events[0, 37, 2] == 2
    _close(tiled.events, dense.events)
    _close(tiled.trades, dense.trades)
    for field in ("daily_returns", "daily_turnover", "equity_curve"):
        _close(getattr(tiled.portfolio, field), getattr(dense.portfolio, field))


@cuda
@pytest.mark.skipif(sys.platform != "linux" or platform.machine().lower() != "x86_64",
                    reason="local Linux x86-64 native worker")
def test_native_controller_fallback_sends_only_fp64_tiles(tmp_path, monkeypatch):
    from sandevistan._remote_cuda import _Channel

    monkeypatch.setattr(devices, "ssh_command", lambda node, cmd: ["env", f"HOME={tmp_path}", "sh", "-c", cmd])
    monkeypatch.setenv("SDV_CACHE_DIR", str(tmp_path / "controller"))
    node = devices.check_profile({"host": "test@worker.invalid", "name": "Lab", "port": 2222})
    package = {"node": node, "ordinal": 0, "uuid": str(torch.cuda.get_device_properties(0).uuid), "cache": True}
    cfg = default_config("demo") | {
        "start": "2024-03-12", "end": "2024-07-18", "mode": "top_k", "topK": 20, "lag": 1,
        "code": "score = rolling_max(close + w * low, 37)",
        "axes": [{"name": "w", "values": np.linspace(-.5, 1.5, 17).tolist()}],
    }
    uploads = []
    send = _Channel.upload_tile

    def observe(self, dest, tile):
        assert dest.dtype == np.float64 and tile.dtype == torch.float64
        batch, days, width = tile.shape
        assert dest.size == batch * 32 * width * 8
        uploads.append((batch, days))
        send(self, dest, tile)

    monkeypatch.setattr(_Channel, "upload_tile", observe)
    expected = engine.evaluate(cfg, 0)
    actual = engine.evaluate(cfg, 0, package=package)
    sizes = [b - a for a, b in day_blocks(len(actual["dates"]), 0)]
    assert uploads == [(count, length) for count in (16, 1) for length in sizes]
    for x, y in zip(actual["rows"], expected["rows"], strict=True):
        assert x["id"] == y["id"]
        for name, curve in y["curves"].items():
            np.testing.assert_array_equal(x["curves"][name], curve, err_msg=name)
