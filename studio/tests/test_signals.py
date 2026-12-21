"""Signal mode uses an independent, chronological reference in tests only."""


import numpy as np
import pytest

from studio import engine, jobs, market
from studio.templates import default_config


def config(code, axes=(), dataset="demo", **changes):
    return default_config(dataset) | {"code": code, "mode": "signals", "axes": [
        {"name": name, "values": values} for name, values in axes
    ], "rebalance": 1, "feeBps": 0} | changes


MACD = """hist = macd(close, fast, 26, 9)
buy = cross_up(hist, 0) & (rsi(close, 14) < limit)
sell = cross_down(hist, 0) | (close < open)
stop_loss = loss
take_profit = 0.15
max_hold_days = 30"""
AXES = [("fast", [8, 12]), ("limit", [60, 70]), ("loss", [0, 0.05])]


def test_signal_formula_combines_outputs_and_infers_mode_from_code():
    f = engine.validate(config(MACD, AXES))
    assert f.warmup == 34
    assert f.fields == ["open", "close"]
    assert f.risk_values(3) == (0.05, 0.15, 30)
    assert len(f.combos) == 8
    # Longest lookback may belong to the sell rule, even if buy comes last.
    assert engine.validate(config("sell = cross_down(ema(close, 50), 10)\nbuy = close > 2")).warmup == 50
    assert engine.validate(config(MACD, AXES, mode="long_short")).signals


@pytest.mark.parametrize("code", [
    "score = close", "buy = close > 1", "sell = close < open", "buy = 1\nsell = open < 2",
    "buy = close > open\nsell = close < open\nscore = close",
    "buy = close > open\nbuy = close < 1\nsell = open < 5",
    "buy = close > 1\nsell = close < 3\nstop_loss = -1",
    "buy = close > 1\nsell = close < 3\nstop_loss = 1.01",
    "buy = close > 1\nsell = close < 3\ntake_profit = close",
    "buy = close > 1\nsell = close < 3\nmax_hold_days = 1.5",
    "buy = close > 1\nsell = close < 3\nmax_hold_days = True",
    "buy = close > 1\nsell = close < 3\ntake_profit = 1e999",
    "buy = cross_up(close, -1)\nsell = open.foo",
    "buy = cross_up(close, open)\nsell = __import__('os')",
    "buy = close > 1\nsell = close < 3\nclose",
])
def test_bad_signals(code):
    with pytest.raises(ValueError):
        engine.validate(config(code))


def test_signal_risk_axes_are_validated():
    for name in ["stop_loss", "take_profit", "max_hold_days", "buy", "sell"]:
        with pytest.raises(ValueError):
            engine.validate(config("buy = close > 1\nsell = close < 2", [(name, [0])]))
    with pytest.raises(ValueError):
        engine.validate(config(MACD, AXES[:2]+[("loss", [0.1, 2.0])]))


def cuda():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return torch


def test_crossings_are_edges_and_never_bridge_missing_values():
    torch = cuda()
    import sandevistan as sdv

    v = torch.tensor([np.nan, -1, 0, 1, 1, 0, -1, np.nan, 1, -1, 0], device="cuda")[:, None]
    u, d = sdv.compute((sdv.cross_up(v, 0), sdv.cross_down(v, 0)))
    assert u[:, 0].tolist() == [0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]
    assert d[:, 0].tolist() == [0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0]


def test_nonfinite_and_negative_indicators_do_not_place_orders():
    torch = cuda()
    import sandevistan as sdv

    v = torch.tensor([-1., np.inf, -1., 0., -np.inf, 1., 0., np.nan, 1., -1., 1.], device="cuda")[:, None]
    up, down = sdv.compute((sdv.cross_up(v, 0), sdv.cross_down(v, 0)))
    assert up[:, 0].nonzero().flatten().tolist() == [10]
    assert down[:, 0].nonzero().flatten().tolist() == [9]
    x = sdv.Expr("input", attrs={"tensor": v})
    valid = torch.ones_like(v)
    for buy in ("open", "open & (close > 0)", "open | (close < 0)", "~~open"):
        formula = engine.validate(config(f"buy = {buy}\nsell = close < 0"))
        expr = formula.build({"open": x, "close": sdv.Expr("input", attrs={"tensor": valid})},
                             {}, lambda fn, *args: getattr(sdv, fn)(*args))
        assert sdv.compute(expr)[:, 0].nonzero().flatten().tolist() == [5, 8, 10]


def reference(close, buy, sell, mask, lag, start, fee, loss, take, limit):
    """Slow, scalar order book. No forward returns are used to decide orders."""
    n = close.shape[1]
    cash = np.ones(n)
    units = np.zeros(n)
    last = np.zeros(n)
    entry = np.zeros(n)
    opened = np.zeros(n, int)
    pending = np.zeros(n, int)
    events = np.zeros((len(close)-start-1, n), np.uint8)
    returns, durations, curve, turnovers = [], [], [], []
    before = float(n)
    for i, prices in enumerate(close[:-1]):
        if i < start:
            continue
        volume = 0.
        for j, px in enumerate(prices):
            quoted = np.isfinite(px) and px > 0
            if quoted:
                last[j] = px
            can = mask[i, j] and quoted
            if units[j]:
                ref = close[i-lag, j]
                change = (ref-entry[j]) / entry[j] if np.isfinite(ref) and ref > 0 else 0.
                if not pending[j]:
                    if loss and change <= -loss:
                        pending[j] = 3
                    elif take and change >= take:
                        pending[j] = 4
                    elif limit and i - opened[j] >= limit:
                        pending[j] = 5
                    elif sell[i-lag, j]:
                        pending[j] = 2
                if can and pending[j]:
                    events[i-start, j] = pending[j]
                    volume += units[j] * px
                    cash[j] = units[j] * px * (1-fee)
                    returns.append(px * (1-fee)/(entry[j]*(1+fee))-1)
                    durations.append(i - opened[j])
                    units[j], pending[j] = 0, 0
            elif can and i >= lag and buy[i-lag, j] and not sell[i-lag, j]:
                events[i-start, j] = 1
                entry[j], opened[j] = px, i
                units[j] = cash[j] / ((1+fee)*px)
                volume += units[j]*px
                cash[j] = 0.
        fresh = close[i+1]
        value = (cash + units * np.where(np.isfinite(fresh) & (fresh > 0), fresh, last)).sum()
        turnovers.append(volume/before)
        curve.append(value/n)
        before = value
    wins = [x for x in returns if x > 0]
    costs = [-x for x in returns if x < 0]
    stats = {
        "trade_count": len(returns), "open_positions": np.count_nonzero(units),
        "trade_win_rate": len(wins) / len(returns) if returns else np.nan,
        "payoff_ratio": np.mean(wins) / np.mean(costs) if wins and costs else np.nan,
        "avg_hold_days": np.mean(durations) if durations else np.nan,
    }
    return events, curve, turnovers, stats


@pytest.mark.parametrize(("n", "lag", "start", "fee", "loss", "take", "limit"), [
    (1, 1, 0, 0., 0., 0., 0), (129, 1, 5, .0003, .05, .1, 6),
    (77, 0, 2, .002, .12, .05, 0), (1025, 1, 3, .05, 0., 0., 1),
])
def test_signal_kernel_reference(n, lag, start, fee, loss, take, limit):
    torch = cuda()
    import sandevistan as sdv

    rng = np.random.default_rng(12081)
    shape = (42, n)
    close = rng.uniform(90, 110, size=shape).astype(np.float32)
    close[rng.random(shape) < .10] = np.nan
    close[12:14, 0] = 0.
    mask = rng.random(shape) < .8
    buy = rng.random((3, *shape)) < .3
    sell = rng.random((3, *shape)) < .23
    a, b, p, m = (torch.as_tensor(x, device="cuda") for x in (buy, sell, close, mask))
    result = sdv.signal_backtest(a, b, p, tradable_mask=m, start=start, fee_rate=fee, lag=lag,
                                 stop_loss=loss, take_profit=take, max_hold_days=limit)
    assert result.events.is_cuda and result.portfolio.daily_returns.is_cuda
    for j in range(len(buy)):
        acts, eq, turnover, stats = reference(close.astype(float), buy[j], sell[j], mask, lag, start, fee,
                                              loss, take, limit)
        np.testing.assert_array_equal(acts, result.events[j].cpu().numpy())
        np.testing.assert_allclose(eq, result.portfolio.equity_curve[j].cpu().numpy(), rtol=2e-13, atol=2e-14)
        np.testing.assert_allclose(turnover, result.portfolio.daily_turnover[j].cpu().numpy(), rtol=2e-13)
        for key, value in stats.items():
            np.testing.assert_allclose(result.trades[key][j].item(), value, rtol=2e-13, equal_nan=True)


def test_signal_api_calendar_and_no_lookahead():
    torch = cuda()
    import sandevistan as sdv

    # This is also the public API example. Altering the terminal observation
    # cannot add, cancel or change a fill on an earlier day.
    prices = torch.tensor([[9., 10., 11., 12., 9.5, 9., 10.],
                           [9., 10., 11., 12., 9.5, 9., 15.]], device="cuda").T
    assert not prices.is_contiguous()
    buy, sell = sdv.compute((sdv.cross_up(prices, 10), sdv.cross_down(prices, 10)))
    result = sdv.signal_backtest(buy, sell, prices, fee_rate=.0003)
    assert result.events[0].T.tolist() == [[0, 0, 0, 1, 0, 2]] * 2
    assert result.trades["trade_count"].item() == 2
    np.testing.assert_allclose(result.portfolio.equity_curve[0, -1].item(), 9 * .9997 / (12 * 1.0003))
    # Touching the threshold is not a cross. If the actual crossing occurs
    # one row later, its lagged order lands beyond the last execution row.
    touch = prices.clone()
    touch[4] = 10
    later = sdv.compute(sdv.cross_down(touch, 10))
    assert later[:, 0].nonzero().flatten().tolist() == [5]
    pending = sdv.signal_backtest(buy, later, touch, fee_rate=0)
    assert pending.events[0].T.tolist() == [[0, 0, 0, 1, 0, 0]] * 2
    assert pending.trades["open_positions"].item() == 2
    # The final close contributes to valuation, but never triggers liquidation.
    entered = sdv.signal_backtest(buy, sell * 0, prices, start=3, fee_rate=0)
    assert entered.events[0].T.tolist() == [[1, 0, 0]] * 2
    assert entered.trades["open_positions"].item() == 2
    assert entered.trades["trade_count"].item() == 0
    assert entered.portfolio.equity_curve[0, -1].item() == pytest.approx(25 / 24)


def test_signal_api_rejects_invalid_arguments():
    torch = cuda()
    import sandevistan as sdv

    prices = torch.ones(5, 2, device="cuda")
    for kw in [{"fee_rate": 1}, {"fee_rate": np.nan}, {"stop_loss": np.inf}, {"stop_loss": 1.01},
               {"take_profit": -1}, {"lag": 2}, {"start": 4}, {"max_hold_days": .5}, {"capture_events": 1},
               {"tradable_mask": prices}, {"tradable_mask": prices[:1].bool()}, {"annual_periods": 0}]:
        with pytest.raises((ValueError, TypeError)):
            sdv.signal_backtest(prices, prices, prices, **kw)
    for value in [prices.cpu(), prices[:, :1], prices[0], prices.unsqueeze(0), prices.to(torch.complex64)]:
        with pytest.raises(ValueError, match="matching"):
            sdv.signal_backtest(value, prices, prices)


def test_signal_edge_prices_and_suspension():
    torch = cuda()
    import sandevistan as sdv

    # Exact threshold, blocked exit, gap, pending order, no same-bar reentry.
    close = torch.tensor([100., 100., 110., np.nan, np.nan, 80., 75., 73.], device="cuda")[:, None]
    buy = torch.ones_like(close)
    sell = torch.zeros_like(close)
    result = sdv.signal_backtest(buy, sell, close, take_profit=.1, fee_rate=0.)
    assert result.events[0, :, 0].tolist() == [0, 1, 0, 0, 0, 4, 1]
    assert result.trades["trade_count"].item() == 1
    assert result.trades["open_positions"].item() == 1
    assert result.trades["avg_hold_days"].item() == 4
    assert result.trades["trade_win_rate"].item() == 0
    assert result.portfolio.equity_curve[0].tolist() == pytest.approx([1, 1.1, 1.1, 1.1, .8, .8, .8*73/75])
    never = sdv.signal_backtest(buy, buy, close, capture_events=False)
    assert never.events is None
    assert never.trades["trade_count"].item() == 0
    assert never.trades["trade_win_rate"].isnan().all()
    assert (never.portfolio.equity_curve == 1).all()


@pytest.fixture
def home(monkeypatch, tmp_path):
    from studio import devices
    for mod in (market, jobs, devices):
        monkeypatch.setattr(mod, "STATE", tmp_path)
    return tmp_path


def test_signal_grid_with_dynamic_periods_and_static_rules():
    cuda()
    cfg = config(MACD, AXES, feeBps=3, extraRanges=[{"start": "2023-01-02", "end": "2023-10-06"}])
    grid = engine.evaluate(cfg, 0)
    assert len(grid["rows"]) == len(grid["extraResults"][0]["rows"]) == 8
    jobs.encode(grid)
    for i in (0, 3, 6, 7):
        row = grid["rows"][i]
        single = cfg | {"axes": [{"name": k, "values": [v]} for k, v in row["params"].items()]}
        ref = engine.evaluate(single, 0)
        for a, b in ((grid, ref), (grid["extraResults"][0], ref["extraResults"][0])):
            x, y = a["rows"][i], b["rows"][0]
            assert x["metrics"] == y["metrics"]
            assert x["curves"] == y["curves"]
            assert x["metrics"]["trade_count"] > 0 and x["metrics"]["ic_mean"] is None
            assert x["metrics"]["max_drawdown"] == pytest.approx(-min(x["curves"]["draw"]))
    assert grid["rows"][0]["curves"] != grid["rows"][4]["curves"]


@pytest.mark.parametrize(("code", "axes"), [
    (MACD, AXES),
    (("buy = cross_up(close, ema(close, 7))\nsell = cross_down(close, ema(close, 7))\n"
     "max_hold_days = d"), [("d", [0, 1, 10])]),
    ("a = rolling_mean(close, fast)\nb = rolling_mean(close, 10)\nbuy = cross_up(a,b)\nsell = cross_down(a,b)",
     [("fast", [3, 5])]),
    ("buy = rolling_corr(close, volume, 7) > 0.15\nsell = close < open", []),
])
def test_native_signals_match_local(monkeypatch, home, code, axes):
    import platform
    import sys

    from studio import devices

    if sys.platform != "linux" or platform.machine() != "x86_64":
        pytest.skip("Linux native CUDA worker required")
    torch = cuda()
    cfg = config(code, axes, feeBps=3)
    package = {"node": devices.check_profile({"host": "test@worker.invalid", "name": "Lab", "port": 2222}),
                   "ordinal": 0, "uuid": str(torch.cuda.get_device_properties(0).uuid)}
    monkeypatch.setattr(devices, "ssh_command", lambda node, command: ["env", f"HOME={home}", "sh", "-c", command])
    expected = engine.evaluate(cfg, 0)
    actual = engine.evaluate(cfg, 0, package=package)
    for a, b in zip(actual["rows"], expected["rows"], strict=True):
        assert a["params"] == b["params"]
        for k in a["metrics"]:
            assert a["metrics"][k] == pytest.approx(b["metrics"][k], abs=1e-10)
        for k in ("daily", "turnover", "draw", "gain"):
            np.testing.assert_allclose(a["curves"][k], b["curves"][k], atol=2e-13, rtol=2e-13)


def save_run(cfg, identifier, *, paused=False):
    from contextlib import closing
    from itertools import islice

    from studio import stream_store as store

    formula = engine.validate(cfg, stream=True)
    with closing(store.Store(jobs.run_path(identifier).with_suffix(".sqlite"), identifier, cfg,
                             formula.combos, resume=False)) as storage:
        windows = {}
        active = 0

        def emit(**event):
            nonlocal active
            if "window" in event:
                active = event["window"]
                storage.register(active, event)
                windows[active] = iter(range(len(formula.combos)))
            elif "batch" in event:
                storage.append(active, event["batch"])

        engine.evaluate(cfg, 0, shard=[0, 1], pull=lambda w: list(islice(windows[w], 32)), emit=emit)
        storage.finish({}, .1, not paused)


def test_on_demand_trades_match_report_and_survive_market_changes(home):
    from studio import server, trades
    from studio import stream_store as store

    cuda()
    fixture = """date,code,close
2025-01-01,A,100
2025-01-01,B,10
2025-01-02,A,110
2025-01-02,B,10
2025-01-03,A,110
2025-01-03,B,11
2025-01-06,A,100
2025-01-06,B,10
2025-01-07,A,100
2025-01-07,B,12
2025-01-08,A,105
2025-01-08,B,12
"""
    source = market.import_csv(fixture.encode(), "Trades")
    cfg = config("buy = close > 0\nsell = close < 0\ntake_profit = tp", [("tp", [.1, .3])],
                 dataset=source["id"], start=source["start"], end=source["end"], lag=0, feeBps=10)
    uid = "d" * 32
    save_run(cfg, uid)
    path = jobs.run_path(uid).with_suffix(".sqlite")
    with store.reader(path) as db:
        metrics = store.detail(db, 0, 0)["metrics"]
        # B re-enters at 10 on Jan 6 and takes profit again at 12.
        assert metrics["trade_count"] == 3 and metrics["open_positions"] == 1
        assert store.page(db, {"field": "trade_count"})["rows"][0]["id"] == 0
        assert "trade_count" in next(store.export_rows(db, 0, "grid", "en-US"))
        with pytest.raises(ValueError, match="先查看"):
            next(trades.export_rows(db, 0, 0))
    query = {"id": uid, "window": 0, "index": 0, "limit": 2}
    result = server.post("/api/runs/trades", query)
    assert result["count"] == 4 and len(result["rows"]) == 2
    assert result["asOf"] == cfg["end"]
    assert result["rows"][0] == {
        "code": "B", "entryDate": "2025-01-06", "exitDate": "2025-01-07", "days": 1, "reason": "take_profit",
        "entryPrice": 10., "markPrice": 12., "net": pytest.approx(1.2 * .999 / 1.001 - 1),
    }
    assert result["rows"][1]["reason"] == "open"
    assert result["rows"][1]["exitDate"] is None
    assert result["rows"][1]["net"] == pytest.approx(105. / (110 * 1.001) - 1)
    assert server.post("/api/runs/trades", dict(query, status="open"))["count"] == 1
    assert server.post("/api/runs/trades", dict(query, offset=2))["rows"][0]["reason"] == "take_profit"
    closed = server.post("/api/runs/trades", dict(query, status="closed", search="a"))
    assert closed["count"] == 1
    assert closed["rows"] == [{
        "code": "A", "entryDate": "2025-01-01", "exitDate": "2025-01-02", "days": 1, "reason": "take_profit",
        "entryPrice": 100., "markPrice": 110., "net": pytest.approx(1.1 * .999 / 1.001 - 1),
    }]
    with store.reader(path) as db:
        rows = list(trades.export_rows(db, 0, 0))
        assert len(rows) == 5 and rows[-1][-1] == cfg["end"]
    for patch in [{"index": 2}, {"window": -1}, {"window": True}, {"offset": -1}, {"limit": 65},
                  {"status": "bogus"}, {"id": "../foo"}]:
        with pytest.raises(ValueError):
            server.post("/api/runs/trades", query | patch)
    market.remove_dataset(source["id"])
    assert server.post("/api/runs/trades", query) == result
    with pytest.raises(ValueError, match="原行情"):
        server.post("/api/runs/trades", query | {"index": 1})
    assert server.SCHEDULER.replaying is None


def test_grid_replay_and_empty_trades(home):
    from studio import stream_store as store
    from studio import trades
    cuda()
    grid = config(MACD, AXES, extraRanges=[{"start": "2023-01-02", "end": "2023-10-06"}], feeBps=3)
    for i, cfg in enumerate((grid, config("buy = close < 0\nsell = close > 0"))):
        uid = str(i + 2) * 32
        save_run(cfg, uid)
        window, index = (1, 7) if not i else (0, 0)
        path = jobs.run_path(uid).with_suffix(".sqlite")
        trades._generate(path, window, index)
        with store.reader(path) as db:
            meta = store.detail(db, window, index)["metrics"]
            ledger = list(trades.export_rows(db, window, index))[1:]
        closed = [r for r in ledger if r[4]]
        assert len(closed) == meta["trade_count"]
        assert len(ledger)-len(closed) == meta["open_positions"]
        if i:
            assert not ledger
        else:
            values = np.array([r[9] for r in closed])
            assert np.mean(values > 0) == pytest.approx(meta["trade_win_rate"])
            assert np.mean([r[7] for r in closed]) == pytest.approx(meta["avg_hold_days"])
            assert -values[values > 0].mean()/values[values < 0].mean() == pytest.approx(meta["payoff_ratio"])


def test_single_stock_is_only_enabled_for_signals(home):
    from studio import server, trades

    cuda()
    fixture = "date,code,close\n" + "".join(
        f"2025-01-{d:02},ABC,{p}\n" for d, p in enumerate([9, 11, 12, 10, 9, 11, 12, 13], start=1)
    )
    source = market.import_csv(fixture.encode(), "One")
    assert source["draft"] and source["count"] == 1 and market.single_instrument(source)
    cfg = config("buy = cross_up(close, 10)\nsell = cross_down(close, 10)", dataset=source["id"],
                 start=source["start"], end=source["end"], lag=0)
    assert market.calendar_days(cfg, engine.validate(cfg)) == [6]
    factor = dict(cfg, mode="long_short", code="score = close")
    with pytest.raises(ValueError, match="两个标的"):
        market.calendar_days(factor, engine.validate(factor))
    with pytest.raises(ValueError, match="两个标的"):
        next(market.load_market(factor, engine.validate(factor), "cpu"))
    uid = "5" * 32
    save_run(cfg, uid)
    trades._generate(jobs.run_path(uid).with_suffix(".sqlite"), 0, 0)
    result = server.post("/api/runs/trades", {"id": uid, "index": 0, "window": 0})
    assert [r["code"] for r in result["rows"]] == ["ABC", "ABC"]
    assert [r["reason"] for r in result["rows"]] == ["open", "sell"]
    assert [r["net"] for r in result["rows"]] == pytest.approx([13/11-1, 9/11-1])


@pytest.mark.parametrize("text, indicator", [
    ("帮我回测双均线金叉死叉策略", "rolling_mean"),
    ("用 MACD 金叉死叉做网格回测", "macd"),
    ("回测金叉买入死叉卖出", "rolling_mean"),
    ("帮我回测金插死插", "rolling_mean"),
    ("回测 MACD 金插买入死插卖出", "macd"),
    ("backtest a MACD crossover", "macd"),
])
def test_template_selection_from_chat(home, text, indicator):
    from studio import assistant

    cfg = default_config("demo")
    planned = assistant.respond({"config": cfg, "text": text, "harness": True})
    proposal = planned["tool"]
    assert proposal["name"] == ("run_grid_search" if "网格" in text else "run_backtest")
    chosen = proposal["config"]
    assert chosen["mode"] == "signals" and indicator in chosen["code"]
    assert chosen["rebalance"] == 1 and chosen["lag"] == 1
    assert engine.validate(chosen).signals and cfg["mode"] == "long_short"
    other = assistant._template_proposal("价格动量", 5, chosen["mode"])["patch"]
    assert not engine.validate(chosen | other).signals
    denser = assistant._grid(chosen)
    if "patch" in denser:
        assert engine.validate(chosen | denser["patch"]).signals


def test_signal_replica_consumes_the_final_mark_on_worker(home, monkeypatch):
    import platform
    import sys

    from studio import devices
    from studio.tests.test_market_sync import LOCAL, package_for, run_action, source
    if sys.platform != "linux" or platform.machine().lower() != "x86_64":
        pytest.skip("Linux x86-64 worker")
    cuda()
    daily, remote = home / "daily", home / "worker"
    daily.mkdir()
    remote.mkdir(mode=0o700)
    monkeypatch.setattr(market, "DAILY", daily)
    monkeypatch.setattr(devices, "ssh_command", lambda node, cmd: ["env", f"HOME={remote}", "sh", "-c", cmd])
    monkeypatch.setenv("SDV_CACHE_DIR", str(home / "controller"))
    [node] = devices.update_profile(LOCAL)
    source(n=300, size=129)
    package = package_for(node)
    package["marketVersion"] = run_action(package, "sync")["version"]
    cfg = config("buy = cross_up(rolling_mean(close, 3), close)\nsell = close > delay(close, 1)\n"
                 "stop_loss = loss", [("loss", [0.03, 0.05])], dataset="daily", start="2023-02-01",
                 end="2023-05-10", extraRanges=[{"start": "2023-08-01", "end": "2023-09-29"}])
    local = engine.evaluate(cfg, 0)
    native = engine.evaluate(cfg, 0, package=package)
    assert local["rows"] == native["rows"]
    assert local["extraResults"] == native["extraResults"]
    transfers = native["transfer"]
    assert transfers["dailyBytes"] > 0 and transfers["panelUploaded"] == 0
    assert transfers["remoteFactors"] == 4 and not transfers["localFactors"]
