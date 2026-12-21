import math

import numpy as np
import pytest

from studio import engine, market
from studio.lot_account import LotRules, settle
from studio.templates import default_config


def test_fee_and_sell_proceeds_can_fund_the_next_purchase():
    dates = ["2025-01-02", "2025-01-03", "2025-01-06"]
    prices = np.array([[10., 10.], [12., 10.], [12., 11.]])
    returns, turnover, ledger = settle(
        [[0], [1]], prices, np.ones((2, 2), dtype=bool), ["A", "B"], dates,
        LotRules(2300., 100, 0.01, 1),
    )
    assert [day["positions"] for day in ledger] == [[["A", 200]], [["B", 200]], [["B", 200]]]
    assert [day["cash"] for day in ledger] == pytest.approx([280., 636., 636.])
    assert [day["fees"] for day in ledger] == pytest.approx([20., 44., 0.])
    assert [day["equity"] for day in ledger] == pytest.approx([2280., 2636., 2836.])
    assert returns.tolist() == pytest.approx([2636. / 2300. - 1, 2836. / 2636. - 1])
    assert turnover[0] == pytest.approx(2000. / 2300. + 4400. / 2680.)


def test_suspended_position_keeps_its_shares_and_uses_the_last_quote():
    prices = np.array([[10., 20.], [np.nan, 20.], [11., 21.]])
    rules = LotRules(2000., 100, 0., 1)
    _, _, rows = settle([[0], [1]], prices, np.array([[True, True], [False, True]]),
                        ["A", "B"], ["one", "two", "three"], rules)
    assert [day["positions"] for day in rows] == [[["A", 200]]] * 3
    assert [day["equity"] for day in rows] == [2000., 2000., 2200.]


def test_locked_shares_reserve_one_slot_and_odd_lot_instruments_have_their_own_increment():
    codes = [str(i) for i in range(11)]
    mask = np.ones((2, 11), dtype=bool)
    mask[1, 0] = False
    lots = np.array([200] + [100] * 10)
    _, _, rows = settle(
        [range(10), range(1, 11)], np.full((3, 11), 100., dtype=float), mask,
        codes, ["one", "two", "three"], LotRules(220000., 50, 0., 1), lots,
    )
    assert rows[1]["positions"][0] == ["0", 200]
    assert len(rows[1]["positions"]) == 10
    assert all(qty % lots[int(code)] == 0 for code, qty in rows[1]["positions"])


def test_mode_validates_cash_and_lot_size():
    config = default_config("demo") | {"mode": "top_10_lots"}
    assert engine.validate(config)
    for update in ({"initialCash": math.nan}, {"initialCash": False}, {"lotSize": 0}, {"lotSize": 2.5}):
        with pytest.raises(ValueError):
            engine.validate(config | update)
    with pytest.raises(ValueError, match="普通回测"):
        engine.validate(config, stream=True)


def test_whole_lot_reconstructs_imported_prices_before_ranking(tmp_path, monkeypatch):
    import torch

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    monkeypatch.setattr(market, "STATE", tmp_path)
    rows = ["date,code,close,volume"]
    # Price and volume differences are smaller than one FP32 unit at 100.
    for day in range(2, 10):
        for column in range(11):
            price = 100 + (10 - column) * 1e-8
            rows.append(f"2025-01-{day:02d},A{column:02d},{price:.8f},{price:.8f}")
    meta = market.import_csv("\n".join(rows).encode(), "Close ranks")
    config = default_config(meta["id"]) | {
        "name": "Close ranks",
        "code": "score = cs_rank(rolling_mean(close, 2) + rolling_mean(volume, 2))",
        "axes": [],
        "mode": "top_10_lots",
        "start": "2025-01-03",
        "end": "2025-01-09",
    }
    formula = engine.validate(config)
    source = next(market.load_market(config, formula, torch.device("cuda", 0)))
    assert source["panels"]["close"].dtype == source["panels"]["volume"].dtype == np.float64
    assert source["panels"]["close"][0, 0] > source["panels"]["close"][0, 10]
    assert source["panels"]["volume"][0, 0] > source["panels"]["volume"][0, 10]
    result = engine.evaluate(config, 0)
    first = result["rows"][0]["account"]["daily"][0]
    assert [code for code, _ in first["positions"]] == [f"A{i:02d}" for i in range(10)]


def test_fp64_factor_stages_preserve_precision():
    import torch

    import sandevistan as sdv
    from sandevistan.runtime import _compute_fp64

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    panel = torch.arange(240, dtype=torch.float64, device="cuda").reshape(20, 12) * 1e-8 + 100
    expr = sdv.Expr("input", attrs={"tensor": panel})
    windows = panel.unfold(0, 4, 1)
    expected = [
        (sdv.rolling_mean(expr, 4), windows.mean(-1)),
        (sdv.rolling_std(expr, 4), windows.std(-1)),
        (sdv.rolling_max(expr, 4), windows.amax(-1)),
        (sdv.rolling_sum(expr, 4), windows.sum(-1)),
    ]
    for graph, reference in expected:
        result = _compute_fp64(graph)
        assert result.dtype == torch.float64
        torch.testing.assert_close(result[3:], reference, rtol=1e-10, atol=1e-13)
