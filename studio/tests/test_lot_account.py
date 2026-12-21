import math

import numpy as np
import pytest

from studio import engine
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
