"""Daily Top 10 account settlement for Studio's ranked candidates."""

from dataclasses import dataclass
from math import floor, isfinite

import numpy as np

MODE = "top_10_lots"
TOP_K = 10
DEFAULT_CASH = 1_000_000
DEFAULT_LOT = 100


@dataclass(frozen=True)
class LotRules:
    initial_cash: float
    lot_size: int
    fee_rate: float
    rebalance: int


def settle(picks, prices, tradeable, codes, dates, rules, lot_sizes=None):
    """Return the account after each close, including the first trade and the last valuation.

    Picks are pre-ranked on the GPU. A suspension reserves both the held
    shares and their portfolio slot. Target allocations use pre-trade equity.
    """
    width = len(codes)
    lots = np.full(width, rules.lot_size, dtype=np.int64) if lot_sizes is None else lot_sizes
    shares = np.zeros(width, dtype=np.int64)
    marks = np.zeros(width, dtype=np.float64)
    cash = rules.initial_cash
    ledger = []
    turnover = []
    for day, date in enumerate(dates):
        price = prices[day]
        quoted = np.isfinite(price) & (price > 0)
        marks[quoted] = price[quoted]
        equity = cash + float(shares @ marks)
        fees = traded = 0.0
        if day < len(picks) and day % rules.rebalance == 0:
            active = quoted & tradeable[day]
            locked = (shares > 0) & ~active
            selection = [int(i) for i in picks[day] if i >= 0 and active[i]][:TOP_K - int(locked.sum())]
            target = np.where(locked, shares, 0)
            if selection:
                budget = max(0.0, equity - float(shares[locked] @ marks[locked])) / len(selection)
                for i in selection:
                    lot = int(lots[i])
                    count = budget / (marks[i] * lot)
                    if not isfinite(count) or count >= (2**63 - 1) // lot:
                        raise ValueError("成交价过低，持股数超出整数范围")
                    target[i] = floor(count) * lot
            # Sell in the stable data-column order. Commit purchases in rank order.
            for i in np.flatnonzero(shares > target):
                gross = float((shares[i] - target[i]) * marks[i])
                commission = gross * rules.fee_rate
                cash += gross - commission
                shares[i] = target[i]
                fees += commission
                traded += gross
            for i in selection:
                desired = int(target[i] - shares[i])
                if desired <= 0:
                    continue
                lot = int(lots[i])
                per_lot = (lot * marks[i]) * (1 + rules.fee_rate)
                quantity = floor(min(desired // lot, cash / per_lot)) * lot
                if quantity:
                    gross = float(quantity * marks[i])
                    commission = gross * rules.fee_rate
                    balance = cash - (gross + commission)
                    # Price times quantity can round differently from the per-lot bound.
                    if balance < 0:
                        quantity -= lot
                        gross = float(quantity * marks[i])
                        commission = gross * rules.fee_rate
                        balance = cash - (gross + commission)
                    cash = balance
                    shares[i] += quantity
                    fees += commission
                    traded += gross
        turnover.append(traded / equity if equity > 0 else 0.0)
        ledger.append({
            "date": date, "cash": cash, "equity": cash + float(shares @ marks), "fees": fees,
            "positions": [[codes[i], int(shares[i])] for i in np.flatnonzero(shares)],
        })
    settled = np.asarray([row["equity"] for row in ledger[1:]], dtype=np.float64)
    previous = np.r_[rules.initial_cash, settled[:-1]]
    returns = settled / previous - 1
    turnover[1] += turnover[0]
    return returns, turnover[1:], ledger
