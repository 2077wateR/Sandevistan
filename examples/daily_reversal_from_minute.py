"""Run a daily reversal backtest directly on the minute Parquet directory.

Run from the repository root with ``python examples/daily_reversal_from_minute.py``
after installing Sandevistan, Polars and pandas in a CUDA-enabled environment.

The source prices are unadjusted, as verified for 000001.SZ on its ex-dividend
date of 2024-06-14. Apply forward-adjustment factors to OHLC before computing
cross-day returns for production research.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import sandevistan as sdv

if TYPE_CHECKING:
    import pandas as pd


def run_reversal_strategy() -> tuple[pd.DataFrame, sdv.BacktestResult, sdv.BacktestResult]:
    warmup_start = "2023-09-01"
    backtest_start = "2024-01-01"
    end = "2025-01-01"
    data = sdv.load(
        "data", freq="1d", fields=("open", "close", "volume", "amount"),
        start_date=warmup_start, end_date=end, cache_dir="cache/daily_reversal/native",
    )

    rev_win, min_amount_wan, skip_low = 20, 5000.0, 0.10
    trailing_return = data.close / sdv.delay(data.close, rev_win) - 1.0
    liquid = sdv.where(sdv.ge(data.amount, min_amount_wan * 1e4), trailing_return, float("nan"))
    screened = sdv.where(sdv.cs_rank(liquid) > skip_low, liquid, float("nan"))
    score = -sdv.cs_rank(screened)

    top_k = sdv.quick_backtest(
        score, data, start=backtest_start, end=end, mode="top_k",
        top_k=30, rebalance_every=5, fee_rate=0.001,
    )
    quantiles = sdv.quick_backtest(
        score, data, start=backtest_start, end=end, mode="quantiles",
        quantiles=10, rebalance_every=5, fee_rate=0.001, split_half=False,
    )

    print(f"加载 {len(data.dates)} 个交易日，{len(data.codes)} 只标的")
    print(
        f"回测区间 {str(top_k.dates[0])[:10]} 至 {str(top_k.dates[-1])[:10]}，"
        f"共 {len(top_k.dates)} 个交易日"
    )
    print("原始价格未复权。实盘研究应在计算跨日收益前应用前复权因子。")
    print("\nTop-30 日线反转")
    top_k.show()
    print("\n十组分层与多空组合")
    quantiles.show()

    nav_df = top_k.to_dataframe().drop(columns="cum_pnl").reset_index()
    print("\n净值曲线末尾 5 个交易日")
    print(nav_df.tail().to_string(index=False))
    return nav_df, top_k.raw, quantiles.raw


if __name__ == "__main__":
    run_reversal_strategy()
