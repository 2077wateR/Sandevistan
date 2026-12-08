"""3D parameter grid search for the daily reversal strategy on GPU.

Sweeps (rev_win x min_amount_wan x skip_low) using ``sdv.load(..., freq="1d")``
and ``sdv.grid_search(..., metrics=("ic", "top_k"))``.
"""

from __future__ import annotations

import itertools
from time import perf_counter

import numpy as np
import pandas as pd
import torch

import sandevistan as sdv


def run_reversal_grid_search() -> pd.DataFrame:
    # 1. 一行加载日线宽表（原生降频 + 自动缓存）
    data = sdv.load(
        "data",
        freq="1d",
        fields=("open", "close", "volume", "amount"),
        start_date="2023-09-01",
        end_date="2025-01-01",
        cache_dir="cache/daily_reversal/native",
    )

    # 2. 定义三维参数空间：5 x 4 x 4 = 80 组组合
    rev_wins = [5, 10, 15, 20, 30]
    min_amts_wan = [2000.0, 5000.0, 10000.0, 20000.0]
    skip_lows = [0.0, 0.05, 0.10, 0.20]

    inner_combos = list(itertools.product(min_amts_wan, skip_lows))
    inner_params = {
        "min_amount": [amt * 1e4 for amt, _ in inner_combos],
        "skip_low": [sk for _, sk in inner_combos],
    }

    # 3. 正式回测起点与前后半段切片
    t0_idx = int(np.searchsorted(data.dates, np.datetime64("2024-01-01")))
    mid_idx = t0_idx + (len(data.dates) - t0_idx) // 2
    slices = {
        "all": (t0_idx, len(data.dates)),
        "前半段": (t0_idx, mid_idx),
        "后半段": (mid_idx, len(data.dates)),
    }
    pf_cfg = sdv.PortfolioConfig(
        mode="top_k",
        top_k=30,
        rebalance_every=5,
        fee_rate=0.001,
        annual_periods=252,
    )
    compile_cfg = sdv.CompileConfig(compute_dtype="float32")

    # 4. 外层遍历静态 delay 窗口，内层用 GPU grid_search 批量评估 (min_amount x skip_low)
    rows = []
    started = perf_counter()
    for w in rev_wins:
        ret = data.close / sdv.delay(data.close, w) - 1.0
        ret_liq = sdv.where(sdv.ge(data.amount, sdv.param("min_amount")), ret, float("nan"))
        ret_safe = sdv.where(sdv.cs_rank(ret_liq) > sdv.param("skip_low"), ret_liq, float("nan"))
        score = -sdv.cs_rank(ret_safe)

        res = sdv.grid_search(
            score,
            inner_params,
            data.fwd_ret,
            metrics=("ic", "top_k"),
            portfolio_config=pf_cfg,
            tradable_mask=data.tradable_mask,
            slices=slices,
            warmup_bars=t0_idx,
            config=compile_cfg,
        )
        pf = res.portfolio.summary["all"]
        pf_h1 = res.portfolio.summary["前半段"]
        pf_h2 = res.portfolio.summary["后半段"]
        ic_all = res.ic_slices["all"]
        for i, (amt, sk) in enumerate(inner_combos):
            rows.append({
                "rev_win": w,
                "min_amt_wan": int(amt),
                "skip_low": sk,
                "ic_mean": ic_all.ic_mean[i].item(),
                "icir": ic_all.icir[i].item(),
                "ann_ret": pf.annual_return[i].item(),
                "sharpe": pf.sharpe[i].item(),
                "max_dd": pf.max_drawdown[i].item(),
                "turnover": pf.avg_turnover[i].item(),
                "h1_sharpe": pf_h1.sharpe[i].item(),
                "h2_sharpe": pf_h2.sharpe[i].item(),
                "final_nav": res.portfolio.equity_curve[i, -1].item(),
            })

    torch.cuda.synchronize()
    print(f"完成 {len(rows)} 组参数 GPU 网格搜索，总耗时 {perf_counter() - started:.3f} s")

    df = pd.DataFrame(rows).sort_values("sharpe", ascending=False).reset_index(drop=True)
    print("\n=== Top 10 参数组合（按 Top-30 费后夏普排序）===")
    print(df.head(10).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== Bottom 5 参数组合 ===")
    print(df.tail(5).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    return df


if __name__ == "__main__":
    run_reversal_grid_search()
