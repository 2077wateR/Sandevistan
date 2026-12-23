"""Native experiment C summaries, with the reference FP64 operation order."""

import math

import numpy as np
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from sandevistan._backtest_triton import _daily_moments
from sandevistan._remote_plan import _batch


@triton.jit
def _inputs(Gross, Turnover, IC, RankIC, Net, ICCount, RankICCount, Wins,
            Days: tl.int64, Fee: tl.float64, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    day = tl.arange(0, BLOCK)
    idx = row * Days + day
    live = day < Days
    gross = tl.load(Gross + idx, live, 0.0)
    turnover = tl.load(Turnover + idx, live, 0.0)
    ic = tl.load(IC + idx, live, float("nan"))
    ric = tl.load(RankIC + idx, live, float("nan"))
    ic_valid = tl.abs(ic) < float("inf")
    ric_valid = tl.abs(ric) < float("inf")
    # Tensor.add_ with a scalar alpha uses the fused CUDA multiply-add.
    net = tl.fma(turnover, -Fee, gross)
    tl.store(Net + idx, net, live)
    tl.store(ICCount + row, tl.sum(ic_valid.to(tl.int64), 0))
    tl.store(RankICCount + row, tl.sum(ric_valid.to(tl.int64), 0))
    tl.store(Wins + 3 * row, tl.sum((live & (net > 0.0)).to(tl.int64), 0))
    tl.store(Wins + 3 * row + 1, tl.sum((ic_valid & (ic > 0.0)).to(tl.int64), 0))
    tl.store(Wins + 3 * row + 2, tl.sum((ric_valid & (ric > 0.0)).to(tl.int64), 0))


@triton.jit
def _portfolio_moments(Net, Turnover, Out, Days: tl.int64):
    _daily_moments(Net, Turnover, None, Out, Days, WIDTH=256)


@triton.jit
def _correlation_moments(Values, Count, Out, Days: tl.int64):
    _daily_moments(Values, None, Count, Out, Days, WIDTH=256)


@triton.jit
def _finite_or_zero(value):
    limit = 1.7976931348623157e308
    return tl.where(value == value, tl.minimum(tl.maximum(value, -limit), limit), 0.0)


@triton.jit
def _write_correlation(out, moments, count, wins):
    std = tl.load(moments)
    mean = tl.load(moments + 1)
    nan = float("nan")
    ir = libdevice.div_rn(mean, tl.where((count >= 2) & (std != 0.0), std, nan))
    win_rate = libdevice.div_rn(wins.to(tl.float64), tl.maximum(count, 1).to(tl.float64))
    tl.store(out, tl.where(count > 0, mean, nan))
    tl.store(out + 1, tl.where(count >= 2, std, nan))
    tl.store(out + 2, ir)
    tl.store(out + 3, tl.where(count > 0, win_rate, nan))


@triton.jit
def _pack(Net, Moments, ICMoments, RankMoments, ICCount, RankCount, Wins, Out,
          Days: tl.int64, AnnualFactor: tl.float64, AnnualScale: tl.float64, DayInverse: tl.float64):
    row = tl.program_id(0).to(tl.int64)
    equity = tl.full((), 1.0, tl.float64)
    peak = tl.full((), 1.0, tl.float64)
    drawdown = tl.full((), 0.0, tl.float64)
    # The reference scan updates equity in time order per portfolio.
    for day in range(Days):
        value = tl.load(Net + row * Days + day)
        growth = tl.maximum(value + 1.0, 0.0)
        equity *= growth
        reported = _finite_or_zero(equity)
        peak = tl.maximum(peak, reported)
        drawdown = tl.maximum(drawdown, 1.0 - libdevice.div_rn(reported, peak))

    final = _finite_or_zero(equity)
    annual = tl.where(final > 0.0, libdevice.expm1(libdevice.log(final) * AnnualFactor), -1.0)
    std = tl.load(Moments + 3 * row)
    mean = tl.load(Moments + 3 * row + 1)
    turnover = tl.load(Moments + 3 * row + 2)
    sharpe = tl.where(std > 0.0, libdevice.div_rn(mean, std) * AnnualScale, 0.0)
    calmar = tl.where(drawdown > 0.0, libdevice.div_rn(annual, drawdown), 0.0)
    out = Out + 16 * row
    tl.store(out, final - 1.0)
    tl.store(out + 1, _finite_or_zero(annual))
    tl.store(out + 2, _finite_or_zero(std * AnnualScale))
    tl.store(out + 3, _finite_or_zero(sharpe))
    tl.store(out + 4, _finite_or_zero(drawdown))
    tl.store(out + 5, _finite_or_zero(calmar))
    tl.store(out + 6, turnover)
    tl.store(out + 7, tl.load(Wins + 3 * row).to(tl.float64) * DayInverse)
    _write_correlation(out + 8, ICMoments + 3 * row,
                       tl.load(ICCount + row), tl.load(Wins + 3 * row + 1))
    _write_correlation(out + 12, RankMoments + 3 * row,
                       tl.load(RankCount + row), tl.load(Wins + 3 * row + 2))


def append_summary(program, outputs, days, portfolio):
    """Replace the transport outputs; all four daily paths stay on the worker."""
    net = program.array(days, np.float64)
    ic_count, rank_count = (program.array(1, np.int64) for _ in range(2))
    wins = program.array(3, np.int64)
    moments, ic_moments, rank_moments = (program.array(3, np.float64) for _ in range(3))
    metrics = program.array(16, np.float64)
    first = len(program._launches)
    grid = (_batch, 1)
    program.add(_inputs, grid, outputs["gross"], outputs["turnover"], outputs["ic"], outputs["rank_ic"],
                net, ic_count, rank_count, wins, days, float(portfolio.fee_rate),
                BLOCK=triton.next_power_of_2(days))
    program.add(_portfolio_moments, grid, net, outputs["turnover"], moments, days)
    program.add(_correlation_moments, grid, outputs["ic"], ic_count, ic_moments, days)
    program.add(_correlation_moments, grid, outputs["rank_ic"], rank_count, rank_moments, days)
    program.add(_pack, grid, net, moments, ic_moments, rank_moments, ic_count, rank_count, wins, metrics,
                days, portfolio.annual_periods / days, math.sqrt(portfolio.annual_periods), 1.0 / days, warps=1)
    if program.score_count:
        program.score_count += len(program._launches) - first
    return {"c_metrics": metrics}
