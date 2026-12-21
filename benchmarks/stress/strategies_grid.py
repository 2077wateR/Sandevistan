"""Deterministic strategy definitions and production Cartesian grids."""

from dataclasses import dataclass
from math import prod
from typing import Callable

import numpy as np
import torch

import sandevistan as sdv
from benchmarks.bench_2x_a100_40g import reversal


def _axis(start, stop, count):
    return tuple(np.linspace(start, stop, count))


def _period(start, count):
    return tuple(range(start, start + count))


def macd(data):
    return sdv.macd(data.close, sdv.param("fast"), sdv.param("slow"), sdv.param("signal"))[2]


def rsi_ema(data):
    close = data.close
    rsi = sdv.rsi(close, sdv.param("rsi"))
    trend = close / sdv.ema(close, sdv.param("smooth")) - 1
    return sdv.where(rsi < sdv.param("limit"), trend, (rsi - 50) / 100) * sdv.param("gain")


def atr_momentum(data):
    close = data.close
    atr = sdv.atr(data.high, data.low, close, sdv.param("period"))
    momentum = close / sdv.delay(close, 3) - 1
    return sdv.param("gain") * momentum / (atr / close + sdv.param("floor"))


def dual_average_stop(data):
    close = sdv.ffill(data.close)
    fast = sdv.ema(close, sdv.param("fast"))
    slow = sdv.ema(close, sdv.param("slow"))
    underwater = sdv.drawdown(close)
    return sdv.where(underwater < -sdv.param("stop"), close / sdv.cummax(close) - 1, fast / slow - 1)


def bollinger(data):
    upper, middle, lower = sdv.bbands(data.close, 20, sdv.param("upper"), sdv.param("lower"))
    position = (middle - data.close) / (upper - lower + 1e-5)
    return position + sdv.param("tilt") * (data.close / middle - 1)


def volume_divergence(data):
    price = sdv.log(data.close)
    volume = sdv.log(sdv.maximum(data.volume, 1.0))
    correlation = sdv.rolling_corr(price, volume, 20)
    covariance = sdv.rolling_cov(price, volume, 12)
    trend = price - sdv.delay(price, 5)
    return (sdv.param("corr") * correlation + sdv.param("cov") * covariance +
            sdv.param("trend") * trend + sdv.param("body") * (data.close / data.open - 1.0))


def donchian(data):
    high = sdv.rolling_max(data.high, 20)
    low = sdv.rolling_min(data.low, 20)
    high_pos = sdv.ts_argmax(data.high, 20) / 19
    low_pos = sdv.ts_argmin(data.low, 20) / 19
    position = (data.close - low) / (high - low + 1e-4)
    return (sdv.param("channel") * position + sdv.param("high_age") * high_pos +
            sdv.param("low_age") * low_pos + sdv.param("trend") * (data.close / sdv.delay(data.close, 5) - 1))


def decay_rank(data):
    change = data.close / sdv.delay(data.close, 2) - 1
    rank = sdv.ts_rank(change, 20) / 20 - 0.5
    decay = sdv.decay_linear(change, 10)
    mixed = rank * sdv.param("rank") + decay * sdv.param("decay")
    return sdv.signedpower(mixed, sdv.param("power")) + sdv.param("body") * (data.close / data.open - 1)


def winsorized(data):
    momentum = data.close / sdv.delay(data.close, 5) - 1
    alpha = momentum + sdv.param("body") * (data.close / data.open - 1)
    cleaned = sdv.cs_winsorize(alpha, method="mad", n=3.0)
    return sdv.cs_scale(sdv.cs_zscore(cleaned), sdv.param("scale")) + sdv.param("volume") * data.volume / 1e6


def groups(data):
    labels = (torch.arange(data.close.shape[1], device=data.close.device) % 31).expand(data.close.shape)
    momentum = data.close / sdv.delay(data.close, 5) - 1
    group_residual = sdv.cs_demean(momentum + sdv.param("body") * (data.close / data.open - 1), labels)
    return sdv.cs_rank(group_residual, ties="average") + sdv.param("volume") * data.volume / 1e6


def neutralize(data):
    close = data.close
    rows, cols = close.shape
    ids = torch.arange(cols, dtype=torch.float32, device=close.device)
    exposures = torch.stack((ids / max(cols, 1), torch.sin(ids / 17), torch.cos(ids / 23),
                             (ids % 7) / 7, (ids % 31) / 31), dim=1)
    exposures = exposures.unsqueeze(0).expand(rows, -1, -1)
    raw = (close / sdv.delay(close, 5) - 1) + sdv.param("volume") * data.volume / 1e6
    raw = raw + sdv.param("gap") * (close / data.open - 1)
    return sdv.cs_rank(sdv.cs_neutralize(raw, exposures, add_intercept=True), ties="average")


def multitimeframe(data):
    close = data.close
    five = sdv.build_timeframe_index(data.dates, "5m", device=close.device)
    fifteen = sdv.build_timeframe_index(data.dates, "15m", device=close.device)
    panels = sdv.resample_ohlcv(five, close=close, high=data.high, low=data.low)
    base_close = sdv.align_to_base(panels["close"], five)
    signal = sdv.ema(close, sdv.param("fast"), timeframe=five) / base_close - 1
    trend = sdv.ema(close, sdv.param("slow"), timeframe=fifteen) / base_close - 1
    return signal + sdv.param("trend") * trend


def locked_top_k(data):
    close = data.close
    mean = sdv.ema(close, sdv.param("period"))
    signal = (close / mean - 1) + sdv.param("gap") * (close / data.open - 1)
    return signal + sdv.param("volume") * data.volume / 1e6


def wide_grid(data):
    # A fully coupled pointwise factor exercises the online IC route at 100k.
    price = sdv.param("price") * data.close + sdv.param("open") * data.open
    range_value = sdv.param("range") * (data.high - data.low)
    volume = sdv.param("volume") * data.volume / 1e6
    return price / (data.open + volume + 1.0) + range_value


@dataclass(frozen=True)
class Strategy:
    key: str
    label: str
    builder: Callable
    axes: dict
    metrics: tuple = ("ic",)
    tier: str = "daily"
    online: bool = False
    micro_batch_size: int | None = None

    @property
    def size(self):
        return prod(map(len, self.axes.values()))

    def portfolio(self, width):
        if "long_short" in self.metrics:
            return sdv.PortfolioConfig(mode="long_short", rebalance_every=20)
        if "top_k" in self.metrics:
            return sdv.PortfolioConfig(mode="top_k", top_k=min(50, width), rebalance_every=20, fee_rate=0.0015)
        return None


MACD_AXES = {"fast": _period(3, 32), "slow": _period(40, 16), "signal": _period(3, 16)}
CORR_AXES = {"corr": _axis(0.1, 1.1, 8), "cov": _axis(0.1, 1, 8), "trend": _axis(-0.5, 1, 8),
             "body": _axis(0.0, 1, 8)}


def _reversal_axes(sizes):
    return dict(zip(("min_volume", "tilt", "exclude"),
                    (_axis(40000, 340000, sizes[0]), _axis(-0.035, 0.035, sizes[1]), _axis(0.06, 0.23, sizes[2])),
                    strict=True))


STRATEGIES = (
    Strategy("S01", "MACD trend", macd, MACD_AXES, ("ic", "rank_ic")),
    Strategy("S02", "RSI and EMA", rsi_ema,
             {"rsi": _period(5, 16), "smooth": _period(10, 16), "limit": _axis(25, 65, 8), "gain": _axis(0.5, 1.5, 4)},
             ("ic", "long_short")),
    Strategy("S03", "ATR momentum", atr_momentum,
             {"period": _period(4, 32), "gain": _axis(0.5, 1.5, 16), "floor": _axis(0.002, 0.02, 16)}, ("ic", "top_k")),
    Strategy("S04", "Dual average and drawdown stop", dual_average_stop,
             {"fast": _period(3, 32), "slow": _period(40, 32), "stop": _axis(0.01, 0.14, 8)}, online=True),
    Strategy("S05", "Bollinger reversion", bollinger,
             {"upper": _axis(1, 3, 16), "lower": _axis(1, 3, 16), "tilt": _axis(-2, 2, 16)}, ("ic", "long_short")),
    Strategy("S06", "Price-volume divergence", volume_divergence, CORR_AXES, ("ic", "rank_ic")),
    Strategy("S07", "Donchian channel", donchian,
             {name: _axis(-1, 1, 8) for name in ("channel", "high_age", "low_age", "trend")}, ("ic", "top_k")),
    Strategy("S08", "Decay and time rank", decay_rank,
             {"rank": _axis(0.4, 1.4, 8), "decay": _axis(0.4, 1.4, 8), "power": _axis(0.7, 1.6, 8), "body": _axis(-1, 1, 8)}),
    Strategy("S09", "Two cross-sectional ranks", reversal, _reversal_axes((32, 32, 16)), ("ic", "rank_ic")),
    Strategy("S10", "Winsorize, z-score and scale", winsorized,
             {"body": _axis(-1, 1, 16), "scale": _axis(1, 2, 16), "volume": _axis(-0.001, 0.001, 16)}, ("ic", "long_short")),
    Strategy("S11", "Group demeaning", groups, {"body": _axis(-1, 1, 64), "volume": _axis(-0.1, 0.1, 32)}, ("ic", "top_k")),
    Strategy("S12", "Five-exposure neutralization", neutralize,
             {"volume": _axis(-0.02, 0.02, 32), "gap": _axis(-1, 1, 32)}),
    Strategy("S13", "Multi-timeframe consensus", multitimeframe,
             {"fast": _period(4, 16), "slow": _period(8, 16), "trend": _axis(-1, 1, 8)}, tier="mtf"),
    Strategy("S14", "Locked top-k", locked_top_k,
             {"period": _period(4, 16), "gap": _axis(-1, 1, 16), "volume": _axis(-0.02, 0.02, 16)}, ("top_k",)),
    # Leave headroom for CUDA allocator reservations and context overhead.
    Strategy("S15a", "5m MACD", macd, {"fast": _period(4, 8), "slow": _period(20, 8), "signal": _period(3, 8)},
             tier="5m", micro_batch_size=14),
    Strategy("S15b", "5m reversal", reversal, _reversal_axes((8, 8, 8)), tier="5m"),
    Strategy("S15c", "5m rolling correlation", volume_divergence,
             {**CORR_AXES, "body": (0.5,)}, tier="5m"),
    Strategy("S16", "100,000-combination online IC", wide_grid,
             {"price": _axis(0.3, 1.3, 10), "open": _axis(-0.25, 0.25, 10), "range": _axis(-0.02, 0.02, 20),
              "volume": _axis(0.0, 3.0, 50)}, online=True),
)
