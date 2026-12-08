"""Lazy implementations of Kakushadze's 101 Formulaic Alphas (arXiv:1601.00991).

Pass a mapping of daily panels to any factor in `ALPHA101`. Price, volume,
returns and cap are floating-point panels and classifications are integer
panels. Only the fields used by a factor are required.

Fractional periods and lags are floored. Average-tie percentile ranks are used
across assets and across time. Arg extrema count from one, starting at the
oldest bar, and use the earliest occurrence on ties. The paper leaves the
variance divisor unspecified, so standard deviation and covariance use the
engine's sample convention. Dollar volume is shares traded times daily VWAP.

For min and max the paper uses both a scalar window length (Alpha029) and a
second series (e.g. Alpha071). The latter means an elementwise comparison.
An undefined comparison remains missing, and a conditional with a known
predicate only requires its selected branch to be defined.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping

from torch import Tensor, finfo, float32

import sandevistan as sdv

Panel = Mapping[str, Tensor | sdv.Expr]


def _field(panel: Panel, key: str) -> sdv.Expr:
    return sdv.shift(panel[key], 0)


def _adv(panel: Panel, period: int) -> sdv.Expr:
    return sdv.rolling_mean(_field(panel, "volume") * _field(panel, "vwap"), period)


def _rank(x) -> sdv.Expr:
    return sdv.cs_rank(x, ties="average")


def _ts_rank(x, period) -> sdv.Expr:
    return sdv.ts_rank(x, math.floor(period))


def _argmax(x, period) -> sdv.Expr:
    return sdv.ts_argmax(x, math.floor(period)) + 1


def _argmin(x, period) -> sdv.Expr:
    return sdv.ts_argmin(x, math.floor(period)) + 1


def _delta(x, period) -> sdv.Expr:
    return sdv.diff(x, math.floor(period))


def _sum(x, period) -> sdv.Expr:
    return sdv.rolling_sum(x, math.floor(period))


def _corr(x, y, period) -> sdv.Expr:
    return sdv.rolling_corr(x, y, math.floor(period))


def _decay(x, period) -> sdv.Expr:
    return sdv.decay_linear(x, math.floor(period))


def _ts_min(x, period) -> sdv.Expr:
    return sdv.rolling_min(x, math.floor(period))


def _ts_max(x, period) -> sdv.Expr:
    return sdv.rolling_max(x, math.floor(period))


def _blend(x, y, weight) -> sdv.Expr:
    return x * weight + y * (1 - weight)


def _midprice(panel: Panel) -> sdv.Expr:
    return (_field(panel, "high") + _field(panel, "low")) / 2


def _known(x) -> sdv.Expr:
    return sdv.lt(sdv.abs(x), math.inf)


def _ratio(x, y) -> sdv.Expr:
    quotient = sdv.shift(x, 0) / y
    return sdv.where(_known(y) & _known(quotient), quotient, math.nan)


def _choose(a, b, yes, no, *, compare=sdv.lt) -> sdv.Expr:
    return sdv.where(_known(a) & _known(b), sdv.where(compare(a, b), yes, no), math.nan)


def _less(a, b) -> sdv.Expr:
    return sdv.where(_known(a) & _known(b), sdv.lt(a, b), math.nan)


def _trend_delta(close, window) -> sdv.Expr:
    change = _delta(close, 1)
    return _choose(0, _ts_min(change, window), change,
                   _choose(_ts_max(change, window), 0, change, -change))


def _acceleration(close) -> sdv.Expr:
    prev = sdv.shift(close, 10)
    return (sdv.shift(close, 20) - prev) / 10 - (prev - close) / 10


def alpha001(panel: Panel) -> sdv.Expr:
    returns = _field(panel, "returns")
    base = _choose(returns, 0, sdv.rolling_std(returns, 20), _field(panel, "close"))
    return _rank(_argmax(sdv.signedpower(base, 2), 5)) - 0.5


def alpha002(panel: Panel) -> sdv.Expr:
    opening, close = _field(panel, "open"), _field(panel, "close")
    volume_change = _rank(_delta(sdv.log(panel["volume"]), 2))
    return -_corr(volume_change, _rank(_ratio(close - opening, opening)), 6)


def alpha003(panel: Panel) -> sdv.Expr:
    return -_corr(_rank(panel["open"]), _rank(panel["volume"]), 10)


def alpha004(panel: Panel) -> sdv.Expr:
    return -_ts_rank(_rank(panel["low"]), 9)


def alpha005(panel: Panel) -> sdv.Expr:
    vwap = _field(panel, "vwap")
    opening_gap = _field(panel, "open") - sdv.rolling_mean(vwap, 10)
    return -_rank(opening_gap) * sdv.abs(_rank(_field(panel, "close") - vwap))


def alpha006(panel: Panel) -> sdv.Expr:
    return -_corr(panel["open"], panel["volume"], 10)


def alpha007(panel: Panel) -> sdv.Expr:
    change = _delta(panel["close"], 7)
    reversal = -_ts_rank(sdv.abs(change), 60) * sdv.sign(change)
    return _choose(_adv(panel, 20), panel["volume"], reversal, -1)


def alpha008(panel: Panel) -> sdv.Expr:
    return -_rank(_delta(_sum(panel["open"], 5) * _sum(panel["returns"], 5), 10))


def alpha009(panel: Panel) -> sdv.Expr:
    return _trend_delta(panel["close"], 5)


def alpha010(panel: Panel) -> sdv.Expr:
    return _rank(_trend_delta(panel["close"], 4))


def alpha011(panel: Panel) -> sdv.Expr:
    spread = _field(panel, "vwap") - _field(panel, "close")
    return (_rank(_ts_max(spread, 3)) + _rank(_ts_min(spread, 3))) * _rank(_delta(panel["volume"], 3))


def alpha012(panel: Panel) -> sdv.Expr:
    return -sdv.sign(_delta(panel["volume"], 1)) * _delta(panel["close"], 1)


def alpha013(panel: Panel) -> sdv.Expr:
    return -_rank(sdv.rolling_cov(_rank(panel["close"]), _rank(panel["volume"]), 5))


def alpha014(panel: Panel) -> sdv.Expr:
    return -_rank(_delta(panel["returns"], 3)) * _corr(panel["open"], panel["volume"], 10)


def alpha015(panel: Panel) -> sdv.Expr:
    return -_sum(_rank(_corr(_rank(panel["high"]), _rank(panel["volume"]), 3)), 3)


def alpha016(panel: Panel) -> sdv.Expr:
    return -_rank(sdv.rolling_cov(_rank(panel["high"]), _rank(panel["volume"]), 5))


def alpha017(panel: Panel) -> sdv.Expr:
    close = panel["close"]
    volume_ratio = _ratio(panel["volume"], _adv(panel, 20))
    return -_rank(_ts_rank(close, 10)) * _rank(_delta(_delta(close, 1), 1)) * _rank(_ts_rank(volume_ratio, 5))


def alpha018(panel: Panel) -> sdv.Expr:
    close, opening = _field(panel, "close"), _field(panel, "open")
    move = close - opening
    return -_rank(sdv.rolling_std(sdv.abs(move), 5) + move + _corr(close, opening, 10))


def alpha019(panel: Panel) -> sdv.Expr:
    change = _delta(panel["close"], 7)
    return -sdv.sign(change + change) * (1 + _rank(1 + _sum(panel["returns"], 250)))


def alpha020(panel: Panel) -> sdv.Expr:
    opening = _field(panel, "open")
    return (-_rank(opening - sdv.shift(panel["high"], 1))
            * _rank(opening - sdv.shift(panel["close"], 1))
            * _rank(opening - sdv.shift(panel["low"], 1)))


def alpha021(panel: Panel) -> sdv.Expr:
    close = panel["close"]
    mean_8, mean_2 = sdv.rolling_mean(close, 8), sdv.rolling_mean(close, 2)
    deviation = sdv.rolling_std(close, 8)
    volume_ratio = _ratio(panel["volume"], _adv(panel, 20))
    volume_signal = _choose(1, volume_ratio, 1, -1, compare=sdv.le)
    return _choose(mean_8 + deviation, mean_2, -1,
                   _choose(mean_2, mean_8 - deviation, 1, volume_signal))


def alpha022(panel: Panel) -> sdv.Expr:
    corr_change = _delta(_corr(panel["high"], panel["volume"], 5), 5)
    return -corr_change * _rank(sdv.rolling_std(panel["close"], 20))


def alpha023(panel: Panel) -> sdv.Expr:
    high = panel["high"]
    return _choose(sdv.rolling_mean(high, 20), high, -_delta(high, 2), 0)


def alpha024(panel: Panel) -> sdv.Expr:
    close = _field(panel, "close")
    long_change = _ratio(_delta(sdv.rolling_mean(close, 100), 100), sdv.shift(close, 100))
    return _choose(long_change, 0.05, _ts_min(close, 100) - close, -_delta(close, 3), compare=sdv.le)


def alpha025(panel: Panel) -> sdv.Expr:
    high, close = _field(panel, "high"), _field(panel, "close")
    return _rank(-_field(panel, "returns") * _adv(panel, 20) * _field(panel, "vwap") * (high - close))


def alpha026(panel: Panel) -> sdv.Expr:
    corr = _corr(_ts_rank(panel["volume"], 5), _ts_rank(panel["high"], 5), 5)
    return -_ts_max(corr, 3)


def alpha027(panel: Panel) -> sdv.Expr:
    corr = _corr(_rank(panel["volume"]), _rank(panel["vwap"]), 6)
    return _choose(0.5, _rank(sdv.rolling_mean(corr, 2)), -1, 1)


def alpha028(panel: Panel) -> sdv.Expr:
    return sdv.cs_scale(_corr(_adv(panel, 20), panel["low"], 5) + _midprice(panel) - _field(panel, "close"))


def alpha029(panel: Panel) -> sdv.Expr:
    close_ranks = _rank(_rank(-_rank(_delta(_field(panel, "close") - 1, 5))))
    log_ranks = _rank(_rank(sdv.cs_scale(sdv.log(_sum(_ts_min(close_ranks, 2), 1)))))
    product_minimum = _ts_min(sdv.rolling_prod(log_ranks, 1), 5)
    return product_minimum + _ts_rank(sdv.shift(-_field(panel, "returns"), 6), 5)


def alpha030(panel: Panel) -> sdv.Expr:
    close, volume = _field(panel, "close"), panel["volume"]
    prev, prev_2 = sdv.shift(close, 1), sdv.shift(close, 2)
    direction = sdv.sign(close - prev) + sdv.sign(prev - prev_2) + sdv.sign(prev_2 - sdv.shift(close, 3))
    return _ratio((1 - _rank(direction)) * _sum(volume, 5), _sum(volume, 20))


def alpha031(panel: Panel) -> sdv.Expr:
    close = panel["close"]
    trend = _rank(_rank(_rank(_decay(-_rank(_rank(_delta(close, 10))), 10))))
    reversal = _rank(-_delta(close, 3))
    return trend + reversal + sdv.sign(sdv.cs_scale(_corr(_adv(panel, 20), panel["low"], 12)))


def alpha032(panel: Panel) -> sdv.Expr:
    close = _field(panel, "close")
    trend = sdv.cs_scale(sdv.rolling_mean(close, 7) - close)
    corr = sdv.cs_scale(_corr(panel["vwap"], sdv.shift(close, 5), 230))
    return trend + 20 * corr


def alpha033(panel: Panel) -> sdv.Expr:
    return _rank(_ratio(panel["open"], panel["close"]) - 1)


def alpha034(panel: Panel) -> sdv.Expr:
    returns = panel["returns"]
    volatility = _ratio(sdv.rolling_std(returns, 2), sdv.rolling_std(returns, 5))
    return _rank((1 - _rank(volatility)) + (1 - _rank(_delta(panel["close"], 1))))


def alpha035(panel: Panel) -> sdv.Expr:
    price = _field(panel, "close") + _field(panel, "high") - _field(panel, "low")
    return _ts_rank(panel["volume"], 32) * (1 - _ts_rank(price, 16)) * (1 - _ts_rank(panel["returns"], 32))


def alpha036(panel: Panel) -> sdv.Expr:
    opening, close = _field(panel, "open"), _field(panel, "close")
    move = close - opening
    lagged_volume = sdv.shift(panel["volume"], 1)
    lagged_returns = sdv.shift(-_field(panel, "returns"), 6)
    return (2.21 * _rank(_corr(move, lagged_volume, 15))
            + 0.7 * _rank(-move)
            + 0.73 * _rank(_ts_rank(lagged_returns, 5))
            + _rank(sdv.abs(_corr(panel["vwap"], _adv(panel, 20), 6)))
            + 0.6 * _rank((sdv.rolling_mean(close, 200) - opening) * move))


def alpha037(panel: Panel) -> sdv.Expr:
    close = _field(panel, "close")
    spread = _field(panel, "open") - close
    return _rank(_corr(sdv.shift(spread, 1), close, 200)) + _rank(spread)


def alpha038(panel: Panel) -> sdv.Expr:
    return -_rank(_ts_rank(panel["close"], 10)) * _rank(_ratio(panel["close"], panel["open"]))


def alpha039(panel: Panel) -> sdv.Expr:
    volume_ratio = _ratio(panel["volume"], _adv(panel, 20))
    trend = _delta(panel["close"], 7) * (1 - _rank(_decay(volume_ratio, 9)))
    return -_rank(trend) * (1 + _rank(_sum(panel["returns"], 250)))


def alpha040(panel: Panel) -> sdv.Expr:
    high = panel["high"]
    return -_rank(sdv.rolling_std(high, 10)) * _corr(high, panel["volume"], 10)


def alpha041(panel: Panel) -> sdv.Expr:
    return sdv.power(_field(panel, "high") * _field(panel, "low"), 0.5) - _field(panel, "vwap")


def alpha042(panel: Panel) -> sdv.Expr:
    vwap, close = _field(panel, "vwap"), _field(panel, "close")
    return _ratio(_rank(vwap - close), _rank(vwap + close))


def alpha043(panel: Panel) -> sdv.Expr:
    volume_ratio = _ratio(panel["volume"], _adv(panel, 20))
    return _ts_rank(volume_ratio, 20) * _ts_rank(-_delta(panel["close"], 7), 8)


def alpha044(panel: Panel) -> sdv.Expr:
    return -_corr(panel["high"], _rank(panel["volume"]), 5)


def alpha045(panel: Panel) -> sdv.Expr:
    close = panel["close"]
    lagged_mean = sdv.rolling_mean(sdv.shift(close, 5), 20)
    sum_corr = _corr(_sum(close, 5), _sum(close, 20), 2)
    return -_rank(lagged_mean) * _corr(close, panel["volume"], 2) * _rank(sum_corr)


def alpha046(panel: Panel) -> sdv.Expr:
    close = panel["close"]
    acceleration = _acceleration(close)
    return _choose(0.25, acceleration, -1, _choose(acceleration, 0, 1, -_delta(close, 1)))


def alpha047(panel: Panel) -> sdv.Expr:
    high, close, volume = (_field(panel, key) for key in ("high", "close", "volume"))
    relative_volume = _ratio(_rank(_ratio(1, close)) * volume, _adv(panel, 20))
    high_rank = _ratio(high * _rank(high - close), sdv.rolling_mean(high, 5))
    return relative_volume * high_rank - _rank(_delta(panel["vwap"], 5))


def alpha048(panel: Panel) -> sdv.Expr:
    close = _field(panel, "close")
    lagged_close = sdv.shift(close, 1)
    change = _delta(close, 1)
    autocorr = _corr(change, _delta(lagged_close, 1), 250)
    numerator = sdv.cs_demean(_ratio(autocorr * change, close), group_id=panel["subindustry"])
    denominator = _sum(sdv.power(_ratio(change, lagged_close), 2), 250)
    return _ratio(numerator, denominator)


def alpha049(panel: Panel) -> sdv.Expr:
    close = panel["close"]
    return _choose(_acceleration(close), -0.1, 1, -_delta(close, 1))


def alpha050(panel: Panel) -> sdv.Expr:
    corr = _corr(_rank(panel["volume"]), _rank(panel["vwap"]), 5)
    return -_ts_max(_rank(corr), 5)


def alpha051(panel: Panel) -> sdv.Expr:
    close = panel["close"]
    return _choose(_acceleration(close), -0.05, 1, -_delta(close, 1))


def alpha052(panel: Panel) -> sdv.Expr:
    trailing_low = _ts_min(panel["low"], 5)
    returns = panel["returns"]
    long_returns = _rank((_sum(returns, 240) - _sum(returns, 20)) / 220)
    return -_delta(trailing_low, 5) * long_returns * _ts_rank(panel["volume"], 5)


def alpha053(panel: Panel) -> sdv.Expr:
    close, low, high = (_field(panel, key) for key in ("close", "low", "high"))
    pressure = _ratio((close - low) - (high - close), close - low)
    return -_delta(pressure, 9)


def alpha054(panel: Panel) -> sdv.Expr:
    low, close, high, opening = (_field(panel, key) for key in ("low", "close", "high", "open"))
    return _ratio(-(low - close) * sdv.power(opening, 5), (low - high) * sdv.power(close, 5))


def alpha055(panel: Panel) -> sdv.Expr:
    minimum = _ts_min(panel["low"], 12)
    position = _ratio(_field(panel, "close") - minimum, _ts_max(panel["high"], 12) - minimum)
    return -_corr(_rank(position), _rank(panel["volume"]), 6)


def alpha056(panel: Panel) -> sdv.Expr:
    returns = _field(panel, "returns")
    trend = _ratio(_sum(returns, 10), _sum(_sum(returns, 2), 3))
    return -_rank(trend) * _rank(returns * _field(panel, "cap"))


def alpha057(panel: Panel) -> sdv.Expr:
    close = _field(panel, "close")
    return -_ratio(close - _field(panel, "vwap"), _decay(_rank(_argmax(close, 30)), 2))


def alpha058(panel: Panel) -> sdv.Expr:
    vwap = sdv.cs_demean(panel["vwap"], group_id=panel["sector"])
    return -_ts_rank(_decay(_corr(vwap, panel["volume"], 3.92795), 7.89291), 5.50322)


def alpha059(panel: Panel) -> sdv.Expr:
    # The weighted pair in the paper has VWAP on both sides.
    vwap = sdv.cs_demean(panel["vwap"], group_id=panel["industry"])
    return -_ts_rank(_decay(_corr(vwap, panel["volume"], 4.25197), 16.2289), 8.19648)


def alpha060(panel: Panel) -> sdv.Expr:
    close, low, high = (_field(panel, key) for key in ("close", "low", "high"))
    pressure = _ratio((close - low) - (high - close), high - low)
    volume_rank = sdv.cs_scale(_rank(pressure * _field(panel, "volume")))
    return sdv.cs_scale(_rank(_argmax(close, 10))) - 2 * volume_rank


def alpha061(panel: Panel) -> sdv.Expr:
    vwap = _field(panel, "vwap")
    return _less(_rank(vwap - _ts_min(vwap, 16.1219)), _rank(_corr(vwap, _adv(panel, 180), 17.9282)))


def alpha062(panel: Panel) -> sdv.Expr:
    corr = _rank(_corr(panel["vwap"], _sum(_adv(panel, 20), 22.4101), 9.91009))
    opening, high = _rank(panel["open"]), _rank(panel["high"])
    price_signal = _rank(_less(opening + opening, _rank(_midprice(panel)) + high))
    return -_less(corr, price_signal)


def alpha063(panel: Panel) -> sdv.Expr:
    close = sdv.cs_demean(panel["close"], group_id=panel["industry"])
    vwap, opening = _field(panel, "vwap"), _field(panel, "open")
    first = _rank(_decay(_delta(close, 2.25164), 8.22237))
    corr = _corr(_blend(vwap, opening, 0.318108), _sum(_adv(panel, 180), 37.2467), 13.557)
    return _rank(_decay(corr, 12.2883)) - first


def alpha064(panel: Panel) -> sdv.Expr:
    opening, low, vwap = (_field(panel, key) for key in ("open", "low", "vwap"))
    price_sum = _sum(_blend(opening, low, 0.178404), 12.7054)
    corr = _corr(price_sum, _sum(_adv(panel, 120), 12.7054), 16.6208)
    change = _delta(_blend(_midprice(panel), vwap, 0.178404), 3.69741)
    return -_less(_rank(corr), _rank(change))


def alpha065(panel: Panel) -> sdv.Expr:
    opening, vwap = _field(panel, "open"), _field(panel, "vwap")
    corr = _corr(_blend(opening, vwap, 0.00817205), _sum(_adv(panel, 60), 8.6911), 6.40374)
    return -_less(_rank(corr), _rank(opening - _ts_min(opening, 13.635)))


def alpha066(panel: Panel) -> sdv.Expr:
    vwap, low, opening = (_field(panel, key) for key in ("vwap", "low", "open"))
    # The weighted pair in the paper has low on both sides.
    price_ratio = _ratio(low - vwap, opening - _midprice(panel))
    return -(_rank(_decay(_delta(vwap, 3.51013), 7.23052)) + _ts_rank(_decay(price_ratio, 11.4157), 6.72611))


def alpha067(panel: Panel) -> sdv.Expr:
    high = _field(panel, "high")
    vwap = sdv.cs_demean(panel["vwap"], group_id=panel["sector"])
    adv = sdv.cs_demean(_adv(panel, 20), group_id=panel["subindustry"])
    return -sdv.power(_rank(high - _ts_min(high, 2.14593)), _rank(_corr(vwap, adv, 6.02936)))


def alpha068(panel: Panel) -> sdv.Expr:
    high_rank, adv_rank = _rank(panel["high"]), _rank(_adv(panel, 15))
    close, low = _field(panel, "close"), _field(panel, "low")
    change = _delta(_blend(close, low, 0.518371), 1.06157)
    return -_less(_ts_rank(_corr(high_rank, adv_rank, 8.91644), 13.9333), _rank(change))


def alpha069(panel: Panel) -> sdv.Expr:
    vwap, close = _field(panel, "vwap"), _field(panel, "close")
    neutral_vwap = sdv.cs_demean(vwap, group_id=panel["industry"])
    base = _rank(_ts_max(_delta(neutral_vwap, 2.72412), 4.79344))
    corr = _corr(_blend(close, vwap, 0.490655), _adv(panel, 20), 4.92416)
    return -sdv.power(base, _ts_rank(corr, 9.0615))


def alpha070(panel: Panel) -> sdv.Expr:
    close = sdv.cs_demean(panel["close"], group_id=panel["industry"])
    corr = _corr(close, _adv(panel, 50), 17.8256)
    return -sdv.power(_rank(_delta(panel["vwap"], 1.29456)), _ts_rank(corr, 17.9171))


def alpha071(panel: Panel) -> sdv.Expr:
    close_rank = _ts_rank(panel["close"], 3.43976)
    adv_rank = _ts_rank(_adv(panel, 180), 12.0647)
    corr = _ts_rank(_decay(_corr(close_rank, adv_rank, 18.0175), 4.20501), 15.6948)
    vwap = _field(panel, "vwap")
    spread = (_field(panel, "low") + _field(panel, "open")) - (vwap + vwap)
    squared_rank = sdv.power(_rank(spread), 2)
    return sdv.maximum(corr, _ts_rank(_decay(squared_rank, 16.4662), 4.4388))


def alpha072(panel: Panel) -> sdv.Expr:
    mid_corr = _corr(_midprice(panel), _adv(panel, 40), 8.93345)
    rank_corr = _corr(_ts_rank(panel["vwap"], 3.72469), _ts_rank(panel["volume"], 18.5188), 6.86671)
    return _ratio(_rank(_decay(mid_corr, 10.1519)), _rank(_decay(rank_corr, 2.95011)))


def alpha073(panel: Panel) -> sdv.Expr:
    first = _rank(_decay(_delta(panel["vwap"], 4.72775), 2.91864))
    weighted_price = _blend(_field(panel, "open"), _field(panel, "low"), 0.147155)
    inverse_change = -_ratio(_delta(weighted_price, 2.03608), weighted_price)
    return -sdv.maximum(first, _ts_rank(_decay(inverse_change, 3.33829), 16.7411))


def alpha074(panel: Panel) -> sdv.Expr:
    high, vwap = _field(panel, "high"), _field(panel, "vwap")
    close_corr = _corr(panel["close"], _sum(_adv(panel, 30), 37.4843), 15.1365)
    rank_corr = _corr(_rank(_blend(high, vwap, 0.0261661)), _rank(panel["volume"]), 11.4791)
    return -_less(_rank(close_corr), _rank(rank_corr))


def alpha075(panel: Panel) -> sdv.Expr:
    vwap_corr = _corr(panel["vwap"], panel["volume"], 4.24304)
    rank_corr = _corr(_rank(panel["low"]), _rank(_adv(panel, 50)), 12.4413)
    return _less(_rank(vwap_corr), _rank(rank_corr))


def alpha076(panel: Panel) -> sdv.Expr:
    vwap_change = _rank(_decay(_delta(panel["vwap"], 1.24383), 11.8259))
    low = sdv.cs_demean(panel["low"], group_id=panel["sector"])
    corr_rank = _ts_rank(_corr(low, _adv(panel, 81), 8.14941), 19.569)
    return -sdv.maximum(vwap_change, _ts_rank(_decay(corr_rank, 17.1543), 19.383))


def alpha077(panel: Panel) -> sdv.Expr:
    midprice, high, vwap = _midprice(panel), _field(panel, "high"), _field(panel, "vwap")
    spread = (midprice + high) - (vwap + high)
    corr = _corr(midprice, _adv(panel, 40), 3.1614)
    return sdv.minimum(_rank(_decay(spread, 20.0451)), _rank(_decay(corr, 5.64125)))


def alpha078(panel: Panel) -> sdv.Expr:
    low, vwap = _field(panel, "low"), _field(panel, "vwap")
    total_price = _sum(_blend(low, vwap, 0.352233), 19.7428)
    total_adv = _sum(_adv(panel, 40), 19.7428)
    rank_corr = _corr(_rank(vwap), _rank(panel["volume"]), 5.77492)
    return sdv.power(_rank(_corr(total_price, total_adv, 6.83313)), _rank(rank_corr))


def alpha079(panel: Panel) -> sdv.Expr:
    close, opening = _field(panel, "close"), _field(panel, "open")
    weighted_price = sdv.cs_demean(_blend(close, opening, 0.60733), group_id=panel["sector"])
    vwap_rank = _ts_rank(panel["vwap"], 3.60973)
    adv_rank = _ts_rank(_adv(panel, 150), 9.18637)
    return _less(_rank(_delta(weighted_price, 1.23438)), _rank(_corr(vwap_rank, adv_rank, 14.6644)))


def alpha080(panel: Panel) -> sdv.Expr:
    opening, high = _field(panel, "open"), _field(panel, "high")
    price = sdv.cs_demean(_blend(opening, high, 0.868128), group_id=panel["industry"])
    change_rank = _rank(sdv.sign(_delta(price, 4.04545)))
    return -sdv.power(change_rank, _ts_rank(_corr(high, _adv(panel, 10), 5.11456), 5.53756))


def alpha081(panel: Panel) -> sdv.Expr:
    vwap = panel["vwap"]
    corr = _corr(vwap, _sum(_adv(panel, 10), 49.6054), 8.47743)
    powered_rank = _rank(sdv.power(_rank(corr), 4))
    volume_corr = _corr(_rank(vwap), _rank(panel["volume"]), 5.07914)
    return -_less(_rank(sdv.log(sdv.rolling_prod(powered_rank, math.floor(14.9655)))), _rank(volume_corr))


def alpha082(panel: Panel) -> sdv.Expr:
    opening = panel["open"]
    open_change = _rank(_decay(_delta(opening, 1.46063), 14.8717))
    volume = sdv.cs_demean(panel["volume"], group_id=panel["sector"])
    # The weighted pair in the paper has open on both sides.
    corr_rank = _ts_rank(_decay(_corr(volume, opening, 17.4842), 6.92131), 13.4283)
    return -sdv.minimum(open_change, corr_rank)


def alpha083(panel: Panel) -> sdv.Expr:
    high, low, close, vwap = (_field(panel, key) for key in ("high", "low", "close", "vwap"))
    range_ratio = _ratio(high - low, sdv.rolling_mean(close, 5))
    volume_rank = _rank(_rank(panel["volume"]))
    return _ratio(_rank(sdv.shift(range_ratio, 2)) * volume_rank, _ratio(range_ratio, vwap - close))


def alpha084(panel: Panel) -> sdv.Expr:
    vwap = _field(panel, "vwap")
    score = sdv.signedpower(_ts_rank(vwap - _ts_max(vwap, 15.3217), 20.7127),
                            _delta(panel["close"], 4.96796))
    # A large negative price change can exceed FP32 even when pow is finite.
    return sdv.where(sdv.le(sdv.abs(score), finfo(float32).max), score, math.nan)


def alpha085(panel: Panel) -> sdv.Expr:
    high, close = _field(panel, "high"), _field(panel, "close")
    price_corr = _corr(_blend(high, close, 0.876703), _adv(panel, 30), 9.61331)
    rank_corr = _corr(_ts_rank(_midprice(panel), 3.70596), _ts_rank(panel["volume"], 10.1595), 7.11408)
    return sdv.power(_rank(price_corr), _rank(rank_corr))


def alpha086(panel: Panel) -> sdv.Expr:
    opening, close, vwap = (_field(panel, key) for key in ("open", "close", "vwap"))
    corr = _corr(close, _sum(_adv(panel, 20), 14.7444), 6.00049)
    return -_less(_ts_rank(corr, 20.4195), _rank((opening + close) - (vwap + opening)))


def alpha087(panel: Panel) -> sdv.Expr:
    close, vwap = _field(panel, "close"), _field(panel, "vwap")
    weighted_change = _delta(_blend(close, vwap, 0.369701), 1.91233)
    adv = sdv.cs_demean(_adv(panel, 81), group_id=panel["industry"])
    corr = sdv.abs(_corr(adv, close, 13.4132))
    return -sdv.maximum(_rank(_decay(weighted_change, 2.65461)), _ts_rank(_decay(corr, 4.89768), 14.4535))


def alpha088(panel: Panel) -> sdv.Expr:
    opening, low, high, close = (_rank(panel[key]) for key in ("open", "low", "high", "close"))
    price_ranks = _rank(_decay((opening + low) - (high + close), 8.06882))
    corr = _corr(_ts_rank(panel["close"], 8.44728), _ts_rank(_adv(panel, 60), 20.6966), 8.01266)
    return sdv.minimum(price_ranks, _ts_rank(_decay(corr, 6.65053), 2.61957))


def alpha089(panel: Panel) -> sdv.Expr:
    # The weighted pair in the paper has low on both sides.
    corr = _corr(panel["low"], _adv(panel, 10), 6.94279)
    vwap = sdv.cs_demean(panel["vwap"], group_id=panel["industry"])
    return _ts_rank(_decay(corr, 5.51607), 3.79744) - _ts_rank(_decay(_delta(vwap, 3.48158), 10.1466), 15.3012)


def alpha090(panel: Panel) -> sdv.Expr:
    close = _field(panel, "close")
    adv = sdv.cs_demean(_adv(panel, 40), group_id=panel["subindustry"])
    corr = _corr(adv, panel["low"], 5.38375)
    return -sdv.power(_rank(close - _ts_max(close, 4.66719)), _ts_rank(corr, 3.21856))


def alpha091(panel: Panel) -> sdv.Expr:
    close = sdv.cs_demean(panel["close"], group_id=panel["industry"])
    close_corr = _corr(close, panel["volume"], 9.74928)
    close_rank = _ts_rank(_decay(_decay(close_corr, 16.398), 3.83219), 4.8667)
    vwap_corr = _corr(panel["vwap"], _adv(panel, 30), 4.01303)
    return _rank(_decay(vwap_corr, 2.6809)) - close_rank


def alpha092(panel: Panel) -> sdv.Expr:
    low, opening, close = (_field(panel, key) for key in ("low", "open", "close"))
    price_comparison = _less(_midprice(panel) + close, low + opening)
    corr = _corr(_rank(low), _rank(_adv(panel, 30)), 7.58555)
    return sdv.minimum(_ts_rank(_decay(price_comparison, 14.7221), 18.8683),
                       _ts_rank(_decay(corr, 6.94024), 6.80584))


def alpha093(panel: Panel) -> sdv.Expr:
    close, vwap = _field(panel, "close"), _field(panel, "vwap")
    neutral_vwap = sdv.cs_demean(vwap, group_id=panel["industry"])
    corr = _corr(neutral_vwap, _adv(panel, 81), 17.4193)
    change = _delta(_blend(close, vwap, 0.524434), 2.77377)
    return _ratio(_ts_rank(_decay(corr, 19.848), 7.54455), _rank(_decay(change, 16.2664)))


def alpha094(panel: Panel) -> sdv.Expr:
    vwap = _field(panel, "vwap")
    base = _rank(vwap - _ts_min(vwap, 11.5783))
    corr = _corr(_ts_rank(vwap, 19.6462), _ts_rank(_adv(panel, 60), 4.02992), 18.0926)
    return -sdv.power(base, _ts_rank(corr, 2.70756))


def alpha095(panel: Panel) -> sdv.Expr:
    opening = _field(panel, "open")
    corr = _corr(_sum(_midprice(panel), 19.1351), _sum(_adv(panel, 40), 19.1351), 12.8742)
    return _less(_rank(opening - _ts_min(opening, 12.4105)), _ts_rank(sdv.power(_rank(corr), 5), 11.7584))


def alpha096(panel: Panel) -> sdv.Expr:
    vwap_corr = _corr(_rank(panel["vwap"]), _rank(panel["volume"]), 3.83878)
    close_corr = _corr(_ts_rank(panel["close"], 7.45404), _ts_rank(_adv(panel, 60), 4.13242), 3.65459)
    close_peak = _argmax(close_corr, 12.6556)
    return -sdv.maximum(_ts_rank(_decay(vwap_corr, 4.16783), 8.38151),
                        _ts_rank(_decay(close_peak, 14.0365), 13.4143))


def alpha097(panel: Panel) -> sdv.Expr:
    low, vwap = _field(panel, "low"), _field(panel, "vwap")
    price = sdv.cs_demean(_blend(low, vwap, 0.721001), group_id=panel["industry"])
    price_rank = _rank(_decay(_delta(price, 3.3705), 20.4523))
    corr = _corr(_ts_rank(low, 7.87871), _ts_rank(_adv(panel, 60), 17.255), 4.97547)
    corr_rank = _ts_rank(_decay(_ts_rank(corr, 18.5925), 15.7152), 6.71659)
    return corr_rank - price_rank


def alpha098(panel: Panel) -> sdv.Expr:
    corr = _corr(panel["vwap"], _sum(_adv(panel, 5), 26.4719), 4.58418)
    rank_corr = _corr(_rank(panel["open"]), _rank(_adv(panel, 15)), 20.8187)
    oldest_minimum = _argmin(rank_corr, 8.62571)
    return _rank(_decay(corr, 7.18088)) - _rank(_decay(_ts_rank(oldest_minimum, 6.95668), 8.07206))


def alpha099(panel: Panel) -> sdv.Expr:
    price_corr = _corr(_sum(_midprice(panel), 19.8975), _sum(_adv(panel, 60), 19.8975), 8.8136)
    low_corr = _corr(panel["low"], panel["volume"], 6.28259)
    return -_less(_rank(price_corr), _rank(low_corr))


def alpha100(panel: Panel) -> sdv.Expr:
    close, low, high, volume = (_field(panel, key) for key in ("close", "low", "high", "volume"))
    groups = panel["subindustry"]
    adv = _adv(panel, 20)
    pressure_rank = _rank(_ratio((close - low) - (high - close), high - low) * volume)
    # Appendix A applies subindustry demeaning twice to the pressure rank.
    pressure = sdv.cs_demean(sdv.cs_demean(pressure_rank, group_id=groups), group_id=groups)
    corr = _corr(close, _rank(adv), 5) - _rank(_argmin(close, 30))
    trend = sdv.cs_demean(corr, group_id=groups)
    return -(1.5 * sdv.cs_scale(pressure) - sdv.cs_scale(trend)) * _ratio(volume, adv)


def alpha101(panel: Panel) -> sdv.Expr:
    close, opening, high, low = (_field(panel, key) for key in ("close", "open", "high", "low"))
    return _ratio(close - opening, high - low + 0.001)


ALPHA101: dict[str, Callable[[Panel], sdv.Expr]] = {
    name: globals()[name] for name in (f"alpha{number:03d}" for number in range(1, 102))
}

__all__ = ["ALPHA101", *ALPHA101]
