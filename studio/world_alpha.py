"""Studio formulas adapted from the World Alpha subset in KunQuant (Apache-2.0)."""

from decimal import Decimal
from itertools import pairwise


def _dense(values):
    # Keep the original coordinates while sampling 2,000 distinct FP64 values.
    points = []
    size, remainder = divmod(1999, len(values) - 1)
    for i, (left, right) in enumerate(pairwise(values)):
        steps = size + (i < remainder)
        low, high = Decimal(str(left)), Decimal(str(right))
        points.extend([left, *(float(low + (high - low) * j / steps) for j in range(1, steps))])
    return (*points, values[-1])


WORLD_ALPHA = {
    "alpha001": ("""
v6 = delay(close, 1)
v7 = close / v6
v8 = v7 - 1.0
v9 = lt(v8, 0.0)
v10 = rolling_std(v8, return_std)
v11 = where(v9, v10, close)
v12 = v11 * v11
v13 = ts_argmax(v12, argmax) + 1
v14 = cs_rank_avg(v13)
score = v14
""", {'return_std': range(2, 42), 'argmax': range(2, 52)}),
    "alpha002": ("""
v9 = log(volume)
v10 = delay(v9, volume_lag)
v11 = v9 - v10
v12 = cs_rank_avg(v11)
v13 = close - open
v14 = v13 / open
v15 = cs_rank_avg(v14)
v16 = rolling_corr(v12, v15, corr)
v17 = v16 * -1
v18 = finite_or(v17, 0.0)
score = v18
""", {'volume_lag': range(1, 41), 'corr': range(2, 52)}),
    "alpha003": ("""
v2 = cs_rank_avg(open)
v3 = cs_rank_avg(volume)
v4 = rolling_corr(v2, v3, corr)
v5 = v4 * -1
v6 = finite_or(v5, 0.0)
score = v6
""", {'corr': range(2, 2002)}),
    "alpha004": ("""
v1 = cs_rank_avg(low)
v2 = ts_rank(v1, low_rank) * low_rank
v3 = v2 * -1
score = v3
""", {'low_rank': range(2, 2002)}),
    "alpha005": ("""
v3 = rolling_sum(vwap, vwap_mean)
v4 = v3 / vwap_mean
v5 = open - v4
v6 = cs_rank_avg(v5)
v7 = close - vwap
v8 = cs_rank_avg(v7)
v9 = abs(v8)
v10 = v9 * -1
v11 = v6 * v10
score = v11
""", {'vwap_mean': range(2, 2002)}),
    "alpha006": ("""
v2 = rolling_corr(open, volume, corr)
v3 = v2 * -1
v4 = finite_or(v3, 0.0)
score = v4
""", {'corr': range(2, 2002)}),
    "alpha007": ("""
v9 = rolling_mean(volume, volume_mean)
v10 = delay(close, close_lag)
v11 = close - v10
v12 = abs(v11)
v13 = ts_rank(v12, time_rank) * time_rank
v14 = delay(close, close_lag)
v15 = close - v14
v16 = sign(v15)
v17 = v13 * v16
v18 = v17 * -1
v19 = ge(v9, volume)
v21 = where(v19, -1, v18)
score = v21
""", {'volume_mean': range(15, 25), 'close_lag': range(1, 11), 'time_rank': range(50, 70)}),
    "alpha008": ("""
v6 = delay(close, 1)
v7 = close / v6
v8 = v7 - 1.0
v9 = rolling_sum(open, sum_window)
v10 = rolling_sum(v8, sum_window)
v11 = v9 * v10
v12 = rolling_sum(open, sum_window)
v13 = rolling_sum(v8, sum_window)
v14 = v12 * v13
v15 = delay(v14, product_lag)
v16 = v11 - v15
v17 = cs_rank_avg(v16)
v18 = v17 * -1
score = v18
""", {'sum_window': range(2, 42), 'product_lag': range(1, 51)}),
    "alpha009": ("""
v9 = delay(close, close_lag)
v10 = close - v9
v11 = rolling_min(v10, extrema)
v13 = gt(v11, 0)
v14 = rolling_max(v10, extrema)
v16 = lt(v14, 0)
v17 = v10 * -1
v18 = logical_or(v13, v16)
v19 = where(v18, v10, v17)
score = v19
""", {'close_lag': range(1, 41), 'extrema': range(2, 52)}),
    "alpha010": ("""
v9 = delay(close, close_lag)
v10 = close - v9
v11 = rolling_min(v10, extrema)
v13 = gt(v11, 0)
v14 = rolling_max(v10, extrema)
v16 = lt(v14, 0)
v17 = v10 * -1
v18 = logical_or(v13, v16)
v19 = where(v18, v10, v17)
score = v19
""", {'close_lag': range(1, 41), 'extrema': range(2, 52)}),
    "alpha011": ("""
v9 = vwap - close
v10 = rolling_max(v9, price_extrema)
v11 = cs_rank_avg(v10)
v12 = vwap - close
v13 = rolling_min(v12, price_extrema)
v14 = cs_rank_avg(v13)
v15 = v11 + v14
v16 = delay(volume, volume_lag)
v17 = volume - v16
v18 = cs_rank_avg(v17)
v19 = v15 * v18
score = v19
""", {'price_extrema': range(2, 42), 'volume_lag': range(1, 51)}),
    "alpha012": ("""
v9 = delay(volume, volume_lag)
v10 = volume - v9
v11 = sign(v10)
v12 = delay(close, close_lag)
v13 = close - v12
v14 = -1 * v13
v15 = v11 * v14
score = v15
""", {'volume_lag': range(1, 41), 'close_lag': range(1, 51)}),
    "alpha013": ("""
v2 = cs_rank_avg(close)
v3 = cs_rank_avg(volume)
v4 = rolling_cov(v2, v3, cov)
v5 = cs_rank_avg(v4)
v6 = -1 * v5
score = v6
""", {'cov': range(2, 2002)}),
    "alpha014": ("""
v6 = delay(close, 1)
v7 = close / v6
v8 = v7 - 1.0
v9 = rolling_corr(open, volume, corr)
v10 = finite_or(v9, 0.0)
v11 = delay(v8, returns_lag)
v12 = v8 - v11
v13 = cs_rank_avg(v12)
v14 = v13 * v10
v15 = -1 * v14
score = v15
""", {'corr': range(2, 42), 'returns_lag': range(1, 51)}),
    "alpha015": ("""
v9 = cs_rank_avg(high)
v10 = cs_rank_avg(volume)
v11 = rolling_corr(v9, v10, corr)
v12 = finite_or(v11, 0.0)
v13 = cs_rank_avg(v12)
v14 = rolling_sum(v13, rank_sum)
v15 = -1 * v14
score = v15
""", {'corr': range(2, 42), 'rank_sum': range(2, 52)}),
    "alpha016": ("""
v2 = cs_rank_avg(high)
v3 = cs_rank_avg(volume)
v4 = rolling_cov(v2, v3, cov)
v5 = cs_rank_avg(v4)
v6 = -1 * v5
score = v6
""", {'cov': range(2, 2002)}),
    "alpha017": ("""
v9 = rolling_mean(volume, volume_mean)
v10 = ts_rank(close, close_rank) * close_rank
v11 = cs_rank_avg(v10)
v12 = delay(close, 1)
v13 = close - v12
v14 = delay(v13, 1)
v15 = v13 - v14
v16 = cs_rank_avg(v15)
v17 = v11 * v16
v18 = volume / v9
v19 = finite_or(v18, 0.0)
v20 = ts_rank(v19, volume_rank) * volume_rank
v21 = cs_rank_avg(v20)
v22 = v17 * v21
v23 = -1 * v22
score = v23
""", {'volume_mean': range(15, 25), 'close_rank': range(2, 12), 'volume_rank': range(2, 22)}),
    "alpha018": ("""
v9 = rolling_corr(close, open, corr)
v10 = finite_or(v9, 0.0)
v11 = close - open
v12 = abs(v11)
v13 = rolling_std(v12, spread_std)
v14 = close - open
v15 = v13 + v14
v16 = v15 + v10
v17 = cs_rank_avg(v16)
v18 = -1 * v17
score = v18
""", {'corr': range(2, 42), 'spread_std': range(2, 52)}),
    "alpha019": ("""
v6 = delay(close, 1)
v7 = close / v6
v8 = v7 - 1.0
v9 = delay(close, close_lag)
v10 = close - v9
v11 = delay(close, close_lag)
v12 = close - v11
v13 = v10 + v12
v14 = sign(v13)
v15 = -1 * v14
v16 = rolling_sum(v8, return_sum)
v17 = v16 + 1
v18 = cs_rank_avg(v17)
v19 = v18 + 1
v20 = v15 * v19
score = v20
""", {'close_lag': range(1, 41), 'return_sum': range(207, 257)}),
    "alpha020": ("""
v9 = delay(high, high_lag)
v10 = open - v9
v11 = cs_rank_avg(v10)
v12 = delay(close, close_lag)
v13 = open - v12
v14 = cs_rank_avg(v13)
v15 = v11 * v14
v16 = delay(low, low_lag)
v17 = open - v16
v18 = cs_rank_avg(v17)
v19 = v15 * v18
v20 = -1 * v19
score = v20
""", {'high_lag': range(1, 11), 'close_lag': range(1, 11), 'low_lag': range(1, 21)}),
    "alpha021": ("""
v9 = rolling_mean(close, 2)
v10 = rolling_mean(close, bands_window)
v11 = rolling_std(close, bands_window)
v12 = v10 - v11
v13 = lt(v9, v12)
v14 = rolling_mean(volume, volume_mean)
v15 = volume / v14
v17 = ge(v15, 1)
v18 = rolling_mean(close, bands_window)
v19 = rolling_std(close, bands_window)
v20 = v18 + v19
v21 = rolling_mean(close, 2)
v22 = lt(v20, v21)
v23 = logical_not(v22)
v24 = logical_or(v13, v17)
v25 = logical_and(v23, v24)
v28 = where(v25, 1, -1)
score = v28
""", {'bands_window': range(3, 43), 'volume_mean': range(2, 52)}),
    "alpha022": ("""
v9 = rolling_corr(high, volume, corr)
v10 = finite_or(v9, 0.0)
v11 = delay(v10, corr_lag)
v12 = v10 - v11
v13 = -1 * v12
v14 = rolling_std(close, close_std)
v15 = cs_rank_avg(v14)
v16 = v13 * v15
score = v16
""", {'corr': range(2, 12), 'corr_lag': range(1, 11), 'close_std': range(2, 22)}),
    "alpha023": ("""
v9 = rolling_mean(high, high_mean)
v10 = lt(v9, high)
v11 = delay(high, high_lag)
v12 = high - v11
v13 = finite_or(v12, 0.0)
v14 = -1 * v13
v16 = where(v10, v14, 0)
score = v16
""", {'high_mean': range(2, 42), 'high_lag': range(1, 51)}),
    "alpha024": ("""
v9 = rolling_mean(close, trend_window)
v10 = delay(v9, trend_window)
v11 = v9 - v10
v12 = delay(close, trend_window)
v13 = v11 / v12
v15 = le(v13, 0.05)
v16 = delay(close, close_lag)
v17 = close - v16
v18 = -1 * v17
v19 = rolling_min(close, trend_window)
v20 = close - v19
v21 = -1 * v20
v22 = where(v15, v21, v18)
score = v22
""", {'trend_window': range(81, 121), 'close_lag': range(1, 51)}),
    "alpha025": ("""
v4 = delay(close, 1)
v5 = close / v4
v6 = v5 - 1.0
v7 = rolling_mean(volume, volume_mean)
v8 = -1 * v6
v9 = v8 * v7
v10 = v9 * vwap
v11 = high - close
v12 = v10 * v11
v13 = cs_rank_avg(v12)
score = v13
""", {'volume_mean': range(2, 2002)}),
    "alpha026": ("""
v9 = ts_rank(volume, rank_window) * rank_window
v10 = ts_rank(high, rank_window) * rank_window
v11 = rolling_corr(v9, v10, corr)
v12 = finite_or(v11, 0.0)
v13 = rolling_max(v12, peak)
v14 = -1 * v13
score = v14
""", {'rank_window': range(2, 12), 'corr': range(2, 12), 'peak': range(2, 22)}),
    "alpha027": ("""
v9 = cs_rank_avg(volume)
v10 = cs_rank_avg(vwap)
v11 = rolling_corr(v9, v10, corr)
v12 = rolling_mean(v11, 2)
v13 = v12 / 2.0
v14 = cs_rank_avg(v13)
v16 = gt(v14, rank_threshold)
v19 = where(v16, -1, 1)
score = v19
""", {'corr': range(2, 42), 'rank_threshold': (0.02, 0.038, 0.056, 0.074, 0.092, 0.11, 0.128, 0.146, 0.164, 0.182, 0.2, 0.218, 0.236, 0.254, 0.272, 0.29, 0.308, 0.326, 0.344, 0.362, 0.38, 0.398, 0.416, 0.434, 0.452, 0.47, 0.506, 0.524, 0.542, 0.56, 0.578, 0.596, 0.614, 0.632, 0.65, 0.668, 0.686, 0.704, 0.722, 0.74, 0.758, 0.776, 0.794, 0.812, 0.83, 0.848, 0.866, 0.884, 0.902, 0.5)}),
    "alpha028": ("""
v9 = rolling_mean(volume, volume_mean)
v10 = rolling_corr(v9, low, corr)
v11 = finite_or(v10, 0.0)
v12 = high + low
v13 = v12 / 2
v14 = v11 + v13
v15 = v14 - close
v16 = cs_scale(v15)
score = v16
""", {'volume_mean': range(2, 42), 'corr': range(2, 52)}),
    "alpha029": ("""
v6 = delay(close, 1)
v7 = close / v6
v8 = v7 - 1.0
v9 = close - 1
v10 = delay(v9, close_lag)
v11 = v9 - v10
v12 = cs_rank_avg(v11)
v13 = -1 * v12
v14 = cs_rank_avg(v13)
v15 = cs_rank_avg(v14)
v16 = rolling_sum(v15, 2)
v17 = log(v16)
v18 = cs_scale(v17)
v19 = cs_rank_avg(v18)
v20 = cs_rank_avg(v19)
v21 = rolling_min(v20, 5)
v22 = -1 * v8
v23 = delay(v22, return_lag)
v24 = ts_rank(v23, return_rank) * return_rank
v25 = v21 + v24
score = v25
""", {'close_lag': range(1, 11), 'return_lag': range(1, 11), 'return_rank': range(2, 22)}),
    "alpha030": ("""
v9 = delay(close, close_lag)
v10 = close - v9
v11 = sign(v10)
v12 = delay(v10, 1)
v13 = sign(v12)
v14 = v11 + v13
v15 = delay(v10, 2)
v16 = sign(v15)
v17 = v14 + v16
v18 = cs_rank_avg(v17)
v19 = 1.0 - v18
v20 = rolling_sum(volume, short_sum)
v21 = rolling_sum(volume, long_sum)
v22 = v20 / v21
v23 = finite_or(v22, 1)
v24 = v19 * v23
score = v24
""", {'close_lag': range(1, 11), 'short_sum': range(2, 12), 'long_sum': range(12, 32)}),
    "alpha031": ("""
adv = rolling_mean(volume, volume_mean)
correlation = finite_or_zero(rolling_corr(adv, low, corr))
fixed = close - delay(close, 10)
smoothed = decay_linear(-1 * cs_rank_avg(cs_rank_avg(fixed)), 10)
first = cs_rank_avg(cs_rank_avg(cs_rank_avg(smoothed)))
momentum = close - delay(close, momentum_lag)
second = cs_rank_avg(-1 * momentum)
score = first + second + sign(cs_scale(correlation))
""", {'volume_mean': range(15, 25), 'corr': range(7, 17), 'momentum_lag': range(1, 21)}),
    "alpha032": ("""
v9 = rolling_mean(close, mean_window)
v10 = v9 / mean_window
v11 = v10 - close
v12 = cs_scale(v11)
v13 = delay(close, 5)
v14 = rolling_corr(vwap, v13, corr)
v15 = cs_scale(v14)
v16 = 20 * v15
v17 = v12 + v16
score = v17
""", {'mean_window': range(2, 42), 'corr': range(201, 251)}),
    "alpha033": ("""
v9 = open / close
v10 = v9 - 1
v11 = cs_rank_avg(v10)
score = v11
""", {}),
    "alpha034": ("""
v6 = delay(close, 1)
v7 = close / v6
v8 = v7 - 1.0
v9 = rolling_std(v8, short_std)
v10 = rolling_std(v8, long_std)
v11 = v9 / v10
v12 = finite_or(v11, 1.0)
v13 = cs_rank_avg(v12)
v14 = 2 - v13
v15 = delay(close, close_lag)
v16 = close - v15
v17 = cs_rank_avg(v16)
v18 = v14 - v17
v19 = cs_rank_avg(v18)
score = v19
""", {'short_std': range(2, 4), 'long_std': range(5, 25), 'close_lag': range(1, 51)}),
    "alpha035": ("""
v6 = delay(close, 1)
v7 = close / v6
v8 = v7 - 1.0
v9 = ts_rank(volume, volume_rank) * volume_rank
v10 = close + high
v11 = v10 - low
v12 = ts_rank(v11, range_rank) * range_rank
v13 = 1 - v12
v14 = v9 * v13
v15 = ts_rank(v8, return_rank) * return_rank
v16 = 1 - v15
v17 = v14 * v16
score = v17
""", {'volume_rank': range(27, 37), 'range_rank': range(11, 21), 'return_rank': range(22, 42)}),
    "alpha036": ("""
v6 = delay(close, 1)
v7 = close / v6
v8 = v7 - 1.0
v9 = rolling_mean(volume, 20)
v10 = close - open
v11 = delay(volume, 1)
v12 = rolling_corr(v10, v11, 15)
v13 = cs_rank_avg(v12)
v14 = spread_weight * v13
v15 = open - close
v16 = cs_rank_avg(v15)
v17 = reversal_weight * v16
v18 = v14 + v17
v19 = -1 * v8
v20 = delay(v19, 6)
v21 = ts_rank(v20, 5) * 5
v22 = cs_rank_avg(v21)
v23 = momentum_weight * v22
v24 = v18 + v23
v25 = rolling_corr(vwap, v9, 6)
v26 = abs(v25)
v27 = cs_rank_avg(v26)
v28 = v24 + v27
v29 = rolling_mean(close, 200)
v30 = v29 / 200
v31 = v30 - open
v32 = close - open
v33 = v31 * v32
v34 = cs_rank_avg(v33)
v35 = 0.6 * v34
v36 = v28 + v35
score = v36
""", {'spread_weight': (0.442, 0.7956, 1.1492, 1.5028, 1.8564, 2.21, 2.5636, 2.9172, 3.2708, 3.6244), 'reversal_weight': (0.14, 0.252, 0.364, 0.476, 0.588, 0.7, 0.812, 0.924, 1.036, 1.148), 'momentum_weight': (0.146, 0.2044, 0.2628, 0.3212, 0.3796, 0.438, 0.4964, 0.5548, 0.6132, 0.6716, 0.73, 0.7884, 0.8468, 0.9052, 0.9636, 1.022, 1.0804, 1.1388, 1.1972, 1.2556)}),
    "alpha037": ("""
v9 = open - close
v10 = delay(v9, spread_lag)
v11 = rolling_corr(v10, close, corr)
v12 = cs_rank_avg(v11)
v13 = open - close
v14 = cs_rank_avg(v13)
v15 = v12 + v14
score = v15
""", {'spread_lag': range(1, 41), 'corr': range(167, 217)}),
    "alpha038": ("""
v2 = close / open
v3 = finite_or(v2, 1.0)
v4 = ts_rank(open, open_rank) * open_rank
v5 = cs_rank_avg(v4)
v6 = -1 * v5
v7 = cs_rank_avg(v3)
v8 = v6 * v7
score = v8
""", {'open_rank': range(2, 2002)}),
    "alpha039": ("""
v6 = delay(close, 1)
v7 = close / v6
v8 = v7 - 1.0
v9 = rolling_mean(volume, volume_mean)
v10 = delay(close, close_lag)
v11 = close - v10
v12 = volume / v9
v13 = decay_linear(v12, decay)
v14 = cs_rank_avg(v13)
v15 = 1 - v14
v16 = v11 * v15
v17 = cs_rank_avg(v16)
v18 = -1 * v17
v19 = rolling_mean(v8, 250)
v20 = cs_rank_avg(v19)
v21 = v20 + 1
v22 = v18 * v21
score = v22
""", {'volume_mean': range(15, 25), 'close_lag': range(1, 11), 'decay': range(2, 22)}),
    "alpha040": ("""
v9 = rolling_std(high, high_std)
v10 = cs_rank_avg(v9)
v11 = -1 * v10
v12 = rolling_corr(high, volume, corr)
v13 = finite_or(v12, 1.0)
v14 = v11 * v13
score = v14
""", {'high_std': range(2, 42), 'corr': range(2, 52)}),
    "alpha041": ("""
v3 = high * low
v5 = pow_value(v3, power)
v6 = v5 - vwap
score = v6
""", {'power': _dense((0.4, 0.41, 0.42, 0.43, 0.44, 0.45, 0.46, 0.47, 0.48, 0.49, 0.5, 0.51, 0.52, 0.53, 0.54, 0.55, 0.56, 0.57, 0.58, 0.59, 0.6))}),
    "alpha042": ("""
v9 = vwap - close
v10 = cs_rank_avg(v9)
v11 = vwap + close
v12 = cs_rank_avg(v11)
v13 = v10 / v12
score = v13
""", {}),
    "alpha043": ("""
v9 = rolling_mean(volume, volume_mean)
v10 = volume / v9
v11 = finite_or(v10, 0.0)
v12 = ts_rank(v11, volume_rank) * volume_rank
v13 = delay(close, 7)
v14 = close - v13
v15 = -1 * v14
v16 = ts_rank(v15, return_rank) * return_rank
v17 = v12 * v16
score = v17
""", {'volume_mean': range(15, 25), 'volume_rank': range(15, 25), 'return_rank': range(2, 22)}),
    "alpha044": ("""
v2 = cs_rank_avg(volume)
v3 = rolling_corr(high, v2, corr)
v4 = finite_or(v3, 0.0)
v5 = -1 * v4
score = v5
""", {'corr': range(2, 2002)}),
    "alpha045": ("""
v9 = rolling_corr(close, volume, volume_corr)
v10 = finite_or(v9, 0.0)
v11 = delay(close, price_lag)
v12 = rolling_mean(v11, price_mean)
v13 = cs_rank_avg(v12)
v14 = v13 * v10
v15 = rolling_sum(close, 5)
v16 = rolling_sum(close, 20)
v17 = rolling_corr(v15, v16, 2)
v18 = finite_or(v17, 1)
v19 = cs_rank_avg(v18)
v20 = v14 * v19
v21 = -1 * v20
score = v21
""", {'price_lag': range(1, 11), 'price_mean': range(15, 25), 'volume_corr': range(2, 22)}),
    "alpha046": ("""
v9 = delay(close, 20)
v10 = delay(close, 10)
v11 = v9 - v10
v12 = v11 / 10
v13 = delay(close, 10)
v14 = v13 - close
v15 = v14 / 10
v16 = v12 - v15
v17 = delay(close, close_lag)
v18 = close - v17
v19 = -1 * v18
v20 = lt(v16, 0)
v22 = where(v20, 1, v19)
v24 = gt(v16, upper_threshold)
v26 = where(v24, -1, v22)
score = v26
""", {'close_lag': range(1, 41), 'upper_threshold': (0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.17, 0.18, 0.19, 0.2, 0.21, 0.22, 0.23, 0.24, 0.25, 0.26, 0.27, 0.28, 0.29, 0.3, 0.31, 0.32, 0.33, 0.34, 0.35, 0.36, 0.37, 0.38, 0.39, 0.4, 0.41, 0.42, 0.43, 0.44, 0.45, 0.46, 0.47, 0.48, 0.49, 0.5)}),
    "alpha047": ("""
v9 = rolling_mean(volume, volume_mean)
v10 = 1 / close
v11 = cs_rank_avg(v10)
v12 = v11 * volume
v13 = v12 / v9
v14 = high - close
v15 = cs_rank_avg(v14)
v16 = high * v15
v17 = rolling_mean(high, 5)
v18 = v17 / 5
v19 = v16 / v18
v20 = v13 * v19
v21 = delay(vwap, vwap_lag)
v22 = vwap - v21
v23 = cs_rank_avg(v22)
v24 = v20 - v23
v25 = finite_or(v24, 0.0)
score = v25
""", {'volume_mean': range(2, 42), 'vwap_lag': range(1, 51)}),
    "alpha049": ("""
v9 = delay(close, 20)
v10 = delay(close, 10)
v11 = v9 - v10
v12 = v11 / 10
v13 = delay(close, 10)
v14 = v13 - close
v15 = v14 / 10
v16 = v12 - v15
v17 = delay(close, close_lag)
v18 = close - v17
v19 = -1 * v18
v20 = lt(v16, lower_threshold)
v22 = where(v20, 1, v19)
score = v22
""", {'close_lag': range(1, 41), 'lower_threshold': (-0.01, -0.02, -0.03, -0.04, -0.05, -0.06, -0.07, -0.08, -0.09, -0.1, -0.11, -0.12, -0.13, -0.14, -0.15, -0.16, -0.17, -0.18, -0.19, -0.2, -0.21, -0.22, -0.23, -0.24, -0.25, -0.26, -0.27, -0.28, -0.29, -0.3, -0.31, -0.32, -0.33, -0.34, -0.35, -0.36, -0.37, -0.38, -0.39, -0.4, -0.41, -0.42, -0.43, -0.44, -0.45, -0.46, -0.47, -0.48, -0.49, -0.5)}),
    "alpha050": ("""
v9 = cs_rank_avg(volume)
v10 = cs_rank_avg(vwap)
v11 = rolling_corr(v9, v10, corr)
v12 = finite_or(v11, 0.0)
v13 = cs_rank_avg(v12)
v14 = rolling_max(v13, peak)
v15 = -1 * v14
score = v15
""", {'corr': range(2, 42), 'peak': range(2, 52)}),
    "alpha051": ("""
v9 = delay(close, 20)
v10 = delay(close, 10)
v11 = v9 - v10
v12 = v11 / 10
v13 = delay(close, 10)
v14 = v13 - close
v15 = v14 / 10
v16 = v12 - v15
v17 = delay(close, close_lag)
v18 = close - v17
v19 = -1 * v18
v20 = lt(v16, lower_threshold)
v22 = where(v20, 1, v19)
score = v22
""", {'close_lag': range(1, 41), 'lower_threshold': (-0.01, -0.02, -0.03, -0.04, -0.05, -0.06, -0.07, -0.08, -0.09, -0.1, -0.11, -0.12, -0.13, -0.14, -0.15, -0.16, -0.17, -0.18, -0.19, -0.2, -0.21, -0.22, -0.23, -0.24, -0.25, -0.26, -0.27, -0.28, -0.29, -0.3, -0.31, -0.32, -0.33, -0.34, -0.35, -0.36, -0.37, -0.38, -0.39, -0.4, -0.41, -0.42, -0.43, -0.44, -0.45, -0.46, -0.47, -0.48, -0.49, -0.5)}),
    "alpha052": ("""
v6 = delay(close, 1)
v7 = close / v6
v8 = v7 - 1.0
v9 = rolling_min(low, minimum)
v10 = delay(v9, minimum_lag)
v11 = v9 - v10
v12 = -1 * v11
v13 = rolling_sum(v8, 240)
v14 = rolling_sum(v8, 20)
v15 = v13 - v14
v16 = v15 / 220
v17 = cs_rank_avg(v16)
v18 = v12 * v17
v19 = ts_rank(volume, volume_rank) * volume_rank
v20 = v18 * v19
score = v20
""", {'minimum': range(2, 12), 'minimum_lag': range(1, 11), 'volume_rank': range(2, 22)}),
    "alpha053": ("""
v3 = close - low
v5 = eq(v3, 0)
v7 = where(v5, 0.0001, v3)
v8 = close - low
v9 = high - close
v10 = v8 - v9
v11 = v10 / v7
v12 = delay(v11, target_lag)
v13 = v11 - v12
v14 = -1 * v13
score = v14
""", {'target_lag': range(1, 2001)}),
    "alpha054": ("""
v4 = low - high
v6 = eq(v4, 0)
v8 = where(v6, 0.0001, v4)
v9 = low - close
v10 = -1 * v9
v12 = pow_value(open, exponent)
v13 = v10 * v12
v15 = pow_value(close, exponent)
v16 = v8 * v15
v17 = v13 / v16
score = v17
""", {'exponent': _dense(range(2, 12))}),
    "alpha055": ("""
v9 = rolling_max(high, extrema)
v10 = rolling_min(low, extrema)
v11 = v9 - v10
v13 = eq(v11, 0)
v15 = where(v13, 0.0001, v11)
v16 = rolling_min(low, extrema)
v17 = close - v16
v18 = v17 / v15
v19 = cs_rank_avg(v18)
v20 = cs_rank_avg(volume)
v21 = rolling_corr(v19, v20, corr)
v22 = finite_or(v21, 0.0)
v23 = -1 * v22
score = v23
""", {'extrema': range(2, 42), 'corr': range(2, 52)}),
    "alpha057": ("""
v9 = close - vwap
v10 = ts_argmax(close, argmax) + 1
v11 = cs_rank_avg(v10)
v12 = decay_linear(v11, decay)
v13 = v9 / v12
v14 = 1 * v13
v15 = 0 - v14
score = v15
""", {'argmax': range(2, 42), 'decay': range(2, 52)}),
    "alpha060": ("""
v9 = high - low
v11 = eq(v9, 0)
v13 = where(v11, 0.0001, v9)
v14 = close - low
v15 = high - close
v16 = v14 - v15
v17 = v16 * volume
v18 = v17 / v13
v19 = cs_rank_avg(v18)
v20 = cs_scale(v19)
v21 = imbalance_weight * v20
v22 = ts_argmax(close, argmax) + 1
v23 = cs_rank_avg(v22)
v24 = cs_scale(v23)
v25 = v21 - v24
v26 = 0 - v25
score = v26
""", {'imbalance_weight': (0.4, 0.48, 0.56, 0.64, 0.72, 0.8, 0.88, 0.96, 1.04, 1.12, 1.2, 1.28, 1.36, 1.44, 1.52, 1.6, 1.68, 1.76, 1.84, 1.92, 2.0, 2.08, 2.16, 2.24, 2.32, 2.4, 2.48, 2.56, 2.64, 2.72, 2.8, 2.88, 2.96, 3.04, 3.12, 3.2, 3.28, 3.36, 3.44, 3.52), 'argmax': range(2, 52)}),
    "alpha061": ("""
v9 = rolling_mean(volume, 180)
v10 = rolling_min(vwap, minimum)
v11 = vwap - v10
v12 = cs_rank_avg(v11)
v13 = rolling_corr(vwap, v9, corr)
v14 = cs_rank_avg(v13)
v15 = lt(v12, v14)
v18 = where(v15, 1, 0)
score = v18
""", {'minimum': range(2, 42), 'corr': range(2, 52)}),
    "alpha062": ("""
v9 = rolling_mean(volume, volume_mean)
v10 = rolling_mean(v9, second_mean)
v11 = rolling_corr(vwap, v10, corr)
v12 = cs_rank_avg(v11)
v13 = cs_rank_avg(open)
v14 = cs_rank_avg(open)
v15 = v13 + v14
v16 = high + low
v17 = v16 / 2
v18 = cs_rank_avg(v17)
v19 = cs_rank_avg(high)
v20 = v18 + v19
v21 = lt(v15, v20)
v24 = where(v21, 1, 0)
v25 = cs_rank_avg(v24)
v26 = lt(v12, v25)
v29 = where(v26, 1, 0)
v30 = v29 * -1
score = v30
""", {'volume_mean': range(15, 25), 'second_mean': range(17, 27), 'corr': range(2, 22)}),
    "alpha064": ("""
v9 = rolling_mean(volume, 120)
v10 = open * 0.178404
v11 = low * 0.821596
v12 = v10 + v11
v13 = rolling_mean(v12, average)
v14 = rolling_mean(v9, average)
v15 = rolling_corr(v13, v14, corr)
v16 = cs_rank_avg(v15)
v17 = high + low
v18 = v17 / 2
v19 = v18 * 0.178404
v20 = vwap * 0.821596
v21 = v19 + v20
v22 = delay(v21, mix_lag)
v23 = v21 - v22
v24 = cs_rank_avg(v23)
v25 = lt(v16, v24)
v28 = where(v25, 1, 0)
v29 = v28 * -1
score = v29
""", {'average': range(8, 18), 'corr': range(12, 22), 'mix_lag': range(1, 21)}),
    "alpha065": ("""
v9 = rolling_mean(volume, 60)
v10 = open * 0.00817205
v11 = vwap * 0.99182795
v12 = v10 + v11
v13 = rolling_mean(v9, second_mean)
v14 = rolling_corr(v12, v13, corr)
v15 = cs_rank_avg(v14)
v16 = rolling_min(open, minimum)
v17 = open - v16
v18 = cs_rank_avg(v17)
v19 = lt(v15, v18)
v22 = where(v19, 1, 0)
v23 = v22 * -1
score = v23
""", {'second_mean': range(2, 12), 'corr': range(2, 12), 'minimum': range(2, 22)}),
    "alpha066": ("""
v9 = delay(vwap, vwap_lag)
v10 = vwap - v9
v11 = decay_linear(v10, price_decay)
v12 = cs_rank_avg(v11)
v13 = low * 0.96633
v14 = low * 0.03366999999999998
v15 = v13 + v14
v16 = v15 - vwap
v17 = high + low
v18 = v17 / 2
v19 = open - v18
v20 = v16 / v19
v21 = finite_or(v20, 0.0)
v22 = decay_linear(v21, 11)
v23 = ts_rank(v22, ratio_rank) * ratio_rank
v24 = v12 + v23
v25 = v24 * -1
score = v25
""", {'vwap_lag': range(1, 11), 'price_decay': range(2, 12), 'ratio_rank': range(2, 22)}),
    "alpha068": ("""
v9 = rolling_mean(volume, volume_mean)
v10 = cs_rank_avg(high)
v11 = cs_rank_avg(v9)
v12 = rolling_corr(v10, v11, corr)
v13 = ts_rank(v12, 14) * 14
v14 = close * 0.518371
v15 = low * 0.481629
v16 = v14 + v15
v17 = delay(v16, price_lag)
v18 = v16 - v17
v19 = cs_rank_avg(v18)
v20 = lt(v13, v19)
v23 = where(v20, 1, 0)
v24 = v23 * -1
score = v24
""", {'volume_mean': range(10, 20), 'corr': range(2, 12), 'price_lag': range(1, 21)}),
    "alpha071": ("""
v9 = rolling_mean(volume, 180)
v10 = ts_rank(close, 3) * 3
v11 = ts_rank(v9, 12) * 12
v12 = rolling_corr(v10, v11, 18)
v13 = decay_linear(v12, 4)
v14 = ts_rank(v13, first_rank) * first_rank
v15 = low + open
v16 = vwap + vwap
v17 = v15 - v16
v18 = cs_rank_avg(v17)
v20 = pow_value(v18, 2)
v21 = decay_linear(v20, 16)
v22 = ts_rank(v21, second_rank) * second_rank
v23 = maximum(v14, v22)
score = v23
""", {'first_rank': range(2, 42), 'second_rank': range(2, 52)}),
    "alpha072": ("""
v9 = rolling_mean(volume, 40)
v10 = high + low
v11 = v10 / 2
v12 = rolling_corr(v11, v9, 9)
v13 = decay_linear(v12, price_decay)
v14 = cs_rank_avg(v13)
v15 = v14 + 0.0001
v16 = ts_rank(vwap, vwap_rank) * vwap_rank
v17 = ts_rank(volume, volume_rank) * volume_rank
v18 = rolling_corr(v16, v17, 7)
v19 = decay_linear(v18, 3)
v20 = cs_rank_avg(v19)
v21 = v20 + 0.0001
v22 = v15 / v21
score = v22
""", {'price_decay': range(2, 12), 'vwap_rank': range(2, 12), 'volume_rank': range(2, 22)}),
    "alpha073": ("""
v9 = delay(vwap, vwap_lag)
v10 = vwap - v9
v11 = decay_linear(v10, vwap_decay)
v12 = cs_rank_avg(v11)
v13 = open * 0.147155
v14 = low * 0.852845
v15 = v13 + v14
v16 = delay(v15, 2)
v17 = v15 - v16
v18 = open * 0.147155
v19 = low * 0.852845
v20 = v18 + v19
v21 = v17 / v20
v22 = v21 * -1
v23 = decay_linear(v22, 3)
v24 = ts_rank(v23, mix_rank) * mix_rank
v25 = maximum(v12, v24)
v26 = -1 * v25
score = v26
""", {'vwap_lag': range(1, 11), 'vwap_decay': range(2, 12), 'mix_rank': range(2, 22)}),
    "alpha074": ("""
v9 = rolling_mean(volume, volume_mean)
v10 = rolling_mean(v9, 37)
v11 = rolling_corr(close, v10, price_corr)
v12 = cs_rank_avg(v11)
v13 = high * 0.0261661
v14 = vwap * 0.9738339
v15 = v13 + v14
v16 = cs_rank_avg(v15)
v17 = cs_rank_avg(volume)
v18 = rolling_corr(v16, v17, mix_corr)
v19 = cs_rank_avg(v18)
v20 = lt(v12, v19)
v23 = where(v20, 1, 0)
v24 = v23 * -1
score = v24
""", {'volume_mean': range(25, 35), 'price_corr': range(10, 20), 'mix_corr': range(2, 22)}),
    "alpha075": ("""
v9 = rolling_mean(volume, volume_mean)
v10 = rolling_corr(vwap, volume, vwap_corr)
v11 = cs_rank_avg(v10)
v12 = cs_rank_avg(low)
v13 = cs_rank_avg(v9)
v14 = rolling_corr(v12, v13, rank_corr)
v15 = cs_rank_avg(v14)
v16 = lt(v11, v15)
v19 = where(v16, 1, 0)
score = v19
""", {'volume_mean': range(45, 55), 'vwap_corr': range(2, 12), 'rank_corr': range(2, 22)}),
    "alpha077": ("""
v9 = rolling_mean(volume, 40)
v10 = high + low
v11 = v10 / 2
v12 = v11 + high
v13 = vwap + high
v14 = v12 - v13
v15 = decay_linear(v14, price_decay)
v16 = cs_rank_avg(v15)
v17 = high + low
v18 = v17 / 2
v19 = rolling_corr(v18, v9, corr)
v20 = finite_or(v19, 1)
v21 = decay_linear(v20, volume_decay)
v22 = cs_rank_avg(v21)
v23 = minimum(v16, v22)
score = v23
""", {'price_decay': range(15, 25), 'corr': range(2, 12), 'volume_decay': range(2, 22)}),
    "alpha078": ("""
v9 = rolling_mean(volume, 40)
v10 = low * 0.352233
v11 = vwap * 0.647767
v12 = v10 + v11
v13 = rolling_sum(v12, sum_window)
v14 = rolling_sum(v9, sum_window)
v15 = rolling_corr(v13, v14, mix_corr)
v16 = cs_rank_avg(v15)
v17 = cs_rank_avg(vwap)
v18 = cs_rank_avg(volume)
v19 = rolling_corr(v17, v18, rank_corr)
v20 = finite_or(v19, 0.0)
v21 = cs_rank_avg(v20)
v22 = pow_value(v16, v21)
score = v22
""", {'sum_window': range(15, 25), 'mix_corr': range(2, 12), 'rank_corr': range(2, 22)}),
    "alpha081": ("""
v9 = rolling_mean(volume, 10)
v10 = rolling_sum(v9, 50)
v11 = rolling_corr(vwap, v10, volume_corr)
v12 = cs_rank_avg(v11)
v14 = pow_value(v12, 4)
v15 = cs_rank_avg(v14)
v16 = rolling_prod(v15, product)
v17 = log(v16)
v18 = cs_rank_avg(v17)
v19 = cs_rank_avg(vwap)
v20 = cs_rank_avg(volume)
v21 = rolling_corr(v19, v20, rank_corr)
v22 = cs_rank_avg(v21)
v23 = lt(v18, v22)
v26 = where(v23, 1, 0)
v27 = v26 * -1
score = v27
""", {'volume_corr': range(2, 12), 'product': range(10, 20), 'rank_corr': range(2, 22)}),
    "alpha083": ("""
v9 = high - low
v10 = rolling_sum(close, close_mean)
v11 = v10 / close_mean
v12 = v9 / v11
v13 = delay(v12, spread_lag)
v14 = cs_rank_avg(v13)
v15 = cs_rank_avg(volume)
v16 = cs_rank_avg(v15)
v17 = v14 * v16
v18 = high - low
v19 = rolling_sum(close, close_mean)
v20 = v19 / close_mean
v21 = v18 / v20
v22 = vwap - close
v23 = v21 / v22
v24 = v17 / v23
score = v24
""", {'close_mean': range(2, 42), 'spread_lag': range(1, 51)}),
    "alpha084": ("""
v9 = rolling_max(vwap, vwap_max)
v10 = vwap - v9
v11 = ts_rank(v10, spread_rank) * spread_rank
v12 = delay(close, close_lag)
v13 = close - v12
v14 = pow_value(v11, v13)
score = v14
""", {'vwap_max': range(10, 20), 'spread_rank': range(16, 26), 'close_lag': range(1, 21)}),
    "alpha085": ("""
v9 = rolling_mean(volume, 30)
v10 = high * 0.876703
v11 = close * 0.12329699999999999
v12 = v10 + v11
v13 = rolling_corr(v12, v9, price_corr)
v14 = finite_or(v13, 1)
v15 = cs_rank_avg(v14)
v16 = high + low
v17 = v16 / 2
v18 = ts_rank(v17, midpoint_rank) * midpoint_rank
v19 = ts_rank(volume, 10) * 10
v20 = rolling_corr(v18, v19, volume_corr)
v21 = finite_or(v20, 1)
v22 = cs_rank_avg(v21)
v23 = pow_value(v15, v22)
score = v23
""", {'price_corr': range(2, 12), 'midpoint_rank': range(2, 12), 'volume_corr': range(2, 22)}),
    "alpha086": ("""
v9 = rolling_mean(volume, volume_mean)
v10 = rolling_mean(v9, 15)
v11 = rolling_corr(close, v10, corr)
v12 = ts_rank(v11, corr_rank) * corr_rank
v13 = open + close
v14 = vwap + open
v15 = v13 - v14
v16 = cs_rank_avg(v15)
v17 = lt(v12, v16)
v20 = where(v17, 1, 0)
v21 = v20 * -1
score = v21
""", {'volume_mean': range(15, 25), 'corr': range(2, 12), 'corr_rank': range(2, 22)}),
    "alpha088": ("""
v9 = rolling_mean(volume, 60)
v10 = cs_rank_avg(open)
v11 = cs_rank_avg(low)
v12 = v10 + v11
v13 = cs_rank_avg(high)
v14 = cs_rank_avg(close)
v15 = v13 + v14
v16 = v12 - v15
v17 = decay_linear(v16, spread_decay)
v18 = cs_rank_avg(v17)
v19 = ts_rank(close, 8) * 8
v20 = ts_rank(v9, 21) * 21
v21 = rolling_corr(v19, v20, corr)
v22 = finite_or(v21, 0.0)
v23 = decay_linear(v22, 7)
v24 = ts_rank(v23, corr_rank) * corr_rank
v25 = minimum(v24, v18)
score = v25
""", {'spread_decay': range(2, 12), 'corr': range(2, 12), 'corr_rank': range(2, 22)}),
    "alpha092": ("""
v9 = rolling_mean(volume, 30)
v10 = high + low
v11 = v10 / 2
v12 = v11 + close
v13 = low + open
v14 = lt(v12, v13)
v17 = where(v14, 1, 0)
v18 = decay_linear(v17, condition_decay)
v19 = ts_rank(v18, condition_rank) * condition_rank
v20 = cs_rank_avg(low)
v21 = cs_rank_avg(v9)
v22 = rolling_corr(v20, v21, 8)
v23 = finite_or(v22, 0.0)
v24 = decay_linear(v23, 7)
v25 = ts_rank(v24, corr_rank) * corr_rank
v26 = minimum(v25, v19)
score = v26
""", {'condition_decay': range(10, 20), 'condition_rank': range(14, 24), 'corr_rank': range(2, 22)}),
    "alpha094": ("""
v9 = rolling_mean(volume, 60)
v10 = rolling_min(vwap, vwap_min)
v11 = vwap - v10
v12 = cs_rank_avg(v11)
v13 = ts_rank(vwap, 20) * 20
v14 = ts_rank(v9, 4) * 4
v15 = rolling_corr(v13, v14, corr)
v16 = finite_or(v15, 0.0)
v17 = ts_rank(v16, corr_rank) * corr_rank
v18 = pow_value(v12, v17)
v19 = v18 * -1
score = v19
""", {'vwap_min': range(7, 17), 'corr': range(13, 23), 'corr_rank': range(2, 22)}),
    "alpha095": ("""
v9 = rolling_mean(volume, 40)
v10 = rolling_min(open, minimum)
v11 = open - v10
v12 = cs_rank_avg(v11)
v13 = high + low
v14 = v13 / 2
v15 = rolling_mean(v14, 19)
v16 = rolling_mean(v9, 19)
v17 = rolling_corr(v15, v16, corr)
v18 = cs_rank_avg(v17)
v20 = pow_value(v18, 5)
v21 = ts_rank(v20, corr_rank) * corr_rank
v22 = lt(v12, v21)
v25 = where(v22, 1, 0)
score = v25
""", {'minimum': range(7, 17), 'corr': range(8, 18), 'corr_rank': range(2, 22)}),
    "alpha096": ("""
v9 = rolling_mean(volume, 60)
v10 = cs_rank_avg(vwap)
v11 = cs_rank_avg(volume)
v12 = rolling_corr(v10, v11, 4)
v13 = finite_or(v12, 0.0)
v14 = decay_linear(v13, 4)
v15 = ts_rank(v14, price_rank) * price_rank
v16 = ts_rank(close, 7) * 7
v17 = ts_rank(v9, 4) * 4
v18 = rolling_corr(v16, v17, 4)
v19 = finite_or(v18, 0.0)
v20 = ts_argmax(v19, argmax) + 1
v21 = decay_linear(v20, 14)
v22 = ts_rank(v21, volume_rank) * volume_rank
v23 = maximum(v15, v22)
v24 = -1 * v23
score = v24
""", {'price_rank': range(2, 12), 'argmax': range(8, 18), 'volume_rank': range(2, 22)}),
    "alpha098": ("""
v9 = rolling_mean(volume, 5)
v10 = rolling_mean(volume, 15)
v11 = rolling_mean(v9, 26)
v12 = rolling_corr(vwap, v11, 5)
v13 = decay_linear(v12, price_decay)
v14 = cs_rank_avg(v13)
v15 = cs_rank_avg(open)
v16 = cs_rank_avg(v10)
v17 = rolling_corr(v15, v16, 21)
v18 = finite_or(v17, 0.0)
v19 = ts_argmin(v18, 9) + 1
v20 = ts_rank(v19, minimum_rank) * minimum_rank
v21 = decay_linear(v20, volume_decay)
v22 = cs_rank_avg(v21)
v23 = v14 - v22
score = v23
""", {'price_decay': range(2, 12), 'minimum_rank': range(2, 12), 'volume_decay': range(2, 22)}),
    "alpha099": ("""
v9 = rolling_mean(volume, 60)
v10 = high + low
v11 = v10 / 2
v12 = rolling_sum(v11, turnover_sum)
v13 = rolling_sum(v9, turnover_sum)
v14 = rolling_corr(v12, v13, price_corr)
v15 = cs_rank_avg(v14)
v16 = rolling_corr(low, volume, low_corr)
v17 = cs_rank_avg(v16)
v18 = lt(v15, v17)
v21 = where(v18, 1, 0)
v22 = v21 * -1
score = v22
""", {'turnover_sum': range(15, 25), 'price_corr': range(2, 12), 'low_corr': range(2, 22)}),
    "alpha101": ("""
v4 = close - open
v5 = high - low
v6 = v5 + price_epsilon
v7 = v4 / v6
score = v7
""", {'price_epsilon': _dense(tuple(i / 10_000 for i in range(1, 101)))}),
}
