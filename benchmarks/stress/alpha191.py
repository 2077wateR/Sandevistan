"""GTJA's daily Alpha191 formula inventory, with a NumPy/Pandas reference.

Source: Li Chen and Liu Fubing, Guotai Junan Securities, 2017-06-15,
*基于短周期价量特征的多因子选股体系*, Table 6 and operator appendix (pp. 11–17, 31).
https://guorn.com/static/upload/file/3/134065454575605.pdf

DolphinDB's published implementation clarifies omitted arguments in the table.
https://docs.dolphindb.cn/zh/2.00.16/modules/gtja191Alpha/src/gtja191Alpha.dos

Inputs are aligned [time, asset] panels. Broadcast benchmark prices to that
shape. When omitted, returns are derived from unfilled close-to-close prices
and amount is VWAP times volume in matching units. Ranks are ascending average
percentiles. Rolling windows require complete finite observations and STD/COV
use sample moments. Extrema positions count bars back from the latest
observation (zero on that bar) and choose the earliest observation on ties.

The mathematical reference evaluates the formula vocabulary directly in
NumPy/Pandas. The staged reference obtains storage boundaries from the CPU
partition and evaluates all numerics independently in NumPy.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import partial
from operator import and_, eq, ge, gt, le, lt, or_

import numpy as np
import pandas as pd


_FIELDS = {
    "O": "open", "H": "high", "L": "low", "C": "close", "V": "volume",
    "P": "vwap", "R": "returns", "A": "amount", "BC": "bench_close", "BO": "bench_open",
}

# Shared subexpressions from Table 6. Lag defaults to one day.
_TERMS = {
    "PC": "D(C)",
    "DC": "DELTA(C)",
    "MID": "(H + L) / 2",
    "TYP": "(H + L + C) / 3",
    "FLOW": "((C - L) - (H - C)) / (H - L) * V",
    "GAP": "IF(EQ(C, PC), 0, C - IF(GT(C, PC), MIN(L, PC), MAX(H, PC)))",
    "OV": "IF(GT(C, PC), V, IF(LT(C, PC), -V, 0))",
    "RC": "C / PC - 1",
    "MA6BIAS": "(C - MEAN(C, 6)) / MEAN(C, 6)",
    "UPSTD": "SMA(IF(GT(C, PC), STD(C, 20), 0), 20, 1)",
    "DOWNSTD": "SMA(IF(LE(C, PC), STD(C, 20), 0), 20, 1)",
    "K9": "(C - LMIN(L, 9)) / (LMAX(H, 9) - LMIN(L, 9)) * 100",
    "RANGE6": "(LMAX(H, 6) - C) / (LMAX(H, 6) - LMIN(L, 6)) * 100",
    "MOVED": "MAX(ABS(DELTA(H)), ABS(DELTA(L)))",
    # Compare differences rather than price-level sums rounded at separate
    # execution stages. This preserves the sign of tiny nonzero moves.
    "MID_MOVE": "DELTA(H) + DELTA(L)",
    "VM_DOWN": "SUM(IF(LT(MID_MOVE, 0), MOVED, 0), 12)",
    "VM_UP": "SUM(IF(GT(MID_MOVE, 0), MOVED, 0), 12)",
    "PCT_UP": "VM_UP / (VM_UP + VM_DOWN)",
    "PCT_DOWN": "VM_DOWN / (VM_UP + VM_DOWN)",
    "SI_A": "ABS(H - PC)",
    "SI_B": "ABS(L - PC)",
    "SI_C": "ABS(H - D(L))",
    "SI_D": "ABS(PC - D(O)) / 4",
    "SI_DEN": "IF(AND(GT(SI_A, SI_B), GT(SI_A, SI_C)), SI_A + SI_B / 2, "
              "IF(AND(GT(SI_B, SI_C), GT(SI_B, SI_A)), SI_B + SI_A / 2, SI_C)) + SI_D",
    "SWING": "16 * (C - PC + (C - O) / 2 + PC - D(O)) / SI_DEN * MAX(SI_A, SI_B)",
    "DTM": "IF(LE(O, D(O)), 0, MAX(H - O, DELTA(O)))",
    "DBM": "IF(GE(O, D(O)), 0, MAX(O - L, DELTA(O)))",
    "SUM_DTM": "SUM(DTM, 20)",
    "SUM_DBM": "SUM(DBM, 20)",
    "VALUE": "ABS(RC) / V",
    "ACCEL": "(D(C, 20) - D(C, 10)) / 10 - (D(C, 10) - C) / 10",
    "C_MACD": "SMA(C, 13, 2) - SMA(C, 27, 2)",
    "V_MACD": "SMA(V, 13, 2) - SMA(V, 27, 2)",
    "RSI12": "RSI(DC, 12)",
    "UP12": "SUM(MAX(DC, 0), 12)",
    "DOWN12": "SUM(MAX(-DC, 0), 12)",
    "TRIX": "SMA(SMA(SMA(LOG(C), 13, 2), 13, 2), 13, 2)",
    "TARGET": "(C / D(C, 19)) ** (1 / 20) - 1",
    "UP_TARGET": "GT(RC, TARGET)",
    "DOWN_TARGET": "LT(RC, TARGET)",
    "B20": "BC - MEAN(BC, 20)",
    "DOWN_BENCH": "LT(BC, BO)",
    "SMA_RC": "SMA(RC, 61, 2)",
    "RES_RC": "RC - SMA_RC",
    "A152": "D(SMA(D(C / D(C, 9)), 9, 1))",
    "A164": "IF(GT(C, PC), 1 / DC, 1)",
    "DML": "MIN(L, PC)",
    "DMH": "MAX(H, PC)",
    "HD": "DELTA(H)",
    "LD": "-DELTA(L)",
    "TR": "MAX(MAX(H - L, ABS(PC - H)), ABS(PC - L))",
    "TR14": "SUM(TR, 14)",
    "N_DI": "SUM(IF(AND(GT(LD, 0), GT(LD, HD)), LD, 0), 14) * 100 / TR14",
    "P_DI": "SUM(IF(AND(GT(HD, 0), GT(HD, LD)), HD, 0), 14) * 100 / TR14",
    "ADX": "MEAN(ABS(N_DI - P_DI) / (N_DI + P_DI) * 100, 6)",
}

# Normalize obvious spelling/punctuation errors from Table 6. In 28, the
# distinct TSMAX(LOW) in the second term is present in the printed formula.
# 36, 54, 127 and 181 use the windows from DolphinDB where the table omits or
# misplaces an argument. In 146 the denominator's two-argument SMA is a simple
# rolling average per DolphinDB; both numerator factors remain as printed.
_FORMULAS = {
    1: "-CORR(RANK(DELTA(LOG(V))), RANK((C - O) / O), 6)",
    2: "-DELTA(((C - L) - (H - C)) / (H - L))",
    3: "SUM(GAP, 6)",
    4: "IF(LT(MEAN(C, 8) + STD(C, 8), MEAN(C, 2)), -1, "
       "IF(LT(MEAN(C, 2), MEAN(C, 8) - STD(C, 8)), 1, IF(GE(V / MEAN(V, 20), 1), 1, -1)))",
    5: "-LMAX(CORR(TSR(V, 5), TSR(H, 5), 5), 3)",
    6: "-RANK(SIGN(DELTA(O * 0.85 + H * 0.15, 4)))",
    7: "(RANK(LMAX(P - C, 3)) + RANK(LMIN(P - C, 3))) * RANK(DELTA(V, 3))",
    # Move the change inside the price blend, then clear the positive
    # denominator of ten. The outer rank is invariant to that scaling.
    8: "RANK(-(DELTA(H, 4) + DELTA(L, 4) + 8 * DELTA(P, 4)))",
    9: "SMA(DELTA(MID) * (H - L) / V, 7, 2)",
    10: "RANK(LMAX(IF(LT(R, 0), STD(R, 20), C) ** 2, 5))",
    11: "SUM(FLOW, 6)",
    12: "-RANK(O - SUM(P, 10) / 10) * RANK(ABS(C - P))",
    13: "(H * L) ** 0.5 - P",
    14: "DELTA(C, 5)",
    15: "O / PC - 1",
    16: "-LMAX(RANK(CORR(RANK(V), RANK(P), 5)), 5)",
    17: "RANK(P - LMAX(P, 15)) ** DELTA(C, 5)",
    18: "C / D(C, 5)",
    19: "IF(LT(C, D(C, 5)), DELTA(C, 5) / D(C, 5), IF(EQ(C, D(C, 5)), 0, DELTA(C, 5) / C))",
    20: "DELTA(C, 6) / D(C, 6) * 100",
    21: "BETA(MEAN(C, 6), 6)",
    22: "SMA(DELTA(MA6BIAS, 3), 12, 1)",
    23: "UPSTD / (UPSTD + DOWNSTD) * 100",
    24: "SMA(DELTA(C, 5), 5, 1)",
    25: "-RANK(DELTA(C, 7) * (1 - RANK(DECAY(V / MEAN(V, 20), 9)))) * (1 + RANK(SUM(R, 250)))",
    26: "SUM(C, 7) / 7 - C + CORR(P, D(C, 5), 230)",
    27: "WMA(DELTA(C, 3) / D(C, 3) * 100 + DELTA(C, 6) / D(C, 6) * 100, 12)",
    28: "3 * SMA(K9, 3, 1) - 2 * SMA(SMA((C - LMIN(L, 9)) / (LMAX(H, 9) - LMAX(L, 9)) * 100, 3, 1), 3, 1)",
    29: "DELTA(C, 6) / D(C, 6) * V",
    31: "(C - MEAN(C, 12)) / MEAN(C, 12) * 100",
    32: "-SUM(RANK(CORR(RANK(H), RANK(V), 3)), 3)",
    33: "-DELTA(LMIN(L, 5), 5) * RANK((SUM(R, 240) - SUM(R, 20)) / 220) * TSR(V, 5)",
    34: "MEAN(C, 12) / C",
    35: "-MIN(RANK(DECAY(DELTA(O), 15)), RANK(DECAY(CORR(V, O * 0.65 + O * 0.35, 17), 7)))",
    36: "RANK(SUM(CORR(RANK(V), RANK(P), 6), 2))",
    37: "-RANK(DELTA(SUM(O, 5) * SUM(R, 5), 10))",
    38: "IF(LT(SUM(H, 20) / 20, H), -DELTA(H, 2), 0)",
    39: "RANK(DECAY(CORR(P * 0.3 + O * 0.7, SUM(MEAN(V, 180), 37), 14), 12)) - RANK(DECAY(DELTA(C, 2), 8))",
    40: "SUM(IF(GT(C, PC), V, 0), 26) / SUM(IF(LE(C, PC), V, 0), 26) * 100",
    41: "-RANK(LMAX(DELTA(P, 3), 5))",
    42: "-RANK(STD(H, 10)) * CORR(H, V, 10)",
    43: "SUM(OV, 6)",
    44: "TSR(DECAY(CORR(L, MEAN(V, 10), 7), 6), 4) + TSR(DECAY(DELTA(P, 3), 10), 15)",
    45: "RANK(DELTA(C * 0.6 + O * 0.4)) * RANK(CORR(P, MEAN(V, 150), 15))",
    46: "(MEAN(C, 3) + MEAN(C, 6) + MEAN(C, 12) + MEAN(C, 24)) / (4 * C)",
    47: "SMA(RANGE6, 9, 1)",
    48: "-RANK(SIGN(DC) + SIGN(D(DC)) + SIGN(D(DC, 2))) * SUM(V, 5) / SUM(V, 20)",
    49: "PCT_DOWN",
    50: "PCT_UP - PCT_DOWN",
    51: "PCT_UP",
    52: "SUM(MAX(0, H - D(TYP)), 26) / SUM(MAX(0, D(TYP) - L), 26) * 100",
    53: "COUNT(GT(C, PC), 12) / 12 * 100",
    54: "-RANK(STD(ABS(C - O), 10) + (C - O) + CORR(C, O, 10))",
    55: "SUM(SWING, 20)",
    56: "LT(RANK(O - LMIN(O, 12)), RANK(RANK(CORR(SUM(MID, 19), SUM(MEAN(V, 40), 19), 13)) ** 5))",
    57: "SMA(K9, 3, 1)",
    58: "COUNT(GT(C, PC), 20) / 20 * 100",
    59: "SUM(GAP, 20)",
    60: "SUM(FLOW, 20)",
    61: "-MAX(RANK(DECAY(DELTA(P), 12)), RANK(DECAY(RANK(CORR(L, MEAN(V, 80), 8)), 17)))",
    62: "-CORR(H, RANK(V), 5)",
    63: "RSI(DC, 6)",
    64: "-MAX(RANK(DECAY(CORR(RANK(P), RANK(V), 4), 4)), RANK(DECAY(LMAX(CORR(RANK(C), RANK(MEAN(V, 60)), 4), 13), 14)))",
    65: "MEAN(C, 6) / C",
    66: "MA6BIAS * 100",
    67: "RSI(DC, 24)",
    68: "SMA(DELTA(MID) * (H - L) / V, 15, 2)",
    69: "IF(EQ(SUM_DTM, SUM_DBM), 0, (SUM_DTM - SUM_DBM) / MAX(SUM_DTM, SUM_DBM))",
    70: "STD(A, 6)",
    71: "(C - MEAN(C, 24)) / MEAN(C, 24) * 100",
    72: "SMA(RANGE6, 15, 1)",
    73: "RANK(DECAY(CORR(P, MEAN(V, 30), 4), 3)) - TSR(DECAY(DECAY(CORR(C, V, 10), 16), 4), 5)",
    74: "RANK(CORR(SUM(L * 0.35 + P * 0.65, 20), SUM(MEAN(V, 40), 20), 7)) + RANK(CORR(RANK(P), RANK(V), 6))",
    75: "COUNT(AND(GT(C, O), DOWN_BENCH), 50) / COUNT(DOWN_BENCH, 50)",
    76: "STD(VALUE, 20) / MEAN(VALUE, 20)",
    77: "MIN(RANK(DECAY((MID + H) - (P + H), 20)), RANK(DECAY(CORR(MID, MEAN(V, 40), 3), 6)))",
    78: "(TYP - MEAN(TYP, 12)) / (0.015 * MEAN(ABS(C - MEAN(TYP, 12)), 12))",
    79: "RSI12",
    80: "DELTA(V, 5) / D(V, 5) * 100",
    81: "SMA(V, 21, 2)",
    82: "SMA(RANGE6, 20, 1)",
    83: "-RANK(COV(RANK(H), RANK(V), 5))",
    84: "SUM(OV, 20)",
    85: "TSR(V / MEAN(V, 20), 20) * TSR(-DELTA(C, 7), 8)",
    86: "IF(GT(ACCEL, 0.25), -1, IF(LT(ACCEL, 0), 1, -DC))",
    87: "-(RANK(DECAY(DELTA(P, 4), 7)) + TSR(DECAY((L * 0.9 + L * 0.1 - P) / (O - MID), 11), 7))",
    88: "DELTA(C, 20) / D(C, 20) * 100",
    89: "2 * (C_MACD - SMA(C_MACD, 10, 2))",
    90: "-RANK(CORR(RANK(P), RANK(V), 5))",
    91: "-RANK(C - LMAX(C, 5)) * RANK(CORR(MEAN(V, 40), L, 5))",
    92: "-MAX(RANK(DECAY(DELTA(C * 0.35 + P * 0.65, 2), 3)), TSR(DECAY(ABS(CORR(MEAN(V, 180), C, 13)), 5), 15))",
    93: "SUM(DBM, 20)",
    94: "SUM(OV, 30)",
    95: "STD(A, 20)",
    96: "SMA(SMA(K9, 3, 1), 3, 1)",
    97: "STD(V, 10)",
    98: "IF(LE(DELTA(SUM(C, 100) / 100, 100) / D(C, 100), 0.05), -(C - LMIN(C, 100)), -DELTA(C, 3))",
    99: "-RANK(COV(RANK(C), RANK(V), 5))",
    100: "STD(V, 20)",
    101: "-LT(RANK(CORR(C, SUM(MEAN(V, 30), 37), 15)), RANK(CORR(RANK(H * 0.1 + P * 0.9), RANK(V), 11)))",
    102: "RSI(DELTA(V), 6)",
    103: "(20 - LOWDAY(L, 20)) / 20 * 100",
    104: "-DELTA(CORR(H, V, 5), 5) * RANK(STD(C, 20))",
    105: "-CORR(RANK(O), RANK(V), 10)",
    106: "DELTA(C, 20)",
    107: "-RANK(O - D(H)) * RANK(O - PC) * RANK(O - D(L))",
    108: "-(RANK(H - LMIN(H, 2)) ** RANK(CORR(P, MEAN(V, 120), 6)))",
    109: "SMA(H - L, 10, 2) / SMA(SMA(H - L, 10, 2), 10, 2)",
    110: "SUM(MAX(0, H - PC), 20) / SUM(MAX(0, PC - L), 20) * 100",
    111: "SMA(V * ((C - L) - (H - C)) / (H - L), 11, 2) - SMA(V * ((C - L) - (H - C)) / (H - L), 4, 2)",
    112: "(UP12 - DOWN12) / (UP12 + DOWN12) * 100",
    113: "-RANK(SUM(D(C, 5), 20) / 20) * CORR(C, V, 2) * RANK(CORR(SUM(C, 5), SUM(C, 20), 2))",
    114: "RANK(D((H - L) / (SUM(C, 5) / 5), 2)) * RANK(RANK(V)) / (((H - L) / (SUM(C, 5) / 5)) / (P - C))",
    115: "RANK(CORR(H * 0.9 + C * 0.1, MEAN(V, 30), 10)) ** RANK(CORR(TSR(MID, 4), TSR(V, 10), 7))",
    116: "BETA(C, 20)",
    117: "TSR(V, 32) * (1 - TSR(C + H - L, 16)) * (1 - TSR(R, 32))",
    118: "SUM(H - O, 20) / SUM(O - L, 20) * 100",
    119: "RANK(DECAY(CORR(P, SUM(MEAN(V, 5), 26), 5), 7)) - RANK(DECAY(TSR(LMIN(CORR(RANK(O), RANK(MEAN(V, 15)), 21), 9), 7), 8))",
    120: "RANK(P - C) / RANK(P + C)",
    121: "-(RANK(P - LMIN(P, 12)) ** TSR(CORR(TSR(P, 20), TSR(MEAN(V, 60), 2), 18), 3))",
    122: "DELTA(TRIX) / D(TRIX)",
    123: "-LT(RANK(CORR(SUM(MID, 20), SUM(MEAN(V, 60), 20), 9)), RANK(CORR(L, V, 6)))",
    124: "(C - P) / DECAY(RANK(LMAX(C, 30)), 2)",
    125: "RANK(DECAY(CORR(P, MEAN(V, 80), 17), 20)) / RANK(DECAY(DELTA(C * 0.5 + P * 0.5, 3), 16))",
    126: "(C + H + L) / 3",
    127: "MEAN((100 * (C - LMAX(C, 12)) / LMAX(C, 12)) ** 2, 12) ** 0.5",
    128: "100 - 100 / (1 + SUM(IF(GT(TYP, D(TYP)), TYP * V, 0), 14) / SUM(IF(LT(TYP, D(TYP)), TYP * V, 0), 14))",
    129: "DOWN12",
    130: "RANK(DECAY(CORR(MID, MEAN(V, 40), 9), 10)) / RANK(DECAY(CORR(RANK(P), RANK(V), 7), 3))",
    131: "RANK(DELTA(P)) ** TSR(CORR(C, MEAN(V, 50), 18), 18)",
    132: "MEAN(A, 20)",
    133: "((20 - HIGHDAY(H, 20)) / 20 - (20 - LOWDAY(L, 20)) / 20) * 100",
    134: "DELTA(C, 12) / D(C, 12) * V",
    135: "SMA(D(C / D(C, 20)), 20, 1)",
    136: "-RANK(DELTA(R, 3)) * CORR(O, V, 10)",
    137: "SWING",
    138: "TSR(DECAY(TSR(CORR(TSR(L, 8), TSR(MEAN(V, 60), 17), 5), 19), 16), 7) - RANK(DECAY(DELTA(L * 0.7 + P * 0.3, 3), 20))",
    139: "-CORR(O, V, 10)",
    140: "MIN(RANK(DECAY((RANK(O) + RANK(L)) - (RANK(H) + RANK(C)), 8)), TSR(DECAY(CORR(TSR(C, 8), TSR(MEAN(V, 60), 20), 8), 7), 3))",
    141: "-RANK(CORR(RANK(H), RANK(MEAN(V, 15)), 9))",
    142: "-RANK(TSR(C, 10)) * RANK(DELTA(DC)) * RANK(TSR(V / MEAN(V, 20), 5))",
    143: "CUMPROD(FILLNA(IF(GT(C, PC), DC / PC, 1), 1))",
    144: "SUM(IF(LT(C, PC), ABS(RC) / A, 0), 20) / COUNT(LT(C, PC), 20)",
    145: "(MEAN(V, 9) - MEAN(V, 26)) / MEAN(V, 12) * 100",
    146: "MEAN(RES_RC, 20) * RES_RC / MEAN((RC - RES_RC) ** 2, 60)",
    147: "BETA(MEAN(C, 12), 12)",
    148: "-LT(RANK(CORR(O, SUM(MEAN(V, 60), 9), 6)), RANK(O - LMIN(O, 14)))",
    150: "(C + H + L) / 3 * V",
    151: "SMA(DELTA(C, 20), 20, 1)",
    152: "SMA(MEAN(A152, 12) - MEAN(A152, 26), 9, 1)",
    153: "(MEAN(C, 3) + MEAN(C, 6) + MEAN(C, 12) + MEAN(C, 24)) / 4",
    154: "LT(P - LMIN(P, 16), CORR(P, MEAN(V, 180), 18))",
    155: "V_MACD - SMA(V_MACD, 10, 2)",
    156: "-MAX(RANK(DECAY(DELTA(P, 5), 3)), RANK(DECAY(-DELTA(O * 0.15 + L * 0.85, 2) / (O * 0.15 + L * 0.85), 3)))",
    157: "LMIN(PROD(RANK(RANK(LOG(SUM(LMIN(RANK(RANK(-RANK(DELTA(C - 1, 5)))), 2), 1)))), 1), 5) + TSR(D(-R, 6), 5)",
    158: "((H - SMA(C, 15, 2)) - (L - SMA(C, 15, 2))) / C",
    159: "((C - SUM(DML, 6)) / SUM(DMH - DML, 6) * 12 * 24 + "
         "(C - SUM(DML, 12)) / SUM(DMH - DML, 12) * 6 * 24 + "
         "(C - SUM(DML, 24)) / SUM(DMH - DML, 24) * 6 * 24) * 100 / (6 * 12 + 6 * 24 + 12 * 24)",
    160: "DOWNSTD",
    161: "MEAN(TR, 12)",
    162: "(RSI12 - LMIN(RSI12, 12)) / (LMAX(RSI12, 12) - LMIN(RSI12, 12))",
    163: "RANK(-R * MEAN(V, 20) * P * (H - C))",
    164: "SMA((A164 - LMIN(A164, 12)) / (H - L) * 100, 13, 2)",
    167: "UP12",
    168: "-V / MEAN(V, 20)",
    169: "SMA(MEAN(D(SMA(DC, 9, 1)), 12) - MEAN(D(SMA(DC, 9, 1)), 26), 10, 1)",
    170: "RANK(1 / C) * V / MEAN(V, 20) * (H * RANK(H - C) / (SUM(H, 5) / 5)) - RANK(P - D(P, 5))",
    171: "-(L - C) * O ** 5 / ((C - H) * C ** 5)",
    172: "ADX",
    173: "3 * SMA(C, 13, 2) - 2 * SMA(SMA(C, 13, 2), 13, 2) + TRIX",
    174: "UPSTD",
    175: "MEAN(TR, 6)",
    176: "CORR(RANK((C - LMIN(L, 12)) / (LMAX(H, 12) - LMIN(L, 12))), RANK(V), 6)",
    177: "(20 - HIGHDAY(H, 20)) / 20 * 100",
    178: "DELTA(C) / PC * V",
    179: "RANK(CORR(P, V, 4)) * RANK(CORR(RANK(L), RANK(MEAN(V, 50)), 12))",
    180: "IF(LT(MEAN(V, 20), V), -TSR(ABS(DELTA(C, 7)), 60) * SIGN(DELTA(C, 7)), -V)",
    181: "SUM((RC - MEAN(RC, 20)) - B20 ** 2, 20) / SUM(B20 ** 3, 20)",
    182: "COUNT(OR(AND(GT(C, O), GT(BC, BO)), AND(LT(C, O), DOWN_BENCH)), 20) / 20",
    184: "RANK(CORR(D(O - C), C, 200)) + RANK(O - C)",
    185: "RANK(-((1 - O / C) ** 2))",
    186: "(ADX + D(ADX, 6)) / 2",
    187: "SUM(DTM, 20)",
    188: "((H - L) - SMA(H - L, 11, 2)) / SMA(H - L, 11, 2) * 100",
    189: "MEAN(ABS(C - MEAN(C, 6)), 6)",
    # The printed lower-tail numerator subtracts the two ones separately.
    190: "LOG((COUNT(UP_TARGET, 20) - 1) * SUM(IF(DOWN_TARGET, (RC - TARGET - 2) ** 2, 0), 20) / "
         "(COUNT(DOWN_TARGET, 20) * SUM(IF(UP_TARGET, (RC - TARGET) ** 2, 0), 20)))",
    191: "CORR(MEAN(V, 20), L, 5) + MID - C",
}

UNSUPPORTED = {
    "alpha_030": "UNSUPPORTED_OP (rolling multiple-regression residual), requires MKT, SMB and HML",
    "alpha_149": "UNSUPPORTED_OP (regression over a variable-length series after FILTER selects benchmark down days)",
    "alpha_165": "AMBIGUOUS_SOURCE (SUMAC window and outer extrema axis unspecified by the report)",
    "alpha_166": "AMBIGUOUS_SOURCE (malformed return/history expression in denominator of Table 6)",
    "alpha_183": "AMBIGUOUS_SOURCE (SUMAC window and outer extrema axis unspecified by the report)",
}


def _members(x: np.ndarray, n: int) -> np.ndarray:
    return np.lib.stride_tricks.sliding_window_view(x, n, axis=0)


def _reference_window(reduce, x, n):
    out = np.full_like(x, np.nan)
    if len(x) >= n:
        windows = _members(x, n)
        out[n - 1:] = np.where(np.isfinite(windows).all(axis=-1), reduce(windows), np.nan)
    return out


def _reference_delay(x, n=1):
    if n == 0:
        return x
    out = np.full_like(x, np.nan)
    out[n:] = x[:-n]
    return out


def _reference_rank(x):
    frame = pd.DataFrame(np.where(np.isfinite(x), x, np.nan))
    return frame.rank(axis=1, method="average", pct=True).to_numpy()


def _reference_ts_rank(windows):
    latest = windows[..., -1:]
    return ((windows < latest).sum(axis=-1) + ((windows == latest).sum(axis=-1) + 1) / 2) / windows.shape[-1]


def _reference_pair(x, y, n, *, correlation):
    out = np.full_like(x, np.nan)
    if len(x) >= n:
        a = _members(x, n)
        b = _members(y, n)
        valid = np.isfinite(a).all(axis=-1) & np.isfinite(b).all(axis=-1)
        # Shift by an observation, then combine the moments before dividing
        # by the window size. This preserves exact ties for discrete ranks
        # that separately rounded sample means can split by a few ULPs.
        da = a - a[..., :1]
        db = b - b[..., :1]
        if correlation and n == 2:
            change_a, change_b = da[..., -1], db[..., -1]
            valid &= (change_a != 0) & (change_b != 0)
            value = np.sign(change_a) * np.sign(change_b)
        else:
            sum_a, sum_b = da.sum(axis=-1), db.sum(axis=-1)
            cross = n * (da * db).sum(axis=-1) - sum_a * sum_b
            if correlation:
                var_a = n * (da * da).sum(axis=-1) - sum_a * sum_a
                var_b = n * (db * db).sum(axis=-1) - sum_b * sum_b
                value = np.clip(cross / np.sqrt(var_a * var_b), -1, 1)
            else:
                value = cross / (n * (n - 1))
        out[n - 1:] = np.where(valid, value, np.nan)
    return out


def _reference_sma(x, n, m):
    frame = pd.DataFrame(np.where(np.isfinite(x), x, np.nan))
    return frame.ewm(alpha=m / n, adjust=False, ignore_na=False).mean().to_numpy()


def _reference_weighted(x, weights):
    weights = weights / weights.sum()
    return _reference_window(lambda windows: windows @ weights, x, len(weights))


def _reference_beta(x, n):
    time = np.arange(n, dtype=np.float64) - (n - 1) / 2
    denominator = time @ time

    def slope(windows):
        return (windows - windows[..., :1]) @ time / denominator

    return _reference_window(slope, x, n)


def _reference_logic(op, a, b, *, truth_values=False):
    known = np.isfinite(a) & np.isfinite(b)
    if truth_values:
        a, b = a != 0, b != 0
    return np.where(known, op(a, b), np.nan)


def _reference_if(condition, yes, no):
    return np.where(np.isfinite(condition), np.where(condition, yes, no), np.nan)


def _reference_log(x):
    return np.log(np.where(np.isfinite(x) & (x > 0), x, np.nan))


def _reference_operators():
    return {
        "D": _reference_delay,
        "DELTA": lambda x, n=1: x - _reference_delay(x, n),
        "RANK": _reference_rank,
        "TSR": partial(_reference_window, _reference_ts_rank),
        "SUM": partial(_reference_window, lambda x: x.sum(axis=-1)),
        "PROD": partial(_reference_window, lambda x: x.prod(axis=-1)),
        "MEAN": partial(_reference_window, lambda x: x.mean(axis=-1)),
        "STD": partial(_reference_window, lambda x: x.std(axis=-1, ddof=1)),
        "LMIN": partial(_reference_window, lambda x: x.min(axis=-1)),
        "LMAX": partial(_reference_window, lambda x: x.max(axis=-1)),
        "LOWDAY": partial(_reference_window, lambda x: x.shape[-1] - 1 - x.argmin(axis=-1)),
        "HIGHDAY": partial(_reference_window, lambda x: x.shape[-1] - 1 - x.argmax(axis=-1)),
        "ABS": np.abs,
        "LOG": _reference_log,
        "SIGN": np.sign,
        "MIN": np.minimum,
        "MAX": np.maximum,
        "CORR": partial(_reference_pair, correlation=True),
        "COV": partial(_reference_pair, correlation=False),
        "CUMPROD": partial(np.cumprod, axis=0),
        "FILLNA": lambda x, value: np.where(np.isnan(x), value, x),
        "BETA": _reference_beta,
        "SMA": _reference_sma,
        "WMA": lambda x, n: _reference_weighted(x, 0.9 ** np.arange(n - 1, -1, -1)),
        "DECAY": lambda x, n: _reference_weighted(x, np.arange(1, n + 1, dtype=np.float64)),
        "IF": _reference_if,
        "LT": partial(_reference_logic, lt),
        "LE": partial(_reference_logic, le),
        "GT": partial(_reference_logic, gt),
        "GE": partial(_reference_logic, ge),
        "EQ": partial(_reference_logic, eq),
        "AND": partial(_reference_logic, and_, truth_values=True),
        "OR": partial(_reference_logic, or_, truth_values=True),
        "COUNT": partial(_reference_window, lambda x: x.sum(axis=-1)),
        "RSI": lambda x, n: _reference_sma(np.maximum(x, 0), n, 1)
        / _reference_sma(np.abs(x), n, 1) * 100,
    }


def _native_operators(panel):
    import sandevistan as sdv

    def known(x):
        return sdv.lt(sdv.abs(x), np.inf)

    def compare(op, a, b):
        return sdv.where(known(a) & known(b), op(a, b), np.nan)

    def choose(cond, yes, no):
        return sdv.where(known(cond), sdv.where(cond, yes, no), np.nan)

    def sma(x, n, m):
        return sdv.ewm_mean(x, alpha=m / n, adjust=False)

    def wma(x, n):
        weights = [0.9 ** lag for lag in range(n)]
        x = sdv.where(known(x), x, np.nan)
        return sum(sdv.shift(x, lag) * weight for lag, weight in enumerate(weights)) / sum(weights)

    def beta(x, n):
        # On t = 1..n, Cov(x,t) = (n+1)/2 * (decay_linear(x) - mean(x)).
        # Dividing by Var(t) = (n**2-1)/12 gives the OLS slope.
        return 6 / (n - 1) * (sdv.decay_linear(x, n) - sdv.rolling_mean(x, n))

    def cumprod(x):
        # SELF is seeded at one (DolphinDB Alpha143). Successively multiply
        # adjacent segments of sizes 1, 2, 4, ... to form inclusive prefixes.
        # An all-ones panel distinguishes padded lags from actual missing
        # products, which must still propagate.
        length = _field(panel, "close").shape[0]
        exists = sdv.where(sdv.eq(x, x), 1, 1)
        lag = 1
        while lag < length:
            previous = sdv.where(known(sdv.shift(exists, lag)), sdv.shift(x, lag), 1)
            x = x * previous
            lag *= 2
        return x

    return {
        "D": lambda x, n=1: sdv.shift(x, n),
        "DELTA": sdv.diff,
        "RANK": partial(sdv.cs_rank, ties="average"),
        "TSR": sdv.ts_rank,
        "SUM": sdv.rolling_sum,
        "PROD": sdv.rolling_prod,
        "MEAN": sdv.rolling_mean,
        "STD": sdv.rolling_std,
        "LMIN": sdv.rolling_min,
        "LMAX": sdv.rolling_max,
        "LOWDAY": lambda x, n: n - 1 - sdv.ts_argmin(x, n),
        "HIGHDAY": lambda x, n: n - 1 - sdv.ts_argmax(x, n),
        "ABS": sdv.abs,
        "LOG": sdv.log,
        "SIGN": sdv.sign,
        "MIN": sdv.minimum,
        "MAX": sdv.maximum,
        "CORR": sdv.rolling_corr,
        "COV": sdv.rolling_cov,
        "CUMPROD": cumprod,
        "FILLNA": lambda x, value: sdv.where(sdv.eq(x, x), x, value),
        "BETA": beta,
        "SMA": sma,
        "WMA": wma,
        "DECAY": sdv.decay_linear,
        "IF": choose,
        "LT": partial(compare, sdv.lt),
        "LE": partial(compare, sdv.le),
        "GT": partial(compare, sdv.gt),
        "GE": partial(compare, sdv.ge),
        "EQ": partial(compare, sdv.eq),
        "AND": partial(compare, sdv.logical_and),
        "OR": partial(compare, sdv.logical_or),
        "COUNT": sdv.rolling_sum,
        "RSI": lambda x, n: sma(sdv.maximum(x, 0), n, 1) / sma(sdv.abs(x), n, 1) * 100,
    }


def _field(panel, key):
    return panel[key] if isinstance(panel, Mapping) else getattr(panel, key)


_TERMS_CODE = {name: compile(formula, f"<GTJA {name}>", "eval") for name, formula in _TERMS.items()}
_FORMULA_CODE = {i: compile(formula, f"<GTJA Alpha{i}>", "eval") for i, formula in _FORMULAS.items()}
_EVAL_GLOBALS = {"__builtins__": {}}


class _FormulaEnvironment(dict):
    """Lazily resolve the fields and subexpressions used by a static formula."""

    def __init__(self, panel, operators, convert):
        super().__init__(operators)
        self.panel = panel
        self.convert = convert

    def __missing__(self, name):
        if name in _TERMS_CODE:
            value = eval(_TERMS_CODE[name], _EVAL_GLOBALS, self)
        else:
            try:
                value = self.convert(_field(self.panel, _FIELDS[name]))
            except (AttributeError, KeyError):
                if name == "R":
                    value = self["RC"]
                elif name == "A":
                    value = self["P"] * self["V"]
                else:
                    raise
        self[name] = value
        return value

    def evaluate(self, factor):
        return eval(_FORMULA_CODE[factor], _EVAL_GLOBALS, self)


def _build(factor, panel):
    import sandevistan as sdv

    environment = _FormulaEnvironment(panel, _native_operators(panel), lambda x: sdv.shift(x, 0))
    return environment.evaluate(factor)


def _reference(factor, panel):
    environment = _FormulaEnvironment(panel, _reference_operators(), lambda x: np.asarray(x, dtype=np.float64))
    with np.errstate(invalid="ignore", divide="ignore", over="ignore", under="ignore"):
        return environment.evaluate(factor)


def _staged_reference(factor, panel, config):
    import torch

    from benchmarks.stress._alpha101_reference import staged_reference

    names = set(_FIELDS.values())
    inputs = {name: torch.from_numpy(np.asarray(_field(panel, name)))
              for name in names if name in panel} if isinstance(panel, Mapping) else {
        name: torch.from_numpy(np.asarray(getattr(panel, name)))
        for name in names if hasattr(panel, name)
    }
    return staged_reference(_build(factor, inputs), config)


FACTORS: dict[str, Callable] = {f"alpha_{i:03d}": partial(_build, i) for i in _FORMULAS}
REFERENCES: dict[str, Callable] = {f"alpha_{i:03d}": partial(_reference, i) for i in _FORMULAS}
STAGED_REFERENCES: dict[str, Callable] = {f"alpha_{i:03d}": partial(_staged_reference, i) for i in _FORMULAS}

__all__ = ["FACTORS", "REFERENCES", "STAGED_REFERENCES", "UNSUPPORTED"]
