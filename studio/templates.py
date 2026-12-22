"""Runnable examples for the editor and the assistant."""

import re

from .formula import DEFAULT_REBALANCE

DEFAULT_TOP_K = 50
DEFAULT_SELECTION = {"longPct": 20, "shortPct": 20}
DEFAULT_PORTFOLIO = (
    f"portfolio = long_short(score, long_pct=0.20, short_pct=0.20, rebalance_every={DEFAULT_REBALANCE})"
)


def example(name, description, code, **axes):
    return {
        "name": name,
        "description": description,
        "code": code,
        "axes": [{"name": k, "values": values} for k, values in axes.items()],
    }


VOLUME_REVERSAL_CODE = """# 计算短期反转因子
ret = pct_change(close, window)
rev = -cs_rank(ret)

# 计算相对成交量
vol = volume / rolling_mean(volume, period)

# 合成量价信号
score = rev - weight * cs_rank(vol)"""


TEMPLATES = [
    example(
        "量价反转策略",
        "结合短期反转与相对成交量，降低放量标的的权重。",
        VOLUME_REVERSAL_CODE,
        window=[3, 5, 10],
        period=[10, 20],
        weight=[0.2, 0.4],
    ),
    example(
        "双均线动量",
        "比较短期与长期均线，捕捉价格趋势。",
        """# 快慢均线
short_ma = rolling_mean(close, fast)
long_ma = rolling_mean(close, slow)

# 横截面动量
score = cs_rank(short_ma / long_ma - 1)""",
        fast=[5, 10, 15],
        slow=[20, 40, 60],
    ),
    example(
        "低波动策略",
        "按收益率波动从低到高选择标的。",
        """# 日收益标准差
volatility = rolling_std(returns, window)

# 低波动优先
score = -cs_rank(volatility)""",
        window=[10, 20, 30, 60],
    ),
    example(
        "MACD 趋势",
        "用快慢指数均线与信号线构造相对动量。",
        """# MACD 柱值
hist = macd(close, fast, slow, signal)

# 按价格归一化
score = cs_rank(hist / close)""",
        fast=[8, 12],
        slow=[24, 26],
        signal=[7, 9],
    ),
    example(
        "RSI 反转",
        "用 RSI 衡量近期相对强弱，优先选择弱势标的。",
        """# 计算相对强弱
strength = rsi(close, period)

# 反转打分
score = -cs_rank(strength)""",
        period=[6, 12, 14, 21],
    ),
    example(
        "价格动量",
        "使用滞后的区间收益衡量动量。",
        """# 跳过最近若干期
momentum = pct_change(close, window)

# 对动量排名
score = cs_rank(delay(momentum, skip))""",
        window=[20, 40, 60],
        skip=[1, 5],
    ),
]


SIGNAL_TEMPLATES = [
    example(
        "双均线金叉死叉",
        "快线上穿慢线且 RSI 低于 70 时买入，下穿时卖出。含止损、止盈与持仓期限。",
        """# 金叉买入，死叉卖出
a = rolling_mean(close, fast)
b = rolling_mean(close, slow)
buy = cross_up(a, b) & (rsi(close, 14) < 70)
sell = cross_down(a, b)

stop_loss = loss
take_profit = 0.15
max_hold_days = 30""",
        fast=[5, 10],
        slow=[20, 40],
        loss=[0.05, 0.08],
    ) | {"mode": "signals"},
    example(
        "MACD 金叉死叉",
        "MACD 柱值上穿零轴时买入，下穿零轴时卖出。",
        """# MACD 柱值
hist = macd(close, fast, slow, signal)
buy = cross_up(hist, 0)
sell = cross_down(hist, 0)""",
        fast=[8, 12],
        slow=[24, 26],
        signal=[7, 9],
    ) | {"mode": "signals"},
]


ALL_TEMPLATES = TEMPLATES + SIGNAL_TEMPLATES
EDITOR_TEMPLATES = [dict(t, code=t["code"] + "\n\n" + DEFAULT_PORTFOLIO) for t in TEMPLATES] + SIGNAL_TEMPLATES
CROSS_PATTERN = r"金[叉插]|死[叉插]|均线交叉|上穿.*下穿|golden cross|death cross|(?:moving average|macd) crossover"
CROSS_TEMPLATES = (
    (rf"(?:macd.*(?:{CROSS_PATTERN})|(?:{CROSS_PATTERN}).*macd|macd crossover)", len(TEMPLATES) + 1),
    (CROSS_PATTERN, len(TEMPLATES)),
)


def crossover_template(text):
    return next((i for pattern, i in CROSS_TEMPLATES if re.search(pattern, text, re.IGNORECASE)), None)


def default_config(dataset="daily"):
    return {k: v for k, v in TEMPLATES[0].items() if k != "description"} | {
        "dataset": dataset,
        "start": "2024-01-02",
        "end": "2025-12-31",
        "topK": DEFAULT_TOP_K,
        "mode": "long_short",
        **DEFAULT_SELECTION,
        "feeBps": 3,
        "rebalance": DEFAULT_REBALANCE,
        "lag": 1,
    }
