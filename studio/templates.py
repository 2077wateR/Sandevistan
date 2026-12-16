"""Runnable examples for the editor and the assistant."""


def example(name, description, code, **axes):
    return {
        "name": name,
        "description": description,
        "code": code,
        "axes": [{"name": k, "values": values} for k, values in axes.items()],
    }


TEMPLATES = [
    example(
        "量价反转策略",
        "结合短期反转与相对成交量，降低放量标的的权重。",
        """# 计算短期反转因子
ret = pct_change(close, window)
rev = -cs_rank(ret)

# 计算相对成交量
vol = volume / rolling_mean(volume, period)

# 合成量价信号
score = rev - weight * cs_rank(vol)""",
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


DEFAULT_SELECTION = {"longPct": 20, "shortPct": 20}


def default_config(dataset="daily"):
    return {k: v for k, v in TEMPLATES[0].items() if k != "description"} | {
        "dataset": dataset,
        "start": "2024-01-02",
        "end": "2025-12-31",
        "topK": 50,
        "mode": "long_short",
        **DEFAULT_SELECTION,
        "feeBps": 3,
        "rebalance": 5,
        "lag": 1,
    }
