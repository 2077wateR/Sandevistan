"""Restricted factor expressions. No Python eval, imports, attributes or code generation."""

import ast
import keyword
import math
import operator
import re
from dataclasses import dataclass
from itertools import product

FIELDS = ("open", "high", "low", "close", "volume", "amount", "returns", "vwap")
# Each signature accepts panels (x), panel/scalar values (v) or fixed periods (p).
FUNCTIONS = {
    "cs_rank": ("x", "截面百分位排名，按列顺序处理相同值"),
    "cs_rank_avg": ("x", "截面百分位排名，给并列值分配平均名次"),
    "cs_zscore": ("x", "截面标准化"),
    "cs_demean": ("x", "减去截面均值"),
    "cs_scale": ("x", "按截面绝对值之和缩放"),
    "delay": ("xp", "向后滞后 p 期"),
    "diff": ("xp", "与 p 期前的差值"),
    "pct_change": ("xp", "过去 p 期的涨跌幅"),
    "rolling_mean": ("xp", "过去 p 期的均值"),
    "rolling_sum": ("xp", "过去 p 期的总和"),
    "rolling_prod": ("xp", "过去 p 期的乘积"),
    "rolling_std": ("xp", "过去 p 期的样本标准差"),
    "rolling_max": ("xp", "过去 p 期最大值"),
    "rolling_min": ("xp", "过去 p 期最小值"),
    "rolling_corr": ("xxp", "两个序列在窗口内的相关系数"),
    "rolling_cov": ("xxp", "两个序列在窗口内的样本协方差"),
    "ts_rank": ("xp", "当前值在过去 p 期内的归一化排名"),
    "ts_argmax": ("xp", "过去 p 期内最大值的位置，从 0 开始"),
    "ts_argmin": ("xp", "过去 p 期内最小值的位置，从 0 开始"),
    "decay_linear": ("xp", "按时间递增权重计算滚动加权均值"),
    "ema": ("xp", "指数移动平均"),
    "macd": ("xppp", "MACD 柱值，依次为价格、快线、慢线和信号周期"),
    "cross_up": ("vv", "上穿，前一期不高于、当期高于另一序列或阈值"),
    "cross_down": ("vv", "下穿，前一期不低于、当期低于另一序列或阈值"),
    "rsi": ("xp", "相对强弱指标"),
    "where": ("xvv", "按条件选择第二或第三个值"),
    "finite_or_zero": ("x", "将缺失和无穷值替换为零"),
    "finite_or": ("xv", "用指定值替换缺失和无穷值"),
    "abs": ("x", "绝对值"),
    "sign": ("x", "符号"),
    "log": ("x", "自然对数"),
    "sqrt": ("x", "平方根"),
    "minimum": ("vv", "逐元素取较小值"),
    "maximum": ("vv", "逐元素取较大值"),
    "pow_value": ("vv", "逐元素求幂"),
    "eq": ("vv", "逐元素比较是否相等"),
    "gt": ("vv", "逐元素比较是否大于"),
    "ge": ("vv", "逐元素比较是否大于等于"),
    "lt": ("vv", "逐元素比较是否小于"),
    "le": ("vv", "逐元素比较是否小于等于"),
    "logical_and": ("vv", "逐元素逻辑与"),
    "logical_or": ("vv", "逐元素逻辑或"),
    "logical_not": ("x", "逐元素逻辑非"),
}
BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_,
}
RISK_FIELDS = ("stop_loss", "take_profit", "max_hold_days")
SIGNALS = ("buy", "sell")
PORTFOLIOS = {
    "long_top_k": ("top_k", ("k",)),
    "long_short": ("long_short", ("long_pct", "short_pct")),
}
DEFAULT_REBALANCE = 5
NAME = re.compile(r"[a-zA-Z][a-zA-Z0-9_]{0,31}")
MAX_GRID = 256
STREAM_LIMIT = 1_000_000
MAX_AXIS = 4096


def number(value, low=-1e12, high=1e12):
    return type(value) in (float, int) and low <= value <= high and math.isfinite(value)


def check_axes(axes, *, stream=False, registered=False):
    if not isinstance(axes, list) or len(axes) > 8:
        raise ValueError("最多支持 8 个参数轴")
    params = {}
    for item in axes:
        if not isinstance(item, dict):
            raise TypeError("参数轴格式无效")
        name, values = item.get("name"), item.get("values")
        if not isinstance(name, str) or not NAME.fullmatch(name) or keyword.iskeyword(name):
            raise ValueError("参数名应以英文字母开头，只含字母、数字或下划线，最长 32 位")
        if name in (*FIELDS, "score", "factor") or (not registered and name in FUNCTIONS) or name in params:
            raise ValueError(f"参数名 {name} 重复或与已有字段冲突")
        if not isinstance(values, list) or not values or any(not number(v) for v in values):
            raise ValueError(f"{name} 需要有限数值，绝对值不超过 10¹²")
        if len(set(values)) != len(values):
            raise ValueError(f"{name} 包含重复值")
        params[name] = values
    limit = STREAM_LIMIT if stream else MAX_GRID
    if math.prod(map(len, params.values())) > limit:
        raise ValueError(f"单次最多支持 {limit} 组，请缩小参数范围")
    if any(len(axis) > MAX_AXIS for axis in params.values()):
        raise ValueError(f"单个参数最多支持 {MAX_AXIS} 个取值")
    return params


class Combinations:
    """Random access in Cartesian product order without allocating the product."""

    def __init__(self, params, static=()):
        self.axes = []
        self.size = math.prod(map(len, params.values()))
        stride = self.size
        for name, values in params.items():
            stride //= len(values)
            self.axes.append((name, values, stride))
        self.static = frozenset(static)
        # Adjacent weights after the last fixed period share one CUDA grid.
        self.group_size = next((step for name, _, step in reversed(self.axes) if name in self.static), 1)

    def blocks(self, *, separate_layouts=False):
        """Visit compatible period layouts together, preserving Cartesian IDs."""
        fixed = [axis for axis in self.axes if axis[0] in self.static]
        stride = self.group_size
        if len(fixed) < 2 or (not separate_layouts and stride > 32):
            yield from range(self.size)
            return

        def partitions(axis):
            # Period one often lowers to different kernels. This is only
            # a hint. The worker still verifies each complete program layout.
            _, values, step = axis
            offsets = range(0, len(values) * step, step)
            if separate_layouts and 1 in values:
                special = values.index(1) * step
                yield (special,)
                if len(values) > 1:
                    yield tuple(i for i in offsets if i != special)
            else:
                yield offsets

        # Share the 16 hot inner periods across all inner axes, leaving
        # room in the worker's bounded cache for the changing outer branch.
        # product() pools individual axes, never the Cartesian grid.
        tile = 16 // (len(fixed) - 1)
        last = self.axes.index(fixed[-1])
        scalars = [range(0, len(values) * step, step)
                   for name, values, step in self.axes[:last] if name not in self.static]
        for outer, *inner in product(*(partitions(axis) for axis in fixed)):
            for starts in product(*(range(0, len(axis), tile) for axis in inner)):
                chunks = [axis[i:i + tile] for axis, i in zip(inner, starts, strict=True)]
                for offsets in product(outer, *chunks, *scalars):
                    start = sum(offsets)
                    yield from range(start, start + stride)

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        if not 0 <= index < self.size:
            raise IndexError(index)
        return {name: values[index // stride % len(values)] for name, values, stride in self.axes}


@dataclass(frozen=True)
class Info:
    panel: bool
    warmup: int = 0
    names: frozenset = frozenset()
    depth: int = 0
    size: int = 1


class Formula:
    """Validate a restricted expression and lower its AST to a Sandevistan GPU graph."""

    def __init__(self, code, axes, *, stream=False, signals=False, infer_strategy=False, registered=False):
        self.stream = stream
        self.registered = registered
        self.params = check_axes(axes, stream=stream, registered=registered)
        if not isinstance(code, str) or len(code) > 4096:
            raise ValueError("策略需要 1 至 4096 个字符")
        try:
            root = ast.parse(code)
        except (SyntaxError, ValueError, RecursionError) as exc:
            raise ValueError(f"第 {getattr(exc, 'lineno', 1)} 行语法错误，请检查括号和运算符") from None
        if not root.body or len(root.body) > 32 or len(list(ast.walk(root))) > 384:
            raise ValueError("请写入有效因子，最多 32 条语句、384 个语法节点")
        assignments = [
            (stmt.targets[0].id, stmt)
            for stmt in root.body
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)
        ]
        declarations = [
            stmt for name, stmt in assignments
            if name == "portfolio" and (
                stmt is root.body[-1] or (
                    isinstance(stmt.value, ast.Call) and isinstance(stmt.value.func, ast.Name)
                    and stmt.value.func.id in PORTFOLIOS
                )
            )
        ]
        body = root.body
        self.portfolio = {}
        self.portfolio_node = declarations[0] if declarations else None
        self.portfolio_score = None
        if self.portfolio_node is not None:
            if len(declarations) != 1 or self.portfolio_node is not body[-1]:
                self.fail(self.portfolio_node, "portfolio 必须是最后一条语句且只能定义一次")
            if "portfolio" in self.params:
                self.fail(self.portfolio_node, "portfolio 不能用作网格参数名")
            self.portfolio, self.portfolio_score = self._portfolio(self.portfolio_node.value)
            signals = False
            if self.portfolio_score is None:
                body = body[:-1]
                if not body:
                    self.fail(self.portfolio_node, "请在 portfolio 中传入因子或在前面定义 score")
            else:
                body = [*body[:-1], ast.copy_location(ast.Expr(value=self.portfolio_score), self.portfolio_node)]
        elif infer_strategy:
            outputs = {name for name, _ in assignments}
            ranked = bool(outputs & {"score", "factor"}) or isinstance(body[-1], ast.Expr)
            signals = signals or (not ranked and bool(outputs.intersection(SIGNALS)))
        self.signals = signals
        if signals and self.params.keys() & {*SIGNALS, *RISK_FIELDS}:
            raise ValueError("买卖信号与风控字段不能用作参数名，请另取参数名后赋值")
        self.static = set()
        self.period_params = set()
        self.steps = []
        self.risk = {}
        used = set()
        outputs = {}
        env = {key: Info(True, names=frozenset({key})) for key in FIELDS}
        env.update({key: Info(False, names=frozenset({key})) for key in self.params})
        for index, stmt in enumerate(body):
            final = index == len(body) - 1
            if (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
            ):
                name = stmt.targets[0].id
                if not NAME.fullmatch(name) or name in (*FIELDS, *FUNCTIONS, *self.params):
                    self.fail(stmt, f"变量名 {name} 无效或已被占用")
                if signals and name in ("score", "factor"):
                    self.fail(stmt, "条件交易请分别输出 buy 和 sell，无需 score")
                if signals and name in RISK_FIELDS:
                    if name in self.risk:
                        self.fail(stmt, "风控字段不能重复赋值")
                    self.risk[name] = self._risk(name, stmt.value, used)
                    continue
                if signals and name in outputs:
                    self.fail(stmt, "买卖信号不能重复赋值")
                if not signals and final and name not in ("score", "factor"):
                    if name in (*SIGNALS, *RISK_FIELDS):
                        self.fail(stmt, "条件交易需要分别定义 buy 和 sell 两条行情条件")
                    self.fail(stmt, "请用 score = ... 输出因子，或以单个表达式结尾")
            elif not signals and final and isinstance(stmt, ast.Expr):
                name = "score"
            else:
                self.fail(stmt, "仅支持变量赋值及最终的因子表达式")
            info = self._inspect(stmt.value, env)
            if not info.panel:
                self.fail(stmt, "赋值或输出必须包含行情序列，参数请在网格中设置")
            env[name] = info
            self.steps.append((name, stmt.value))
            if signals and name in SIGNALS:
                outputs[name] = info
        if signals:
            if len(outputs) != 2:
                raise ValueError("条件交易需要分别定义 buy 和 sell 两条行情条件")
            for output in outputs.values():
                used.update(output.names)
            self.warmup = max(output.warmup for output in outputs.values())
        else:
            used.update(info.names)
            self.warmup = info.warmup
        for key in self.params:
            if key not in used:
                raise ValueError(f"参数 {key} 未用于输出，请在公式中使用或移除该参数")
        self.fields = [
            key
            for key in FIELDS
            if any(isinstance(node, ast.Name) and node.id == key for node in ast.walk(root))
        ]
        if self.registered:
            self.static.update(self.params)
        self.combos = Combinations(self.params, self.static)

    def _portfolio(self, node):
        if not (
            isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in PORTFOLIOS and len(node.args) <= 1
        ):
            self.fail(node, "portfolio 请使用 long_top_k(...) 或 long_short(...)")
        mode, required = PORTFOLIOS[node.func.id]
        options = {}
        for arg in node.keywords:
            if (
                arg.arg not in (*required, "rebalance_every") or arg.arg in options
                or not isinstance(arg.value, ast.Constant)
            ):
                self.fail(arg, "portfolio 参数需使用对应的关键字和固定数值")
            options[arg.arg] = arg.value.value
        if not options.keys() >= set(required):
            self.fail(node, f"{node.func.id} 需要参数 {', '.join(required)}")
        rebalance = options.get("rebalance_every", DEFAULT_REBALANCE)
        if type(rebalance) is not int or not 1 <= rebalance <= 252:
            self.fail(node, "rebalance_every 应为 1 至 252 之间的整数")
        if mode == "top_k":
            k = options["k"]
            if type(k) is not int or not 1 <= k <= 10000:
                self.fail(node, "k 应为 1 至 10000 之间的整数")
            selection = {"topK": k}
        else:
            long, short = (options[key] for key in required)
            if any(not number(v, 0.0001, 0.9999) or round(v, 4) != v for v in (long, short)):
                self.fail(node, "long_pct 和 short_pct 应为 0.0001 至 0.9999 的小数，最多四位小数")
            if round(long * 10000) + round(short * 10000) > 10000:
                self.fail(node, "做多和做空比例之和不能超过 100%")
            selection = {"longPct": round(long * 100, 2), "shortPct": round(short * 100, 2)}
        return {"mode": mode, "rebalance": rebalance, **selection}, node.args[0] if node.args else None

    def _risk(self, name, node, used):
        if isinstance(node, ast.Name) and node.id in self.params:
            value = node.id
            values = self.params[value]
            used.add(value)
            if name == "max_hold_days":
                self.period_params.add(value)
        elif isinstance(node, ast.Constant):
            value = node.value
            values = [value]
        else:
            self.fail(node, "风控字段请填写非负数或参数网格中的参数名")
        for v in values:
            if name == "max_hold_days":
                if not number(v, 0, 1_000_000) or int(v) != v:
                    self.fail(node, "max_hold_days 需要 0 到 1000000 的整数，0 表示不限")
            elif name == "stop_loss":
                if not number(v, 0, 1):
                    self.fail(node, "stop_loss 需要 0 到 1 的小数，0 表示关闭")
            elif not number(v, 0):
                self.fail(node, "take_profit 需要非负数，0 表示关闭")
        return value

    def risk_values(self, index):
        params = self.combos[index]
        values = (self.risk.get(k, 0) for k in RISK_FIELDS)
        return tuple(params[v] if isinstance(v, str) else v for v in values)

    @staticmethod
    def fail(node, message):
        raise ValueError(f"第 {node.lineno} 行 · {message}")

    def _periods(self, arg, *, dynamic=False):
        if isinstance(arg, ast.Constant):
            values = [arg.value]
        elif isinstance(arg, ast.Name) and arg.id in self.params:
            self.period_params.add(arg.id)
            if not dynamic:
                self.static.add(arg.id)
            values = self.params[arg.id]
        elif isinstance(arg, ast.Name):
            self.fail(arg, f"未定义 {arg.id} 周期，请在参数网格中添加同名参数或填写正整数")
        else:
            self.fail(arg, "周期需要填写正整数或网格参数名")
        maximum = 2001 if self.registered else 504
        if any(not number(v, 1, maximum) or int(v) != v for v in values):
            self.fail(arg, f"周期必须是 1 到 {maximum} 之间的整数")
        return [int(v) for v in values]

    def _inspect(self, n, env):
        delta = 0
        if isinstance(n, ast.Name):
            if n.id not in env:
                self.fail(n, f"未定义 {n.id}，请先赋值或在参数网格中添加")
            return env[n.id]
        if isinstance(n, ast.Constant) and number(n.value):
            return Info(False)
        if isinstance(n, ast.BinOp) and type(n.op) in BINARY:
            args = [n.left, n.right]
        elif isinstance(n, ast.Compare) and len(n.ops) == 1 and type(n.ops[0]) in BINARY:
            args = [n.left, n.comparators[0]]
        elif isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.Invert)):
            args = [n.operand]
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in FUNCTIONS:
            fn = n.func.id
            sig = FUNCTIONS[fn][0]
            if n.keywords or len(n.args) != len(sig):
                self.fail(n, f"{fn} 需要 {len(sig)} 个位置参数")
            args = n.args
            dynamic = self.signals and fn in ("ema", "rsi", "macd")
            periods = [self._periods(arg, dynamic=dynamic) for arg, role in zip(args, sig) if role == "p"]
            if fn in ("cross_up", "cross_down"):
                delta = 1
            if periods:
                delta = max(periods[0])
                if fn == "macd":
                    if max(periods[0]) > min(periods[1]) and ast.dump(args[1]) != ast.dump(args[2]):
                        self.fail(n, "MACD 每个组合都应满足快线周期 ≤ 慢线周期")
                    delta = max(periods[1]) + max(periods[2]) - 2
                elif fn.startswith(("rolling_", "ts_")) or fn in ("ema", "decay_linear"):
                    if fn in ("rolling_std", "rolling_cov", "rolling_corr") and min(periods[0]) < 2:
                        self.fail(n, f"{fn} 的周期至少为 2")
                    delta -= 1
        else:
            self.fail(n, "仅支持行情字段、数字、网格参数、算术、比较和算子库中的函数")
        children = [self._inspect(a, env) for a in args]
        if (isinstance(n, (ast.BinOp, ast.UnaryOp))
                and isinstance(n.op, (ast.BitAnd, ast.BitOr, ast.Invert))
                and not all(c.panel for c in children)):
            self.fail(n, "逻辑运算需使用行情条件，比较条件请加括号")
        if isinstance(n, ast.Call) and (
            not any(c.panel for c in children)
            or any(role == "x" and not c.panel for c, role in zip(children, sig))
        ):
            self.fail(n, f"{fn} 需要行情序列作为输入")
        depth = max(c.depth for c in children) + 1
        size = sum(c.size for c in children) + 1
        if depth > 32 or size > 1024:
            self.fail(n, "表达式过于复杂，请简化嵌套")
        return Info(
            any(c.panel for c in children),
            max(c.warmup for c in children) + delta,
            frozenset.union(*(c.names for c in children)),
            depth,
            size,
        )

    def build(self, inputs, params, call):
        env = {**inputs, **params}
        for key, node in self.steps:
            try:
                env[key] = _build_node(node, env, call)
            except (TypeError, ValueError, ArithmeticError) as exc:
                self.fail(node, str(exc))
        if self.signals:
            # A single signed panel keeps one graph and gives an exit priority
            # over a simultaneous entry, including while the account is flat.
            return call("where", _positive(env["sell"]), -1, call("where", _positive(env["buy"]), 1, 0))
        return env[self.steps[-1][0]]

    def runtime_periods(self):
        """Validate bounded axes for the opt-in scalar-period execution plan."""
        from sandevistan._runtime_period import RuntimePeriod, RuntimeScalar

        supported = {"delay": 1, "pct_change": 1, "rolling_mean": 1, "rolling_corr": 2}
        if self.registered:
            supported.update(rolling_std=2, rolling_cov=2, rolling_prod=2, rolling_sum=1,
                             rolling_min=1, rolling_max=1, decay_linear=1, ts_rank=1, ts_argmax=1, ts_argmin=1)
        if (not self.stream or self.signals or not self.static
                or not self.period_params.issubset(self.static)):
            raise ValueError("运行时周期只支持使用固定窗口算子的流式组合回测")
        for _, expression in self.steps:
            valid_uses = set()
            for node in ast.walk(expression):
                if not isinstance(node, ast.Call) or node.func.id not in supported:
                    continue
                period = node.args[-1]
                if isinstance(period, ast.Name) and period.id in self.params:
                    if min(self.params[period.id]) < supported[node.func.id]:
                        self.fail(period, "运行时周期低于该算子支持的最小值")
                    valid_uses.add(id(period))
            for node in ast.walk(expression):
                if (not self.registered and isinstance(node, ast.Name) and node.id in self.static
                        and id(node) not in valid_uses):
                    self.fail(node, "运行时周期仅支持 delay、pct_change、rolling_mean 和 rolling_corr 的窗口位置")
        if any(type(value) is not int for key in self.period_params for value in self.params[key]):
            raise ValueError("运行时周期参数值必须为整数")
        return tuple(
            (RuntimePeriod if name in self.period_params else RuntimeScalar)(name, min(axis), max(axis))
            for name, axis in self.params.items() if name in self.static
        )


def _positive(value):
    # Match signal_backtest on raw numeric conditions, including NaN/Inf.
    return (value > 0) & (value < math.inf)


def _build_node(n, env, call):
    """Build a validated node without capturing GPU inputs in a recursive closure."""
    if isinstance(n, ast.Name):
        return env[n.id]
    if isinstance(n, ast.Constant):
        return n.value
    if isinstance(n, ast.UnaryOp):
        value = _build_node(n.operand, env, call)
        if isinstance(n.op, ast.Invert):
            # Preserve non-finite inputs through negation, including ~~x.
            finite = (value > -math.inf) & (value < math.inf)
            return call("where", finite, value <= 0, value)
        return -value
    if isinstance(n, ast.BinOp):
        left, right = _build_node(n.left, env, call), _build_node(n.right, env, call)
        if isinstance(n.op, (ast.BitAnd, ast.BitOr)):
            left, right = _positive(left), _positive(right)
        return BINARY[type(n.op)](left, right)
    if isinstance(n, ast.Compare):
        return BINARY[type(n.ops[0])](_build_node(n.left, env, call), _build_node(n.comparators[0], env, call))
    fn = n.func.id
    args = []
    for arg, kind in zip(n.args, FUNCTIONS[fn][0]):
        value = _build_node(arg, env, call)
        args.append(int(value) if kind == "p" and isinstance(value, (float, int)) else value)
    return call(fn, *args)
