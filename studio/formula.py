"""Restricted factor expressions. No Python eval, imports, attributes or code generation."""

import ast
import keyword
import math
import operator
import re
from dataclasses import dataclass

FIELDS = ("open", "high", "low", "close", "volume", "amount", "returns", "vwap")
# Each signature accepts panels (x), panel/scalar values (v) or fixed periods (p).
FUNCTIONS = {
    "cs_rank": ("x", "截面百分位排名，按列顺序处理相同值"),
    "cs_zscore": ("x", "截面标准化"),
    "cs_demean": ("x", "减去截面均值"),
    "delay": ("xp", "向后滞后 p 期"),
    "diff": ("xp", "与 p 期前的差值"),
    "pct_change": ("xp", "过去 p 期的涨跌幅"),
    "rolling_mean": ("xp", "过去 p 期的均值"),
    "rolling_sum": ("xp", "过去 p 期的总和"),
    "rolling_std": ("xp", "过去 p 期的样本标准差"),
    "rolling_max": ("xp", "过去 p 期最大值"),
    "rolling_min": ("xp", "过去 p 期最小值"),
    "rolling_corr": ("xxp", "两个序列在窗口内的相关系数"),
    "ema": ("xp", "指数移动平均"),
    "macd": ("xppp", "MACD 柱值，依次为价格、快线、慢线和信号周期"),
    "cross_up": ("vv", "上穿，前一期不高于、当期高于另一序列或阈值"),
    "cross_down": ("vv", "下穿，前一期不低于、当期低于另一序列或阈值"),
    "rsi": ("xp", "相对强弱指标"),
    "where": ("xvv", "按条件选择第二或第三个值"),
    "abs": ("x", "绝对值"),
    "sign": ("x", "符号"),
    "log": ("x", "自然对数"),
    "sqrt": ("x", "平方根"),
    "minimum": ("vv", "逐元素取较小值"),
    "maximum": ("vv", "逐元素取较大值"),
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
NAME = re.compile(r"[a-zA-Z][a-zA-Z0-9_]{0,31}")
MAX_GRID = 256
STREAM_LIMIT = 1_000_000
MAX_AXIS = 4096


def number(value, low=-1e12, high=1e12):
    return type(value) in (float, int) and low <= value <= high and math.isfinite(value)


def check_axes(axes, *, stream=False):
    if not isinstance(axes, list) or len(axes) > 8:
        raise ValueError("最多支持 8 个参数轴")
    params = {}
    for item in axes:
        if not isinstance(item, dict):
            raise TypeError("参数轴格式无效")
        name, values = item.get("name"), item.get("values")
        if not isinstance(name, str) or not NAME.fullmatch(name) or keyword.iskeyword(name):
            raise ValueError("参数名应以英文字母开头，只含字母、数字或下划线，最长 32 位")
        if name in (*FIELDS, *FUNCTIONS, "score", "factor") or name in params:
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
        """Visit short groups of the second fixed axis across the first.

        Only change dispatch order. IDs, slices and persisted reports retain
        Cartesian order. Small tiles keep the two sets of ranks resident.
        """
        if len(self.static) == 2 and all(a[0] in self.static for a in self.axes[:2]):
            _, outer, span = self.axes[0]
            _, inner, stride = self.axes[1]
            if len(outer) > 1 and len(inner) > 16 and stride <= 32:
                if separate_layouts and (1 in outer or 1 in inner):
                    # Period one often lowers to a different set of kernels.
                    # This is only a scheduling hint. The worker still checks
                    # actual modules, buffers and arguments before every reuse.
                    def partitions(axis):
                        if 1 in axis:
                            yield [axis.index(1)]
                        yield [i for i, value in enumerate(axis) if value != 1]

                    for rows in partitions(outer):
                        for columns in partitions(inner):
                            for offset in range(0, len(columns), 16):
                                tile = columns[offset:offset + 16]
                                for i in rows:
                                    for j in tile:
                                        start = i * span + j * stride
                                        yield from range(start, start + stride)
                    return
                for offset in range(0, span, 16 * stride):
                    for i in range(len(outer)):
                        start = i * span + offset
                        yield from range(start, min(start + 16 * stride, (i + 1) * span))
                return
        yield from range(self.size)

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

    def __init__(self, code, axes, *, stream=False, signals=False):
        self.stream = stream
        self.signals = signals
        self.params = check_axes(axes, stream=stream)
        if signals and self.params.keys() & {*SIGNALS, *RISK_FIELDS}:
            raise ValueError("买卖信号与风控字段不能用作参数名，请另取参数名后赋值")
        if not isinstance(code, str) or len(code) > 4096:
            raise ValueError("策略需要 1 至 4096 个字符")
        try:
            root = ast.parse(code)
        except (SyntaxError, ValueError, RecursionError) as exc:
            raise ValueError(f"第 {getattr(exc, 'lineno', 1)} 行语法错误，请检查括号和运算符") from None
        if not root.body or len(root.body) > 32 or len(list(ast.walk(root))) > 384:
            raise ValueError("请写入有效因子，最多 32 条语句、384 个语法节点")
        self.static = set()
        self.period_params = set()
        self.steps = []
        self.risk = {}
        used = set()
        outputs = {}
        env = {key: Info(True, names=frozenset({key})) for key in FIELDS}
        env.update({key: Info(False, names=frozenset({key})) for key in self.params})
        for index, stmt in enumerate(root.body):
            final = index == len(root.body) - 1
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
                        self.fail(stmt, "请在回测配置中选择条件交易，分别输出 buy 和 sell")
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
        self.combos = Combinations(self.params, self.static)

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
        if any(not number(v, 1, 504) or int(v) != v for v in values):
            self.fail(arg, "周期必须是 1 到 504 之间的整数")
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
                elif fn.startswith("rolling_") or fn == "ema":
                    if fn in ("rolling_std", "rolling_corr") and min(periods[0]) < 2:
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
