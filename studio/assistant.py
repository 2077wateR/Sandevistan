"""Offline GPU semantic routing and auditable, user-applied editing proposals."""

import ast
import gzip
import json
import math
import re
import sys
from functools import lru_cache
from http.client import HTTPException
from pathlib import Path
from threading import Lock
from time import monotonic
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from . import ai_settings, stream_store
from .engine import portfolio_patch, validate
from .formula import FIELDS, FUNCTIONS, MAX_AXIS, STREAM_LIMIT
from .jobs import encode, run_path
from .records import file_lock
from .templates import ALL_TEMPLATES, DEFAULT_SELECTION, crossover_template

LOCAL = Path(__file__).parent / ".local"
MODEL = LOCAL / "bge-small-zh-v1.5"
INTENTS = {
    # A nearest-neighbour bank needs non-task examples too. The similarity
    # threshold alone cannot separate short conversation from a report request.
    "help": ["你好", "在吗", "你能做什么", "你是谁", "谢谢你", "聊聊天", "我需要帮助", "hello"],
    "analysis": [
        "帮我解读本次回测结果",
        "这套策略表现怎么样",
        "评估当前组合的风险和收益",
        "分析最大回撤与夏普",
        "这条净值曲线有什么问题",
        "看看本次收益情况",
        "最大回撤发生在什么时候",
    ],
    "best": [
        "哪组参数最好",
        "选出夏普最高的组合",
        "帮我找最小回撤的参数",
        "用最佳组合的参数",
        "选出回撤最小的组合",
    ],
    "grid": ["帮我优化参数网格", "调整网格搜索范围", "给窗口多加几个值", "推荐一组稳健的参数范围"],
    "check": ["检查并解释当前策略代码", "我的因子写对了吗", "解释这段公式的含义", "帮我排查策略中的问题"],
    "settings": ["怎么设置交易成本持仓和调仓周期", "修改回测时间区间", "在哪儿上传我的行情数据"],
    "devices": ["添加远程显卡", "怎么更换本地GPU", "看看可以用的计算资源", "连接另一台机器"],
    "run": ["请开始运行回测", "执行当前策略", "跑一下网格测试"],
    "history": ["查找以往的回测记录", "打开历史报告"],
    "ic": ["解释IC和Rank IC", "因子预测能力和有效性如何", "什么是信息系数", "分析因子表现"],
    "export": ["导出所有网格结果", "下载回测记录为表格"],
    "template0": ["生成量价反转策略", "写一个量价结合的因子"],
    "template1": ["写一个双均线动量策略", "均线金叉选股", "快慢均线交叉趋势策略"],
    "template2": ["写一个低波动因子", "偏好波动小的股票", "我要防御型低波动率策略"],
    "template3": ["生成MACD策略", "指数均线异同移动平均线"],
    "template4": ["用RSI捕捉超卖反弹", "相对强弱反转策略", "写个RSI策略"],
    "template5": ["编写价格动量因子", "追踪前期表现强势的股票", "帮我设计趋势跟随因子"],
}
MODEL_LOCK = Lock()


def _social(text):
    """Only match a complete message. '你好，帮我回测当前策略' still carries a task."""
    phrase = re.sub(r"[\s，,。.!！?？~～…、]+", "", text.casefold())
    if re.fullmatch(
        r"(?:(?:你好|您好|你们好|嗨|哈喽|哈啰|在吗|在不在|早安|早上好|上午好|中午好|下午好|晚上好)[呀啊哇嘛吗]?|"
        r"hello|hi|hey|こんにちは|こんばんは|안녕하세요|안녕|👋)(?:👋|🙂|😊)?",
        phrase,
    ):
        return "你好！我是 Sandevistan 助手。今天想聊点什么？"
    if phrase in {
        "谢谢",
        "谢谢你",
        "好的谢谢",
        "多谢",
        "辛苦了",
        "thanks",
        "thankyou",
        "ありがとう",
        "감사합니다",
    }:
        return "不客气！"
    if phrase in {
        "你是谁",
        "你能做什么",
        "你会做什么",
        "你有什么功能",
        "你能干什么",
        "你能帮我做什么",
        "whoareyou",
    }:
        return "我是 Sandevistan 助手。可以聊策略、查看行情、回测公式，也能调用 RD-Agent 研究新策略。输入 /skills 查看技能。"
    return None


def options(profile=None):
    return {
        "local": bool((MODEL / "model.safetensors").is_file()),
        **(profile or ai_settings.current()).public(),
    }


@lru_cache(maxsize=1)
def _model():
    # Optional packages live in Studio's private directory, outside the project's venv.
    if (LOCAL / "python").is_dir():
        sys.path.append(str(LOCAL / "python"))
    import torch
    from transformers import AutoModel, AutoTokenizer

    if not torch.cuda.is_available():
        raise ValueError("本地语义模型需要可用的 CUDA 显卡")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    encoder = AutoModel.from_pretrained(MODEL, local_files_only=True, use_safetensors=True).to("cuda").eval()

    @torch.inference_mode()
    def embed(texts):
        tokens = tokenizer(texts, padding=True, truncation=True, max_length=256, return_tensors="pt").to(
            "cuda"
        )
        output = encoder(**tokens).last_hidden_state[:, 0]
        return torch.nn.functional.normalize(output)

    labels = [key for key, examples in INTENTS.items() for _ in examples]
    examples = [t for lines in INTENTS.values() for t in lines]
    return embed, embed(examples), labels


def classify(text):
    with MODEL_LOCK:
        try:
            embed, bank, labels = _model()
        except (ImportError, OSError) as exc:
            raise ValueError("请安装本地模型依赖，然后重启服务") from exc
        scores = (embed([text]) @ bank.T).squeeze(0)
        value, index = scores.max(0)
        return labels[int(index)] if float(value) >= 0.53 else "help"


def _context(body):
    identifier = body.get("runId")
    if not identifier:
        return None, None
    index = body.get("rangeIndex", 0)
    path = run_path(identifier)
    try:
        if path.with_suffix(".sqlite").is_file():
            with stream_store.reader(path.with_suffix(".sqlite")) as db:
                run = stream_store.report(db)
                if type(index) is not int or not 0 <= index < len(run["counts"]):
                    raise ValueError("报告中没有所选时段，请重新选择")
                if not run["counts"][index]:
                    return None, None
                if index:
                    run.update(run["extraResults"][index - 1])
                    run["rangeIndex"] = index
                selected = body.get("rowId")
                if selected is None:
                    selected = stream_store.page(db, {"window": index, "limit": 1})["rows"][0]["id"]
                row = stream_store.detail(db, index, selected)
                return run, row
        with file_lock, gzip.open(path.with_suffix(".gz"), "rb") as file:
            run = json.load(file)
    except FileNotFoundError:
        return None, None
    if type(index) is not int or not 0 <= index <= len(run.get("extraResults", [])):
        raise ValueError("报告中没有所选时段，请重新选择")
    if index:
        run.update(run["extraResults"][index - 1])
        run["rangeIndex"] = index
    row = next((r for r in run["rows"] if r["id"] == body.get("rowId")), run["rows"][0])
    return run, row


def _pct(value):
    return f"{value:.2%}" if value is not None else "无有效值"


def _num(value, digits=4):
    return f"{value:.{digits}f}" if value is not None else "无有效值"


def _performance(action, text, run, row):
    if row is None:
        return {
            "text": "还没有可供分析的报告。请先运行回测，或从记录里打开一次已完成的回测。",
            "target": "history",
        }
    period = f"{run['baseDate']} 至 {run['dates'][-1]}，" if run.get("extraResults") else ""
    prefix = f"《{run['config']['name']}》组合 #{row['id'] + 1}，{period}共 {len(run['dates'])} 个结算日。\n"
    if run.get("mining") and period:
        number = run.get("rangeIndex")
        label = f"研究期 {number}" if number else "留出期"
        prefix = (
            f"《{run['config']['name']}》研究期排名 #{run['mining']['rank']}，"
            f"{label} {period}共 {len(run['dates'])} 个结算日。\n"
        )
    m = row["metrics"]
    if run["config"].get("mode") == "signals" and (
        action == "ic" or re.search("交易|平仓|胜率|盈亏比|成交", text) and action != "best"
    ):
        return {
            "text": prefix + f"已平仓 {int(m['trade_count'])} 笔，交易胜率 {_pct(m['trade_win_rate'])}，"
            f"盈亏比 {_num(m['payoff_ratio'], 2)}，期末持仓 {int(m['open_positions'])} 个。"
            "条件交易按每只标的的买卖信号回测，不计算截面 IC。",
            "target": "trades",
        }
    if action == "ic":
        return {
            "text": prefix + f"平均 IC 为 {_num(m['ic_mean'])}，Rank IC 为 {_num(m['rank_ic_mean'])}，"
            f"ICIR 为 {_num(m['icir'])}，IC 胜率为 {_pct(m['ic_win_rate'])}。"
            "IC 衡量因子分数与下一期收益的截面相关性，Rank IC 比较排序。建议按年份检查方向是否一致。",
            "target": "ic",
        }
    if action == "best":
        field, label = ("sharpe", "夏普比率")
        if run["config"].get("mode") == "signals" and "胜率" in text:
            field, label = ("trade_win_rate", "交易胜率")
        elif "回撤" in text:
            field, label = "max_drawdown", "最大回撤"
        elif "收益" in text:
            field, label = "total", "累计收益"
        rows = run["rows"]
        if run.get("paged"):
            with stream_store.reader(run_path(run["id"]).with_suffix(".sqlite")) as db:
                rows = stream_store.page(db, {
                    "field": field, "limit": 1, "window": run.get("rangeIndex", 0),
                    "direction": "ascending" if field == "max_drawdown" else "descending",
                })["rows"]
        available = [r for r in rows if r["metrics"][field] is not None]
        if not available:
            return {"text": f"当前报告没有有效的{label}，请检查区间和因子输出。"}
        best = (min if field == "max_drawdown" else max)(available, key=lambda r: r["metrics"][field])
        val = best["metrics"][field]
        params = "、".join(f"{k} = {v}" for k, v in best["params"].items())
        return {
            "text": f"{period}按{label}排序，组合 #{best['id'] + 1} 排在首位，{label}为 "
            f"{f'{val:.2f}' if field == 'sharpe' else _pct(val)}。{params}\n"
            "这是样本内筛选结果，建议另选未参与筛选的时段复测。",
            "target": "select",
            "rowId": best["id"],
        }
    low = row["curves"]["draw"].index(min(row["curves"]["draw"]))
    gain = row["curves"]["gain"]
    peak = max(range(low + 1), key=gain.__getitem__)
    peak_date = run["dates"][peak] if gain[peak] > 0 else run["baseDate"]
    benchmark = run.get("benchmark")
    reference = f"，同期等权基准 {_pct(benchmark['gain'][-1])}" if benchmark else ""
    return {
        "text": prefix + f"累计收益 {_pct(m['total'])}{reference}。"
        f"年化收益 {_pct(m['annual_return'])}，夏普比率 {_num(m['sharpe'], 2)}。\n"
        f"最大回撤 {_pct(-m['max_drawdown'] if m['max_drawdown'] else m['max_drawdown'])}，从 {peak_date} 到 {run['dates'][low]}。"
        f"日均双边换手 {_pct(m['avg_turnover'])}。可提高费率做敏感性测试，检查收益对成本的依赖。",
        "target": "draw",
    }


def _edits(text, axes):
    """Collect independent, explicit changes in one reviewable proposal."""
    changes = {}
    for key, pattern in (
        (
            "rebalance",
            r"(?:每隔?|调仓周期\s*(?:改为|改成|设为|调整为|为)?)\s*(\d+)\s*(?:个)?(?:交易)?[天日]",
        ),
        (
            "topK",
            r"(?:top\s*k?|持仓(?:数量|数)?|持有|选取|买入)\s*(?:设置为|改为|设为|调整为|为|=)?\s*(\d+)",
        ),
        ("feeBps", r"(\d+(?:\.\d+)?)\s*(?:bp[s]?|基点|个基点)"),
        ("lag", r"滞后\s*(?:设置为|改为|设为|调整为|为|=)?\s*([01])\s*(?:个)?(?:交易)?[天日]"),
    ):
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            changes[key] = float(match[1]) if key == "feeBps" else int(match[1])
    for key, side in (("longPct", r"做多(?:比例|前)|long\s+top"), ("shortPct", r"做空(?:比例|后)|short\s+bottom")):
        match = re.search(
            rf"(?:{side})\s*(?:改为|改成|设为|调整为|为|=)?\s*(\d+(?:\.\d+)?)\s*[%％]", text, re.IGNORECASE,
        )
        if match:
            changes[key] = float(match[1])
    if "longPct" in changes or "shortPct" in changes:
        changes.pop("topK", None)
        changes["mode"] = "long_short"
    elif "topK" in changes:
        changes["mode"] = "top_k"
    elif re.search(r"改成五分组|五分组多空", text):
        changes.update(mode="long_short", longPct=20, shortPct=20)
    elif re.search(r"切换到多空|使用多空|按比例多空", text):
        changes["mode"] = "long_short"
    dates = re.search(r"(\d{4}-\d\d-\d\d)\s*(?:至|到|~|—)\s*(\d{4}-\d\d-\d\d)", text)
    if dates:
        changes.update(start=dates[1], end=dates[2])
    adjusted = []
    for axis in axes:
        name = axis["name"]
        number = r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)"
        match = re.search(
            r"(?<![a-zA-Z0-9_])" + re.escape(name) + r"\s*(?:设置为|改成|改为|设为|调整为|=|为)\s*"
            rf"({number}(?:\s*[,，、]\s*{number})*)",
            text,
            re.IGNORECASE,
        )
        if match:
            values = [float(v) for v in re.split("[,，、]", match[1])]
            adjusted.append(dict(axis, values=values))
        else:
            adjusted.append(axis)
    if adjusted != axes:
        changes["axes"] = adjusted
    return changes


def _template_proposal(text, index, mode=None):
    template = ALL_TEMPLATES[index]
    patch = {k: template[k] for k in ("name", "code", "axes")}
    label = {2: "低波动", 4: "(?:RSI|相对强弱)", 5: "(?:价格)?动量"}.get(index)
    if label:
        period = re.search(r"(\d+)\s*(?:个)?(?:交易)?[天日]\s*的?\s*" + label, text, re.IGNORECASE)
        if period:
            patch["axes"] = [
                dict(axis, values=[int(period[1])]) if i == 0 else axis
                for i, axis in enumerate(patch["axes"])
            ]
    if template.get("mode") == "signals":
        patch.update(mode="signals", rebalance=1)
    elif mode == "signals":
        patch.update(mode="long_short")
    patch.update(_edits(text, patch["axes"]))
    return {"text": template["description"] + " 可在副本中试用，保留原策略。", "patch": patch, "new": True}


def _grid(cfg):
    formula = validate(cfg, stream=True)
    if not formula.params:
        return {"text": "公式还没有网格轴。可将窗口数字改成 window，再添加同名参数。", "target": "grid"}
    axes = []
    for name, values in formula.params.items():
        keys = sorted(values)
        if len(keys) >= 2:
            value = (keys[-1] + keys[0]) / 2
            if value in keys:
                value = (keys[0] + keys[1]) / 2
        else:
            value = keys[0] * 1.5 or 1
        value = round(value) if name in formula.period_params else round(value, 6)
        if value not in keys:
            keys = sorted([*keys, value])
        axes.append({"name": name, "values": keys})
    count = math.prod(len(a["values"]) for a in axes)
    if count <= len(formula.combos) or count > STREAM_LIMIT or any(len(a["values"]) > MAX_AXIS for a in axes):
        return {
            "text": "当前网格不适合整体加密，建议先减少一个维度的候选值，再在相邻窗口间补点。",
            "target": "grid",
        }
    return {
        "text": f"建议在现有取值间补点，组合从 {len(formula.combos)} 组增加到 {count} 组。"
        "比较相邻参数的表现，检查是否只有单个尖峰。",
        "patch": {"axes": axes},
    }


def local_reply(text, cfg, run, row):
    edits = _edits(text, cfg.get("axes", []))
    cross = crossover_template(text)
    if (cross is not None and re.search("写|生成|创建|设计|新建|做一个|来一个|create|write", text, re.IGNORECASE)
            and not re.search("解释|检查|分析", text)):
        return _template_proposal(text, cross, cfg.get("mode"))
    if row and run["config"].get("mode") == "signals" and re.search("交易胜率|盈亏比|平仓笔数|成交明细", text):
        return _performance("best" if re.search("最高|最好", text) else "analysis", text, run, row)
    if (
        not edits
        and not re.search(
            r"因子|策略|回测|组合|收益|风险|回撤|净值|夏普|调仓|持仓|持有|费率|费用|成本|基点|滞后|"
            r"参数|网格|窗口|代码|表达式|公式|指标|动量|反转|均线|波动|股|信号|成交|量价|"
            r"显卡|计算|节点|记录|历史|热[力]?图|报告|下载|导出|交易|数据|行情|上传|时段|周期|"
            r"信息系数|\b(?:bp|gpu|ic|icir|macd|rsi|csv|top|rank)\b",
            text,
            re.IGNORECASE,
        )
        and not (row and re.search("分析|解读|表现|怎么样", text))
    ):
        return {"text": "本机助手可以查询、回测和研究策略。要自由问答，请在输入框下选择 API 模型。"}
    action = classify(text)
    if re.search("显卡|GPU|计算资源|节点", text, re.IGNORECASE):
        action = "devices"
    elif "记录" in text and "导出" not in text:
        action = "history"
    elif re.search("热图|热力图|参数敏感", text):
        action = "heat"
    elif re.search("导出|下载", text):
        action = "export"
    elif re.search("写|生成|创建|设计|新建|做一个|来一个", text) and not re.search("解释|检查|分析", text):
        for pattern, key in [
            ("MACD", 3),
            ("RSI|相对强弱", 4),
            ("双均线|均线交叉", 1),
            ("低波动", 2),
            ("量价", 0),
            ("动量", 5),
        ]:
            if re.search(pattern, text, re.IGNORECASE):
                action = f"template{key}"
                break
        if action.startswith("template"):
            return _template_proposal(text, int(action[8:]), cfg.get("mode"))
    if edits and action not in ("devices", "history", "heat", "export"):
        return {"text": "已按你的要求整理配置。应用后请重新运行，旧报告将继续保留。", "patch": edits}
    if action.startswith("template"):
        return _template_proposal(text, int(action[8:]), cfg.get("mode"))
    if action in ("heat", "export") and row is None:
        return {"text": "请先运行一次回测，或从记录中打开一份报告。", "target": "history"}
    if action == "heat":
        return {"text": "参数热图可以固定其他参数，对比不同窗口和权重下各组合的表现。", "target": "heat"}
    if action in ("analysis", "ic", "best"):
        return _performance(action, text, run, row)
    if action == "check":
        try:
            formula = validate(cfg, stream=True)
        except ValueError as exc:
            return {"text": f"发现问题 · {exc}。可在算子库核对可用函数和参数。", "target": "operators"}
        calls = list(
            dict.fromkeys(
                n.func.id for _, node in formula.steps for n in ast.walk(node) if isinstance(n, ast.Call)
            )
        )
        return {
            "text": f"语法检查通过。使用 {', '.join(formula.fields)}，共 {len(formula.combos)} 组，"
            f"因子本身至少预热 {formula.warmup} 期。\n"
            + "\n".join(f"{fn} · {FUNCTIONS[fn][1]}" for fn in calls)
            + ("\n当前是同收盘成交假设，可设置 1 日滞后再对照。" if not cfg["lag"] else "")
        }
    if action == "grid":
        return _grid(cfg)
    return {
        "settings": {
            "text": "在回测配置中选择数据集、日期和交易费用。在因子编辑器的 portfolio 中设置持仓和调仓规则。",
            "target": "settings",
        },
        "devices": {
            "text": "可以在计算资源页刷新本机显卡或登记 SSH 节点。保存节点不会触发远程连接。",
            "target": "devices",
        },
        "run": {"text": "请核对参数和计算设备。打开运行确认后，由你决定是否提交。", "target": "run"},
        "history": {"text": "可以按策略名称搜索历史回测，再恢复当时的代码与网格。", "target": "history"},
        "export": {"text": "可以下载当前报告的完整参数网格与绩效字段。", "target": "export"},
    }.get(
        action,
        {
            "text": "我可以解释因子、分析当前回测、调整参数或生成策略。试试“写一个低波动因子”或“每 10 天调仓”。"
        },
    )


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


urlopen = build_opener(_NoRedirect).open


class ToolsUnsupported(ValueError):
    """The provider explicitly rejected the tools parameter before generation."""


def _request(profile, path, payload=None, *, timeout=15):
    request = Request(profile.base + path, encode(payload) if payload is not None else None)
    request.add_header("Accept", "application/json")
    if payload is not None:
        request.add_header("Content-Type", "application/json")
    if profile.key:
        request.add_unredirected_header("Authorization", "Bearer " + profile.key)
    try:
        with urlopen(request, timeout=timeout) as response:
            raw = response.read(1024 * 1024 + 1)
    except HTTPError as exc:
        if exc.code in (400, 422) and payload and "tools" in payload:
            with exc:
                reason = exc.read(8192).decode("utf-8", errors="replace").lower()
            if re.search(r"\btools?\b|function.calling|工具调用", reason) and re.search(
                r"unsupported|not support|not allowed|unknown (?:field|parameter)|unrecognized|not permitted|不支持",
                reason,
            ):
                raise ToolsUnsupported from None
        exc.close()
        if 300 <= exc.code < 400:
            raise ValueError("服务返回重定向，请直接填写最终服务地址") from None
        if exc.code in (401, 403):
            raise ValueError("认证失败，请检查 API 密钥和模型访问权限") from None
        if exc.code == 429:
            raise ValueError("请求过于频繁或额度不足，请检查服务额度后重试") from None
        if exc.code == 404:
            if path == "/models":
                raise ValueError("未找到模型列表，请检查服务地址或手动填写模型 ID") from None
            raise ValueError("找不到接口或模型，请检查服务地址和模型 ID") from None
        raise ValueError(f"模型服务返回 HTTP {exc.code}，请检查接口与模型配置") from None
    except TimeoutError:
        raise ValueError("模型服务响应超时，请稍后重试") from None
    except (URLError, OSError, HTTPException, ValueError):
        raise ValueError("无法连接模型服务，请检查服务地址、网络和证书") from None
    if len(raw) > 1024 * 1024:
        raise ValueError("模型服务返回的数据过大")
    try:
        return json.loads(raw)
    except (ValueError, RecursionError):
        raise ValueError("模型服务没有返回 JSON，请检查服务地址和接口格式") from None


def list_models(body):
    profile = ai_settings.draft(body, require_model=False)
    data = _request(profile, "/models")
    models = set()
    if isinstance(data, dict) and isinstance(data.get("data"), list):
        for item in data["data"]:
            if not isinstance(item, dict):
                continue
            try:
                name = ai_settings.model_id(item.get("id"))
            except ValueError:
                continue
            if not profile.key or profile.key not in name:
                models.add(name)
    if not models:
        raise ValueError("未获取到可用模型，请手动填写模型 ID")
    return {"models": sorted(models)}


def _chat(profile, messages, *, timeout, tools=None):
    payload = {"model": profile.model, "messages": messages}
    if tools:
        payload["tools"] = tools
    data = _request(
        profile,
        "/chat/completions",
        payload,
        timeout=timeout,
    )
    try:
        message = data["choices"][0]["message"]
        if tools and isinstance(message, dict) and message.get("tool_calls"):
            if not isinstance(message["tool_calls"], list):
                raise TypeError
            return message["tool_calls"]
        content = message["content"]
    except (KeyError, TypeError, IndexError):
        raise ValueError("返回格式不兼容，请使用支持 Chat Completions 的模型服务") from None
    if not isinstance(content, str) or not content.strip() or (profile.key and profile.key in content):
        raise ValueError("模型未返回可用文本，请检查模型 ID 和接口格式")
    return content


def test_connection(body):
    profile = ai_settings.draft(body)
    started = monotonic()
    _chat(profile, [{"role": "user", "content": "请只回复 OK"}], timeout=15)
    return {"latencyMs": round((monotonic() - started) * 1000)}


def model_reply(body, cfg, run, row):
    profile = ai_settings.active(body)
    context = {
        "question": body["text"],
        "strategy": cfg,
        "metrics": row["metrics"] if row else None,
        "params": row["params"] if row else None,
    }
    if run and run.get("extraResults"):
        context["selectedPeriod"] = [run["baseDate"], run["dates"][-1]]
    locale = body.get("locale")
    languages = {"en-US": "英语", "ko-KR": "韩语", "ja-JP": "日语"}
    language = languages.get(locale, "中文") if isinstance(locale, str) else "中文"
    prompt = (
        f"你是量化研究操作助手，以{language}回答。指标是所选历史组合的结果，可能与当前策略不同。不要承诺收益。"
        '只回复 JSON {"text":"回复","patch":{}}，不修改时省略 patch。仅可建议修改策略字段。'
        "code 使用受限 Python 表达式。选股策略先赋给 score，末行使用 portfolio = "
        "long_top_k(score, k=10, rebalance_every=5) 或 long_short(score, long_pct=0.10, short_pct=0.15, "
        "rebalance_every=5)。调整选股数量、比例和调仓周期时修改该行。"
        "金叉死叉分别赋给 buy 和 sell，可用 cross_up 和 cross_down。"
        "可选 stop_loss、take_profit 为小数，max_hold_days 为交易日，零表示禁用。"
        f"字段 {FIELDS}。函数签名 x=序列，p=整数周期，v=数值或序列。可用函数 {FUNCTIONS}。"
        "网格变量在代码中直接使用，axes 为 [{name, values:[数字]}]，不得执行代码或连接设备。"
    )
    raw = _chat(
        profile,
        [
            {"role": "system", "content": prompt},
            {"role": "user", "content": encode(context).decode()},
        ],
        timeout=45,
    )
    if profile.key and profile.key in raw:
        raise ValueError("语言模型返回内容包含 API 密钥")
    raw = raw.strip()
    fence = chr(96) * 3
    if raw.startswith(fence) and raw.endswith(fence):
        content = raw[3:-3].strip()
        if content[:4].lower() == "json":
            content = content[4:].strip()
        if content.startswith("{"):
            raw = content
    # Plain answers from a chat service are display-only. Never extract edits from prose.
    if raw and not raw.startswith(("{", "[")):
        return {"text": raw[:5000]}
    try:
        answer = json.loads(raw)
        if profile.key and profile.key in encode(answer).decode():
            raise ValueError
        if not isinstance(answer["text"], str) or not answer["text"].strip():
            raise ValueError
        reply = {"text": answer["text"].strip()[:5000]}
        if isinstance(answer.get("patch"), dict) and answer["patch"]:
            edits = {k: v for k, v in answer["patch"].items() if k in cfg and k != "extraRanges"}
            if edits:
                reply["patch"] = edits
        return reply
    except (KeyError, TypeError, ValueError, IndexError, RecursionError) as exc:
        raise ValueError("语言模型未返回可用结果，请检查服务端模型配置或切换至本地助手") from exc


def respond(body):
    text = body.get("text")
    if not isinstance(text, str) or not 1 <= len(text.strip()) <= 1500:
        raise ValueError("请输入 1 到 1500 个字符")
    cfg = body.get("config")
    if not isinstance(cfg, dict):
        raise TypeError("缺少策略上下文")
    # Old strategies must expose both editable cutoffs to all proposal paths.
    cfg = DEFAULT_SELECTION | cfg
    started = monotonic()
    interactive = body.get("harness") is True
    external = body.get("useModel") is True
    social = _social(text)
    result = {"text": social} if social and not external else None
    details = {}
    if interactive:
        from . import agent_dialogue, agent_skills, harness

        if not social:
            result = harness.dispatch(body, cfg)
    planned = result is not None
    # With skills active, the model must explicitly request the workbench.
    run, row = (None, None) if planned or (interactive and external) else _context(body)
    ready = monotonic()
    if not planned:
        if external:
            if interactive:
                result = agent_dialogue.answer(body, cfg, details, social=bool(social))
            else:
                result = model_reply(body, cfg, run, row)
        elif (MODEL / "model.safetensors").is_file():
            result = local_reply(text.strip(), cfg, run, row)
            if interactive and harness.READ_ONLY.search(text):
                result = {"text": result["text"]}
        else:
            raise ValueError("未安装本地模型，请运行 python -m studio.setup_ai 或配置模型服务")
    answered = monotonic()
    if result.get("patch"):
        result["patch"] = portfolio_patch(cfg, result["patch"])
        validate(cfg | result["patch"], stream=True)
    # Only expose measured operations. The model's raw output and request
    # context are never part of the activity log.
    if body.get("includeTrace") is True:
        trace = {
            "contextMs": round((ready - started) * 1000),
            "answerMs": round((answered - ready) * 1000),
        }
        if interactive:
            trace.update(details)
            operation = result.get("tool", {}).get("name")
            if result.get("patch"):
                operation = "propose_edit"
            if operation in agent_skills.OPERATIONS:
                trace["skill"] = agent_skills.OPERATIONS[operation]
        if planned:
            trace["planned"] = True
        if row is not None:
            trace["rowId"] = row["id"]
        if result.get("patch"):
            trace["validationMs"] = round((monotonic() - answered) * 1000)
        result = {**result, "trace": trace}
    return result
