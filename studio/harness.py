"""Chat tool planning. A plan has no authority to execute, select hosts or change a draft.

The browser owns confirmations. The ordinary Studio job endpoints independently
validate formulas, budgets, current settings, device identities and transfer scope.
"""

import json
import re
from datetime import date, timedelta

from . import agent_skills, jobs, market, stream_store
from .engine import portfolio_patch, strategy_config, validate
from .plugins.rdagent import research, service
from .records import file_lock
from .templates import CROSS_TEMPLATES

READ_TOOLS = {
    "list_datasets": "以下是工作台中的行情数据。",
    "list_devices": "以下是本机与已检测的显卡。",
    "get_current_strategy": "这是工作台当前的策略。",
    "compare_strategies": "按保存的报告对比策略。请留意数据集与回测区间是否一致。",
    "get_backtest_result": "以下是已保存的回测结果。",
    "list_research": "选择一份研究记录查看结果。",
}

# Keep explanations and negations out of the executable proposal path, including
# when a provider misclassifies a question as an instruction.
DISCUSSION = re.compile(
    r"只聊|聊聊|先聊|讨论一下|(?:只[是想要]?|仅|先)讨论|谈谈|"
    r"(?:先别|别|先不|暂不|不要|不用|不必|无需|不需要|请勿|不想|不)\s*(?:再|直接|实际|立即|进行)?\s*"
    r"(?:运行|启动|执行|提交|调用|回测|挖掘|研究|跑)|"
    r"\b(?:do not|don['’]t|never)\s+(?:run|execute|start|backtest)|\b(?:just discuss|without running)\b|"
    r"하지 마|しないで",
    re.IGNORECASE,
)
READ_ONLY = re.compile(
    DISCUSSION.pattern
    + r"|只说|打个招呼|先说说|不要|不必|先别|无需|不用|仅解释|只(?:想|要)?(?:解释|了解|问|看|写|生成)|"
    r"什么是|是什么|什么用|什么叫|什么意[思义]|差别|区别|可不可以|如何|怎么|为什么|原理|教程|能不能|是否|(?:能|可以).{0,24}吗|介绍一下|"
    r"讲讲|解释|先不|暂不|不需要|"
    r"\b(?:what is|how (?:to|do|does|can|would)|why|explain|do not|don['’]t)\b|"
    r"무엇|방법|とは|方法を教",
    re.IGNORECASE,
)
RESEARCH = re.compile(
    r"(?:研究|挖掘|发掘|挖几个|挖个|找出|找个|找一|寻找|探索|筛选|开发|迭代|优化|提出|构思|想一个|(?:想|给我|设计|找)几[种套条个]).{0,65}(?:因子|策略|动量|反转|选股|信号|模型|回撤|收益|夏普|波动)|"
    r"(?:因子|策略)(?:挖掘|研究|迭代|自动优化)|(?:让|请|用|调用|启动)\s*rd[- ]?agent.{0,25}(?:找|提出|生成|回测|挖掘|研究)|(?:用|调用|启动)\s*rd[- ]?agent|"
    r"^(?:请|帮我|请帮我)?(?:研究|挖掘|探索)(?:一下|下)?(?!记录|结果|报告).+|"
    r"(?:继续|接着|再)(?:优化|改进|研究|迭代|挖掘)|(?:控制|降低|限制).{0,8}回撤|"
    r"\b(?:research|mine|discover|explore|optimize|improve|refine)\b.{0,65}\b(?:strateg\w*|alpha\w*|factors?|signals?|momentum|reversal|it|this)\b|"
    r"(?:전략|팩터).{0,18}(?:연구|탐색|발굴|최적화)|(?:戦略|ファクター).{0,18}(?:研究|探索|改善|最適化)",
    re.IGNORECASE,
)
BACKTEST = re.compile(
    r"(?:回测|回測)(?!记录|结果|报告|表现|数据|指标|曲线|分析|区间|配置|时间|参数|引擎|工具)|"
    r"(?:运行|跑一下|跑一遍|跑一次|执行|跑下|再跑).{0,14}(?:策略|公式|因子|网格|刚才|这个)|"
    r"^(?:请|帮我)?(?:跑一下|跑一遍|跑下|跑一次)[。！! ]*$|"
    r"\b(?:backtest|run (?:this|it|the strategy))\b|백테스트.{0,12}(?:실행|해)|バックテスト.{0,12}(?:実行|して)",
    re.IGNORECASE,
)
GRID = re.compile(
    r"网格搜索|网格回测|参数搜索|(?:寻找|找到|搜索|优化|跑).{0,8}(?:最佳|最优)?参数(?:组合)?(?!网格)|grid search|parameter sweep",
    re.IGNORECASE,
)
FOLLOW = re.compile(
    r"继续|接着|刚才|上次|上一|这个|这条|这组|这些|刚刚|再改|再优化|再跑|回撤.{0,12}(?:控制|降到)|\b(?:it|this|previous|last|continue|those)\b|이전|계속|前回|続け",
    re.IGNORECASE,
)
ANALYZE = re.compile(
    r"解读|分析|表现|回测结果|报告|怎么看|风险|回撤|收益|夏普|results?|performance|drawdown", re.IGNORECASE
)
GENERATE = re.compile(r"生成|设计|写一|编写|创建|提出|构建|generate|create|design|write", re.IGNORECASE)
TEMPLATES = (
    *CROSS_TEMPLATES,
    ("双均线", 1),
    ("macd", 3),
    ("rsi|相对强弱", 4),
    ("低波动", 2),
    ("量价", 0),
    ("动量|momentum", 5),
)
DIGITS = "零一二三四五六七八九十"


def _count(text, pattern, default):
    match = re.search(pattern, text, re.IGNORECASE)
    if not match:
        return default
    raw = match[1].replace("两", "二")
    if "十" in raw:
        tens, units = raw.split("十")
        return (DIGITS.index(tens) if tens else 1) * 10 + DIGITS.index(units or "零")
    return DIGITS.index(raw) if raw in DIGITS else int(raw)


N = r"(\d{1,4}|[一二两三四五六七八九]?十[一二三四五六七八九]?|[一二两三四五六七八九])"
CANDIDATE_COUNT = (
    r"(?:提出|挖掘?|设计|研究|探索|生成|构思|找出?|想|给我)\s*"
    + N
    + r"\s*(?:种|条|个|套)[^，。！？,\n\d]{0,14}?(?:策略|因子|信号|候选)"
)
REVISION = re.compile(
    r"改成|改为|调整为|换成|换用|换到|再来|改用|继续|改下|缩短|放宽|加上|上限|每轮|迭代|保留|入围|"
    r"最大回撤|回撤.{0,8}(?:降|压|限制|控制)|降低|控制|取消.*回撤|不限制回撤|再跑|再优化|换手.{0,5}低|"
    r"\b(?:instead|change (?:this|to)|make it|adjust|continue|limit drawdown|keep)\b",
    re.IGNORECASE,
)
ROUND_COUNT = N + r"\s*(?:轮|rounds?|회|ラウンド)"
BATCH_COUNT = (
    r"(?:每轮|每次|每批|회당|各|batch(?: size)?)\s*(?:生成|提出|测试|研究|取|=|为|改成|改为)?\s*" + N
)
KEEP_COUNT = r"(?:入围|保留|留下|选出|keep)\s*(?:前|数量|=)?\s*" + N
PORTFOLIO_KEYS = ("dataset", "start", "end", *research.PORTFOLIO)
CONFIG_KEYS = {*PORTFOLIO_KEYS, "name", "axes", "code", "lag", "extraRanges"}
EDIT_KEYS = CONFIG_KEYS - {"dataset", "extraRanges"}


def _source(text, cfg, changes):
    """Resolve a local dataset by name. Never send the catalog to a provider."""
    datasets = market.datasets()
    if cfg.get("mode") == "signals":
        datasets += [d for d in market.datasets(include_drafts=True) if d.get("draft") and market.single_instrument(d)]
    compact = re.sub(r"\s+", "", text.casefold())
    matches = [s for s in datasets if re.sub(r"\s+", "", s["name"].casefold()) in compact]
    if not matches:
        aliases = [
            (r"七姐妹|七巨头|magnificent\s*(?:seven|7)|mag7", "美股七姐妹"),
            (r"模拟行情|模拟数据|demo\b|simulated market", "模拟市场"),
            (r"a\s*股全市场", "A 股全市场"),
        ]
        for pattern, name in aliases:
            if re.search(pattern, text, re.IGNORECASE):
                matches = [s for s in datasets if s["name"] == name]
                if not matches:
                    raise ValueError("未找到指定行情，请在工作台选择数据集")
                break
    if len(matches) > 1:
        raise ValueError("匹配到多份行情，请先在工作台选择数据集，再用“当前数据集”提问")
    source = matches[0] if matches else next((s for s in datasets if s["id"] == cfg.get("dataset")), None)
    if not source:
        raise ValueError("请先选择有效的数据集")
    if source["id"] != cfg.get("dataset") or re.search(
        "完整区间|全部历史|全时段|full history", text, re.IGNORECASE
    ):
        cfg.update(
            dataset=source["id"],
            start=source["start"],
            end=source["end"],
            extraRanges=[],
            topK=min(cfg["topK"], source["count"]),
        )
    years = _count(text, rf"(?:(?:近|过去|最近|使用|用|last|past)\s*)?{N}\s*(?:年(?!\d|度)|years?\b)", 0)
    if years and years <= 100 and "start" not in changes:
        end = date.fromisoformat(source["end"])
        try:
            start = end.replace(year=end.year - years) + timedelta(days=1)
        except ValueError:  # February 29
            start = end.replace(year=end.year - years, day=28) + timedelta(days=1)
        cfg.update(start=max(start.isoformat(), source["start"]), end=source["end"], extraRanges=[])
    if "start" in changes:
        cfg["extraRanges"] = []
    cfg.update(changes)
    return source


def _prior(ref):
    """Read saved data by validated ID only. No client-supplied scores or paths."""
    if not isinstance(ref, dict):
        raise TypeError("请求格式无效")
    try:
        if ref.get("kind") == "research":
            record = json.loads(service._path(ref.get("id")).read_bytes())
            if record["state"] != "done" or not record["shortlist"]:
                raise ValueError("请先完成研究，再继续优化")
            rank = ref.get("rank", 1)
            if type(rank) is not int or not 1 <= rank <= len(record["shortlist"]):
                raise ValueError("请先选择有效的入围策略")
            uid = ref.get("factor") or record["shortlist"][rank - 1]
            if uid not in record["shortlist"]:
                raise ValueError("请先选择有效的入围策略")
            row = next(r for s in record["steps"] for r in s["rows"] if r["id"] == uid)
            return (
                record["spec"]["settings"] | {"name": row["name"], "code": row["code"], "axes": []},
                record["spec"],
                row,
            )
        if ref.get("kind") == "backtest":
            path = jobs.run_path(ref.get("id"))
            with file_lock:
                if path.with_suffix(".sqlite").is_file():
                    with stream_store.reader(path.with_suffix(".sqlite")) as db:
                        return stream_store.summary(db)["config"], {}, None
                if not path.with_suffix(".gz").is_file():
                    raise FileNotFoundError
                run = json.loads(path.with_suffix(".json").read_bytes())
            # A research report uses the holdout as its display period. Refine
            # its original study, never optimize on that display period alone.
            if study := run.get("mining"):
                return _prior({"kind": "research", "id": study["studyId"], "factor": study["factor"]})
            config = run["config"]
            return config, {}, None
    except FileNotFoundError:
        raise ValueError("关联记录已删除，请重新选择") from None
    raise ValueError("请求格式无效")


def _draft_context(draft):
    """Validate a pending plan before editing it. Never inherit a version or any devices."""
    if not isinstance(draft, dict) or not isinstance(draft.get("settings"), dict):
        raise TypeError("请求格式无效")
    if not isinstance(draft.get("goal"), str) or draft.get("objective") not in research.OBJECTIVES:
        raise ValueError("请求格式无效")
    if not all(type(draft.get(k)) is int for k in ("rounds", "batch", "keep")):
        raise ValueError("请求格式无效")
    if "maxDrawdown" in draft and type(draft["maxDrawdown"]) not in (int, float):
        raise ValueError("请求格式无效")
    base = draft.get("baseline", {"code": "close", "axes": []})
    if not isinstance(base, dict) or set(base) != {"code", "axes"}:
        raise ValueError("请检查参考策略的公式与参数")
    cfg = {k: draft["settings"][k] for k in PORTFOLIO_KEYS if k in draft["settings"]}
    cfg.update(name="RD-Agent", lag=1, **base)
    validate(cfg)
    return cfg


def _research_plan(text, cfg, prior, baseline):
    objective = prior.get("objective", "rank_ic_mean")
    for pattern, value in (
        (r"rank\s*icir", "rank_icir"),
        (r"rank\s*ic", "rank_ic_mean"),
        (r"夏普|sharpe|シャープ|샤프", "sharpe"),
        (r"\bic\b", "ic_mean"),
    ):
        if re.search(pattern, text, re.IGNORECASE):
            objective = value
            break
    rounds, batch = prior.get("rounds", 3), prior.get("batch", 3)
    total = _count(text, CANDIDATE_COUNT, None)
    if total is not None and total > 1 and not re.search(BATCH_COUNT, text, re.IGNORECASE):
        # Explicitly asking for N proposals should not silently use the default 3 x 3.
        # If an exact split is impossible, leave an invalid size visible for correction.
        split = next((i for i in range(1, 21) if total % i == 0 and total // i <= 8), 1)
        rounds = _count(text, ROUND_COUNT, split)
        if not rounds or total % rounds:
            raise ValueError("候选总数无法平均分配到每轮，请指定轮数和每轮候选数")
        batch = total // rounds
    rounds = _count(text, ROUND_COUNT, rounds)
    batch = _count(text, BATCH_COUNT, batch)
    keep = _count(text, KEEP_COUNT, min(prior.get("keep", 2), rounds * batch))
    goal = text
    if prior.get("goal") and prior.get("engine", "rdagent") == "rdagent":
        # Keep the research objective while making the newest constraint explicit.
        if re.fullmatch(r"继续优化这个策略|继续优化|再来.{1,4}轮", text):
            goal = prior["goal"]
        else:
            goal = prior["goal"] + "\n" + text
    draft = {
        "goal": goal,
        "settings": {k: cfg[k] for k in PORTFOLIO_KEYS if k in cfg} | {"lag": 1},
        "objective": objective,
        "rounds": rounds,
        "batch": batch,
        "keep": keep,
    }
    if baseline:
        draft["baseline"] = {k: cfg[k] for k in ("code", "axes")}
    limit = re.search(r"(?:回撤|drawdown)[^%％\d]{0,18}(\d+(?:\.\d+)?)\s*[%％]", text, re.IGNORECASE)
    if limit:
        draft["maxDrawdown"] = float(limit[1]) / 100
    elif "maxDrawdown" in prior and not re.search(r"取消.*回撤|不限制回撤", text):
        draft["maxDrawdown"] = prior["maxDrawdown"]
    if not 1 <= len(goal.strip()) <= 1200:
        raise ValueError("请输入 1 到 1200 个字符的研究目标")
    return draft


def _tool(name, text, **args):
    return {"text": text, "tool": {"name": name, **args}}


def _read_result(text, ref):
    """Explain the linked report locally, independent of the selected workbench report."""
    from . import assistant

    if not isinstance(ref, dict):
        raise TypeError("请求格式无效")
    period = 0
    if ref.get("kind") == "research":
        _, _, row = _prior(ref)
        identifier = row.get("runId")
        if not identifier:
            return {"text": "这个候选没有有效的留出期报告。请在研究记录中查看验证详情。"}
        period = _count(text, r"第\s*" + N + r"\s*(?:个|段)?研究(?:期|时段)", 0)
        period = _count(text, r"(?:研究期|研究时段|research period)\s*" + N, period)
        if period not in (0, 1, 2):
            raise ValueError("报告中没有所选时段，请重新选择")
    elif ref.get("kind") == "backtest":
        identifier = ref.get("id")
    else:
        raise ValueError("请求格式无效")
    lookup = {"runId": identifier}
    if period:
        lookup["rangeIndex"] = period
    run, selected = assistant._context(lookup)
    if not run:
        raise ValueError("关联记录已删除，请重新选择")
    # Use the same main-period selection as jobs.persist and the chat card.
    best = selected if run.get("stream") else max(
        run["rows"],
        key=lambda r: r["metrics"]["sharpe"] if r["metrics"]["sharpe"] is not None else -float("inf"),
    )
    action = "ic" if re.search("rank.?ic|icir|信息系数|IC", text) else "analysis"
    answer = assistant._performance(action, text, run, best)
    return _tool(
        "get_backtest_result",
        answer["text"],
        reportId=identifier,
        **({"reportPeriod": period} if period else {}),
    )


def dispatch(body, cfg):
    """Shortcuts and explicit local operations work offline. Free conversation goes to the chosen model."""
    text = body["text"].strip()
    if re.fullmatch(
        r"/skills|(?:查看|列出|我能用|你有|有)?(?:哪些|可用)?技能[？?。 ]*|list skills", text, re.IGNORECASE
    ):
        return _tool(
            "list_skills", "可以直接说想法，也可以点选示例后编辑。", skills=list(agent_skills.SKILLS)
        )
    command = re.fullmatch(r"[/\$](rd-agent|backtest|grid|workspace)(?:\s+([\s\S]+))?", text, re.IGNORECASE)
    if command:
        name, request = command[1].lower(), command[2]
        if name == "workspace":
            return _workspace(request or "查看当前策略") or {
                "text": "工作台查询支持查看当前策略、行情、显卡和研究记录。"
            }
        if name == "rd-agent" and not request:
            return {"text": "请告诉我想研究的方向、市场和区间。例如“研究美股七姐妹近十年的动量策略”。"}
        action = {"rd-agent": "run_research", "backtest": "run_backtest", "grid": "run_grid_search"}[name]
        return route(dict(body, text=request or "当前策略"), cfg, suggested=action)
    if body.get("useModel") is True:
        # A discussion mentioning a strategy must not be mistaken for a request to run it.
        local = (
            body.get("reference")
            or body.get("researchDraft")
            or body.get("proposal")
            or re.match(
                r"^(?:请|请帮我|帮我)?(?:查看|列出|显示|取消|停止|对比|比较|回测当前策略|有哪些可用|看看显卡)",
                text,
            )
            or re.fullmatch(r"研究并回测低换手的反转策略|回测当前策略|查看研究记录|继续优化这个策略", text)
            or (
                not body.get("conversation")
                and re.match(
                    r"^(?:请|请帮我|帮我)?(?:研究|挖掘|回测|运行回测).*(?:因子|策略|动量|反转|score\s*=)",
                    text,
                )
                and not text.endswith(("?", "？"))
            )
        )
        if not local:
            return None
    return route(body, cfg)


def _workspace(text):
    if re.search(r"(?:研究|挖掘)(?:记录|历史)|历史研究|research history", text, re.IGNORECASE):
        return _tool("list_research", READ_TOOLS["list_research"])
    if re.search(
        r"(有哪些|查看|列出|可用|显示).{0,9}(数据集|行情数据|行情库)|list datasets", text, re.IGNORECASE
    ):
        return _tool("list_datasets", READ_TOOLS["list_datasets"])
    if re.search(
        r"(有哪些|查看|列出|可用|显示|看看).{0,9}(显卡|gpu|计算资源)|list (devices|gpus)", text, re.IGNORECASE
    ):
        return _tool("list_devices", READ_TOOLS["list_devices"])
    if re.search(
        r"(显示|查看|列出|看看|读取)(当前|工作台)(的)?(策略|公式|代码)|show (?:the )?current strategy|현재 전략 보기|現在の戦略を表示",
        text,
        re.IGNORECASE,
    ):
        return _tool("get_current_strategy", READ_TOOLS["get_current_strategy"])
    if re.search(
        r"(比较|对比).{0,22}(策略|结果|报告|回测|因子)|compare .*(strateg|result)", text, re.IGNORECASE
    ):
        return _tool("compare_strategies", READ_TOOLS["compare_strategies"])
    return None


def route(body, cfg, *, suggested=None, patch=None, earlier=None, goal=None, objective=None):
    """Produce an inert proposal. No API calls, job submission, SSH or writes."""
    from . import assistant

    text = body["text"].strip()
    ref = body.get("reference")
    rank = _count(text, r"(?:第|排名|rank\s*#?)\s*" + N + r"\s*(?:名|个(?!研究)|条|位|$)", 0)
    if rank and isinstance(ref, dict) and ref.get("kind") == "research":
        ref = {"kind": "research", "id": ref.get("id"), "rank": rank}
    if not suggested and not READ_ONLY.search(text) and (workspace := _workspace(text)):
        return workspace
    if re.fullmatch(
        r"(请|帮我)?(取消|停止|中止)(当前|本次|这个|正在运行的)?(任务|回测|研究|挖掘)?[。！! ]*|cancel (?:the )?(?:job|task)",
        text,
        re.IGNORECASE,
    ):
        return _tool("cancel_task", "请确认要停止的任务。")
    linked = bool(ref and not re.search("工作台|当前策略|当前报告|当前选中", text))
    asking_result = re.search(
        r"(?:研究期|研究时段|留出期|第.{1,3}名)\s*(?:[一二12])?\s*呢[？?。 ]*$|"
        r"(?:结果|回测|表现|报告|收益|回撤|夏普|换手|因子|策略|排名|留出期|研究期|IC|第.{1,3}名).{0,10}(?:怎么样|如何|是多少|多少|怎样|好不好)|"
        r"(?:解读|解释|分析|看看|查看).{0,12}(?:报告|结果|表现|回撤|夏普|收益|留出期|研究期|IC)|"
        r"how did .*perform|what was .*drawdown",
        text,
        re.IGNORECASE,
    )
    if (
        linked
        and asking_result
        and not re.search(r"如何回测|怎么回测|不要|不用|先别|为什么要|如何优化", text)
    ):
        return _read_result(text, ref)
    if READ_ONLY.search(text):
        if body.get("useModel") is True:
            return None
        if DISCUSSION.search(text) and not re.search(
            r"(?:检查|解释|解读|分析).{0,12}(?:公式|代码|报告|结果)|如何|怎么|是什么|原理", text
        ):
            return {"text": "明白，先不启动任务。想继续讨论，请在输入框下选择 API 模型。"}
        if re.search(r"因子挖掘|挖掘因子|策略研究|rd[- ]?agent", text, re.IGNORECASE):
            return {
                "text": "在聊天里说明研究目标、行情和时间范围。确认计划后，RD-Agent 用你配置的模型提出策略，工作台回测并反馈，最后用留出的时段验证。"
            }
        if re.search(r"怎么.{0,6}回测|如何.{0,6}回测|回测怎么", text):
            return {"text": "直接说“回测当前策略”，核对公式、行情、区间和显卡后就能在这里运行。"}
        return None
    if re.search(r"alphagpt|混合模式", text, re.IGNORECASE):
        return {"text": "当前研究使用 RD-Agent。请告诉我想研究的策略和回测范围。"}
    follow = bool(rank or FOLLOW.search(text) or re.search("再回测|重跑|重新回测", text))
    grid = bool(GRID.search(text))
    backtest = bool(BACKTEST.search(text))
    revision = bool(REVISION.search(text) or re.search(ROUND_COUNT, text, re.IGNORECASE))
    base = body.get("researchDraft")
    changing = (
        base is not None and revision and not (grid or re.search("重新研究|新研究|另一个|当前策略", text))
    )
    continuing = bool(ref and revision and not re.search("重新研究|新研究|另一个|当前策略|工作台", text))
    optimize = bool(
        changing
        or RESEARCH.search(text)
        or _count(text, CANDIDATE_COUNT, 0) > 1
        or (rank and linked and re.search("优化|改进|完善", text))
        or (continuing and re.search("控制|降低|改进|优化|再来|回撤|轮|换手|迭代", text))
    )
    if suggested:
        grid = suggested == "run_grid_search"
        optimize = suggested == "run_research"
        backtest = suggested == "run_backtest"
        changing = changing and optimize
    if (
        not suggested
        and backtest
        and not grid
        and not optimize
        and not (body.get("proposal") or follow or patch)
    ):
        # A novel strategy cannot silently turn into a backtest of the editor's formula.
        explicit = re.search(r"当前|工作台|已有|现有|current|active|this", text, re.IGNORECASE)
        unknown = re.search(r"回归|反转|低换手|趋势|突破|择时|低估值|reversal|breakout", text, re.IGNORECASE)
        if (
            not explicit
            and (unknown or GENERATE.search(text))
            and not any(re.search(pattern, text, re.IGNORECASE) for pattern, _ in TEMPLATES)
        ):
            optimize = True
    if (
        not suggested
        and not (grid or optimize)
        and re.search("分析|解读|报告|结果|表现|查看|历史|上次的回测|刚才的回测", text)
        and not re.search(r"再跑|重新回测|再次回测|重新运行", text)
    ):
        if linked:
            return _read_result(text, ref)
        return None
    if not grid and not optimize and not backtest:
        if linked and (follow or not body.get("runId")) and ANALYZE.search(text):
            return _read_result(text, ref)
        else:
            return None
    cfg = cfg.copy()
    prior = {}
    use_ref = (
        ref
        and not re.search("工作台|当前策略|现有策略", text)
        and (
            follow
            or (continuing and optimize)
            or re.fullmatch(r"(?:帮我|请)?(?:回测|跑)(?:一下|下)?[。！! ]*", text)
        )
    )
    candidate = None
    if changing:
        cfg = _draft_context(base)
        prior = base
        # Changing the reference must not reset the date range, risk limit or
        # budget that the user just edited on the pending plan.
        if use_ref and "baseline" in base and isinstance(ref, dict) and ref.get("kind") == "research":
            selected, _, candidate = _prior(ref)
            cfg.update(code=selected["code"], axes=selected["axes"])
        elif rank:
            raise ValueError("请先选择有效的入围策略")
    elif use_ref:
        cfg, prior, candidate = _prior(ref)
    elif body.get("proposal") and (follow or backtest) and not re.search("工作台|当前策略", text):
        # A live, unapplied suggestion may be the subject of a new turn.
        proposal = body["proposal"]
        if not isinstance(proposal, dict) or set(proposal) - CONFIG_KEYS:
            raise ValueError("请求格式无效")
        cfg.update(proposal)
        validate(cfg, stream=True)
    if earlier and not (changing or use_ref):
        # Only a real previous user question can supply date/budget defaults. A model
        # argument is never a device selection, an execution flag, or a transfer grant.
        _source(earlier, cfg, assistant._edits(earlier, cfg.get("axes", [])))
        if optimize:
            prior = _research_plan(earlier, cfg, {}, False)
            prior.pop("goal")
    changes = portfolio_patch(cfg, assistant._edits(text, cfg.get("axes", [])))
    source = _source(text, cfg, changes)
    count = _count(text, N + r"\s*(?:张\s*(?:显卡|卡|gpu)|卡|gpus?)", 0)
    if optimize and not grid:
        if cfg.get("mode") == "signals":
            return {"text": "条件交易可用参数网格比较买卖规则和风控参数。因子挖掘需要输出 score 的选股策略。", "target": "grid"}
        baseline = bool(
            use_ref
            or body.get("proposal")
            and follow
            or re.search(
                r"当前策略|当前公式|这个策略|基于现有|继续优化|优化策略|improve this", text, re.IGNORECASE
            )
        )
        if changing:
            baseline = "baseline" in base
        if objective is not None:
            if objective not in research.OBJECTIVES:
                raise ValueError("请选择有效的优化指标")
            prior = {**prior, "objective": objective}
        draft = _research_plan(text, cfg, prior, baseline)
        if goal and not changing:
            draft["goal"] = goal.strip()
        result = _tool(
            "run_research",
            "我会提出策略，用两个研究期的回测结果逐轮改进，再单独验证入围策略。",
            draft=draft,
            requestedCards=count,
        )
        if candidate and ref.get("kind") == "research":
            # A live reference is for conversation only, never part of the model request.
            result["tool"]["reference"] = {"kind": "research", "id": ref["id"], "factor": candidate["id"]}
        return result
    supplied = re.search(
        r"(?<![a-zA-Z0-9_])((?:score|factor)\s*=(?!=)[^\n]+(?:\n[ \t]*\n?[ \t]*portfolio\s*=[^\n]+)?)",
        text,
    )
    if supplied:
        # The same restricted compiler validates chat input and editor code.
        code = re.sub(r"(?:[，。 ]*(?:并)?(?:帮我)?(?:回测|跑一下)(?:一下)?)?[。！! ]*$", "", supplied[1])
        axes = [a for a in cfg["axes"] if re.search(r"\b" + re.escape(a["name"]) + r"\b", code)]
        cfg.update(name="Studio · " + code[:48], code=code, axes=axes)
        if cfg["mode"] == "signals":
            cfg["mode"] = "long_short"
    elif patch:
        cfg.update({k: v for k, v in patch.items() if k in ("name", "code", "axes", "mode")})
    elif (
        not use_ref
        and not (body.get("proposal") and follow)
        and not re.search("当前策略|工作台|现有策略", text)
    ):
        index = next((i for pattern, i in TEMPLATES if re.search(pattern, text, re.IGNORECASE)), None)
        if index is not None:
            cfg.update(assistant._template_proposal(text, index, cfg["mode"])["patch"])
        elif GENERATE.search(text):
            if body.get("useModel") is True and not suggested:
                return None
            return {"text": "请描述具体的策略公式，或让我研究并回测多个候选。"}
    if grid and not patch and not supplied and "axes" not in changes:
        result = assistant._grid(cfg)
        if "patch" not in result:
            return result
        cfg.update(result["patch"])
    if cfg["mode"] == "signals":
        cfg["rebalance"] = 1
    formula = validate(cfg, stream=True)
    if not source["start"] <= cfg["start"] < cfg["end"] <= source["end"]:
        raise ValueError("请选择数据集内有效的研究区间")
    return _tool(
        "run_grid_search" if grid else "run_backtest",
        "核对策略和计算资源后，可直接在这里运行回测。",
        config=strategy_config(cfg, formula),
        count=len(formula.combos),
        requestedCards=count,
    )
