"""Chat planning is separate from Studio's execution and transfer APIs."""

import json

import pytest

from studio import ai_settings, assistant, jobs, market
from studio.plugins.rdagent import service
from studio.templates import default_config


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    for name in ("SDV_AI_BASE_URL", "SDV_AI_KEY", "SDV_AI_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(market, "STATE", tmp_path)
    monkeypatch.setattr(jobs, "STATE", tmp_path)
    markets = [
        {"id": "demo", "name": "模拟市场", "start": "2022-01-03", "end": "2025-12-31", "count": 80},
        {
            "id": "csv-" + "a" * 20,
            "name": "美股七姐妹",
            "start": "2016-12-12",
            "end": "2026-12-11",
            "count": 7,
        },
    ]
    monkeypatch.setattr(market, "datasets", lambda: markets)

    def forbidden(*args, **kwargs):
        pytest.fail("a plan must never run a job or contact a provider")

    monkeypatch.setattr(service, "submit", forbidden)
    monkeypatch.setattr(jobs.Scheduler, "submit", forbidden)
    monkeypatch.setattr(assistant, "_chat", forbidden)
    return markets


def ask(text, **kw):
    return assistant.respond(
        {"harness": True, "config": default_config("demo"), "text": text, "includeTrace": True, **kw}
    )


@pytest.mark.parametrize(
    "text", ["你好", "  您好！ ", "你好呀～", "在吗？", "哈喽", "Hello!", "こんにちは", "안녕하세요", "👋"]
)
def test_greeting_never_loads_a_report_or_model(text, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("a greeting should not load a report or run a model")

    monkeypatch.setattr(assistant, "_context", forbidden)
    monkeypatch.setattr(assistant, "_model", forbidden)
    for context in ({}, {"runId": "3" * 32, "reference": {"kind": "research", "id": "4" * 32}}):
        reply = ask(text, **context)
        assert set(reply) == {"text", "trace"}
        assert reply["text"].startswith("你好") and reply["trace"]["planned"]
        assert "rowId" not in reply["trace"]


def test_only_standalone_greetings_are_social_turns(monkeypatch):
    assert "不客气" in ask("谢谢！")["text"]
    assert "Sandevistan" in ask("你是谁？")["text"]
    assert ask("你好，帮我回测当前策略")["tool"]["name"] == "run_backtest"
    assert ask("您好，请帮我研究美股七姐妹的动量策略")["tool"]["name"] == "run_research"
    monkeypatch.setattr(assistant, "classify", lambda text: "analysis")
    monkeypatch.setattr(assistant, "MODEL", market.STATE)
    (market.STATE / "model.safetensors").touch()
    assert ask("你好，帮我解读本次回测结果")["target"] == "history"


def test_selected_api_still_answers_greetings_without_suggesting_tasks(monkeypatch):
    answer = {"text": "嗨！", "tool": "run_research", "patch": {"rebalance": 1}}
    result = ask("你好", **provider(monkeypatch, answer))
    assert result["text"] == "嗨！"
    assert set(result) == {"text", "trace"} and not result["trace"].get("planned")


@pytest.mark.parametrize(
    "text",
    ["前面只是讨论，先别回测", "先聊聊七姐妹的动量思路，先不跑", "先别调用 RD-Agent", "Don't run a backtest"],
)
def test_local_discussion_never_suggests_starting_the_task(monkeypatch, text):
    monkeypatch.setattr(assistant, "classify", lambda _: "run")
    monkeypatch.setattr(assistant, "MODEL", market.STATE)
    (market.STATE / "model.safetensors").touch()
    result = ask(text, reference={"kind": "research", "id": "e" * 32})
    assert set(result) == {"text", "trace"} and "先不启动任务" in result["text"]
    assert "确认" not in result["text"] and "报告" not in result["text"]


def test_local_plan_no_provider_no_device_no_job(isolated):
    reply = ask(
        "请研究美股七姐妹过去十年的动量策略，两轮，每轮 4 个候选，按夏普保留 1 个，最大回撤控制在 20% 以内，用三张显卡",
        useModel=True,
    )
    assert reply["trace"]["planned"]
    tool = reply["tool"]
    assert set(tool) == {"name", "requestedCards", "draft"}
    assert tool["name"] == "run_research" and tool["requestedCards"] == 3
    draft = tool["draft"]
    assert draft["rounds"] == 2 and draft["batch"] == 4 and draft["keep"] == 1
    assert draft["objective"] == "sharpe" and draft["maxDrawdown"] == 0.20
    assert draft["settings"] == {
        "dataset": isolated[1]["id"],
        "start": "2016-12-12",
        "end": "2026-12-11",
        "mode": "long_short",
        "longPct": 20,
        "shortPct": 20,
        "topK": 7,
        "lag": 1,
        "feeBps": 3,
        "rebalance": 5,
    }
    assert "baseline" not in draft


@pytest.mark.parametrize(
    ("query", "name"),
    [
        ("列出可用数据集", "list_datasets"),
        ("帮我看看显卡", "list_devices"),
        ("查看当前策略", "get_current_strategy"),
        ("比较刚才的三个策略", "compare_strategies"),
        ("查看研究记录", "list_research"),
        ("取消本次研究", "cancel_task"),
        ("帮我回测一下当前策略", "run_backtest"),
        ("用当前策略跑网格搜索", "run_grid_search"),
        ("帮我挖掘低换手因子", "run_research"),
        ("研究并回测低换手的反转策略", "run_research"),
        ("Run a backtest on the current strategy", "run_backtest"),
        ("Research a momentum strategy", "run_research"),
    ],
)
def test_intents(query, name):
    assert ask(query)["tool"]["name"] == name


@pytest.mark.parametrize(
    ("query", "rounds", "batch"),
    [
        ("帮我想三套不同的交易策略并回测", 1, 3),
        ("给我五个反转因子，做个回测", 1, 5),
        ("请让 RD-Agent 挖掘十二个因子", 2, 6),
        ("设计六个候选策略，分三轮", 3, 2),
        ("研究一个低换手的策略", 3, 3),
        ("研究一个反转策略，十一轮，每轮三个", 11, 3),
    ],
)
def test_research_budget_from_natural_counts(query, rounds, batch):
    plan = ask(query)["tool"]
    assert plan["name"] == "run_research"
    assert (plan["draft"]["rounds"], plan["draft"]["batch"]) == (rounds, batch)


def test_uneven_budget_never_rounds_up():
    with pytest.raises(ValueError, match="平均分配"):
        ask("给我五个动量因子，分两轮")


def test_ambiguous_or_missing_source_requires_clarification(isolated):
    before = isolated[-1]
    isolated.append(before | {"id": "csv-" + "b" * 20})
    with pytest.raises(ValueError, match="多份"):
        ask("帮我回测美股七姐妹")
    del isolated[1:]
    with pytest.raises(ValueError, match="未找到"):
        ask("研究七姐妹的动量策略")


def test_backtest_honors_dates_settings_and_live_patch():
    tool = ask(
        "按每 10 天调仓，3 个基点，2024-02-01 到 2025-02-01 回测一下",
        proposal={"code": "score = close", "axes": []},
    )["tool"]
    cfg = tool["config"]
    assert cfg["code"] == "score = close" and cfg["axes"] == [] and tool["count"] == 1
    assert (cfg["rebalance"], cfg["start"], cfg["end"]) == (10, "2024-02-01", "2025-02-01")
    tool = ask("帮我回测 20 日动量策略")["tool"]
    assert tool["config"]["axes"][0]["values"] == [20]
    assert "momentum" in tool["config"]["code"]


def test_research_continuation_uses_ranked_expression_without_holdout():
    ref = {"id": "a" * 32, "kind": "research"}
    path = service._path(ref["id"])
    path.parent.mkdir()
    record = {
        "state": "done",
        "spec": {
            "settings": default_config("demo") | {"rebalance": 8},
            "maxDrawdown": 0.12,
            "objective": "sharpe",
        },
        "shortlist": ["b", "a"],
        "steps": [
            {
                "rows": [
                    {"id": k, "code": "score = " + v, "name": k, "test": {"sharpe": 99.33}}
                    for k, v in (("a", "open"), ("b", "close"))
                ]
            }
        ],
    }
    path.write_bytes(jobs.encode(record))
    reply = ask("继续优化，把换手率降低", reference=ref)
    draft = reply["tool"]["draft"]
    assert draft["baseline"] == {"code": "score = close", "axes": []}
    assert (
        draft["maxDrawdown"] == 0.12
        and draft["settings"]["rebalance"] == 8
        and draft["objective"] == "sharpe"
    )
    assert "99.33" not in str(reply)
    assert (
        ask("继续优化", reference=ref | {"factor": "a"})["tool"]["draft"]["baseline"]["code"]
        == "score = open"
    )
    assert ask("继续优化第二名", reference=ref)["tool"]["draft"]["baseline"]["code"] == "score = open"
    current = ask("继续优化第二名，改成两轮", reference=ref)["tool"]
    assert current["reference"] == ref | {"factor": "a"}
    revised = ask(
        "改用第一名，最大回撤限制 15%", reference=current["reference"], researchDraft=current["draft"]
    )["tool"]
    assert revised["reference"] == ref | {"factor": "b"}
    assert revised["draft"]["baseline"]["code"] == "score = close"
    assert revised["draft"]["rounds"] == 2 and revised["draft"]["maxDrawdown"] == 0.15
    assert "reference" not in revised["draft"]
    with pytest.raises(ValueError, match="入围"):
        ask("改进第三名", reference=ref)
    missing = ask("分析刚才的回测结果", reference=ref)
    assert "没有有效的留出期报告" in missing["text"] and "tool" not in missing
    with pytest.raises(ValueError, match="入围"):
        ask("继续优化", reference=ref | {"factor": "other"})
    path.unlink()
    with pytest.raises(ValueError, match="删除"):
        ask("继续优化", reference=ref)


def test_refer_to_backtest_and_reject_forged_paths():
    ref = {"kind": "backtest", "id": "b" * 32}
    path = jobs.run_path(ref["id"])
    path.parent.mkdir()
    path.with_suffix(".json").write_bytes(jobs.encode({"config": default_config("demo") | {"feeBps": 9}}))
    path.with_suffix(".gz").touch()
    draft = ask("继续优化这个策略", reference=ref)["tool"]["draft"]
    assert draft["settings"]["feeBps"] == 9
    with pytest.raises(ValueError, match="编号"):
        ask("继续优化", reference=ref | {"id": "../settings"})


def provider(monkeypatch, answer):
    profile = ai_settings.save(
        {
            "key": "test-key-123",
            "baseUrl": "https://model.example/v1",
            "model": "test",
            "version": assistant.options()["version"],
        }
    )

    def chat(_profile, messages, *, timeout, tools=None):
        assert "run_research" in messages[0]["content"]
        assert set(json.loads(messages[1]["content"])) == {"question"}
        return answer if isinstance(answer, str) else json.dumps(answer)

    monkeypatch.setattr(assistant, "_chat", chat)
    return {"useModel": True, "version": profile.version}


@pytest.mark.parametrize(
    "query",
    [
        "RD-Agent 是什么？",
        "怎么回测？",
        "能不能帮我研究一个策略？",
        "只讨论，先不要挖掘因子",
        "Don't run a backtest",
        "如何降低策略回撤？",
    ],
)
def test_qa_stays_read_only_even_if_provider_wants_execution(query, monkeypatch):
    kw = provider(monkeypatch, {"text": "解释", "tool": "run_research", "patch": {"rebalance": 1}})
    assert set(ask(query, **kw)) == {"text", "trace"}


def test_provider_can_edit_rank_cutoffs_on_legacy_strategies(monkeypatch):
    cfg = default_config("demo")
    del cfg["longPct"], cfg["shortPct"]
    kw = provider(monkeypatch, {"text": "调整选股比例", "patch": {"shortPct": 7.25, "node": "bad"}})
    proposal = ask("请调整空头选股范围", config=cfg, **kw)
    assert proposal["patch"] == {"shortPct": 7.25}
    assert "longPct" not in cfg and "shortPct" not in cfg


def test_provider_suggestions_are_bounded(monkeypatch):
    kw = provider(
        monkeypatch,
        {
            "text": "已经完成",
            "tool": "run_research",
            "draft": {"rounds": 20, "keep": 10},
            "devices": ["other"],
            "autoStart": True,
        },
    )
    reply = ask("给我试几条不同思路", **kw)
    assert "已经完成" not in reply["text"]
    assert reply["tool"]["draft"]["rounds"] == 3
    assert "devices" not in reply["tool"] and "autoStart" not in reply["tool"]
    kw = provider(
        monkeypatch,
        {
            "text": "测试",
            "tool": "run_backtest",
            "patch": {"code": "score = open", "axes": [], "rebalance": 1, "node": "bad"},
        },
    )
    tool = ask("试试开盘价排序", **kw)["tool"]
    assert tool["config"]["code"] == "score = open" and tool["config"]["rebalance"] == 5
    kw = provider(monkeypatch, {"text": "测试", "tool": "run_backtest", "patch": {"code": "import os"}})
    with pytest.raises(ValueError):
        ask("试试其他方式", **kw)


@pytest.mark.parametrize(
    "answer",
    [
        '文字 {"tool":"run_backtest"}',
        {"text": "ok", "tool": "exec"},
        {"text": "ok", "tool": {"name": "run_backtest"}},
    ],
)
def test_no_actions_from_prose_unknown_or_invalid_structure(answer, monkeypatch):
    assert "tool" not in ask("讨论一些思路", **provider(monkeypatch, answer))


def test_edit_plan_only_in_live_chat():
    first = ask("研究美股七姐妹近五年的动量策略，夏普优先，保留 3 个，最多回撤 20%，三张显卡")["tool"]
    first["draft"]["devices"] = [{"node": "no"}]
    second = ask("改成两轮，每轮四个，回撤限制 12%", researchDraft=first["draft"])["tool"]
    draft = second["draft"]
    assert (draft["rounds"], draft["batch"], draft["keep"]) == (2, 4, 3)
    assert draft["settings"] == first["draft"]["settings"]
    assert draft["settings"]["start"] == "2021-12-12"
    assert draft["maxDrawdown"] == 0.12
    assert "动量策略" in draft["goal"] and "baseline" not in draft
    assert second["requestedCards"] == 0 and "devices" not in draft
    assert "maxDrawdown" not in ask("取消回撤限制", researchDraft=draft)["tool"]["draft"]
    assert ask("回测当前策略", researchDraft=draft)["tool"]["name"] == "run_backtest"


def test_novel_strategies_never_substitute_default_formula():
    assert ask("设计一个均值回归策略并回测")["tool"]["name"] == "run_research"
    assert "tool" not in ask("用混合模式研究量价策略")
    assert (
        ask("研究当前策略", useModel=True)["tool"]["draft"]["baseline"]["code"]
        == default_config("demo")["code"]
    )


def test_reject_invalid_followup_without_side_effects():
    with pytest.raises(ValueError, match="格式"):
        ask("改成2轮", researchDraft={"settings": {}, "url": "malicious"})
    with pytest.raises(ValueError, match="格式"):
        ask("回测一下", proposal={"node": "server"})


def test_literal_formula_uses_studio_compiler():
    tool = ask("回测 score = -pct_change(close, 5)")["tool"]
    assert tool["config"]["code"] == "score = -pct_change(close, 5)" and tool["count"] == 1
    with pytest.raises(ValueError):
        ask("回测 score = open('/tmp/sample')")
    assert ask("帮我提出几个可以测试的反转策略")["tool"]["name"] == "run_research"


def test_no_decoded_provider_credential_echo(monkeypatch):
    with pytest.raises(ValueError):
        ask("打个招呼", **provider(monkeypatch, r'{"text":"test-key-12\u0033"}'))


def test_mining_summary_does_not_turn_holdout_into_research():
    path = jobs.run_path("9" * 32)
    path.parent.mkdir()
    path.with_suffix(".gz").touch()
    path.with_suffix(".json").write_bytes(
        jobs.encode({"config": default_config("demo"), "mining": {"studyId": "1" * 32, "factor": "r1"}})
    )
    with pytest.raises(ValueError, match="删除"):
        ask("继续优化", reference={"kind": "backtest", "id": path.name})


def test_give_feedback_for_linked_backtest_without_sending_it_to_model(monkeypatch):
    identifier = "6" * 32

    def context(body):
        assert body == {"runId": identifier}
        return {"rows": [{"id": 1, "metrics": {"sharpe": -1}}, {"id": 2, "metrics": {"sharpe": 0}}]}, None

    def feedback(action, text, run, row):
        assert row["id"] == 2 and action == "analysis"
        return {"text": "按报告分析", "target": "draw"}

    monkeypatch.setattr(assistant, "_context", context)
    monkeypatch.setattr(assistant, "_performance", feedback)
    result = ask(
        "刚才这次回测结果怎么样？",
        runId="4" * 32,
        reference={"kind": "backtest", "id": identifier},
        useModel=True,
    )
    assert result["text"] == "按报告分析"
    assert result["tool"] == {"name": "get_backtest_result", "reportId": identifier}
    assert "target" not in result


def test_research_report_uses_requested_window_and_retains_selected_candidate():
    import gzip

    ref = {"kind": "research", "id": "a" * 32, "factor": "second"}
    path = service._path(ref["id"])
    path.parent.mkdir()
    run_id = "b" * 32
    record = {
        "state": "done",
        "spec": {"settings": default_config("demo")},
        "shortlist": ["first", "second"],
        "steps": [
            {
                "rows": [
                    {"id": "first", "name": "甲", "code": "close"},
                    {"id": "second", "name": "乙", "code": "open", "runId": run_id},
                ]
            }
        ],
    }
    path.write_bytes(jobs.encode(record))

    def window(year):
        row = {
            "id": 0,
            "metrics": {
                "sharpe": 1.5,
                "ic_mean": 0.02,
                "rank_ic_mean": 0.05,
                "icir": 0.2,
                "ic_win_rate": 0.5,
            },
        }
        return {"baseDate": f"{year}-01-02", "dates": [f"{year}-01-03"], "rows": [row]}

    report = {
        **window(2025),
        "extraResults": [window(2023), window(2024)],
        "config": {"name": "乙"},
        "mining": {"rank": 2},
    }
    path = jobs.run_path(run_id)
    path.parent.mkdir()
    path.with_suffix(".gz").write_bytes(gzip.compress(jobs.encode(report)))
    for period, year, question in (
        (0, 2025, "留出期的 IC 怎么样？"),
        (1, 2023, "第一个研究期的 IC 如何？"),
        (2, 2024, "研究期 2 的 IC 是多少？"),
    ):
        result = ask(question, reference=ref, useModel=True)
        assert result["tool"]["reportId"] == run_id
        assert result["tool"].get("reportPeriod", 0) == period
        assert "《乙》研究期排名 #2" in result["text"] and str(year) in result["text"]
        assert ("留出期" in result["text"]) == (period == 0)
    with pytest.raises(ValueError, match="时段"):
        ask("第三个研究期的 IC 怎么样？", reference=ref)
