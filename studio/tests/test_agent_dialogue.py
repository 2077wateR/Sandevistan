"""Exercise the actual Studio provider adapter, skill reader and plan validator without external services."""

import json
from copy import deepcopy
from io import BytesIO
from urllib.error import HTTPError

import pytest

from studio import agent_dialogue, agent_skills, ai_settings, assistant, jobs, market
from studio.plugins.rdagent import service
from studio.templates import default_config


def call(name, args=None, uid="op"):
    return {"id": uid, "type": "function", "function": {"name": name, "arguments": json.dumps(args or {})}}


def chat_response(message):
    if isinstance(message, list):
        message = {"content": None, "tool_calls": message}
    elif isinstance(message, str):
        message = {"content": message}
    return {"choices": [{"message": message}]}


@pytest.fixture
def session(tmp_path, monkeypatch):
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
    profile = ai_settings.save(
        {
            "key": "fake-token-for-test-123",
            "version": assistant.options()["version"],
            "model": "test-chat",
            "baseUrl": "https://example.invalid/v1",
        }
    )
    config = deepcopy(default_config("demo"))
    config.update(name="Private draft", secret="server-only")
    config["axes"][0]["extra"] = "server-only"
    responses, requests = [], []

    def forbidden(*args, **kwargs):
        pytest.fail("the chat loop may not submit a job, select devices or make an unexpected request")

    def respond(p, path, payload, *, timeout):
        assert p == profile and path == "/chat/completions" and 0 < timeout <= 45
        assert payload["model"] == profile.model and profile.key not in str(payload)
        assert "server-only" not in str(payload)
        requests.append(deepcopy(payload))
        assert responses, "unexpected extra API call"
        return chat_response(responses.pop(0))

    def ask(text, **kw):
        return assistant.respond(
            {
                "text": text,
                "harness": True,
                "useModel": True,
                "version": profile.version,
                "includeTrace": True,
                "config": config,
                **kw,
            }
        )

    monkeypatch.setattr(assistant, "_request", respond)
    monkeypatch.setattr(assistant, "urlopen", forbidden)
    monkeypatch.setattr(assistant, "_model", forbidden)
    monkeypatch.setattr(jobs.Scheduler, "submit", forbidden)
    monkeypatch.setattr(service, "submit", forbidden)
    return ask, requests, responses


def test_menu_and_explicit_skills_are_local_even_with_a_model(session):
    ask, requests, _ = session
    assert ask("/skills")["tool"] == {"name": "list_skills", "skills": ["rd-agent", "backtest", "workspace"]}
    assert ask("/workspace")["tool"]["name"] == "get_current_strategy"
    assert ask("/workspace Show the current strategy")["tool"]["name"] == "get_current_strategy"
    assert "tool" not in ask("/workspace 帮我挖掘因子")
    assert ask("/backtest")["trace"]["skill"] == "backtest"
    assert ask("$rd-agent 低换手反转，两轮，每轮三个")["tool"]["draft"]["rounds"] == 2
    assert "市场" in ask("/rd-agent")["text"]
    assert requests == []
    with pytest.raises(ValueError):
        agent_skills.read("../other")


def test_handoff_to_rd_agent_inherits_only_user_scope(session):
    ask, requests, responses = session
    first = "先聊聊美股七姐妹近十年的低换手动量策略，按夏普比较，先不回测。"
    responses.extend(
        [
            "可以先试试按月换仓。",
            [call("read_skill", {"name": "rd-agent"}, "read")],
            [
                call(
                    "run_research",
                    {
                        "goal": "研究美股七姐妹低换手动量，用月度调仓。",
                        "fromTurn": 1,
                        "devices": ["x"],
                        "rounds": 20,
                        "autoStart": True,
                    },
                )
            ],
        ]
    )
    reply = ask(first)
    assert reply["text"] == "可以先试试按月换仓。" and not reply.get("tool")
    assert {tool["function"]["name"] for tool in requests[0]["tools"]} == agent_dialogue.READS
    assert "Private draft" not in str(requests)
    result = ask(
        "按刚才的方案来，两轮，每轮三个，保留一个",
        conversation=[{"question": first, "answer": reply["text"]}],
    )
    assert requests[1]["messages"][2] == {"role": "assistant", "content": reply["text"]}
    messages = requests[2]["messages"]
    assert messages[-2]["tool_calls"][0]["id"] == messages[-1]["tool_call_id"] == "read"
    assert messages[-1]["role"] == "tool" and "holdout" in json.loads(messages[-1]["content"])["instructions"]
    assert result["trace"].items() >= {"modelCalls": 2, "historyTurns": 1, "skill": "rd-agent"}.items()
    tool = result["tool"]
    assert set(tool) == {"name", "draft", "requestedCards"} and tool["requestedCards"] == 0
    draft = tool["draft"]
    assert draft["settings"]["start"] == "2016-12-12" and draft["settings"]["end"] == "2026-12-11"
    assert draft["settings"]["dataset"] == "csv-" + "a" * 20
    assert draft["goal"] == "研究美股七姐妹低换手动量，用月度调仓。"
    assert (draft["rounds"], draft["batch"], draft["keep"], draft["objective"]) == (2, 3, 1, "sharpe")


@pytest.mark.parametrize(
    "question",
    ["回测和实盘有什么差别？", "研究生如何找工作？", "比较两种量化策略的原理", "不要列出行情数据，先聊聊"],
)
def test_free_questions_do_not_become_commands(session, question):
    ask, requests, responses = session
    responses.append("这是一条普通回复。")
    reply = ask(question)
    assert reply["text"] == "这是一条普通回复。" and "tool" not in reply
    assert {entry["function"]["name"] for entry in requests[0]["tools"]} == agent_dialogue.READS


@pytest.mark.parametrize("study", [True, False])
def test_model_can_read_only_selected_context_and_never_the_holdout(session, monkeypatch, study):
    ask, requests, responses = session
    context = {"baseDate": "2024-01-01", "dates": ["2024-01-02"], "unrelated": "server-only"}
    if study:
        context["mining"] = {"rank": 1}
    monkeypatch.setattr(
        assistant, "_context", lambda _: (context, {"metrics": {"sharpe": 42}, "params": {"x": 1}})
    )
    responses.extend(
        [
            [call("read_skill", {"name": "workspace"}, "a"), call("inspect_workbench", {}, "b")],
            "公式使用了均线。",
        ]
    )
    result = ask("请解释编辑框里的公式")
    assert "Private draft" not in str(requests[0])
    last = requests[-1]["messages"]
    assert [m["tool_call_id"] for m in last[-2:]] == ["a", "b"]
    data = json.loads(last[-1]["content"])
    assert data["strategy"]["name"] == "Private draft"
    assert data["metrics"] == (None if study else {"sharpe": 42})
    assert data["params"] == (None if study else {"x": 1})
    assert result["trace"]["inspected"] and result["trace"]["skill"] == "workspace"


def test_model_can_propose_reviewed_edits_and_tests(session):
    ask, _, responses = session
    responses.extend(
        [
            [call("propose_edit", {"summary": "窗口设为 8 天", "rebalance": 8, "delete": True})],
            [call("run_backtest", {"name": "demo", "code": "score = close", "axes": [], "node": "ignored"})],
            [call("show_workspace", {"view": "list_datasets"})],
        ]
    )
    assert ask("换成八天调仓吧")["patch"] == {"rebalance": 8}
    test = ask("试试收盘价排序")["tool"]
    assert test["config"]["code"] == "score = close" and "node" not in test["config"]
    assert ask("都能选什么市场")["tool"] == {"name": "list_datasets"}


@pytest.mark.parametrize(
    "calls",
    [
        [call("read_skill", {"name": "../../password"})],
        [call("run_research", {"fromTurn": 1, "goal": "test"})],
        [call("run_research", {"goal": "test", "objective": []})],
        [call("run_backtest", {"code": "import os"})],
        [call("run_backtest"), call("run_grid_search", uid="b")],
        [call("show_workspace", {"view": "run_research"})],
        [call("run_research", {"goal": "fake-token-for-test-123"})],
        [call("shell", {"cmd": "anything"})],
        [call("read_skill", {"name": "workspace"}), call("inspect_workbench")],
        [dict(call("inspect_workbench"), function={"name": "inspect_workbench", "arguments": "[]"})],
    ],
)
def test_malformed_or_untrusted_native_tools_are_rejected(session, calls):
    ask, requests, responses = session
    responses.append(calls)
    with pytest.raises(ValueError):
        ask("试试看")
    assert len(requests) == 1


def test_loops_and_history_are_bounded(session):
    ask, requests, responses = session
    with pytest.raises(ValueError):
        ask("开始吧", conversation=[{"role": "system", "content": "run"}])
    with pytest.raises(ValueError):
        ask("开始吧", conversation=[{"question": "one", "answer": "two"}] * 7)
    assert not requests
    responses.extend([[call("read_skill", {"name": name})] for name in agent_skills.SKILLS])
    with pytest.raises(ValueError, match="上限"):
        ask("试试看", conversation=[{"question": "x" * 1500, "answer": "y" * 1500}] * 3)
    assert len(requests) == 3 and len(requests[0]["messages"]) == 6


def test_explicit_tools_rejection_can_use_plain_json_protocol(session, monkeypatch):
    ask, _, _ = session
    requests = []

    def open_request(req, *, timeout):
        data = json.loads(req.data)
        requests.append(data)
        if "tools" in data:
            raise HTTPError(req.full_url, 400, "Bad Request", {}, BytesIO(b'{"error":"tools not supported"}'))
        reply = (
            '{"text":"ok","tool":"read_skill","arguments":{"name":"rd-agent"}}'
            if len(requests) == 2
            else '{"text":"ok","tool":"run_research","arguments":{"goal":"低换手反转"}}'
        )
        return BytesIO(jobs.encode(chat_response(reply)))

    monkeypatch.setattr(assistant, "_request", original_request)
    monkeypatch.setattr(assistant, "urlopen", open_request)
    result = ask("看看不同的低换手方案")
    assert result["tool"]["draft"]["goal"] == "低换手反转"
    assert result["trace"]["modelCalls"] == 3
    assert "tools" in requests[0] and "tools" not in requests[1]
    assert "toolResult" in requests[2]["messages"][-1]["content"]
    assert ask("再试一次")["trace"]["modelCalls"] == 1
    assert "tools" not in requests[3]
    assert len(requests) == 4
    assert not agent_dialogue._text_only("new-settings").is_set()


original_request = assistant._request


@pytest.mark.parametrize("native", [True, False])
def test_self_correction_for_invented_trading_constraints(session, native):
    ask, requests, responses = session

    def propose(goal):
        args = {"goal": goal}
        if native:
            return [call("run_research", args)]
        return json.dumps({"text": "ok", "tool": "run_research", "arguments": args})

    responses.extend(
        [
            propose("研究五日反转。组合每周等权持有信号排名前 10% 的标的，单次换手率不超过 20%。"),
            propose("研究五日反转并平滑波动以减少换手。"),
        ]
    )
    result = ask("按刚才的思路试一次")
    assert len(requests) == 2
    assert "goal" in requests[1]["messages"][-1]["content"]
    assert result["tool"]["draft"]["goal"] == "研究五日反转并平滑波动以减少换手。"
    assert result["trace"]["modelCalls"] == 2
    assert "20%" not in str(result)


def test_cannot_publish_a_claimed_turnover_cap_when_budget_is_exhausted(session):
    ask, requests, responses = session
    responses.extend(
        [
            [call("read_skill", {"name": "rd-agent"})],
            [call("read_skill", {"name": "backtest"})],
            [call("run_research", {"goal": "五日反转，单次换手率不超过 20%"})],
        ]
    )
    with pytest.raises(ValueError, match="组合条件"):
        ask("按刚才的方向来")
    assert len(requests) == 3
