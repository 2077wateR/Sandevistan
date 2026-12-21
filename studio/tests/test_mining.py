"""Research plugin tests. No user profile, network provider or remote machine is used."""

import gzip
import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Event, Thread

import numpy as np
import pytest

from studio import ai_settings, assistant, devices, jobs, market, server
from studio.plugins.rdagent import research, runtime, service, worker


@pytest.fixture(autouse=True)
def local(tmp_path, monkeypatch):
    monkeypatch.setattr(market, "STATE", tmp_path)
    monkeypatch.setattr(jobs, "STATE", tmp_path)
    monkeypatch.setattr(server, "SCHEDULER", jobs.Scheduler())
    monkeypatch.setenv("SDV_STUDIO_HOME", str(tmp_path))
    for key in ("SDV_AI_BASE_URL", "SDV_AI_MODEL", "SDV_AI_KEY"):
        monkeypatch.delenv(key, raising=False)
    yield
    active = server.SCHEDULER.status()
    if active:
        server.SCHEDULER.cancel(active["id"], expired=True)
        wait_for(lambda: not server.SCHEDULER.status())


def request(**changes):
    return {
        "goal": "低换手反转信号",
        "dataset": "demo",
        "start": "2023-01-01",
        "end": "2025-12-31",
        "mode": "long_short",
        "topK": 20,
        "feeBps": 3,
        "rebalance": 5,
        "objective": "rank_ic_mean",
        "rounds": 2,
        "batch": 3,
        "keep": 2,
        "ordinal": 0,
        "version": ai_settings.current().version,
    } | changes


def wait_for(condition, timeout=90):
    limit = time.monotonic() + timeout
    while not condition():
        if time.monotonic() >= limit:
            pytest.fail("timed out waiting for research worker")
        time.sleep(0.1)


def test_calendar_split_lag_and_short_history():
    spec = research.plan(request(start="2022-01-03", end="2022-02-11"))
    assert spec["warmup"] == 4 and spec["settings"]["lag"] == 1
    dates = market.calendar_dates("demo")
    spans = [
        dates[(dates >= np.datetime64(w["start"])) & (dates <= np.datetime64(w["end"]))]
        for w in spec["windows"]
    ]
    assert [len(d) for d in spans] == [9, 10, 6]
    np.testing.assert_array_equal(np.concatenate(spans), dates[5:30])
    with pytest.raises(ValueError, match="30"):
        research.preview(request(start="2022-01-03", end="2022-02-10"))
    with pytest.raises(ValueError, match="日期"):
        research.preview(request(start="2023-02-30"))


@pytest.mark.parametrize(
    "bad",
    [
        {"rounds": True},
        {"batch": 9},
        {"rounds": 0},
        {"rounds": 21},
        {"batch": 7, "rounds": 15},
        {"keep": 7},
        {"keep": 0},
        {"objective": "total"},
        {"node": "other"},
        {"lag": 0},
        {"devices": []},
        {"dataset": "../file"},
        {"model": "unapproved"},
        {"goal": " "},
        {"goal": "a" * 1201},
        {"baseUrl": "http://localhost"},
        {"feeBps": -5},
        {"mode": "top_k", "topK": 161},
    ],
)
def test_reject_out_of_budget_targets_and_provider_overrides(bad):
    with pytest.raises(ValueError):
        research.plan(request(**bad))


def test_guard_validates_and_deduplicates_without_executing(tmp_path):
    spec = research.plan(request(start="2022-01-03", end="2022-02-11"))
    spec["fields"] = ["close", "returns"]
    codes = [
        "x = -pct_change(close, 2)\nscore = x",
        "score=-pct_change(close,2)",
        "delay(close, -1)",
        "score = tomorrow",
        "score = close[1]",
        f"__import__('pathlib').Path('{tmp_path}/x').touch()",
        "rolling_mean(volume, 3)",
        "rolling_mean(returns, 5)",
        "score = cs_rank(close)",
    ]
    rows = [{"code": code, "id": str(i), "name": "candidate"} for i, code in enumerate(codes)]
    seen = set()
    assert research.accept(spec, rows, seen) == ["0", "8"]
    assert "重复" in rows[1]["error"] and "预热" in rows[7]["error"]
    assert not (tmp_path / "x").exists()
    assert research.accept(spec, [{"name": "renamed", "id": "9", "code": "cs_rank( close )"}], seen) == []


def test_malformed_response_is_bounded_and_consumes_one_round(monkeypatch):
    spec = research.plan(request())
    monkeypatch.setattr(assistant, "_chat", lambda *a, **kw: raw)
    for raw in ("bad json", '{"factors":[]}', '{"factors":[1,2,3,4]}', "true"):
        step = research.propose(None, spec, 1, None, [])
        assert step["rows"][0]["error"] == "模型未按约定返回因子列表"
        assert raw not in str(step)
    raw = chr(96) * 3 + 'json\n{"factors":[{"code":"close"}]}\n' + chr(96) * 3
    assert research.propose(None, spec, 1, None, [])["rows"][0]["code"] == "close"


def test_escaped_provider_key_does_not_enter_trace(monkeypatch):
    spec = research.plan(request())
    profile = ai_settings.Profile(key="private-token")
    raw = r'{"factors":[{"code":"score=close","name":"private-\u0074oken"}]}'
    assert profile.key not in raw
    monkeypatch.setattr(assistant, "_chat", lambda *a, **kw: raw)
    with pytest.raises(ValueError, match="模型未返回可用文本"):
        research.propose(profile, spec, 1, None, [])


def test_sparse_calendar_and_no_private_identifiers_in_prompt(monkeypatch):
    dates = market.DEMO_DATES[::3]
    source = market.dataset_meta("csv-" + "1" * 20, "private-file.csv", dates, 50, ["close", "returns"])
    monkeypatch.setattr(market, "datasets", lambda: [source])
    monkeypatch.setattr(market, "calendar_dates", lambda _: dates)
    spec = research.plan(request(dataset=source["id"]))
    assert spec["fields"] == ["close", "returns"]
    for window in spec["windows"]:
        assert all(np.datetime64(d) in dates for d in window.values())
    messages = str(research.messages(spec, 1, None, []))
    for text in (source["name"], source["id"], spec["windows"][2]["end"], "SDV_AI_KEY"):
        assert text not in messages


def test_invalid_scores_and_coverage():
    cfg = research.config(research.plan(request()), {"name": "x", "code": "close"}, holdout=True)
    values = {"valid_days": 8, "rank_valid_days": 7, "ic_mean": 0.02, "rank_ic_mean": 0.04}
    result = {"config": cfg, "rows": [{"metrics": values}], "dates": list(range(10))}
    with pytest.raises(research.InvalidMetrics):
        research.score_result(result, cfg, "rank_ic_mean")
    assert research.score_result(result, cfg, "ic_mean")[0]["ic_mean"] == 0.02
    for invalid in (None, float("nan"), float("inf")):
        values["ic_mean"] = invalid
        with pytest.raises(research.InvalidMetrics):
            research.score_result(result, cfg, "ic_mean")


def test_installation_status_is_local_and_does_not_initialize_plugin(monkeypatch, tmp_path):
    monkeypatch.setattr(runtime, "BASE", tmp_path / "plugin")
    assert not service.index(server.SCHEDULER)["runtime"]["ready"]
    assert not runtime.BASE.exists()
    with pytest.raises(ValueError, match="API"):
        server.post("/api/mining", request())
    monkeypatch.setenv("SDV_AI_BASE_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("SDV_AI_MODEL", "local")
    with pytest.raises(ValueError, match="请先安装"):
        server.post("/api/mining", request())
    assert not runtime.BASE.exists()


def test_profile_check_is_required_and_isolated(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="API"):
        server.post("/api/mining", request())
    monkeypatch.setenv("SDV_AI_KEY", "private-token")
    monkeypatch.setenv("SDV_AI_BASE_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("SDV_AI_MODEL", "test-model")
    monkeypatch.setenv("OPENAI_API_KEY", "private-token")
    assert "private-token" not in str(runtime.isolated_env(tmp_path))
    for bad in ({"version": None}, {"goal": "private-token"}):
        with pytest.raises(ValueError, match="API"):
            server.post("/api/mining", request(**bad))
    snapshot = {"model": "test-model", "source": "env", "version": "different-process"}
    assert worker._profile(snapshot).key == "private-token"
    ai_settings.save(
        {"baseUrl": "http://127.0.0.1:1", "model": "test-model", "key": "", "version": request()["version"]}
    )
    with pytest.raises(ValueError, match="设置已更改"):
        worker._profile(snapshot)
    assert not service.index(server.SCHEDULER)["history"]


def test_invalid_id_and_interrupted_notebook(tmp_path):
    for bad in ("../assistant-api", "", "a" * 33, 123):
        with pytest.raises(ValueError):
            service.detail(server.SCHEDULER, bad)
        with pytest.raises(ValueError):
            service.remove(server.SCHEDULER, bad)
    job = {"id": "1" * 32, "state": "running", "revision": 0, "calls": 1, "message": "Starting"}
    record = {"id": job["id"], "model": "test", "spec": research.plan(request()), "time": "2026-01-01"}
    service._save(job, record)
    assert service.index(server.SCHEDULER)["history"][0]["state"] == "error"
    if os.name != "nt":
        assert service._path(job["id"]).stat().st_mode & 0o777 == 0o600
    assert not service.remove(server.SCHEDULER, job["id"])["history"]


@pytest.fixture
def provider():
    if not runtime.ready():
        pytest.skip("optional Microsoft RD-Agent plugin not installed")
    gpu = next((g for g in devices.local_devices()["cards"] if g["available"]), None)
    if gpu is None:
        pytest.skip("requires one local CUDA device")
    calls, entered, release = [], Event(), Event()
    release.set()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            prompt = json.loads(body["messages"][1]["content"])
            calls.append((self.path, self.headers["Authorization"], body, prompt))
            entered.set()
            release.wait(60)
            if prompt["goal"] == "simulate quota":
                self.send_error(429, "secret provider response")
                return
            formulas = [
                ["score=-pct_change(close,3)", "score=pct_change(close,10)", "__import__('os')"],
                ["score=-pct_change(close,5)", "x=-pct_change(close,3)\nscore=x", "delay(close,-2)"],
            ][prompt["round"] - 1]
            reply = {"hypothesis": "mean reversion", "factors": [{"code": code} for code in formulas]}
            content = "malformed" if prompt["goal"] == "invalid text" else json.dumps(reply)
            out = json.dumps({"choices": [{"message": {"content": content}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            try:
                self.wfile.write(out)
            except OSError:
                pass  # Deliberate abort during cancellation.

    mock = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    Thread(target=mock.serve_forever, daemon=True).start()
    ai_settings.save(
        {
            "baseUrl": f"http://127.0.0.1:{mock.server_port}/v1",
            "model": "test-local-api",
            "key": "test-key-mining",
            "version": request()["version"],
        }
    )
    try:
        yield request(ordinal=gpu["index"], uuid=gpu["uuid"]), calls, entered, release
    finally:
        release.set()
        mock.shutdown()
        mock.server_close()


def test_real_loop_feedback_selection_holdout_and_report(provider):
    body, calls, _, _ = provider
    job = server.post("/api/mining", body)
    wait_for(lambda: not server.SCHEDULER.status())
    record = service.detail(server.SCHEDULER, job["id"])
    assert record["state"] == "done", record["message"]
    assert record["calls"] == len(calls) == 2
    assert calls[0][3]["previous"] is None and calls[1][3]["previous"][2]["error"]
    assert len(calls[1][3]["previous"][0]["periods"]) == 2
    assert len(record["decisions"]) == 2
    assert "重复" in record["steps"][1]["rows"][1]["error"]
    for path, key, body, prompt in calls:
        assert path == "/v1/chat/completions" and key == "Bearer test-key-mining"
        assert body["model"] == "test-local-api"
        assert not {"dataset", "windows", "test", "key", "version"} & prompt.keys()
        assert record["spec"]["windows"][2]["start"] not in str(body)
    assert "test-key-mining" not in str(record)
    ranked = research.ranked([row for step in record["steps"] for row in step["rows"]])
    assert record["shortlist"] == [r["id"] for r in ranked[:2]]
    assert len(ranked) == 3 and "test" not in ranked[2]
    assert len(jobs.history()) == 2
    for row in ranked[:2]:
        values = [m["rank_ic_mean"] for m in row["metrics"]]
        assert row["score"] == min(values)
        assert row["passed"] == (min(*values, row["test"]["rank_ic_mean"]) > 0)
        result = json.loads(gzip.decompress(jobs.run_path(row["runId"]).with_suffix(".gz").read_bytes()))
        assert result["config"]["code"] == row["code"]
        assert result["config"]["extraRanges"] == record["spec"]["windows"][:2]
        assert result["baseDate"] == record["spec"]["windows"][2]["start"]
        assert result["mining"]["studyId"] == job["id"]
        assert result["mining"]["passed"] == row["passed"]
        assert result["rows"][0]["metrics"]["rank_ic_mean"] == row["test"]["rank_ic_mean"]
        jobs.check_result(result, result["config"], [{}])
    server.post("/api/mining/remove", {"id": job["id"]})
    assert len(jobs.history()) == 2


@pytest.mark.parametrize(
    ("goal", "count", "reason"),
    [
        ("invalid text", 2, "没有有效候选"),
        ("simulate quota", 1, "请求过于频繁"),
    ],
)
def test_failed_proposals_do_not_create_fake_backtests(provider, goal, count, reason):
    body, calls, _, _ = provider
    job = server.post("/api/mining", {**body, "goal": goal})
    wait_for(lambda: not server.SCHEDULER.status())
    record = service.detail(server.SCHEDULER, job["id"])
    assert record["state"] == "error" and reason in record["message"]
    assert record["calls"] == len(calls) == count
    assert "secret provider response" not in str(record)
    assert not record["shortlist"] and not jobs.history()


def test_cancel_prevents_followup_call_and_releases_scheduler(provider):
    body, calls, entered, release = provider
    release.clear()
    job = server.post("/api/mining", body)
    assert entered.wait(60)
    with pytest.raises(ValueError, match="已有任务"):
        server.post("/api/mining", body)
    with pytest.raises(ValueError, match="已有任务"):
        server.SCHEDULER.submit(
            {
                "config": research.config(research.plan(body), {"code": "close", "name": "x"}),
                "ordinal": body["ordinal"],
            }
        )
    with pytest.raises(ValueError, match="停止"):
        server.post("/api/mining/remove", {"id": job["id"]})
    server.post("/api/jobs/cancel", {"id": job["id"]})
    wait_for(lambda: not server.SCHEDULER.status(), timeout=10)
    release.set()
    assert len(calls) == 1 and not jobs.history()
    assert service.detail(server.SCHEDULER, job["id"])["state"] == "cancelled"


def test_config_change_stops_after_current_request(provider):
    body, calls, entered, release = provider
    release.clear()
    job = server.post("/api/mining", body)
    assert entered.wait(60)
    ai_settings.reset({"version": body["version"]})
    release.set()
    wait_for(lambda: not server.SCHEDULER.status())
    record = service.detail(server.SCHEDULER, job["id"])
    assert record["state"] == "error" and "API 设置已更改" in record["message"]
    assert record["steps"] and len(calls) == 1 and not jobs.history()


@pytest.mark.parametrize("mode", ["hybrid", "alphagpt", "unknown"])
def test_only_rd_agent_can_start_new_studies(mode, monkeypatch):
    monkeypatch.setattr(assistant, "_chat", lambda *_: pytest.fail("No API request permitted"))
    with pytest.raises(ValueError, match="RD-Agent"):
        server.post("/api/mining", request(engine=mode, batch=6))


def test_continuation_only_sends_expression_and_checks_drawdown():
    baseline = {"code": "score = pct_change(close, n)", "axes": [{"name": "n", "values": [3]}]}
    spec = research.plan(request(baseline=baseline, maxDrawdown=0.2))
    prompt = json.loads(research.messages(spec, 1, None, [])[1]["content"])
    assert prompt["baseline"] == baseline and prompt["maxDrawdown"] == 0.2
    assert "windows" not in prompt and "dataset" not in prompt
    assert research.within_limit(spec, [{"max_drawdown": 0.20}])
    assert not research.within_limit(spec, [{"max_drawdown": None}])
    assert not research.within_limit(spec, [{"max_drawdown": 0.1}, {"max_drawdown": 0.21}])
    for bad in (
        {"maxDrawdown": True},
        {"maxDrawdown": 2},
        {"baseline": baseline | {"test": 0.51}},
        {"baseline": {"code": "import os", "axes": []}},
    ):
        with pytest.raises(ValueError):
            research.plan(request(**bad))


def test_research_inherits_custom_portfolio_and_validates_it():
    spec = research.plan(request(longPct=15.25, shortPct=10))
    settings = spec["settings"]
    assert (settings["longPct"], settings["shortPct"]) == (15.25, 10)
    with pytest.raises(ValueError, match="100%"):
        research.plan(request(longPct=75.1, shortPct=25))
