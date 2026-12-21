"""Functional checks. No test contacts a remote machine or language-model service."""

import gzip
import json
import math
import os
import subprocess
import sys
import time
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from studio import assistant, devices, engine, jobs, market, server
from studio.formula import Formula
from studio.templates import TEMPLATES, default_config


@pytest.fixture
def home(monkeypatch, tmp_path):
    for module in [market, jobs, devices]:
        monkeypatch.setattr(module, "STATE", tmp_path)
    return tmp_path


def require_gpu():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or not devices.supports_cuda(torch.cuda.get_device_capability()):
        pytest.skip("requires a supported CUDA GPU")
    return torch


@pytest.mark.parametrize(
    "code",
    [
        "import os\nscore = close",
        "score = close.__class__",
        "score = close[1:]",
        "score = exec('noop')",
        "score = returns + fwd_ret",
        "score = close ** 2",
        "score = delay(close, -2)",
        "score = pct_change(close, 0)",
        "score = rsi(close, 1.5)",
        "score = macd(close, 25, 10, 3)",
        "score = rolling_std(close, 1)",
        "score = True",
        "score = 123",
        "score = 1e999 * close",
        "score = [p for p in close]",
        "close = open\nscore = close",
        "score = close\nscore += open",
        "score = ()",
        "",
    ],
)
def test_limited_syntax(code):
    with pytest.raises(ValueError):
        Formula(code, [])


@pytest.mark.parametrize(
    "axes",
    [
        [{"name": "invalid name", "values": [3]}],
        [{"name": "window", "values": [1, 1]}],
        [{"name": "window", "values": [True]}],
        [{"name": "window", "values": [float("nan")]}],
        [{"name": "window", "values": list(range(1, 258))}],
        [{"name": "window", "values": [3]}, {"name": "unused", "values": [4]}],
        [{"name": "window", "values": [3]}, {"name": "window", "values": [4]}],
    ],
)
def test_reject_invalid_grid(axes):
    with pytest.raises(ValueError):
        Formula("score = delay(close, window)", axes)


def test_grouped_axes_preserve_grid_ids():
    formula = engine.validate(default_config("demo"))
    assert formula.warmup == 19
    assert len(list(engine.batches(formula))) == 6
    indices = []
    for fixed, ids, vectors in engine.batches(formula):
        indices.extend(ids)
        for i, j in enumerate(ids):
            assert formula.combos[j] == (fixed | {k: v[i] for k, v in vectors.items()})
    assert sorted(indices) == list(range(12))
    assert list(engine.batches(Formula("close", []))) == [({}, [0], {})]


@pytest.mark.parametrize(
    "change",
    [
        {"feeBps": -1},
        {"lag": -1},
        {"topK": True},
        {"end": "2023-02-29"},
        {"mode": "unknown"},
        {"rebalance": 0},
        {"start": "2026-01-01"},
        {"dataset": "../../tmp"},
    ],
)
def test_config_guards(change):
    with pytest.raises(ValueError):
        engine.validate(default_config() | change)


def test_no_compute_path_when_cuda_is_unavailable(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(jobs, "local_devices", lambda: {"cards": []})
    monkeypatch.setattr(engine, "load_market", lambda *_: pytest.fail("must reject before loading panels"))
    monkeypatch.setattr(subprocess, "Popen", lambda *_a, **_k: pytest.fail("must not launch a job"))
    cfg = default_config("demo")
    with pytest.raises(ValueError, match="CUDA"):
        engine.evaluate(cfg, 0)
    with pytest.raises(ValueError, match="CUDA"):
        jobs.Scheduler().submit({"config": cfg, "ordinal": 0})


def test_turing_preview_is_limited_to_windows_targets():
    assert devices.supports_cuda((7, 5), windows=True)
    assert not devices.supports_cuda((7, 5), windows=False)
    for windows in (False, True):
        assert not devices.supports_cuda((7, 0), windows=windows)
        assert devices.supports_cuda((8, 0), windows=windows)
        assert devices.supports_cuda((12, 0), windows=windows)


def test_windows_cuda_probe_exits_before_worker_and_caches_only_inventory(monkeypatch):
    calls = []
    inventory = [{"index": 0, "uuid": "one", "name": "本机", "available": True}]

    def run(command, **kwargs):
        if command == devices.SMI:
            raise FileNotFoundError
        assert command == [sys.executable, "-m", "studio.devices"]
        assert kwargs["cwd"] == market.ROOT and kwargs["stdin"] == subprocess.DEVNULL
        calls.append(command)
        if len(calls) > 1:
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        return subprocess.CompletedProcess(command, 0, json.dumps([inventory, "12.8"]).encode())

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(devices, "_read_cuda", lambda: pytest.fail("server loaded CUDA"))
    try:
        assert devices.local_devices(refresh=True)["cards"] == inventory
        assert devices.local_devices()["cuda"] == "12.8" and len(calls) == 1
        assert not devices.local_devices(refresh=True)["cards"] and len(calls) == 2
    finally:
        devices.cuda_runtime.cache_clear()


def test_profile_management_is_offline(home, monkeypatch):
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("SSH must not run"))
    config = {"name": "Dev node", "host": "test@node.invalid", "port": 2222, "root": "/opt/Sandevistan"}
    [item] = devices.update_profile(config)
    assert devices.profiles() == [item]
    assert "password" not in item
    assert (
        devices.worker_command(item)[-1] == "cd /opt/Sandevistan && exec .venv/bin/python -m studio.worker"
    )
    assert "-oStrictHostKeyChecking=yes" in devices.worker_command(item)
    for key, value in [("host", "-bad"), ("host", "host;echo"), ("root", "/srv/../tmp"), ("port", 65536)]:
        with pytest.raises(ValueError):
            devices.update_profile(config | {key: value})
    with pytest.raises(ValueError, match="确认"):
        server.post("/api/nodes/probe", {"id": item["id"]})
    with pytest.raises(ValueError, match="确认"):
        jobs.Scheduler().submit({"config": default_config(), "ordinal": 0, "node": item["id"]})
    assert devices.update_profile(item, remove=True) == []


def test_nvidia_smi_missing_readings():
    [gpu] = devices.parse_smi("0, GPU-123, Card Name, 8192, 1234, 0, [N/A], 555.9, 8.6")
    assert gpu["total"] == 8192 and gpu["used"] == 1234
    assert gpu["utilization"] == 0 and gpu["temperature"] is None


def test_windows_profile_is_offline_and_uses_quoted_cmd_path(home, monkeypatch):
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("SSH must not run"))
    config = {"name": "多卡节点", "host": "test@node.invalid", "port": 22, "root": "D:/量化 1/Sandevistan"}
    [item] = devices.update_profile(config)
    assert devices.profiles() == [item]
    assert item["root"] == r"D:\量化 1\Sandevistan"
    assert devices.worker_command(item)[-1] == (
        r'cd /d "D:\量化 1\Sandevistan" && .venv\Scripts\python.exe -m studio.worker'
    )
    for path in (
        "D:relative", r"\\host\shared", r"D:\bad\..\dir", r"D:\a&b", 'D:\\a"b',
        r"D:\%TEMP%", r"D:\!name!", r"C:\foo.", r"C:\a \b", "C:\\a\nb", r"C:\NUL", r"C:\a:b",
    ):
        with pytest.raises(ValueError):
            devices.check_profile(config | {"root": path})


def test_worker_json_is_utf8_even_with_legacy_console_encoding():
    result = subprocess.run(
        [sys.executable, "-m", "studio.worker"], cwd=market.ROOT,
        env=dict(os.environ, PYTHONIOENCODING="ascii"),
        input=jobs.encode({"ordinal": 0, "config": {"name": "本地回测"}}),
        capture_output=True, check=True, timeout=30,
    )
    assert "error" in json.loads(result.stdout)


@pytest.mark.parametrize("redirector", [False, True])
def test_local_job_cancellation_reaps_worker_tree(monkeypatch, redirector):
    monkeypatch.setattr(jobs, "local_devices", lambda: {"cards": [{"available": True, "index": 0, "uuid": ""}]})
    script = (
        'import sys, time; sys.stdin.buffer.read(); '
        'print(\'{"done":1,"message":"ready"}\', flush=True); time.sleep(30)'
    )
    if redirector:
        script = f"import subprocess, sys; sys.exit(subprocess.call([sys.executable, '-c', {script!r}]))"
    monkeypatch.setattr(jobs, "worker_command", lambda _: [sys.executable, "-c", script])
    scheduler = jobs.Scheduler()
    job = scheduler.submit({"config": default_config("demo"), "ordinal": 0})
    deadline = time.monotonic() + 12
    while not scheduler.status(job["id"])["done"] and time.monotonic() < deadline:
        time.sleep(.01)
    assert scheduler.status(job["id"])["message"] == "ready"
    child = scheduler.process
    assert child is not None
    assert scheduler.cancel(job["id"])["state"] == "cancelled"
    assert child.wait(timeout=5) != 0
    while scheduler.active and time.monotonic() < deadline:
        time.sleep(.01)
    assert scheduler.active is None
    assert scheduler.status(job["id"])["state"] == "cancelled"


def test_invalid_csv_payloads(home):
    for text in [
        "time,code,close\n",
        "date,code,close\n2024-01-02,a,nan\n",
        "date,code,close\n2024-01-02,a,3\n2024-01-02,a,4\n",
    ]:
        with pytest.raises(ValueError):
            market.import_csv(text.encode(), "prices")
    with pytest.raises(ValueError):
        market.csv_path("../../secret")


def test_local_http_contract(home, monkeypatch):
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("bootstrap must not connect"))
    monkeypatch.setattr(server, "WEB", home)
    (home / "boot.js").write_bytes(b"export {}")
    (home / "ASSISTANT-API.JSON").write_bytes(b"{}")
    with server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as http:
        worker = Thread(target=http.serve_forever, daemon=True)
        worker.start()
        root = f"http://127.0.0.1:{http.server_port}"
        try:
            with urlopen(root + "/api/bootstrap") as response:
                meta = json.load(response)
                assert meta["history"] == [] and meta["job"] is None
                assert meta["limit"] == 256
                assert response.headers["Cache-Control"] == "no-store"
            for headers in ({}, {"X-Studio": "1", "Origin": "https://example.invalid"}):
                req = Request(root + "/api/validate", jobs.encode(default_config()), headers)
                with pytest.raises(HTTPError) as e:
                    urlopen(req)
                assert e.value.code == 403
            req = Request(
                root + "/api/validate",
                jobs.encode(default_config()),
                {"X-Studio": "1", "Content-Type": "application/json"},
            )
            assert json.load(urlopen(req))["count"] == 12
            with urlopen(root + "/boot.js") as response:
                assert response.headers.get_content_type() == "text/javascript"
            for path in ["/../market.py", "/ASSISTANT-API.JSON", "/boot.js:alternate", "/..\\market.py"]:
                with pytest.raises(HTTPError) as error:
                    urlopen(root + path)
                assert error.value.code == 404
        finally:
            http.shutdown()
            worker.join()


@pytest.mark.parametrize("template", TEMPLATES, ids=[str(i) for i in range(len(TEMPLATES))])
def test_all_templates_execute_on_cuda(template):
    require_gpu()
    cfg = default_config("demo") | {k: template[k] for k in ("name", "axes", "code")}
    cfg.update(start="2025-02-03", end="2025-04-30")
    events = []
    result = engine.evaluate(cfg, 0, lambda done, total, phase: events.append((done, total)))
    rows, days = result["rows"], len(result["dates"])
    assert events[-1] == (len(rows), len(rows))
    assert len(rows) == math.prod(len(a["values"]) for a in cfg["axes"])
    assert result["baseDate"] == cfg["start"] and result["dates"][-1] == cfg["end"]
    assert result["dates"][0] > result["baseDate"] and result["ordinal"] == 0
    for index, r in enumerate(rows):
        assert r["id"] == index
        assert len(r["metrics"]) == 18
        assert all(len(c) == days for c in r["curves"].values())
        assert r["metrics"]["max_drawdown"] == pytest.approx(-min(r["curves"]["draw"]))
        assert r["metrics"]["total"] == r["curves"]["gain"][-1]
        assert r["periods"]["2025"] == pytest.approx(r["metrics"]["total"], abs=1e-10)
    jobs.encode(result)


def test_gpu_dates_fees_and_signal_lag(home):
    require_gpu()
    # Constant second stock. Day 4 must not contribute to a run ending on day 3.
    csv_text = (
        "date,code,close\n2025-01-01,A,10\n2025-01-01,B,15\n"
        "2025-01-02,A,20\n2025-01-02,B,15\n2025-01-03,A,22\n2025-01-03,B,15\n"
        "2025-01-06,A,220\n2025-01-06,B,15\n"
    )
    meta = market.import_csv(csv_text.encode(), "Small fixture")
    cfg = default_config(meta["id"]) | {
        "code": "score = close",
        "axes": [],
        "mode": "top_k",
        "topK": 1,
        "start": "2025-01-01",
        "end": "2025-01-05",
        "rebalance": 1,
        "lag": 0,
        "feeBps": 10,
    }
    result = engine.evaluate(cfg, 0)
    r = result["rows"][0]
    assert result["dates"] == ["2025-01-02", "2025-01-03"]
    assert result["benchmark"]["daily"] == pytest.approx([0.5, 0.05])
    assert r["curves"]["daily"] == pytest.approx([-0.001, 0.098], abs=1e-6)
    assert r["curves"]["turnover"] == [1.0, 2.0]
    result = engine.evaluate(cfg | {"end": "2025-01-06", "lag": 1}, 0)
    assert result["baseDate"] == "2025-01-02"
    assert result["rows"][0]["curves"]["daily"] == pytest.approx([-0.001, 8.998], abs=1e-6)
    key = "1" * 32
    jobs.persist(result, key)
    assert jobs.history()[0]["id"] == key
    assert json.loads(gzip.decompress(jobs.run_path(key).with_suffix(".gz").read_bytes())) == result
    jobs.remove_run(key)
    assert jobs.history() == []


def test_gpu_assistant_transaction_and_templates(home, monkeypatch):
    require_gpu()
    if not assistant.options()["local"]:
        pytest.skip("optional BGE model not installed")
    cfg = default_config("demo")

    def ask(text):
        return assistant.respond({"text": text, "config": cfg})

    monkeypatch.setattr(assistant, "urlopen", lambda *a, **k: pytest.fail("no external AI calls"))
    assert "macd(close," in ask("帮我写一个MACD策略")["patch"]["code"]
    assert "rsi(close," in ask("生成RSI策略")["patch"]["code"]
    assert ask("每隔10天调仓，持有50只，费率为5bp")["patch"] == {
        "rebalance": 10,
        "topK": 50,
        "feeBps": 5,
        "mode": "top_k",
    }
    assert ask("请把window改为3, 6, 12")["patch"]["axes"][0]["values"] == [3, 6, 12]
    combined = ask("帮我写一个20日动量因子，每10天调仓，费用为2bp，持有30只")
    assert combined["new"] and combined["patch"]["name"] == "价格动量"
    assert combined["patch"]["axes"] == [
        {"name": "window", "values": [20]},
        {"name": "skip", "values": [1, 5]},
    ]
    assert combined["patch"]["rebalance"] == 10 and combined["patch"]["topK"] == 30
    assert combined["patch"]["feeBps"] == 2
    axes = ask("window=4, 7，period=8, 16，weight=0.3，每10天调仓")["patch"]
    assert [v["values"] for v in axes["axes"]] == [[4, 7], [8, 16], [0.3]]
    assert axes["rebalance"] == 10
    assert ask("改成 2024-01-05 至 2025-01-08")["patch"] == {"start": "2024-01-05", "end": "2025-01-08"}
    assert cfg["rebalance"] == 5 and cfg["axes"][0]["values"] == [3, 5, 10]
    assert ask("帮我优化参数网格")["patch"]["axes"][0]["values"] == [3, 5, 6, 10]
    _, bank, _ = assistant._model()
    assert bank.is_cuda


def test_demo_panels_stay_on_selected_device():
    torch = require_gpu()
    data = market.demo(torch.device("cuda", 0))
    assert all(tensor.is_cuda and tensor.device.index == 0 for tensor in data.values())
    assert torch.equal(data["close"], market.demo(torch.device("cuda", 0))["close"])


@pytest.mark.parametrize("operator", list(assistant.FUNCTIONS))
def test_each_editor_operator_runs_on_gpu(operator):
    require_gpu()
    signature = assistant.FUNCTIONS[operator][0]
    args = []
    for i, kind in enumerate(signature):
        if kind == "p":
            args.append(str([0, 5, 20, 9][i]))
        elif kind == "x":
            args.append("volume" if i else "close")
        else:
            args.append("1" if i else "close")
    if operator == "where":
        args = ["close > open", "close", "open"]
    code = f"score = {operator}({', '.join(args)})"
    cfg = default_config("demo") | {"code": code, "axes": [], "start": "2025-02-03", "end": "2025-03-10"}
    result = engine.evaluate(cfg, 0)
    assert len(result["rows"]) == 1
    assert result["rows"][0]["metrics"]["total"] is not None


def test_job_refuses_changed_gpu_identity(monkeypatch):
    monkeypatch.setattr(
        jobs, "local_devices", lambda: {"cards": [{"uuid": "now", "index": 0, "available": True}]}
    )
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("never run on a different card"))
    with pytest.raises(ValueError, match="已更改"):
        jobs.Scheduler().submit({"ordinal": 0, "uuid": "old", "config": default_config()})


def test_report_reader_does_not_stop_on_incomplete_record(home):
    (home / "runs").mkdir()
    base = jobs.run_path("e" * 32)
    base.with_suffix(".json").write_bytes(b"{")
    base.with_suffix(".gz").touch()
    assert jobs.history() == []


def test_optional_model_contract_without_external_requests(home, monkeypatch):
    from io import BytesIO

    monkeypatch.setenv("SDV_AI_BASE_URL", "http://127.0.0.1:9001/v1")
    monkeypatch.setenv("SDV_AI_MODEL", "test-local")
    monkeypatch.setenv("SDV_AI_KEY", "placeholder")
    response = {"text": "建议缩短窗口", "patch": {"rebalance": 3, "node": "must-not-be-accepted"}}

    def reply(req, timeout):
        assert req.full_url == "http://127.0.0.1:9001/v1/chat/completions"
        assert req.get_header("Authorization") == "Bearer placeholder"
        assert timeout == 45
        sent = json.loads(req.data)
        assert sent["model"] == "test-local"
        assert set(json.loads(sent["messages"][1]["content"])) == {
            "question",
            "strategy",
            "metrics",
            "params",
        }
        return BytesIO(jobs.encode({"choices": [{"message": {"content": json.dumps(response)}}]}))

    monkeypatch.setattr(assistant, "urlopen", reply)
    obj = {"config": default_config("demo"), "text": "调整参数", "useModel": True}
    assert assistant.respond(obj)["patch"] == {"rebalance": 3}
    response["patch"] = {"code": "import os\nscore = close"}
    with pytest.raises(ValueError, match="仅支持"):
        assistant.respond(obj)
    monkeypatch.setenv("SDV_AI_BASE_URL", "http://domain.invalid")
    with pytest.raises(ValueError, match="HTTPS"):
        assistant.respond(obj)


@pytest.mark.parametrize("change", [
    {"longPct": 0}, {"shortPct": -1}, {"longPct": True}, {"shortPct": None}, {"shortPct": "10"},
    {"longPct": 0.009}, {"shortPct": 1.234}, {"shortPct": float("nan")},
    {"longPct": float("inf")}, {"shortPct": 100}, {"longPct": 99.99, "shortPct": .02},
])
def test_long_short_selection_guards(change):
    with pytest.raises(ValueError, match="做多和做空比例"):
        server.post("/api/validate", default_config("demo") | change)


def test_selection_legacy_and_boundary_values():
    cfg = default_config("demo")
    assert engine.selection_percentages(cfg) == (20, 20)
    assert engine.selection_percentages({}) == (20, 20)
    assert engine.selection_percentages({"longPct": 5.75}) == (5.75, 20)
    assert engine.selection_percentages({"longPct": 99.99, "shortPct": .01}) == (99.99, .01)
    assert engine.custom_selection(cfg | {"mode": "top_k", "longPct": 10}) is None
    assert engine.custom_selection(cfg | {"longPct": 12.5, "shortPct": 7.25}) == [12.5, 7.25]
    assert assistant._edits("做多前 12.5%，做空后 7.25%", []) == {
        "mode": "long_short", "longPct": 12.5, "shortPct": 7.25,
    }
    assert assistant._edits("五分组多空", []) == {"mode": "long_short", "longPct": 20, "shortPct": 20}


def test_custom_percentages_drive_studio_net_returns_and_legacy_stays_identical(home):
    require_gpu()
    lines = ["date,code,close"]
    for i in range(10):
        for day in range(1, 7):
            price = (i + 1) * 1000 + (day - 1) * (i + 1) ** 2
            lines.append(f"2025-01-{day:02},S{i},{price}")
    source = market.import_csv("\n".join(lines).encode(), "ten")
    cfg = default_config("demo") | {
        "dataset": source["id"], "start": source["start"], "end": source["end"],
        "code": "score = close", "axes": [], "lag": 0, "rebalance": 1, "feeBps": 3,
    }
    base = engine.evaluate(cfg, 0)
    legacy = {k: v for k, v in cfg.items() if k not in ("longPct", "shortPct")}
    assert engine.evaluate(legacy, 0)["rows"] == base["rows"]
    custom = engine.evaluate(cfg | {"longPct": 30, "shortPct": 10}, 0)
    curves = custom["rows"][0]["curves"]
    # Top three average 0.9%, bottom one returns 0.1%, opening fee is 6 bp.
    assert curves["daily"][0] == pytest.approx(.009 - .001 - .0006, abs=1e-7)
    assert curves["turnover"][0] == pytest.approx(2)
    assert curves["daily"][1] != base["rows"][0]["curves"]["daily"][1]
    assert custom["rows"][0]["curves"]["rankIc"] == base["rows"][0]["curves"]["rankIc"]
