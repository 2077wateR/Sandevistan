"""Integration tests for the assistant settings. All HTTP traffic stays on loopback."""

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from studio import ai_settings, assistant, jobs, market, server
from studio.templates import default_config


@pytest.fixture(autouse=True)
def isolated_config(tmp_path, monkeypatch):
    monkeypatch.setattr(market, "STATE", tmp_path)
    for name in ("SDV_AI_BASE_URL", "SDV_AI_MODEL", "SDV_AI_KEY"):
        monkeypatch.delenv(name, raising=False)


def settings(**changes):
    return {
        "baseUrl": "https://model.example/v1",
        "model": "quant-chat",
        "version": assistant.options()["version"],
    } | changes


@pytest.mark.parametrize(
    "address",
    [
        "http://example.invalid/v1",
        "http://127.0.0.1.example.invalid/v1",
        "http://localhost@example.invalid",
        "https://user:pass@models.example",
        "https://api.example/v1?api_key=not-allowed",
        "https://api.example:123456",
        "https://api.example/v1#fragment",
        "https://bad host.example/v1",
        "https://example.invalid/\r\nheader",
        "file:///etc/",
        "data:text/html",
        "https://[bad",
        "http://[::1]bad.example/v1",
        None,
    ],
)
def test_invalid_address_rejected_before_save_or_network(address, monkeypatch):
    monkeypatch.setattr(assistant, "urlopen", lambda *a, **kw: pytest.fail("unexpected network"))
    for path in ["settings", "test", "models"]:
        with pytest.raises(ValueError):
            server.post("/api/assistant/" + path, settings(baseUrl=address))
    assert assistant.options()["source"] == "none"


def test_private_durable_storage_and_reset(tmp_path, monkeypatch):
    monkeypatch.setattr(assistant, "urlopen", lambda *a, **kw: pytest.fail("save must not connect"))
    original = settings(baseUrl="https://Model.Example/v1/chat/completions/", key="fake-user-key")
    saved = server.post("/api/assistant/settings", original)
    assert saved["hasKey"] and saved["source"] == "saved"
    assert saved["baseUrl"] == "https://model.example/v1"
    assert "fake-user-key" not in json.dumps(saved)
    assert "fake-user-key" not in repr(ai_settings.current())
    assert "fake-user-key" not in json.dumps(assistant.options())
    file = tmp_path / "assistant-api.json"
    if os.name == "nt":
        assert b"fake-user-key" not in file.read_bytes()
        assert json.loads(file.read_bytes())["windowsKey"]
    else:
        assert file.stat().st_mode & 0o777 == 0o600
        assert json.loads(file.read_bytes())["key"] == "fake-user-key"
    assert saved == assistant.options()
    with pytest.raises(ValueError, match="设置已更改"):
        server.post("/api/assistant/settings", original)
    with pytest.raises(ValueError, match="设置已更改"):
        server.post("/api/assistant/settings/reset", original)
    with pytest.raises(ValueError, match="设置已更改"):
        assistant.respond(
            {"text": "hello", "config": default_config(), "version": original["version"], "useModel": True}
        )
    changed = server.post("/api/assistant/settings", settings(model="chat-2"))
    assert changed["version"] != saved["version"]
    assert ai_settings.current().key == "fake-user-key"
    server.post("/api/assistant/settings", settings(key="rotated-test-key"))
    assert ai_settings.current().key == "rotated-test-key"
    assert not server.post("/api/assistant/settings", settings(key=""))["hasKey"]
    assert not ai_settings.current().key
    reset = server.post("/api/assistant/settings/reset", settings())
    assert reset["source"] == "none" and not reset["model"]
    assert not file.exists()


def test_environment_key_never_copied_or_forwarded(tmp_path, monkeypatch):
    monkeypatch.setenv("SDV_AI_BASE_URL", "https://model.example/v1/")
    monkeypatch.setenv("SDV_AI_MODEL", "managed-model")
    monkeypatch.setenv("SDV_AI_KEY", "env-only-secret")
    monkeypatch.setattr(assistant, "urlopen", lambda *a, **kw: pytest.fail("never reuse key at changed URL"))
    env = assistant.options()
    assert env["source"] == "env" and env["hasKey"]
    assert "env-only-secret" not in json.dumps(env)
    for url in ["https://other.example/v1", "https://model.example/other", "https://model.example:8080/v1"]:
        for path in ["settings", "models", "test"]:
            with pytest.raises(ValueError, match="沿用"):
                server.post("/api/assistant/" + path, settings(baseUrl=url))
    saved = server.post("/api/assistant/settings", settings())
    assert saved["model"] == "quant-chat" and saved["hasKey"]
    assert ai_settings.current().key == "env-only-secret"
    assert "env-only-secret" not in (tmp_path / "assistant-api.json").read_text()
    monkeypatch.setenv("SDV_AI_BASE_URL", "https://other.example/v1")
    assert assistant.options()["error"] and not ai_settings.current().key
    restored = server.post("/api/assistant/settings/reset", settings())
    assert restored["model"] == "managed-model" and restored["source"] == "env"


def test_test_and_discovery_exclude_strategy_and_do_not_persist(tmp_path, monkeypatch):
    def reply(req, timeout):
        assert req.get_header("Authorization") == "Bearer test-secret"
        assert timeout == 15
        if req.full_url.endswith("/models"):
            assert req.get_method() == "GET" and req.data is None
            return BytesIO(
                jobs.encode(
                    {"data": [{"id": "two"}, {"id": "one"}, {"id": "one"}, {"id": "test-secret"}, {}]}
                )
            )
        assert req.full_url == "http://127.0.0.1:8000/v1/chat/completions"
        assert json.loads(req.data) == {
            "model": "quant-chat",
            "messages": [{"role": "user", "content": "请只回复 OK"}],
        }
        return BytesIO(jobs.encode({"choices": [{"message": {"content": "OK"}}]}))

    monkeypatch.setattr(assistant, "urlopen", reply)
    data = settings(baseUrl="http://127.0.0.1:8000/v1", key="test-secret", config=default_config())
    assert server.post("/api/assistant/models", data | {"model": ""}) == {"models": ["one", "two"]}
    report = server.post("/api/assistant/test", data)
    assert list(report) == ["latencyMs"] and report["latencyMs"] >= 0
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("code", [401, 403, 404, 429, 500])
def test_provider_errors_do_not_echo_credentials(code, monkeypatch):
    def reject(req, timeout):
        raise HTTPError(req.full_url, code, "upstream-secret", {}, BytesIO(b"upstream-secret"))

    monkeypatch.setattr(assistant, "urlopen", reject)
    with pytest.raises(ValueError) as exc:
        server.post("/api/assistant/test", settings(key="upstream-secret"))
    assert "upstream-secret" not in str(exc.value)


def test_bad_input_and_unreadable_config_leave_studio_usable(tmp_path, monkeypatch):
    for change in [{"key": "example\nsecond"}, {"model": "  "}, {"key": "Bearer secret"}]:
        with pytest.raises(ValueError):
            server.post("/api/assistant/settings", settings(**change))
    path = tmp_path / "assistant-api.json"
    path.write_bytes(b"{broken")
    assert assistant.options()["error"] and not assistant.options()["model"]
    server.post("/api/assistant/settings", settings(key="new-key"))
    assert ai_settings.current().key == "new-key"
    for invalid in [b"{}", b"html", b"[]", b'{"choices":[{"message":{"content":"new-key"}}]}']:
        monkeypatch.setattr(assistant, "urlopen", lambda *a, raw=invalid, **kw: BytesIO(raw))
        with pytest.raises(ValueError) as exc:
            server.post("/api/assistant/test", settings())
        assert "new-key" not in str(exc.value)


def test_do_not_follow_redirects():
    visited = []

    class Redirect(BaseHTTPRequestHandler):
        def do_GET(self):
            visited.append(self.path)
            self.send_response(302 if self.path != "/other" else 200)
            self.send_header("Location", "/other")
            self.end_headers()

    with ThreadingHTTPServer(("127.0.0.1", 0), Redirect) as http:
        worker = Thread(target=http.serve_forever, daemon=True)
        worker.start()
        try:
            data = settings(baseUrl=f"http://127.0.0.1:{http.server_port}/v1", key="local-test")
            with pytest.raises(ValueError, match="重定向"):
                server.post("/api/assistant/models", data)
            assert visited == ["/v1/models"]
        finally:
            http.shutdown()
            worker.join()


def test_settings_http_boundaries(tmp_path, monkeypatch):
    # Even an incorrectly placed state directory must not expose the raw credentials.
    monkeypatch.setattr(server, "WEB", tmp_path)
    path = "/api/assistant/settings"
    headers = {"Content-Type": "application/json", "X-Studio": "1"}
    body = jobs.encode(settings(key="fake-local-key"))
    with ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as http:
        worker = Thread(target=http.serve_forever, daemon=True)
        worker.start()
        base = f"http://127.0.0.1:{http.server_port}"
        try:
            for extra in [{}, headers | {"Origin": "https://other.example"}]:
                with pytest.raises(HTTPError) as error:
                    urlopen(Request(base + path, body, extra))
                assert error.value.code == 403
            assert not list(tmp_path.iterdir())
            with urlopen(Request(base + path, body, headers)) as saved:
                assert b"fake-local-key" not in saved.read()
            with urlopen(base + path) as response:
                assert response.headers["Cache-Control"] == "no-store"
                raw = response.read()
                assert b"fake-local-key" not in raw and json.loads(raw)["hasKey"]
            for name in ["assistant-api.json", ".assistant-api.test"]:
                if name.startswith("."):
                    (tmp_path / name).write_text("fake-local-key")
                with pytest.raises(HTTPError) as error:
                    urlopen(base + "/" + name)
                assert error.value.code == 404
        finally:
            http.shutdown()
            worker.join()


def test_failed_save_keeps_previous_configuration(tmp_path, monkeypatch):
    before = ai_settings.save(settings(key="original"))

    def fail(*args):
        raise OSError("disk unavailable")

    monkeypatch.setattr(ai_settings.os, "replace", fail)
    with pytest.raises(ValueError, match="保存失败"):
        ai_settings.save(settings(key="replacement"))
    assert ai_settings.current() == before
    assert [f.name for f in tmp_path.iterdir()] == ["assistant-api.json"]


@pytest.mark.parametrize(
    ("locale", "language"),
    [
        ("en-US", "英语"),
        ("ko-KR", "韩语"),
        ("ja-JP", "日语"),
        ("zh-CN", "中文"),
        (None, "中文"),
        ("unknown", "中文"),
        (["en-US"], "中文"),
    ],
)
def test_assistant_uses_only_supported_reply_languages(monkeypatch, locale, language):
    profile = ai_settings.save(settings(key="fake-test-key"))
    cfg = default_config("demo")

    def chat(_profile, messages, *, timeout):
        assert f"以{language}回答" in messages[0]["content"]
        context = json.loads(messages[1]["content"])
        assert context["question"] == "原文 {0}"
        assert context["strategy"] == cfg
        return '{"text":"OK"}'

    monkeypatch.setattr(assistant, "_chat", chat)
    body = dict(config=cfg, text="原文 {0}", version=profile.version, useModel=True, locale=locale)
    assert assistant.respond(body) == {"text": "OK"}


def test_saved_model_plain_text_is_read_only_and_only_structured_proposals_allow_edits(monkeypatch):
    profile = ai_settings.save(settings(key="fake-test-key"))
    body = {
        "config": default_config("demo"),
        "text": "调整调仓",
        "version": profile.version,
        "useModel": True,
    }

    def reply(request, timeout):
        assert request.get_header("Authorization") == "Bearer fake-test-key"
        return BytesIO(jobs.encode({"choices": [{"message": {"content": content}}]}))

    monkeypatch.setattr(assistant, "urlopen", reply)
    content = '仅作参考 {"patch":{"rebalance":4}}'
    assert assistant.respond(body) == {"text": content}
    proposal = '{"text":"预览","patch":{"rebalance":4,"node":"unapproved"}}'
    fence = chr(96) * 3
    for content in [proposal, f"{fence}json\n{proposal}\n{fence}", f"{fence}\n{proposal}\n{fence}"]:
        assert assistant.respond(body) == {"text": "预览", "patch": {"rebalance": 4}}
    content = '{"text":"描述","patch":{"node":"unapproved"}}'
    assert assistant.respond(body) == {"text": "描述"}
    for content in ['{"text":"不完整"', '{"text":null}', '{"text":"危险","patch":{"code":"import os"}}']:
        with pytest.raises(ValueError):
            assistant.respond(body)


def test_assistant_trace_contains_only_completed_service_steps(monkeypatch):
    profile = ai_settings.save(settings(key="fake-test-key"))
    cfg = default_config("demo")
    body = dict(config=cfg, text="问题", useModel=True, version=profile.version, includeTrace=True)
    output = {"text": "预览", "patch": {"rebalance": 4}, "reasoning": "not for display"}

    def chat(_profile, messages, *, timeout):
        context = json.loads(messages[1]["content"])
        assert len(messages) == 2
        assert set(context) == {"question", "strategy", "metrics", "params"}
        return json.dumps(output)

    row = {"id": 5, "metrics": {"sample": 0.5}, "params": {"window": 6}}
    monkeypatch.setattr(assistant, "_chat", chat)
    monkeypatch.setattr(assistant, "_context", lambda _: ({}, row))
    ticks = iter([1.0, 1.001, 1.054, 1.057, 2.0, 2.003, 2.028])
    monkeypatch.setattr(assistant, "monotonic", lambda: next(ticks))
    assert assistant.respond(body) == {
        "text": "预览",
        "patch": {"rebalance": 4},
        "trace": {"contextMs": 1, "answerMs": 53, "validationMs": 3, "rowId": 5},
    }
    monkeypatch.setattr(assistant, "_context", lambda _: (None, None))
    del output["patch"]
    assert assistant.respond(body) == {"text": "预览", "trace": {"contextMs": 3, "answerMs": 25}}
