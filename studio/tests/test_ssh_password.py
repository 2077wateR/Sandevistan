"""Studio's SSH flows, using local stand-ins only."""

import gzip
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from studio import devices, jobs, server
from studio.templates import default_config

NODE = {"name": "Lab", "host": "dev@node.invalid", "port": 2222, "root": "/opt/Sandevistan"}
SECRET = "  测试 $'%!^&\\` < > |  "
CARD = "11111111-1111-1111-1111-111111111111"


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(devices, "STATE", tmp_path)
    monkeypatch.setattr(jobs, "STATE", tmp_path)
    monkeypatch.setattr(devices, "_PASSWORDS", {})
    return tmp_path


def save(**changes):
    return server.post("/api/nodes", NODE | {"auth": "password", "password": SECRET} | changes)


def confirmation(node):
    return {"id": node["id"], "confirmHost": node["host"], "confirmPort": node["port"]}


def job_request(node):
    return {
        **confirmation(node),
        "node": node["id"],
        "config": default_config("demo"),
        "ordinal": 0,
        "uuid": CARD,
    }


def test_password_lifecycle_stays_offline_and_private(home, monkeypatch):
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("must not connect"))
    [node] = save()
    assert node["auth"] == "password" and node["hasPassword"]
    assert "password" not in node and SECRET not in repr(node)
    assert server.bootstrap()["nodes"] == [node]
    path = home / "nodes.json"
    assert json.loads(path.read_bytes()) == [NODE | {"auth": "password", "id": node["id"]}]
    if os.name == "posix":
        assert path.stat().st_mode & 0o777 == 0o600
    [edited] = devices.update_profile(node | {"name": "Renamed", "password": ""})
    assert edited == node | {"name": "Renamed"}
    [key] = devices.update_profile(edited | {"auth": "key"})
    assert not key["hasPassword"] and not devices._PASSWORDS
    assert "-oBatchMode=yes" in devices.worker_command(key)
    [changed] = save(id=node["id"])
    assert devices.update_profile(changed, remove=True) == []
    assert not devices._PASSWORDS


def test_legacy_nodes_are_key_only_and_private_fields_are_never_returned(home):
    (home / "nodes.json").write_text(json.dumps([NODE | {"id": "old", "password": SECRET}]))
    [node] = devices.profiles()
    assert node == NODE | {"id": "old", "auth": "key", "hasPassword": False}
    assert "-oBatchMode=yes" in devices.worker_command(node)
    assert "password" not in devices.profile("old")
    devices.update_profile(node)
    assert "password" not in json.loads((home / "nodes.json").read_bytes())[0]


@pytest.mark.parametrize(
    "change", [{"host": "dev@another.invalid"}, {"host": "other@node.invalid"}, {"port": 22}]
)
def test_password_cannot_follow_changed_destination(change):
    [node] = save()
    with pytest.raises(ValueError, match="密码"):
        devices.update_profile(node | change)
    assert devices.profiles() == [node]
    [updated] = devices.update_profile(node | change | {"password": "replacement"})
    assert updated["hasPassword"]
    with pytest.raises(ValueError, match="密码"), devices.ssh_options(node):
        pytest.fail("stale node should not authenticate")


@pytest.mark.parametrize("value", ["", None, True, 12, ["pw"], "a\nb", "a\rb", "a\0b", "中" * 342, "\ud800"])
def test_invalid_password_rejected_without_disclosure(value):
    with pytest.raises(ValueError, match="密码"):
        save(password=value, hasPassword=True)
    assert not devices.profiles() and not devices._PASSWORDS


def test_password_unavailable_after_restart_and_confirmation_still_required(monkeypatch):
    [node] = save()
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("must not connect"))
    with pytest.raises(ValueError, match="确认"):
        server.post("/api/nodes/probe", confirmation(node) | {"confirmPort": 22})
    with pytest.raises(ValueError, match="确认"):
        jobs.Scheduler().submit(job_request(node) | {"confirmHost": "another.invalid"})
    devices._PASSWORDS.clear()
    [cold] = devices.profiles()
    assert cold == node | {"hasPassword": False}
    with pytest.raises(ValueError, match="密码"):
        server.post("/api/nodes/probe", confirmation(cold))
    with pytest.raises(ValueError, match="密码"):
        jobs.Scheduler().submit(job_request(cold))
    with pytest.raises(ValueError, match="密码"):
        devices.update_profile(node)
    assert save(id=node["id"]) == [node]


def test_password_validation_and_transactional_update(home, monkeypatch):
    [node] = save()
    with pytest.raises(ValueError, match="认证"):
        save(auth="unexpected")
    with pytest.raises(ValueError, match="密码"):
        save(auth="key", id=node["id"])
    with pytest.raises(ValueError, match="已保存"):
        save(password="different")
    previous = devices._PASSWORDS.copy()
    with monkeypatch.context() as patch:

        def fail(*_):
            raise OSError("disk full")

        patch.setattr(Path, "replace", fail)
        with pytest.raises(OSError):
            save(id=node["id"], password="different")
    assert previous == devices._PASSWORDS and devices.profiles() == [node]
    assert list(home.iterdir()) == [home / "nodes.json"]


def test_askpass_is_single_use_and_uses_no_secret_files_or_environment():
    [node] = save()
    original = os.environ.get("SSH_ASKPASS")
    with devices.ssh_options(node) as options:
        env = options["env"]
        assert all(SECRET not in v for v in env.values()) and env["SSH_ASKPASS_REQUIRE"] == "force"
        helper = Path(env["SSH_ASKPASS"])
        assert all(SECRET.encode() not in p.read_bytes() for p in helper.parent.iterdir() if p.is_file())

        def run(**overrides):
            return subprocess.run(
                [str(helper), "password:"],
                env=env | overrides,
                capture_output=True,
                timeout=10,
                check=False,
            )

        assert not run(SSH_ASKPASS_PROMPT="confirm").stdout
        assert run().stdout == SECRET.encode()
        assert not run().stdout
    assert not helper.exists() and os.environ.get("SSH_ASKPASS") == original


def test_overlapping_connections_and_profile_removal_are_isolated():
    [first] = save()
    _, second = save(host="other@node.invalid", password="second")
    assert save(id=first["id"]) == [first, second]
    with devices.ssh_options(first) as one, devices.ssh_options(second) as two:
        left, right = one["env"], two["env"]
        assert left["SDV_ASKPASS_CHANNEL"] != right["SDV_ASKPASS_CHANNEL"]
        for env, password in [(right, b"second"), (left, SECRET.encode())]:
            assert subprocess.check_output([env["SSH_ASKPASS"], "password:"], env=env, timeout=10) == password
    assert devices.update_profile(first, remove=True) == [second]
    with pytest.raises(ValueError, match="密码"), devices.ssh_options(first):
        pytest.fail("deleted profile should not authenticate")
    # A client predating the auth field may edit the name without losing the credential.
    [renamed] = devices.update_profile({k: v for k, v in second.items() if k != "auth"} | {"name": "Other"})
    assert renamed == second | {"name": "Other"}


def test_probe_requests_password_once_and_sanitizes_errors(monkeypatch):
    [node] = save()
    seen = []

    def fake(command, **kwargs):
        assert SECRET not in command and "-oPreferredAuthentications=password" in command
        assert "-oNumberOfPasswordPrompts=1" in command and "-oBatchMode=no" in command
        assert "-oStrictHostKeyChecking=yes" in command and "-oClearAllForwardings=yes" in command
        assert command[-3:-1] == ["--", NODE["host"]]
        assert " ".join(devices.SMI) in command[-1]
        assert SECRET not in str(command) and SECRET not in kwargs["input"]
        seen.append(Path(kwargs["env"]["SSH_ASKPASS"]))
        assert seen[-1].is_file()
        if len(seen) == 1:
            return subprocess.CompletedProcess(command, 0, f"0, GPU-{CARD}, Test, 8192, 0, 0, 0, 1, 8.6")
        raise subprocess.CalledProcessError(255, command, stderr="Permission denied. " + SECRET)

    monkeypatch.setattr(subprocess, "run", fake)
    [card] = server.post("/api/nodes/probe", confirmation(node))
    assert card["uuid"] == CARD and card["available"]
    with pytest.raises(ValueError, match="密码") as error:
        devices.probe(node)
    assert SECRET not in str(error.value) and all(not p.exists() for p in seen)


def test_windows_probe_preserves_the_native_query(monkeypatch):
    [node] = save(root="D:/Quant Research/Sandevistan")

    def fake(command, **kwargs):
        assert command[-1] == " ".join(devices.SMI)
        assert kwargs["stdin"] == subprocess.DEVNULL and "input" not in kwargs
        return subprocess.CompletedProcess(command, 0, f"0, GPU-{CARD}, Test, 8192, 0, 0, 0, 1, 8.6")

    monkeypatch.setattr(subprocess, "run", fake)
    [card] = devices.probe(node)
    assert card["available"] and card["uuid"] == CARD


@pytest.mark.parametrize("ready", [True, False])
def test_cuda_readout_keeps_nvml_and_project_issues_distinct(monkeypatch, ready):
    [node] = save(autoPrepare=False)
    attempts = []

    def fake(command, **kwargs):
        attempts.append(command)
        assert "nvidia-smi" in command[-1] and "python3 -I -B -S -" in command[-1]
        assert "cuDeviceGetUuid" in kwargs["input"]
        missing = "" if ready else "SDV_MISSING_ROOT\n"
        return subprocess.CompletedProcess(
            command, 0, f"{missing}SDV_CUDA_FALLBACK\n0,{CARD},Example GPU,7834,,,,,8.6\n",
            stderr="Failed to initialize NVML: Driver/library version mismatch " + SECRET,
        )

    monkeypatch.setattr(subprocess, "run", fake)
    [card] = server.post("/api/nodes/probe", confirmation(node))
    assert len(attempts) == 1 and card["uuid"] == CARD and card["available"] is ready
    assert card["total"] == 7834 and card["used"] is card["temperature"] is card["utilization"] is None
    assert "NVML" in card["probeWarning"] and SECRET not in str(card)
    assert (NODE["root"] in card.get("projectIssue", "")) is not ready


def test_cuda_query_failure_after_login_does_not_look_like_bad_credentials(monkeypatch):
    [node] = save()

    def fake(command, **kwargs):
        raise subprocess.CalledProcessError(
            127, command, output="Driver/library version mismatch\nSDV_CUDA_FALLBACK\n",
            stderr="python3: Permission denied " + SECRET,
        )

    monkeypatch.setattr(subprocess, "run", fake)
    with pytest.raises(ValueError, match="SSH 已连接.*NVML.*CUDA") as error:
        devices.probe(node)
    assert SECRET not in str(error.value)


@pytest.mark.skipif(os.name != "posix", reason="Requires a POSIX shell")
def test_linux_probe_checks_worker_without_running_it_or_requiring_python_for_smi(home, monkeypatch):
    root = home / "project"
    [node] = save(root=str(root))
    smi = home / "nvidia-smi"
    smi.write_text(f"#!/bin/sh\necho '0, GPU-{CARD}, Card, 8192, 123, 4, 55, 555.99, 8.6'\n")
    smi.chmod(0o700)
    python = root / ".venv/bin/python"
    worker = root / "studio/worker.py"
    # Exercise the actual shell command against the temporary folder, never SSH.
    monkeypatch.setattr(devices, "ssh_command", lambda _, command: ["/bin/sh", "-c", command])
    monkeypatch.setenv("PATH", f"{home}:/bin")
    assert "目录" in devices.probe(node)[0]["projectIssue"]
    root.mkdir()
    assert "worker.py" in devices.probe(node)[0]["projectIssue"]
    worker.parent.mkdir()
    worker.touch()
    assert ".venv" in devices.probe(node)[0]["projectIssue"]
    python.parent.mkdir(parents=True)
    python.write_text("#!/bin/sh\nexit 1\n")
    python.chmod(0o700)
    [card] = devices.probe(node)
    assert card["available"] and card["uuid"] == CARD and card["used"] == 123
    assert "projectIssue" not in card and "probeWarning" not in card


def test_password_worker_keeps_json_and_reports_secret_free(home, monkeypatch, caplog):
    [node] = save()
    # Only this local program runs. Mimic OpenSSH consuming askpass, then a remote worker.
    script = """
import json, os, subprocess, sys
helper = os.environ["SSH_ASKPASS"]
password = subprocess.check_output([helper, "password:"]).rstrip(b"\\r\\n")
payload = sys.stdin.buffer.read()
assert password and password not in payload
request = json.loads(payload)
assert set(request) == {"config", "ordinal", "uuid", "checkGrid"}
print(json.dumps({"grid": ["float64", 16, 32]}))
rows = [{"id": i, "params": {}, "metrics": {"sharpe": i}} for i in range(12)]
result = dict(config=request["config"], rows=rows, device="GPU", seconds=1, source={})
print(json.dumps({"result": result}))
"""
    monkeypatch.setattr(jobs, "worker_command", lambda _: [sys.executable, "-c", script])
    scheduler = jobs.Scheduler()
    job = scheduler.submit(job_request(node))
    deadline = time.monotonic() + 15
    while scheduler.active and time.monotonic() < deadline:
        time.sleep(0.02)
    status = scheduler.status(job["id"])
    assert status["state"] == "done", status
    assert SECRET not in str(status) + caplog.text
    assert jobs.history()[0]["node"] == NODE["name"]
    assert SECRET.encode() not in gzip.decompress(next(home.glob("runs/*.gz")).read_bytes())


@pytest.fixture
def vault(monkeypatch):
    from studio import ssh_credentials

    store = {}
    key = ssh_credentials._key
    monkeypatch.setattr(ssh_credentials, "read", lambda home, node: store.get(key(home, node)))
    monkeypatch.setattr(ssh_credentials, "store", lambda home, node, value: store.update({key(home, node): value}))
    monkeypatch.setattr(ssh_credentials, "clear", lambda home, node: store.pop(key(home, node), None))
    return store


def test_remember_survives_restart_changes_and_forget(home, vault, monkeypatch):
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("must not connect"))
    [node] = save(rememberPassword=True)
    assert node["rememberPassword"] and node["hasPassword"] and not devices._PASSWORDS
    assert list(vault.values()) == [SECRET.encode()]
    assert "password" not in json.loads((home / "nodes.json").read_bytes())[0]
    assert SECRET not in str(server.bootstrap()["nodes"])
    devices._PASSWORDS.clear()
    [cold] = devices.profiles()
    assert cold == node and devices._password(cold) == SECRET.encode()
    for changed in ({"host": "someone@node.invalid"}, {"port": 2221}, {"id": "other"}):
        assert devices._password(node | changed) is None
    with pytest.raises(ValueError, match="密码"):
        devices.update_profile(node | {"port": 2221})
    assert len(vault) == 1
    [new] = devices.update_profile(node | {"port": 2221, "password": "updated"})
    assert devices._password(node) is None and devices._password(new) == b"updated"
    assert len(vault) == 1
    [renamed] = devices.update_profile(NODE | {"id": node["id"], "name": "new", "port": 2221})
    assert renamed["rememberPassword"] and devices._password(renamed) == b"updated"
    [temporary] = devices.update_profile(renamed | {"rememberPassword": False})
    assert not vault and temporary["hasPassword"]
    devices._PASSWORDS.clear()
    assert not devices.profiles()[0]["hasPassword"]


def test_upgrading_session_and_removing_credentials(vault):
    [node] = save()
    assert not vault
    [persistent] = devices.update_profile(node | {"rememberPassword": True})
    assert list(vault.values()) == [SECRET.encode()] and persistent["hasPassword"]
    [changed] = devices.update_profile(persistent | {"password": "replaced"})
    assert list(vault.values()) == [b"replaced"]
    [key] = devices.update_profile(changed | {"auth": "key"})
    assert not vault and not key["hasPassword"] and "rememberPassword" not in key
    [stored] = save(id=key["id"], rememberPassword=True)
    assert len(vault) == 1
    assert devices.update_profile(stored, remove=True) == [] and not vault


def test_locked_vault_never_falls_back_to_plaintext(home, vault, monkeypatch):
    from studio import ssh_credentials

    def locked(*args):
        raise ValueError(ssh_credentials.UNAVAILABLE)

    [node] = save()
    original = (home / "nodes.json").read_bytes()
    with monkeypatch.context() as patch:
        patch.setattr(ssh_credentials, "store", locked)
        with pytest.raises(ValueError, match="凭据库"):
            devices.update_profile(node | {"rememberPassword": True})
        assert not vault and (home / "nodes.json").read_bytes() == original
        assert devices._password(node) == SECRET.encode()
    [stored] = devices.update_profile(node | {"rememberPassword": True})
    monkeypatch.setattr(ssh_credentials, "read", locked)
    monkeypatch.setattr(ssh_credentials, "clear", locked)
    assert not devices.profiles()[0]["hasPassword"]
    with pytest.raises(ValueError, match="凭据库"):
        devices.update_profile(stored, remove=True)
    assert len(devices.profiles()) == len(vault) == 1
    assert SECRET not in (home / "nodes.json").read_text()


def test_vault_validation_and_disk_failure(home, vault, monkeypatch):
    [node] = save(rememberPassword=True)
    for bad in ["true", 1, None]:
        with pytest.raises(ValueError, match="记住"):
            devices.update_profile(node | {"rememberPassword": bad})
    def fail(*args):
        raise OSError("disk full")
    monkeypatch.setattr(devices, "_write_profiles", fail)
    with pytest.raises(OSError):
        devices.update_profile(node | {"password": "discard"})
    assert list(vault.values()) == [SECRET.encode()]
    assert devices.profiles() == [node]
