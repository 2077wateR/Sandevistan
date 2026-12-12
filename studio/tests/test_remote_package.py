"""No external hosts. Exercise the cache and GPU protocol with a private local HOME."""

import platform
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from studio import devices, engine, jobs, remote_package
from studio.templates import default_config

NODE = {"name": "Lab", "host": "test@worker.invalid", "port": 2222}
UUID = "11111111-1111-1111-1111-111111111111"
LINUX = pytest.mark.skipif(
    sys.platform != "linux" or platform.machine().lower() != "x86_64",
    reason="Linux x86-64 worker",
)


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(devices, "STATE", tmp_path)
    monkeypatch.setattr(devices, "_PASSWORDS", {})
    monkeypatch.setattr(jobs, "STATE", tmp_path)
    return tmp_path


def test_default_is_pathless_manual_mode_keeps_explicit_paths(monkeypatch):
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("unexpected connection"))
    [node] = devices.update_profile(NODE)
    assert devices.auto_prepare(node) and node["root"] == ""
    with pytest.raises(ValueError, match="运行包"):
        devices.worker_command(node)
    for override in [
        {"autoPrepare": "false"},
        {"autoPrepare": False},
        {"autoPrepare": True, "root": "C:/project"},
        {"autoPrepare": True, "root": "/srv/../project"},
    ]:
        with pytest.raises(ValueError):
            devices.check_profile(NODE | override)
    [node] = devices.update_profile(node | {"root": "/opt/Sandevistan", "autoPrepare": False})
    [node] = devices.update_profile(NODE | {"id": node["id"], "root": "/opt/Sandevistan"})
    assert not devices.auto_prepare(node) and "studio.worker" in devices.worker_command(node)[-1]
    assert not devices.auto_prepare(devices.check_profile(NODE | {"root": "/srv/existing"}))


@pytest.mark.parametrize("marker", ["SDV_MISSING_ROOT", "SDV_MISSING_WORKER", "SDV_MISSING_PYTHON", ""])
def test_legacy_project_checked_before_package(marker, monkeypatch):
    [node] = devices.update_profile(NODE | {"root": "/opt/Sandevistan"})
    body = f"{marker}\nSDV_CUDA_FALLBACK\n0,{UUID},Example,7834,,,,,8.6\n"
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess([], 0, body, ""))
    [gpu] = devices.probe(node)
    assert gpu["available"] and "projectIssue" not in gpu
    assert bool(gpu.get("usePackage")) == bool(marker)
    assert gpu["probeWarning"] and gpu["used"] is None


@pytest.mark.parametrize("marker", ["SDV_NO_TOOLS", "SDV_OTHER_PLATFORM"])
def test_unusable_target_is_still_identified(marker, monkeypatch):
    [node] = devices.update_profile(NODE)
    body = f"{marker}\n0,{UUID},Test,10240,0,0,0,1,8.6\n"
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess([], 0, body, ""))
    [gpu] = devices.probe(node)
    assert gpu["projectIssue"] and not gpu["available"] and "usePackage" not in gpu


def test_package_requires_separate_consent_and_local_gpu(monkeypatch):
    [node] = devices.update_profile(NODE | {"auth": "password", "password": "only-a-fixture"})
    payload = {
        "node": node["id"],
        "confirmHost": node["host"],
        "confirmPort": node["port"],
        "config": default_config("demo"),
        "ordinal": 3,
        "uuid": UUID,
    }
    scheduler = jobs.Scheduler()
    started = []
    monkeypatch.setattr(
        jobs,
        "Thread",
        lambda **kw: SimpleNamespace(start=lambda: started.append(kw["args"])),
    )
    monkeypatch.setattr(jobs, "local_devices", lambda: {"cards": []})
    for changes, match in [
        ({}, "确认"),
        ({"confirmPackage": "daily"}, "确认"),
        ({"confirmPackage": True}, "确认"),
        ({"confirmPackage": "demo", "uuid": "-" * 36}, "检测"),
        ({"confirmPackage": "demo", "confirmPort": 22}, "主机"),
        ({"confirmPackage": "demo", "node": None}, "节点"),
        ({"confirmPackage": "demo"}, "本机 CUDA"),
        (
            {"confirmPackage": "demo", "config": default_config("csv-" + "a" * 20)},
            "CSV",
        ),
    ]:
        with pytest.raises(ValueError, match=match):
            scheduler.submit(payload | changes)
    [manual] = devices.update_profile(node | {"root": "/opt/Sandevistan", "autoPrepare": False})
    with pytest.raises(ValueError, match="确认"):
        scheduler.submit(payload | {"confirmPackage": "demo"})
    assert not started
    devices.update_profile(manual | {"autoPrepare": True})
    local = {"available": True, "index": 1, "uuid": "local"}
    monkeypatch.setattr(jobs, "local_devices", lambda: {"cards": [local]})
    scheduler.submit(payload | {"confirmPackage": "demo"})
    [(_, _, request, _)] = started
    assert request["ordinal"] == 1 and request["uuid"] == "local"
    assert request["package"]["ordinal"] == 3 and request["package"]["uuid"] == UUID
    assert "only-a-fixture" not in str(request)
    assert set(request["package"]["node"]) == {
        "name",
        "host",
        "port",
        "auth",
        "autoPrepare",
        "root",
    }


@LINUX
def test_ssh_probe_is_read_only(monkeypatch, tmp_path):
    [node] = devices.update_profile(NODE)
    smi = tmp_path / "nvidia-smi"
    smi.write_text(f"#!/bin/sh\necho '0, GPU-{UUID}, Card, 8192, 123, 4, 55, 555.99, 8.6'\n")
    smi.chmod(0o700)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", f"{tmp_path}:/bin")
    monkeypatch.setattr(devices, "ssh_command", lambda _, command: ["sh", "-c", command])
    [gpu] = devices.probe(node)
    assert gpu["usePackage"] and gpu["available"]
    assert not (tmp_path / ".cache").exists()


@LINUX
def test_cache_reuse_repair_and_short_read_cleanup(tmp_path):
    home = tmp_path / "home with spaces"
    home.mkdir()
    image = b"#!/bin/sh\nprintf fixture"
    command = ["sh", "-c", remote_package.bootstrap(image)]
    cache = home / ".cache/sandevistan/studio"

    def run(data=b""):
        return subprocess.run(
            command,
            check=False,
            env={"HOME": str(home), "PATH": "/bin:/usr/bin"},
            input=data,
            capture_output=True,
            timeout=5,
        )

    for invalid in (image[:-1], image[:-1] + b"X"):
        failed = run(invalid)
        assert failed.returncode and failed.stdout == b"SDVWRITE" and not list(cache.iterdir())
    assert run(image).stdout == b"SDVWRITESDVBOOT1fixture"
    [path] = cache.iterdir()
    assert path.stat().st_mode & 0o777 == 0o700
    first = path.stat().st_mtime_ns
    assert run().stdout == b"SDVREUSESDVBOOT1fixture"
    assert path.stat().st_mtime_ns == first
    path.write_bytes(b"damaged")
    assert run(image).stdout == b"SDVWRITESDVBOOT1fixture"
    assert path.read_bytes() == image and list(cache.iterdir()) == [path]
    outside = tmp_path / "other"
    outside.mkdir()
    cache.rename(cache.with_name("old"))
    cache.symlink_to(outside)
    assert run(image).returncode != 0 and not list(outside.iterdir())


@LINUX
def test_native_ssh_session_curves_reuse_and_gpu_identity(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("Linux CUDA GPU required")
    uuid = str(torch.cuda.get_device_properties(0).uuid)
    package = {"node": devices.check_profile(NODE), "ordinal": 0, "uuid": uuid}
    calls = []

    def local(node, command):
        assert node["host"] == NODE["host"]
        calls.append(command)
        return ["env", f"HOME={tmp_path}", "sh", "-c", command]

    monkeypatch.setattr(devices, "ssh_command", local)
    cfg = default_config("demo") | {
        "start": "2024-01-02",
        "end": "2024-05-01",
        "extraRanges": [{"start": "2025-02-03", "end": "2025-05-02"}],
    }
    for i, patch in enumerate(
        [
            {},
            {"code": "score = close", "axes": [], "lag": 0, "mode": "top_k"},
            {
                "code": "score = rolling_corr(open, close * w, 7)",
                "axes": [{"name": "w", "values": [0.2, 0.4]}],
            },
        ]
    ):
        actual = engine.evaluate(cfg | patch, 0, package=package)
        assert actual["packageReused"] == bool(i) and len(calls) == i + 1
        expected = engine.evaluate(cfg | patch, 0)
        assert actual["device"] == expected["device"] and actual["ordinal"] == 0
        for left, right in [
            (actual, expected),
            (actual["extraResults"][0], expected["extraResults"][0]),
        ]:
            assert left["dates"] == right["dates"] and left["benchmark"] == right["benchmark"]
            for a, b in zip(left["rows"], right["rows"], strict=True):
                assert a["params"] == b["params"] and a["id"] == b["id"]
                for entry in ("metrics", "curves", "periods"):
                    assert a[entry].keys() == b[entry].keys()
                    for key in a[entry]:
                        np.testing.assert_allclose(
                            np.asarray(a[entry][key], dtype=float),
                            np.asarray(b[entry][key], dtype=float),
                            rtol=2e-5,
                            atol=1e-6,
                            equal_nan=True,
                            err_msg=key,
                        )
    with (
        pytest.raises(ValueError, match="重新检测"),
        remote_package.session(package | {"uuid": UUID}),
    ):
        pytest.fail("a different GPU cannot receive panels")
