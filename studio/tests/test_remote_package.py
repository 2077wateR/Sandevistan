"""No external hosts. Exercise the cache and GPU protocol with a private local HOME."""

import platform
import subprocess
import sys
from contextlib import contextmanager
from hashlib import sha256
from itertools import islice
from types import SimpleNamespace

import numpy as np
import pytest

from studio import devices, engine, jobs, remote_package, server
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


def test_windows_pathless_probe_and_switch_are_explicit(monkeypatch):
    [node] = devices.update_profile(NODE | {"platform": "windows", "autoPrepare": True})
    assert node["root"] == "" and devices.node_platform(devices.profile(node["id"])) == "windows"
    [node] = devices.update_profile(NODE | {"id": node["id"], "name": "Renamed"})
    assert node["platform"] == "windows"
    confirm = {"id": node["id"], "confirmHost": node["host"], "confirmPort": node["port"]}
    called = []

    def run(command, **kwargs):
        called.append(command)
        assert kwargs["stdin"] == subprocess.DEVNULL and "input" not in kwargs
        assert "-oStrictHostKeyChecking=yes" in command
        script = command[-1]
        assert script.startswith("powershell.exe ") and r"System32\nvidia-smi.exe" in script
        assert "python" not in script and "CreateDirectory" not in script and "\n" not in script
        output = f"0, GPU-{UUID}, RTX 2080 Ti, 11264, 25, 0, 30, 566.14, 7.5\r\n"
        return subprocess.CompletedProcess(command, 0, output + output.replace("0, GPU-1", "1, GPU-2"), "")

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(ValueError, match="系统"):
        server.post("/api/nodes/probe", confirm)
    assert not called
    cards = server.post("/api/nodes/probe", confirm | {"confirmPlatform": "windows"})
    assert len(called) == 1 and len(cards) == 2
    assert all(g["available"] and g["usePackage"] for g in cards)
    [node] = devices.update_profile(node | {"platform": "linux"})
    assert devices.node_platform(node) == "linux"
    with pytest.raises(ValueError, match="系统"):
        server.post("/api/nodes/probe", confirm | {"confirmPlatform": "windows"})
    assert len(called) == 1


@pytest.mark.parametrize("extra", [
    {"platform": "win;whoami"}, {"platform": None}, {"platform": []},
    {"platform": "windows", "root": "/opt/Sandevistan"},
    {"platform": "linux", "root": "C:/app"},
    {"platform": "windows", "autoPrepare": True, "root": "C:/app"},
])
def test_inconsistent_remote_platform_is_rejected(extra):
    with pytest.raises(ValueError):
        devices.check_profile(NODE | extra)


def test_windows_package_stays_native_and_requires_uuid(monkeypatch):
    from sandevistan import _remote_cuda

    image = b"MZ" + bytes(range(256))
    node = devices.check_profile(NODE | {"platform": "windows"})
    package = {"node": node, "ordinal": 1, "uuid": UUID, "cache": True}
    actual = SimpleNamespace(device_uuid=lambda: UUID, sm=75)

    @contextmanager
    def connect(target, *, cached_command):
        assert target.platform == "windows" and target.device == 1 and target.cache
        ssh = cached_command(image)
        assert ssh[-2] == node["host"] and "-oStrictHostKeyChecking=yes" in ssh
        cmd = ssh[-1]
        assert cmd.startswith("powershell.exe ") and len(cmd) < 8100
        assert "\n" not in cmd and sha256(image).hexdigest() in cmd
        assert "LOCALAPPDATA" in cmd and "ReparsePoint" in cmd and "workers-v1" in cmd
        assert all(x in cmd for x in ("SDVWRITE", "SDVREUSE", "SDVBOOT1", "OpenStandardInput"))
        assert node["name"] not in cmd and node["host"] not in cmd
        yield actual

    monkeypatch.setattr(_remote_cuda, "connect", connect)
    with remote_package.session(package) as worker:
        assert worker is actual
    with pytest.raises(ValueError, match="显卡顺序"), remote_package.session(package | {"uuid": "stale"}):
        pytest.fail("a stale UUID must not receive panels")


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
        remote_package.session(package | {"uuid": UUID, "cache": True}),
    ):
        pytest.fail("a different GPU cannot receive panels")
    store = tmp_path / ".cache/sandevistan/blocks-v1"
    assert not store.exists()
    monkeypatch.setenv("SDV_CACHE_DIR", str(tmp_path / "index"))
    cold = engine.evaluate(cfg, 0, package=package | {"cache": True})
    warm = engine.evaluate(cfg, 0, package=package | {"cache": True})
    assert store.exists()
    assert cold["transfer"]["kernelUploaded"] > 0
    assert cold["transfer"]["panelUploaded"] > 0
    assert warm["transfer"]["kernelUploaded"] == warm["transfer"]["panelUploaded"] == 0
    assert warm["transfer"]["hits"] > 0
    assert 0 < warm["transfer"]["sent"] < cold["transfer"]["sent"]
    for k in ("rows", "dates", "benchmark", "extraResults"):
        assert cold[k] == warm[k]


def test_resident_buffers_refresh_changed_inputs_and_release_one_layout():
    torch = pytest.importorskip("torch")
    from sandevistan._remote_cuda import Buffer
    from sandevistan._remote_program import Program, ResidentPrograms, _Launch

    class Device:
        sm = 86
        free = total = 8 << 30
        resets = 0
        cache = None

        def __init__(self):
            self.buffers = []
            self.uploads = []
            self.kernels = []

        def module(self, *args):
            self.kernels.append(args)
            return len(self.kernels) - 1

        def reset(self):
            self.resets += 1
            self.kernels.clear()
            self.buffers.clear()

        def allocate(self, count, dtype):
            buf = Buffer(len(self.buffers), count * dtype.itemsize, dtype)
            self.buffers.append(buf)
            return buf

        @property
        def allocated(self):
            return sum(b.size for b in self.buffers)

        def upload_panel(self, buf, panel):
            assert buf in self.buffers
            self.uploads.append(panel.clone())

    worker = Device()
    stats = {}
    resident = ResidentPrograms(worker, stats)
    returns = torch.arange(12, dtype=torch.float32)

    def build(count, kernel=b"abc", panel=returns):
        p = Program(resident)
        data = p.panel(panel)
        out = p.array(1)
        assert resident.module(kernel, "kernel", 4, 0) == 0
        p._launches.append(_Launch(0, (1, 1, 1), (data, out)))
        resident.prepare(p, count)
        assert p.worker is worker and p.capacity >= count
        assert p._launches[0].args[1] == out
        return p._launches[0].args[0].id

    build(4)
    build(2)
    assert len(worker.uploads) == 1 and len(worker.kernels) == 1
    assert stats["residentBytes"] == returns.numel() * 4
    returns.add_(1)
    build(4)
    assert len(worker.uploads) == 2 and torch.equal(worker.uploads[-1], returns)
    other = returns.neg()
    assert build(4, panel=other) == 2
    assert build(4, panel=returns) == 0
    assert build(4, panel=other) == 2
    assert len(worker.uploads) == 3
    build(4, kernel=b"other")
    assert worker.resets == 1 and len(worker.uploads) == 4
    build(9, kernel=b"other")
    assert worker.resets == 2
    build(9, kernel=b"other", panel=returns[:6])
    assert worker.resets == 3
    resident.close()
    assert worker.resets == 4 and not worker.buffers and not worker.kernels
    # Keep all previous tensors alive to force eviction in the native pool.
    panels = [returns + i for i in range(60)]
    for panel in panels:
        build(2, panel=panel)
    assert len(worker.buffers) == 2 + 24
    resident.close()
    worker.free = (768 << 20) + 70
    worker.total = 1 << 30
    build(2)
    assert build(2, panel=other) == 0
    assert len(worker.buffers) == 2
    with torch.inference_mode():
        item = returns.clone()
        count = len(worker.uploads)
        build(2, panel=item)
        build(2, panel=item)
        assert len(worker.uploads) == count + 2
    resident.close()


def test_resident_stage_cache_requires_successful_identical_dependency_chain():
    torch = pytest.importorskip("torch")
    from sandevistan._remote_cuda import Buffer
    from sandevistan._remote_program import BATCH, Program, ResidentPrograms, _Launch

    class Worker:
        sm = 86
        free = total = 8 << 30
        cache = None
        allocated = 0
        fail = False

        def reset(self):
            self.slots = self.modules = 0
            self.ran = []

        def module(self, *unused):
            self.modules += 1
            return self.modules - 1

        def allocate(self, count, dtype):
            self.slots += 1
            return Buffer(self.slots - 1, count * dtype.itemsize, dtype)

        def upload_panel(self, *unused):
            pass

        def launch(self, kernel, grid, args):
            self.ran.append(kernel)

        def download(self, buf, shape):
            if self.fail:
                raise RuntimeError("interrupted")
            return np.zeros(shape)

    worker = Worker()
    worker.reset()
    session = ResidentPrograms(worker, {})
    data = torch.arange(12, dtype=torch.float32)

    def build(panel=data, period=3, graph=b"a", offset=0):
        p = Program(session)
        src = p.panel(panel)
        a, b = p.array(12, fixed=True), p.array(12, fixed=True)
        out = p.array(12)
        for name in (graph, b"rank", b"final"):
            session.module(name, "function", 4, 0)
        arg = Buffer(src.id, src.size, src.dtype, offset=offset)
        p._launches.append(_Launch(0, (12, 1, 1), (arg, a, period)))
        p.mark_fixed(0, [src], [a])
        p._launches.append(_Launch(1, (12, 1, 1), (a, b)))
        p.mark_fixed(1, [a], [b], rank=True)
        p._launches.append(_Launch(2, (12, 1, 1), (b, out, BATCH)))
        p.mark_fixed(2, [b], [out])
        session.prepare(p, 2)
        worker.ran.clear()
        return lambda: (p.run(2, {}, {"result": out}), worker.ran.copy())[1]

    cold = [0, 1, 2]
    first = build()
    assert build()() == cold
    with pytest.raises(RuntimeError, match="no longer resident"):
        first()
    assert build()() == [2]
    assert session.stats["fixedRanksReused"] == 1
    assert session.stats["fixedStagesReused"] == 2
    data.add_(1)
    assert build()() == cold
    assert build(period=7)() == cold
    assert build(period=7)() == [2]
    assert build(period=7, offset=4)() == cold
    assert build(graph=b"other")() == cold
    assert build(graph=b"other")() == [2]
    other = data.clone()
    assert build(panel=other)() == cold
    assert build()() == cold
    assert build(panel=other)() == cold
    with torch.inference_mode():
        tensor = data.clone()
        assert build(panel=tensor)() == cold
        assert build(panel=tensor)() == cold
    worker.fail = True
    with pytest.raises(RuntimeError, match="interrupted"):
        build()()
    worker.fail = False
    assert build()() == cold
    assert build()() == [2]
    session.close()
    assert session.state is None


@LINUX
@pytest.mark.parametrize("first, hits, cache", [(1, 12, False), (2, 22, False), (2, 22, True)])
def test_streaming_remote_keeps_panels_in_vram_and_resets_between_windows(monkeypatch, tmp_path, first, hits, cache):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("Linux CUDA GPU required")
    uuid = str(torch.cuda.get_device_properties(0).uuid)
    package = {"node": devices.check_profile(NODE), "ordinal": 0, "uuid": uuid, "cache": cache}
    monkeypatch.setenv("SDV_CACHE_DIR", str(tmp_path / "index"))
    monkeypatch.setattr(devices, "ssh_command", lambda node, cmd: ["env", f"HOME={tmp_path}", "sh", "-c", cmd])
    cfg = default_config("demo") | {
        "start": "2024-01-02", "end": "2024-02-09",
        "extraRanges": [{"start": "2025-02-03", "end": "2025-03-06"}],
        "axes": [{"name": "window", "values": [3, 4, 5]},
                 {"name": "period", "values": list(range(first, first + 4))},
                 {"name": "weight", "values": [.1, .9]}],
    }

    def run(package):
        queue = [iter(range(24)), iter(range(24))]
        rows = []
        stats = engine.evaluate(
            cfg, 0, package=package, shard=[0, 1], pull=lambda w: list(islice(queue[w], 8)),
            emit=lambda **event: rows.extend(event.get("batch", [])),
        )
        return rows, stats

    actual, remote = run(package)
    expected, local = run(None)
    transfer = remote["transfer"]
    assert remote["completed"] == local["completed"] == 48
    # A one-bar mean changes the lowered graph. Each switch requires a fresh layout.
    assert transfer["residentPrograms"] == hits and transfer["residentBytes"] > 0
    if first > 1:
        assert transfer["residentBytes"] > transfer["panelUploaded"]
    assert transfer["cacheEnabled"] is cache and (tmp_path / ".cache/sandevistan/blocks-v1").exists() is cache
    if cache:
        again, warm = run(package)
        assert again == actual
        assert warm["transfer"]["panelUploaded"] == warm["transfer"]["kernelUploaded"] == 0
    for a, b in zip(actual, expected, strict=True):
        assert (a["id"], a["params"]) == (b["id"], b["params"])
        for entry in ("metrics", "curves", "periods"):
            for key in b[entry]:
                np.testing.assert_allclose(np.asarray(a[entry][key], dtype=float), np.asarray(b[entry][key], dtype=float),
                                           rtol=2e-5, atol=1e-6, equal_nan=True, err_msg=key)
