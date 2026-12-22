"""Native GPU discovery may warm the local kernel cache, never a remote run."""

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from threading import Event, Thread

import pytest

from studio import devices, market, precompile, server

CARD = {"capability": "8.6", "available": True, "usePackage": True}


def wait_ready(compiler):
    end = time.monotonic() + 5
    while time.monotonic() < end:
        with compiler.lock:
            if not compiler.pending:
                return
        time.sleep(.01)
    pytest.fail("precompiler did not become idle")


@pytest.fixture
def compiler():
    service = precompile.Precompiler()
    try:
        yield service
    finally:
        service.close()


def test_probe_returns_while_compiling_and_repeated_probes_share_work(monkeypatch):
    node = {"id": "test", "host": "gpu.invalid", "port": 22, "platform": "windows", "root": ""}
    cards = [CARD, dict(CARD, index=1)]
    monkeypatch.setattr(devices, "profile", lambda _: node)
    monkeypatch.setattr(devices, "probe", lambda _: cards)
    monkeypatch.setattr(server.GPU_METRICS, "register", lambda _, result: result)
    monkeypatch.setattr(market, "datasets", lambda: [{"count": 5951}])
    started, release = Event(), Event()
    compiled = []

    def compile_once(sm, widths):
        compiled.append((sm, widths))
        started.set()
        assert release.wait(10)

    with server.StudioServer(("127.0.0.1", 0), server.Handler) as http:
        pc = http.precompiler
        monkeypatch.setattr(pc, "_compile", compile_once)
        thread = Thread(target=http.serve_forever, args=(.05,), daemon=True)
        thread.start()

        def probe(platform="windows"):
            request = urllib.request.Request(
                f"http://127.0.0.1:{http.server_port}/api/nodes/probe",
                data=json.dumps({
                    "id": "test", "confirmHost": node["host"], "confirmPort": 22, "confirmPlatform": platform,
                }).encode(),
                headers={"Content-Type": "application/json", "X-Studio": "1"},
            )
            with urllib.request.urlopen(request, timeout=3) as response:
                return json.load(response)

        try:
            with pytest.raises(urllib.error.HTTPError) as rejected:
                probe("linux")
            assert rejected.value.code == 400 and not pc.pending and not compiled
            assert probe() == cards
            assert started.wait(3)
            assert probe() == cards and pc.pending == {86}
            release.set()
            wait_ready(pc)
            assert probe() == cards
            wait_ready(pc)
            assert compiled == [(86, [5951])]
        finally:
            release.set()
            http.shutdown()
            thread.join()
    assert pc.closed


def test_only_native_targets_and_new_wide_datasets_are_queued(compiler, monkeypatch):
    widths = [None, "5951", 160, 4096, 8193]
    monkeypatch.setattr(market, "datasets", lambda: [{"count": n} for n in widths])
    compiled = []
    monkeypatch.setattr(compiler, "_compile", lambda sm, sizes: compiled.append((sm, sizes)))
    compiler.request([CARD])
    wait_ready(compiler)
    assert not compiled
    widths.extend((4097, 4097, 8191, 8192))
    compiler.request([dict(CARD, capability=sm) for sm in (None, "7.0", "8.60", "8.6 -x", 86)]
                     + [dict(CARD, available=False), dict(CARD, usePackage=False)])
    wait_ready(compiler)
    assert not compiled
    compiler.request([CARD, dict(CARD, capability="7.5"), dict(CARD, capability="12.0")])
    wait_ready(compiler)
    assert sorted(compiled) == [(sm, [4097, 8191]) for sm in (75, 86, 120)]
    widths.append(5900)
    compiler.request([CARD])
    wait_ready(compiler)
    assert compiled[-1] == (86, [5900])
    assert compiler.ready[86] == {4097, 5900, 8191}


def test_failed_warmup_can_retry_and_never_marks_a_width_ready(compiler, monkeypatch, caplog):
    monkeypatch.setattr(market, "datasets", lambda: [{"count": 5951}])
    attempts = []

    def fail_first(sm, sizes):
        attempts.append(sm)
        if len(attempts) == 1:
            raise OSError("compiler unavailable")

    monkeypatch.setattr(compiler, "_compile", fail_first)
    compiler.request([CARD])
    wait_ready(compiler)
    assert not compiler.ready and "compiler unavailable" in caplog.text
    compiler.request([CARD])
    wait_ready(compiler)
    assert compiler.ready == {86: {5951}} and attempts == [86, 86]


@pytest.mark.parametrize("timed_out", [False, True])
def test_shutdown_and_timeout_release_child(compiler, monkeypatch, timed_out):
    started, terminated = Event(), Event()
    calls = []

    class Child:
        def __init__(self, command, **kwargs):
            calls.append((command, kwargs))

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def wait(self, timeout):
            started.set()
            if timed_out:
                raise subprocess.TimeoutExpired("compile", timeout)
            assert terminated.wait(5)
            return -1

    monkeypatch.setattr(market, "datasets", lambda: [{"count": 5951}])
    monkeypatch.setattr(precompile.subprocess, "Popen", Child)
    monkeypatch.setattr(precompile, "_terminate", lambda proc: terminated.set())
    compiler.request([dict(CARD, host="gpu.invalid", uuid="test-only")])
    assert started.wait(3)
    if timed_out:
        wait_ready(compiler)
    compiler.close()
    compiler.request([CARD])
    assert terminated.is_set() and not compiler.ready and not compiler.processes and not compiler.pending
    (command, options), = calls
    assert command == [sys.executable, "-m", "studio.precompile", "86", "5951"]
    assert options["cwd"] == market.ROOT and options["env"]["CUDA_VISIBLE_DEVICES"] == ""
    assert options["start_new_session"] == (os.name == "posix")


def test_offline_precompile_reuses_cubins_across_processes(tmp_path):
    nvrtc = pytest.importorskip("cuda.bindings.nvrtc")
    from sandevistan._shared_rank import _check

    try:
        supported = _check(nvrtc.nvrtcGetSupportedArchs())
    except (RuntimeError, OSError):
        pytest.skip("NVRTC unavailable")
    if 86 not in supported:
        pytest.skip("NVRTC cannot target SM 86")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", TRITON_CACHE_DIR=str(tmp_path), SANDEVISTAN_RANK_ALGO="auto")

    def warm():
        subprocess.run([sys.executable, "-m", "studio.precompile", "86", "5951"],
                       cwd=market.ROOT, env=env, timeout=90, check=True)
        return {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*.cubin")}

    before = warm()
    assert {p.stem for p in before} >= {
        "factor_rank64", "return_order64", "pair_rank64", "portfolio_order64",
        "_wide_pearson_kernel", "_paired_returns", "_rolling_kernel", "_shift", "_copy",
    }
    assert sum(p.stem == "_wide_masked_portfolio" for p in before) == 2
    assert warm() == before
