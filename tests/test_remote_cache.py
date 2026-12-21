"""Exercise content validation with a real GPU and local pipes. No SSH connections."""

import os
import platform
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
from threading import Barrier

import numpy as np
import pytest
import torch

import sandevistan as sdv
from sandevistan import _remote_cache as blocks
from sandevistan import _remote_cost as costs
from sandevistan import _remote_cuda as transport

TARGET = sdv.RemoteGPU("cache@worker.invalid", port=2222, cache=True)
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")


@pytest.fixture
def store(tmp_path, monkeypatch):
    if not torch.cuda.is_available() or sys.platform != "linux" or platform.machine() != "x86_64":
        pytest.skip("Linux x86-64 worker and CUDA required")
    home = tmp_path / "worker"
    home.mkdir()
    monkeypatch.setenv("SDV_CACHE_DIR", str(tmp_path / "controller"))

    def local(target, size):
        assert target.host == TARGET.host
        return ["env", f"HOME={home}", "sh", "-c", transport._bootstrap(size)]

    monkeypatch.setattr(transport, "_ssh_command", local)
    return home / ".cache/sandevistan/blocks-v1"


def round_trip(data, target=TARGET):
    with transport.connect(target) as w:
        b = w.allocate(data.numel(), data.cpu().numpy().dtype)
        w.upload_panel(b, data)
        result = w.download(b, data.shape)
        np.testing.assert_array_equal(result, data.cpu().numpy())
        return w.transfer_stats()


def panel(rows=118, cols=187):
    return torch.arange(rows * cols, dtype=torch.float32, device="cuda").reshape(rows, cols)


def test_explicit_opt_in():
    assert not sdv.RemoteGPU("worker.invalid").cache
    assert sdv.RemoteGPU("worker.invalid", cache=True, platform="wsl").cache
    for invalid in (None, 0, 1, "true", []):
        with pytest.raises(ValueError, match="cache"):
            replace(TARGET, cache=invalid)
    windows = replace(TARGET, platform="windows")
    assert windows.cache and blocks.endpoint_key(windows) != blocks.endpoint_key(TARGET)
    assert blocks.endpoint_key(replace(windows, device=1)) == blocks.endpoint_key(windows)


@pytest.mark.skipif(os.name != "nt", reason="native Win32 file locks and Windows PowerShell")
@CUDA
def test_windows_concurrent_cold_start_increment_and_repair(tmp_path, monkeypatch):
    from sandevistan._remote_windows import bootstrap

    home = tmp_path / "用户 cache"
    home.mkdir()
    monkeypatch.setenv("LOCALAPPDATA", str(home))
    monkeypatch.setenv("SDV_CACHE_DIR", str(tmp_path / "client"))
    base = home / "Sandevistan"
    target = replace(TARGET, platform="windows")
    data = torch.arange(128 * 257, dtype=torch.float32).reshape(128, 257)

    def local(image):
        return bootstrap(len(image), digest=sha256(image).hexdigest())

    def check(ordinal, x, barrier=None):
        with transport.connect(replace(target, device=ordinal), cached_command=local) as worker:
            assert worker.device_uuid()
            buf = worker.allocate(x.numel())
            worker.upload_panel(buf, x)
            if barrier:
                barrier.wait(timeout=30)
            np.testing.assert_array_equal(worker.download(buf, x.shape), x.numpy())
            return worker.reused, worker.transfer_stats()

    # Start with an empty account and force two sessions to flush together.
    # On single-card CI both processes use that card.
    transport._worker_image("windows")
    other = min(1, torch.cuda.device_count() - 1)
    barrier = Barrier(2)
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda n: check(n, data[:-1], barrier), [0, other]))
    assert sorted(reused for reused, _ in results) == [False, True]
    assert sorted(row["panelUploaded"] for _, row in results) == [0, data[:-1].numel() * 4]
    assert all(row["cacheEnabled"] and not row["unsaved"] for _, row in results)
    assert check(other, data)[1]["panelUploaded"] == data.shape[1] * 4
    assert check(0, data)[1]["hits"] == 1
    key = base / "blocks-v1" / sha256(data.numpy().tobytes()).hexdigest()
    key.write_bytes(bytes(key.stat().st_size))
    (exe,) = (base / "workers-v1").glob("worker-*.exe")
    exe.write_bytes(b"corrupt")
    reused, stats = check(0, data)
    assert not reused and stats["misses"] == 1 and key.read_bytes() == data.numpy().tobytes()
    assert not list((base / "blocks-v1").glob(".part-*"))


def test_no_cache_without_opt_in_or_before_uuid(store):
    with transport.connect(TARGET) as w:
        assert w.device_uuid()
    stats = round_trip(panel(), replace(TARGET, cache=False))
    assert stats["panelUploaded"] == stats["panelBytes"] > 0
    assert not stats["cacheRequested"] and not stats["cacheEnabled"]
    assert not store.exists() and not blocks.state_dir().exists()


def test_repeat_append_correction_shift_and_lost_parent(store):
    data = panel()
    first = round_trip(data[:-1])
    assert first["cacheEnabled"] and first["misses"] == 1
    assert first["panelUploaded"] == data[:-1].numel() * 4
    assert store.stat().st_mode & 0o777 == 0o700
    assert all(p.stat().st_mode & 0o777 == 0o600 for p in store.iterdir())
    warm = round_trip(data[:-1])
    assert warm["panelUploaded"] == 0 and warm["hits"] == 1
    added = round_trip(data)
    assert added["patches"] == 1 and added["panelUploaded"] == data.shape[1] * 4
    data[28, 7] += 2
    revised = round_trip(data)
    assert revised["patches"] == 1 and revised["panelUploaded"] == data.shape[1] * 4
    rolled = round_trip(data[2:])
    assert rolled["patches"] == 1 and rolled["panelUploaded"] == 0
    for f in store.iterdir():
        f.unlink()
    missing = round_trip(data[1:])
    assert missing["misses"] == 1 and missing["panelUploaded"] == data[1:].numel() * 4


def test_damaged_object_expiry_and_atomic_cleanup(store):
    data = panel()
    content = data.cpu().numpy().tobytes()
    first = round_trip(data)
    assert first["unsaved"] == 0
    key = store / sha256(content).hexdigest()
    assert key.read_bytes() == content
    key.write_bytes(b"x" * len(content))
    assert round_trip(data)["misses"] == 1
    assert key.read_bytes() == content
    tmp = store / (".part-" + "a" * 32)
    tmp.write_bytes(b"partial")
    other = store / "unrelated"
    other.write_text("preserve")
    old = time.time() - 8 * 86400
    os.utime(key, (old, old))
    assert round_trip(data)["misses"] == 1
    assert other.read_text() == "preserve" and not tmp.exists()
    assert key.read_bytes() == content


def test_untrusted_paths_are_never_used(store, tmp_path):
    data = panel()
    dest = tmp_path / "elsewhere"
    dest.mkdir()
    store.parent.parent.mkdir(mode=0o700)
    store.parent.mkdir(mode=0o700)
    store.symlink_to(dest, target_is_directory=True)
    fallback = round_trip(data)
    assert fallback["cacheRequested"] and not fallback["cacheEnabled"]
    assert fallback["panelUploaded"] == data.numel() * 4 and not list(dest.iterdir())
    store.unlink()
    store.mkdir(mode=0o700)
    key = store / sha256(data.cpu().numpy().tobytes()).hexdigest()
    keep = dest / "preserve"
    keep.write_bytes(b"preserve")
    key.symlink_to(keep)
    assert round_trip(data)["unsaved"] == 1
    assert key.is_symlink() and keep.read_bytes() == b"preserve"
    key.unlink()
    key.hardlink_to(keep)
    assert round_trip(data)["unsaved"] == 1
    assert key.samefile(keep) and keep.read_bytes() == b"preserve"


def test_corrupt_or_unwritable_index_cannot_change_results(store, monkeypatch, tmp_path):
    data = panel()
    round_trip(data[:-1])
    (path,) = (blocks.state_dir() / "row-index-v1").glob("*.db")
    db = sqlite3.connect(path)
    with db:
        db.execute("UPDATE parents SET rows = zeroblob(length(rows))")
    db.close()
    assert round_trip(data)["misses"] == 1
    path.write_bytes(b"invalid")
    assert round_trip(data)["hits"] == 1
    broken = tmp_path / "not-a-directory"
    broken.write_bytes(b"file")
    monkeypatch.setenv("SDV_CACHE_DIR", str(broken))
    data[1, 2] += 1
    assert round_trip(data)["misses"] == 1
    assert round_trip(data)["hits"] == 1


def test_multiple_blocks_and_batched_readbacks(store, monkeypatch):
    monkeypatch.setattr(blocks, "_BLOCK", 12 << 10)
    monkeypatch.setattr(blocks, "_LIMIT", 24 << 10)
    data = panel().T
    stats = round_trip(data)
    assert stats["manifests"] > 1
    assert stats["panelBytes"] == data.numel() * 4
    assert round_trip(data)["panelUploaded"] == 0
    with transport.connect(TARGET) as w:
        a = w.allocate(5)
        b = w.allocate(3, np.uint8)
        w.upload_panel(a, data[0, :5])
        raw = torch.tensor([5, 0, 8], dtype=torch.uint8)
        w.upload_panel(b, raw)
        x, y = w.download_many([(a, (5,)), (b, (3,))])
        np.testing.assert_array_equal(x, data[0, :5].cpu().numpy())
        np.testing.assert_array_equal(y, raw.numpy())
        w.reset()
        assert w.allocate(5).id == 0


def test_failed_integrity_check_cannot_publish_a_blob(store):
    data = panel()
    with pytest.raises(RuntimeError, match="checksum mismatch"), transport.connect(TARGET) as w:
        b = w.allocate(data.numel())
        w.upload_panel(b, data)
        w.cache.pending[0].digest = bytes(32)
        w.download(b, data.shape)
    assert not list(store.iterdir())
    assert round_trip(data)["misses"] == 1


def _builder(data):
    return sdv.ema(data.close, sdv.param("period"))


def _market():
    rng = np.random.default_rng(419)
    close = rng.random((129, 131), dtype=np.float32)
    return {"inputs": {"close": close}, "fwd_ret": rng.random(close.shape, dtype=np.float32)}


def test_kernels_and_panels_are_independent_and_equivalent(store):
    data = _market()
    axes = {"period": [3, 4, 7, 14, 15, 19]}
    opts = {"metrics": ("ic", "rank_ic", "long_short"), "micro_batch_size": 2, "scheduling": "static"}

    def check():
        ref = sdv.cluster_grid_search(_builder, axes, data, local_devices=[0], **opts)
        result = sdv.cluster_grid_search(_builder, axes, data, remote_gpu=TARGET, **opts)
        assert [s["combos_done"] for s in result.worker_stats] == [3, 3]
        np.testing.assert_allclose(
            result.field_summary, ref.field_summary, rtol=1e-12, atol=1e-12, equal_nan=True
        )
        return result.worker_stats[1]["transfer"]

    cold = check()
    assert cold["kernelUploaded"] and cold["panelUploaded"]
    warm = check()
    assert warm["kernelUploaded"] == warm["panelUploaded"] == 0
    assert warm["sent"] < cold["sent"]
    data["inputs"]["close"][10, 0] += 0.25
    changed = check()
    assert changed["kernelUploaded"] == 0 and changed["patches"] > 0
    assert 0 < changed["panelUploaded"] < changed["panelBytes"]
    kernel = next(f for f in store.iterdir() if f.read_bytes().startswith(b"\x7fELF"))
    kernel.write_bytes(bytes(kernel.stat().st_size))
    repaired = check()
    assert repaired["panelUploaded"] == 0 and repaired["kernelUploaded"] > 0


@CUDA
def test_auto_skips_small_jobs_before_ssh(monkeypatch):
    monkeypatch.setattr(transport, "_ssh_command", lambda *args: pytest.fail("must not connect"))
    targets = [TARGET, replace(TARGET, port=2223)]
    axes = {"period": [7]}
    opts = {"metrics": ("ic",), "micro_batch_size": 2}
    result = sdv.cluster_grid_search(_builder, axes, _market(), remote_gpu=targets, scheduling="auto", **opts)
    ref = sdv.cluster_grid_search(_builder, axes, _market(), local_devices=[0], **opts)
    assert len(result.worker_stats) == 1
    decision = result.worker_stats[0]["scheduling"]
    assert decision["selected"] == 0 and decision["candidates"] == 2
    np.testing.assert_allclose(result.field_summary, ref.field_summary, equal_nan=True)


def test_auto_remeasures_links_and_honors_cache_setting(monkeypatch):
    monkeypatch.setattr(costs, "_samples", lru_cache()(lambda key: {}))
    model = costs.GridCosts([0], (1000, 1000), ("ic",), 40_000_000, 5000, ("sig",))
    assert not model.select([TARGET])
    slow = {"combos_done": 1000, "compute_sec": 0.5}
    stats = {
        "connectSeconds": 0.1,
        "panelUploaded": 40_000_000,
        "kernelUploaded": 0,
        "uploadSeconds": 10.0,
        "cacheEnabled": True,
        "unsaved": 0,
    }
    model.observe([TARGET], [slow, dict(slow, transfer=stats)])
    assert model.select([TARGET]) == (TARGET,)
    assert not model.select([replace(TARGET, cache=False)])
    monkeypatch.setattr(costs, "monotonic", lambda: 1e12)
    assert not model.select([TARGET])
