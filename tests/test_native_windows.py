"""Controller portability checks. Do not connect to any SSH host."""

import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import sandevistan as sdv
from sandevistan import _autotune, _remote_cuda, _remote_windows, cluster, codegen
from sandevistan._remote_windows import WindowsPipes


def _child(code):
    return subprocess.Popen([sys.executable, "-u", "-c", code], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, bufsize=0)


def test_windows_pipe_binary_round_trip():
    payload = bytes(range(256)) * 8193
    with _child(f"import sys; b=sys.stdin.buffer.read({len(payload)});sys.stdout.buffer.write(b)") as child:
        with WindowsPipes(child, 15) as pipe:
            pipe.transfer(memoryview(payload), True)
            answer = bytearray(len(payload))
            pipe.transfer(memoryview(answer), False)
        assert answer == payload and child.wait(timeout=5) == 0
        assert not pipe._watchdog.is_alive()


@pytest.mark.parametrize("write", [False, True])
def test_windows_pipe_idle_timeout_interrupts_both_directions(write):
    with _child("import time; time.sleep(20)") as child:
        with WindowsPipes(child, .25) as pipe, pytest.raises(TimeoutError, match="idle"):
            pipe.transfer(memoryview(bytearray(4 << 20)), write)
        assert child.wait(timeout=5) != 0
        assert not pipe._watchdog.is_alive()


def test_windows_pipe_timeout_excludes_time_between_transfers():
    with _child("import sys; sys.stdout.buffer.write(b'OK')") as child, WindowsPipes(child, .25) as pipe:
        time.sleep(.4)
        data = bytearray(2)
        pipe.transfer(memoryview(data), False)
        assert data == b"OK"
        with pytest.raises(EOFError):
            pipe.transfer(memoryview(data), False)


def test_profile_merge_is_locked(tmp_path):
    path = tmp_path / "显卡 1" / "test.json"
    with ThreadPoolExecutor(max_workers=4) as pool:
        profiles = list(pool.map(lambda i: _autotune._publish(path, {str(i): {"val": i}}), range(12)))
    merged = json.loads(path.read_bytes())
    assert all(profile["fingerprint"] == path.stem for profile in profiles)
    assert all(merged[str(i)] == {"val": i} for i in range(12))
    assert not list(path.parent.glob(".profile-*"))


def test_generated_source_import_keeps_triton_signature():
    source = "import triton\n@triton.jit\ndef probe(data):\n    return\n"
    function = codegen._load_kernel(source, "probe")
    assert function.arg_names == ["data"]
    if os.name == "nt":
        assert codegen._cache_directory().name.startswith("sdv-jit-")
    else:
        info = codegen._cache_directory().lstat()
        assert info.st_uid == os.getuid() and not info.st_mode & 0o022


def test_fp64_power_launch_uses_target_architecture(monkeypatch):
    from sandevistan import _launch

    monkeypatch.setattr(_launch, "_profile", lambda _: (128, 4, 1, 1))
    monkeypatch.setattr(_launch, "device_profile", lambda _: SimpleNamespace(arch=(7, 5)))
    stage = SimpleNamespace(lowered=SimpleNamespace(
        compute_dtype="float64", is_stateful=False, nodes=(("power", (0, 1), None),),
    ))
    assert _launch.launch_warps(None, 1024, stage) == 16
    assert _launch.launch_warps(None, 1024, stage, target_sm=89) == 8
    assert _launch.launch_warps(None, 512, stage, target_sm=75) == 8
    stage.lowered.nodes = (("add", (0, 1), None),)
    assert _launch.launch_warps(None, 1024, stage, target_sm=75) == 8


def test_bundled_linux_worker_checks_source_and_binary(tmp_path, monkeypatch):
    source = tmp_path / "_cuda_worker.c"
    worker = tmp_path / "_cuda_worker.linux-x86_64"
    digest = tmp_path / "_cuda_worker.linux-x86_64.sha256"
    source.write_bytes(b'#include "_cuda_cache.h"\n#include "_cuda_pipeline.h"\n')
    header = tmp_path / "_cuda_cache.h"
    header.write_bytes(b"cache protocol")
    pipeline = tmp_path / "_cuda_pipeline.h"
    pipeline.write_bytes(b"async protocol")
    worker.write_bytes(b"worker")
    monkeypatch.setattr(_remote_windows, "build_linux_worker", lambda *_: pytest.fail("unexpected build"))
    with pytest.raises(RuntimeError, match="Incomplete"):
        _remote_windows.linux_worker(source, None, tmp_path)
    digest.write_text(sha256(source.read_bytes() + header.read_bytes() + pipeline.read_bytes()).hexdigest()
                      + " " + sha256(worker.read_bytes()).hexdigest())
    assert _remote_windows.linux_worker(source, None, tmp_path) == b"worker"
    for file in (source, header, pipeline, worker):
        old = file.read_bytes()
        file.write_bytes(old + b"x")
        with pytest.raises(RuntimeError, match="checksum"):
            _remote_windows.linux_worker(source, None, tmp_path)
        file.write_bytes(old)


def test_exchange_timezone_crosses_midnight():
    from sandevistan.io import _date_bound

    assert _date_bound("2024-05-06T18:01:00Z", exchange_local=True) == _date_bound("2024-05-07T02:01:00")


def test_failed_grid_does_not_pin_windows_mappings(monkeypatch, tmp_path):
    from sandevistan import _remote_grid

    path = tmp_path / "result.npy"
    np.save(path, [13])
    data = {"inputs": {"close": np.ones((4, 5))}, "fwd_ret": np.ones((4, 5)),
            "dates": np.arange("2026-01-01", "2026-01-05", dtype="datetime64[D]")}

    def fail(*args, **kwargs):
        # Intentionally keep the views in the traceback throughout cleanup.
        args[-1].write(slice(0, 1), np.ones((1, *args[-1].block_shape)))
        calendar = cluster._open_panel(args[4].dates)
        assert calendar.shape == (4,)
        raise RuntimeError("simulated dispatch failure")

    monkeypatch.setattr(_remote_grid, "run_grid", fail)
    with pytest.raises(RuntimeError, match="simulated dispatch"):
        sdv.cluster_grid_search(lambda d: d.close, {"p": [1, 2]}, data,
                                remote_gpu=sdv.RemoteGPU("never.invalid"), out_memmap_path=path,
                                shared_dir=tmp_path)
    np.testing.assert_array_equal(np.load(path), [13])
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("compact", [True, False])
def test_disk_backed_grid_published_and_reopenable(monkeypatch, tmp_path, compact):
    from sandevistan import _remote_grid

    def dispatch(*args, **kwargs):
        sink = args[-1]
        sink.write(slice(0, 2), np.full((2, *sink.block_shape), 13.5))
        return [{"combos_done": 1}, {"combos_done": 1}], [1., 2.], 1.

    monkeypatch.setattr(_remote_grid, "run_grid", dispatch)
    path = tmp_path / "多卡 测试.npy"
    data = {"inputs": {"close": np.ones((4, 5))}, "fwd_ret": np.ones((4, 5))}
    grid = sdv.cluster_grid_search(lambda d: d.close, {"p": [1, 2]}, data,
                                   remote_gpu=sdv.RemoteGPU("never.invalid"), out_memmap_path=path,
                                   shared_dir=tmp_path, summary_fields="compact" if compact else "full")
    np.testing.assert_array_equal(grid.summary, 13.5)
    np.testing.assert_array_equal(np.load(path), grid.summary)
    assert path.with_suffix(".fields.npy").is_file() == (not compact)
    assert not list(tmp_path.glob(".sdv-cluster-*"))


def test_windows_launcher_checks_symbol_and_holds_gil_only_during_lookup():
    source = (
        'GetProcAddress((HMODULE)handle, "cuLaunchKernelEx");\n'
        'long error = GetLastError();\n'
        'cuLaunchKernelExHandle = getLaunchKernelExHandle();\n'
    )
    fixed = _remote_windows._windows_launcher(source)
    assert "GetLastError" not in fixed
    assert "long error = (cuLaunchKernelExHandle == NULL);" in fixed
    assert fixed.index("PyGILState_Ensure") < fixed.index("getLaunchKernelExHandle()")
    assert fixed.index("getLaunchKernelExHandle()") < fixed.index("PyGILState_Release")
    assert fixed.index("PyGILState_Release") < fixed.index("if (!cuLaunchKernelExHandle) return;")
    assert _remote_windows._windows_launcher(fixed) == fixed
    for changed in (source + source, source.replace("cuLaunchKernelEx", "other")):
        assert _remote_windows._windows_launcher(changed) == changed


@pytest.mark.skipif(os.name != "nt", reason="Windows Triton launcher")
def test_windows_triton_launcher_keeps_one_wrapper():
    import triton
    from triton.backends.nvidia import driver

    original = driver.make_launcher
    _remote_windows.configure_triton()
    assert driver.make_launcher is original
    if triton.__version__ == "3.6.0":
        source = driver.make_launcher({}, {(0,): "*fp32"}, None)
        assert "long error = GetLastError();" not in source
        assert "cuLaunchKernelExHandle" in source


@pytest.mark.skipif(
    os.name != "nt" and not shutil.which(
        "x86_64-w64-mingw32-gcc",
        path=os.pathsep.join([str(Path(sys.executable).parent), *os.get_exec_path()]),
    ),
    reason="requires TinyCC on Windows or a Linux MinGW-w64 cross-toolchain",
)
def test_native_worker_is_x64_pe_and_uses_the_driver():
    image = _remote_cuda._worker_image("windows")
    assert image[:2] == b"MZ"
    offset = int.from_bytes(image[60:64], "little")
    assert image[offset:offset+6] == b"PE\0\0\x64\x86"
    assert b"nvcuda.dll" in image.lower() and b"cuLaunchKernel" in image
    assert b"SDVCACH1" in image and b"BCryptHash" in image


def test_windows_bootstrap_only_embeds_validated_metadata():
    cmd = _remote_windows.bootstrap(101)
    assert "LOCALAPPDATA" not in cmd and "SDVREUSE" not in cmd
    assert "GetTempPath" in cmd and "SDVBOOT1" in cmd
    for size in ("1;exit", False, 0, -1):
        with pytest.raises(ValueError):
            _remote_windows.bootstrap(size)
    for digest in ("a" * 63, "a" * 64 + "'", "x" * 64):
        with pytest.raises(ValueError):
            _remote_windows.bootstrap(1, digest=digest)


@pytest.mark.skipif(os.name != "nt", reason="Windows build hook")
def test_windows_keeps_custom_compiler_and_build_hook(monkeypatch):
    import triton

    monkeypatch.setattr(triton, "__file__", r"C:\量化\triton\__init__.py")
    monkeypatch.setattr(triton.knobs.build, "impl", None)
    monkeypatch.setenv("CC", "cl.exe")
    _remote_windows.configure_triton()
    assert triton.knobs.build.impl is None
    monkeypatch.delenv("CC")
    monkeypatch.setattr(triton.knobs.build, "impl", print)
    _remote_windows.configure_triton()
    assert triton.knobs.build.impl is print


@pytest.mark.skipif(os.name != "nt", reason="Windows uses a narrow getenv in libtriton")
def test_windows_cache_path_preserves_unicode_and_explicit_overrides(monkeypatch, tmp_path):
    from triton import knobs

    reader = knobs.getenv
    with knobs.cache.scope():
        knobs.cache.dir = knobs.env
        path = str(tmp_path / "量化 缓存")
        monkeypatch.setenv("TRITON_CACHE_DIR", path)
        _remote_windows.configure_triton()
        assert knobs.getenv is reader
        # scope() snapshots the real environment even for explicit overrides.
        # A narrow getenv here used to clear every knob on a Chinese Windows host.
        with knobs.cache.scope():
            assert knobs.getenv("TRITON_CACHE_DIR") == knobs.cache.dir == path
            knobs.cache.dir = str(tmp_path / "替换")
        assert os.environ["TRITON_CACHE_DIR"] == path
        assert knobs.cache.dir == path
        monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "新缓存"))
        assert knobs.cache.dir == str(tmp_path / "新缓存")
        knobs.cache.dir = str(tmp_path / "explicit")
        monkeypatch.setenv("TRITON_CACHE_DIR", path)
        _remote_windows.configure_triton()
        assert knobs.cache.dir == str(tmp_path / "explicit")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_compact_wide_spearman_fits_turing_and_preserves_ties():
    from sandevistan import eval as evaluation

    if not evaluation._HAS_GLUON_RANK:
        pytest.skip("This Triton uses the tiled rank fallback")
    import pandas as pd

    rng = np.random.default_rng(75)
    for n in (4097, 5718, 8192):
        x, y = rng.integers(-8, 9, size=(2, 11, n)).astype("f")
        x[0] = np.nan
        y[1] = 1
        x[::2, ::11] = np.inf
        y[::3, 2::7] = np.nan
        valid = np.isfinite(x) & np.isfinite(y)
        a, b = [pd.DataFrame(np.where(valid, v, np.nan)).rank(axis=1) for v in (x, y)]
        expected = a.corrwith(b, axis=1).to_numpy()
        left, right = [torch.as_tensor(v, device="cuda") for v in (x, y)]
        out = left.new_empty((1, len(x)))
        compiled = evaluation._wide_spearman_kernel[(len(x),)](
            left[None], right, out, len(x), n, left.numel(), LOG=13, KEEP_RANKS=True,
            num_warps=16, enable_fp_fusion=False,
        )
        assert compiled.metadata.shared <= 64 * 1024
        np.testing.assert_allclose(out[0].cpu().numpy(), expected, rtol=0, atol=1e-6, equal_nan=True)


@pytest.mark.skipif(os.name != "nt", reason="requires Windows driver API")
def test_windows_controller_runs_compiled_kernel_on_local_pe_worker(monkeypatch, tmp_path):
    import ctypes

    from triton.backends.nvidia.driver import CudaUtils

    from sandevistan._remote_program import _compile

    try:
        driver = ctypes.WinDLL("nvcuda")
    except OSError:
        pytest.skip("requires an NVIDIA driver")
    devices = ctypes.c_int()
    if driver.cuInit(0) or driver.cuDeviceGetCount(ctypes.byref(devices)) or not devices.value:
        pytest.skip("requires a visible CUDA device")
    assert callable(CudaUtils().load_binary)

    # Isolate the Win32 transport and CUDA worker from both OpenSSH and
    # PowerShell. The remote grid suite separately covers the real bootstrap.
    def local(target, size):
        script = """
import pathlib, subprocess, sys
exe = pathlib.Path(sys.argv[1])
exe.write_bytes(sys.stdin.buffer.read(int(sys.argv[2])))
try:
    sys.stdout.buffer.write(b'SDVBOOT1')
    sys.stdout.buffer.flush()
    raise SystemExit(subprocess.call([str(exe)]))
finally:
    exe.unlink()
"""
        return [sys.executable, "-u", "-c", script, str(tmp_path / "节点 test.exe"), str(size)]

    monkeypatch.setattr(_remote_cuda, "_ssh_command", local)
    source = """import triton
import triton.language as tl
@triton.jit
def twice(x, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(x + i, tl.load(x + i, i < n, 0.) * 2., i < n)
"""
    values = np.arange(524303, dtype=np.float32)
    with _remote_cuda.connect(sdv.RemoteGPU("never.invalid", platform="windows", timeout=25)) as worker:
        buf = worker.allocate(values.size)
        worker.upload(buf, values)
        binary, args = _compile(codegen._load_kernel(source, "twice"), (buf, values.size),
                                {"BLOCK": 256}, worker.sm, 4, False)
        kernel = worker.module(binary.asm["cubin"], binary.name, binary.metadata.num_warps,
                               binary.metadata.shared)
        worker.launch(kernel, ((values.size + 255) // 256, 1, 1), args)
        np.testing.assert_array_equal(worker.download(buf, values.shape), values * 2)
        worker.clear(buf)
        np.testing.assert_array_equal(worker.download(buf, values.shape), 0)
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(os.name != "nt", reason="Windows cross-compiler")
def test_linux_worker_has_no_local_driver_dependency():
    if not Path(_remote_cuda.__file__).with_name("_cuda_worker.linux-x86_64").is_file():
        pytest.importorskip("ziglang")
    image = _remote_cuda._worker_image()
    assert image[:6] == b"\x7fELF\x02\x01"
    assert b"libcuda.so.1" in image and b"cuLaunchKernel" in image


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_upload_respects_selected_gpu(tmp_path):
    array = np.arange(64, dtype="f").reshape(8, 8)
    panel = cluster._panel(array, tmp_path, "panel")
    with torch.cuda.device(1):
        data = cluster._upload(panel, torch.float32)
    assert data.device.index == 1
    np.testing.assert_array_equal(data.cpu().numpy(), array)


def test_windows_pipe_write_does_not_disarm_blocked_reader():
    with _child("import sys, time;sys.stdin.buffer.read(1);time.sleep(10)") as child:
        with WindowsPipes(child, .5) as pipe, ThreadPoolExecutor(max_workers=1) as pool:
            try:
                future = pool.submit(pipe.transfer, memoryview(bytearray(1)), False)
                with pipe._condition:
                    assert pipe._condition.wait_for(lambda: False in pipe._deadlines, timeout=1)
                pipe.transfer(memoryview(b"x"), True)
                with pytest.raises(TimeoutError, match="idle"):
                    future.result(timeout=2)
            finally:
                if child.poll() is None:
                    child.kill()
        assert not pipe._watchdog.is_alive()
