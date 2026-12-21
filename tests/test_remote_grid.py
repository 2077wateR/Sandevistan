"""Real CUDA execution with only the SSH process replaced by a local shell."""

import builtins
from contextlib import contextmanager
import os
import platform
import sys
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import sandevistan as sdv
from sandevistan import _remote_cuda as transport
from sandevistan._grid_report import field_tensor


CUDA = pytest.mark.skipif(
    not torch.cuda.is_available() or sys.platform not in ("linux", "win32")
    or platform.machine().lower() not in ("amd64", "x86_64"),
    reason="native worker tests require Linux/Windows x86-64 and CUDA",
)
TARGET = sdv.RemoteGPU("test@worker.invalid", port=2222, platform="windows" if os.name == "nt" else "linux")
FAILED_COMMAND = [sys.executable, "-c", "import sys; sys.exit('unavailable')"]


@pytest.fixture
def local_worker(monkeypatch, tmp_path):
    # Preserve driver ordinals on hosts with masked devices. No Python
    # environment or project files are passed to the worker.
    def shell(target, size):
        if os.name == "nt":
            assert target.platform == "windows"
            return transport._bootstrap(size, "windows")
        variables = [f"TMPDIR={tmp_path}", "PATH=/usr/bin:/bin"]
        if "CUDA_VISIBLE_DEVICES" in os.environ:
            variables.append(f"CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']}")
        return ["env", "-i", *variables, "sh", "-c", transport._bootstrap(size)]

    if os.name == "nt":
        monkeypatch.setenv("TMP", str(tmp_path))
        monkeypatch.setenv("TEMP", str(tmp_path))
    monkeypatch.setattr(transport, "_ssh_command", shell)
    yield TARGET
    assert not list(tmp_path.glob("tmp.*"))
    assert not list(tmp_path.glob("sdv-*.exe"))


def market(t=81, n=77, *, mask=False):
    rng = np.random.default_rng(20261212)
    close = rng.integers(-10, 11, size=(t, n)).astype("f")
    close[2::19, 3::7] = np.nan
    returns = rng.integers(-9, 10, size=(t, n)).astype("f") / 1000
    returns[3::13, ::4] = np.nan
    returns[-1] = np.nan
    dates = np.datetime64("2025-01-01") + np.arange(t).astype("timedelta64[D]")
    data = {"inputs": {"close": close}, "fwd_ret": returns, "dates": dates, "annual_periods": 12096}
    if mask:
        data["tradable_mask"] = rng.random((t, n)) > .15
    return data


def macd(data):
    return sdv.macd(data.close, fast=sdv.param("fast"), slow=sdv.param("slow"), signal=4)[2]


def ema(data):
    return sdv.ema(data.close, sdv.param("period"))


def compare(builder, axes, data, target, *, metrics=("ic",), **kwargs):
    grid = sdv.cluster_grid_search(builder, axes, data, remote_gpu=target, metrics=metrics, **kwargs)
    targets = (target,) if isinstance(target, sdv.RemoteGPU) else target or ()
    devices = kwargs.get("local_devices", [torch.cuda.current_device()])
    assert [worker["role"] for worker in grid.worker_stats] == ["local"] * len(devices) + ["remote"] * len(targets)
    assert [w["phys_id"] for w in grid.worker_stats[:len(devices)]] == devices
    assert all(w["combos_done"] for w in grid.worker_stats)
    assert sum(w["combos_done"] for w in grid.worker_stats) == grid.total_combos
    for worker, endpoint in zip(grid.worker_stats[len(devices):], targets, strict=True):
        assert worker["bytes_received"] > 168
        assert (worker["host"], worker["port"], worker["platform"]) == (
            endpoint.host, endpoint.port, endpoint.platform)
    tensor_data = SimpleNamespace(close=torch.as_tensor(data["inputs"]["close"], device="cuda"))
    paired = dict(zip(axes, [v.ravel() for v in np.meshgrid(*axes.values(), indexing="ij")], strict=True))
    options = {k: kwargs[k] for k in ("slices", "config", "warmup_bars", "fuse_online_ic", "portfolio_config")
               if k in kwargs}
    if set(metrics) - {"ic", "rank_ic"}:
        options["tradable_mask"] = data.get("tradable_mask")
        options.setdefault("portfolio_config", sdv.PortfolioConfig(annual_periods=data["annual_periods"]))
    reference = sdv.grid_search(builder(tensor_data), paired, torch.as_tensor(data["fwd_ret"], device="cuda"),
                                metrics=metrics, dates=data["dates"], **options)
    for name in grid.field_names:
        for window in grid.slice_names:
            actual = grid.field(name, window)
            expected = field_tensor(reference, name, window).cpu().numpy().reshape(actual.shape)
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12, equal_nan=True,
                                       err_msg=f"{name} ({window})")
    return grid


@pytest.mark.parametrize("devices", [[], [0, 0], [-1], [True], [1.5], "0", 0, [0, 2]])
def test_invalid_explicit_devices_fail_before_opening_data(monkeypatch, devices):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    with pytest.raises((ValueError, TypeError), match="local_devices"):
        sdv.cluster_grid_search(ema, {"period": [3, 4]}, {}, local_devices=devices)


@CUDA
@pytest.mark.parametrize("scheduling", ["guided", "static"])
def test_direct_grid_does_not_require_ray_or_ssh(monkeypatch, tmp_path, scheduling):
    original = builtins.__import__

    def no_ray(name, *args, **kwargs):
        if name == "ray" or name.startswith("ray."):
            pytest.fail("direct mode imported Ray")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_ray)
    monkeypatch.setattr(transport, "_ssh_command", lambda *_: pytest.fail("local grid attempted SSH"))
    current = torch.cuda.current_device()
    with torch.cuda.stream(torch.cuda.Stream()):
        grid = compare(macd, {"slow": [11, 12], "fast": [2, 3, 5]}, market(mask=True), None,
                       local_devices=[current], scheduling=scheduling, micro_batch_size=2,
                       metrics=("ic", "rank_ic", "long_short"), out_memmap_path=tmp_path / "出力.npy")
    assert grid.worker_stats[0]["batches_done"] >= 3
    assert torch.cuda.current_device() == current


@CUDA
def test_direct_grid_combines_local_and_ssh_worker(local_worker):
    compare(ema, {"period": [1, 4, 7, 8]}, market(), local_worker, local_devices=[torch.cuda.current_device()])


@CUDA
@pytest.mark.parametrize("scheduling", ["guided", "static"])
def test_concurrent_local_dispatch_on_single_gpu(monkeypatch, scheduling):
    # Exercise both threads on one physical card. The public API rejects duplicates.
    import sandevistan.cluster as cluster

    index = torch.cuda.current_device()
    monkeypatch.setattr(cluster, "_local_ordinals", lambda devices: tuple(devices))
    compare(ema, {"period": list(range(1, 28))}, market(), None, local_devices=[index, index],
            scheduling=scheduling, micro_batch_size=3, metrics=("ic", "rank_ic"))


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_direct_grid_uses_both_selected_devices():
    current = torch.cuda.current_device()
    grid = compare(ema, {"period": [1, 2, 3, 4, 6]}, market(), None, local_devices=[1, 0], scheduling="static")
    assert [w["combos_done"] for w in grid.worker_stats] == [3, 2]
    assert torch.cuda.current_device() == current


@CUDA
@pytest.mark.parametrize("scheduling", ["guided", "static"])
def test_multiple_workers_share_one_grid(local_worker, scheduling, tmp_path):
    targets = [local_worker, sdv.RemoteGPU(local_worker.host, port=2233, platform=local_worker.platform)]
    grid = compare(macd, {"slow": [10, 13], "fast": [4, 3, 6, 2]}, market(n=153), targets,
                   metrics=("ic", "rank_ic", "long_short"), micro_batch_size=2, scheduling=scheduling,
                   out_memmap_path=tmp_path / "grid.npy")
    if scheduling == "static":
        assert [w["combos_done"] for w in grid.worker_stats] == [3, 3, 2]
    np.testing.assert_array_equal(np.load(tmp_path / "grid.fields.npy"), grid.field_summary)
    tiny = compare(ema, {"period": [3, 1, 2]}, market(), tuple(targets), scheduling=scheduling, num_gpus=3)
    assert [w["combos_done"] for w in tiny.worker_stats] == [1, 1, 1]


def test_check_multi_gpu_targets_before_accessing_data():
    other = sdv.RemoteGPU(TARGET.host, port=2233, platform="wsl")
    for targets, count, reason in [
        ([], None, "nonempty"),
        ([TARGET, "bad"], None, "RemoteGPU"),
        ([TARGET, sdv.RemoteGPU(TARGET.host, port=2222, timeout=5)], None, "Duplicate"),
        ([TARGET, other], 2, "num_gpus"),
        ([TARGET, other], None, "at least 3"),
        (TARGET, 3, "num_gpus"),
    ]:
        with pytest.raises(ValueError, match=reason):
            sdv.cluster_grid_search(ema, {"period": [2, 3]}, {}, remote_gpu=targets, num_gpus=count)


@pytest.mark.parametrize("scheduling", ["static", "guided"])
def test_slow_start_cannot_starve_a_remote_worker(scheduling):
    from sandevistan._remote_grid import _dispatch
    from sandevistan.cluster import LazyParamChunker

    chunker = LazyParamChunker(("x",), (np.arange(37),), 16)
    seen = []
    local_done = Event()

    class Sink:
        block_shape = ()

        @staticmethod
        def write(indices, block):
            np.testing.assert_array_equal(block, np.arange(indices.start, indices.stop))
            seen.extend(block.tolist())

    @contextmanager
    def device(index, limit):
        if index:
            assert local_done.wait(timeout=5)

        def job(params, count):
            assert 1 <= count <= limit
            return params["x"]

        yield job, limit, {}
        if index == 0:
            local_done.set()

    workers = [device(i, limit) for i, limit in enumerate((16, 1, 3))]
    stats, finishes, _ = _dispatch(chunker, scheduling, workers, Sink())
    assert sorted(seen) == list(range(37))
    assert all(s["combos_done"] > 0 for s in stats)
    assert finishes[0] < min(finishes[1:])
    if scheduling == "static":
        assert [s["combos_done"] for s in stats] == [13, 12, 12]


@CUDA
def test_second_worker_startup_failure_preserves_output(monkeypatch, local_worker, tmp_path):
    first_command = transport._ssh_command
    targets = [local_worker, sdv.RemoteGPU(local_worker.host, port=2233, platform=local_worker.platform)]

    def command(target, size):
        if target == targets[1]:
            return FAILED_COMMAND
        return first_command(target, size)

    monkeypatch.setattr(transport, "_ssh_command", command)
    path = tmp_path / "prior.npy"
    np.save(path, [42])
    with pytest.raises(RuntimeError, match=":2233.*unavailable"):
        sdv.cluster_grid_search(ema, {"period": [1, 2, 3]}, market(), remote_gpu=targets, out_memmap_path=path)
    np.testing.assert_array_equal(np.load(path), [42])
    assert not list(tmp_path.glob(".sdv-cluster-*"))


@CUDA
@pytest.mark.parametrize("online", [False, True])
def test_macd_uses_global_warmup_and_original_cartesian_order(local_worker, tmp_path, online):
    axes = {"slow": [15, 10, 11], "fast": np.array([3, 2, 4], dtype=np.uint16)}
    grid = compare(macd, axes, market(n=155), local_worker, micro_batch_size=2, scheduling="static",
                   slices={"train": ("2025-01-01", "2025-02-20"), "recent": (49, 79)},
                   out_memmap_path=tmp_path / "grid.npy", fuse_online_ic=online)
    assert grid.param_names == ("slow", "fast")
    assert grid.summary.shape == (3, 3, 2, 1)
    assert [w["combos_done"] for w in grid.worker_stats] == [5, 4]
    np.testing.assert_array_equal(np.load(tmp_path / "grid.npy"), grid.summary)
    np.testing.assert_array_equal(np.load(tmp_path / "grid.fields.npy"), grid.field_summary)


@CUDA
def test_worker_reduces_long_ic_windows_including_empty_and_single_samples(local_worker):
    data = market(t=1025, n=31)
    data["fwd_ret"][501:550] = np.nan
    grid = compare(ema, {"period": [1, 3, 7, 8, 2, 4]}, data, local_worker,
                   metrics=("ic", "rank_ic"), micro_batch_size=2, scheduling="static",
                   slices={"full": (0, 1025), "partial": (250, 929),
                           "empty": (501, 550), "single": (500, 550)})
    worker = grid.worker_stats[1]
    # Both metrics, including framing, cost less than one daily IC series.
    assert worker["bytes_received"] < worker["combos_done"] * 1025 * 4


@CUDA
@pytest.mark.parametrize("mask,mode", [(False, "top_k"), (True, "top_k"), (False, "long_short"), (True, "long_short")])
def test_rank_portfolio_ties_missing_and_masked_rebalances(local_worker, mask, mode):
    config = sdv.PortfolioConfig(mode=mode, rebalance_every=3, top_k=4 if mode == "top_k" else None,
                                 annual_periods=365, fee_rate=0.003)
    compare(ema, {"period": [4, 8, 2, 1, 7, 3, 5]}, market(mask=mask), local_worker,
            metrics=("ic", "rank_ic", mode), portfolio_config=config, micro_batch_size=2,
            scheduling="static", slices={"all": (12, 78), "b": (39, 81)})


@CUDA
@pytest.mark.parametrize("n,mask", [(91, False), (160, True), (1025, True), (5718, True)])
def test_custom_long_short_matches_native_worker(local_worker, n, mask):
    config = sdv.PortfolioConfig(mode="long_short", long_pct=.125, short_pct=.0725,
                                 rebalance_every=3, fee_rate=.0003)
    compare(ema, {"period": [3, 1, 2, 4]}, market(17, n, mask=mask), local_worker,
            metrics=("rank_ic", "long_short"), portfolio_config=config,
            micro_batch_size=1, scheduling="static")


@CUDA
@pytest.mark.parametrize("n", [1, 1025, 4097, 8192])
def test_rank_across_widths(local_worker, n):
    compare(ema, {"period": [3, 1]}, market(12, n, mask=True), local_worker,
            metrics=("rank_ic", "long_short"), micro_batch_size=1)


@CUDA
@pytest.mark.parametrize("builder", [
    lambda d: sdv.ema(sdv.rolling_max(d.close, 3), sdv.param("period")),
    lambda d: sdv.cs_rank(ema(d), ties="average"),
    lambda d: sdv.rolling_mean(ema(d), 5) + sdv.rolling_std(ema(d), 5),
    lambda d: sdv.cs_zscore(sdv.shift(ema(d), 2)),
    lambda d: sdv.rsi(d.close, sdv.param("period")),
])
def test_multiple_stages_and_static_prefix(local_worker, builder):
    compare(builder, {"period": [2, 3, 5, 6]}, market(), local_worker, micro_batch_size=1)


@CUDA
def test_float32_pointwise_requires_no_ray(monkeypatch, local_worker):
    original = builtins.__import__

    def guard(name, *args, **kwargs):
        if name == "ray" or name.startswith("ray."):
            raise AssertionError("RemoteGPU imported Ray")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guard)
    grid = compare(lambda d: sdv.param("a") * d.close + .125, {"a": [-1., -2., .25, .1]},
                   market(), local_worker, config=sdv.CompileConfig(compute_dtype="float32"),
                   scheduling="guided", summary_fields="compact", micro_batch_size=1)
    assert grid.field_summary is grid.summary


@pytest.mark.parametrize("arg", ["-oProxyCommand=x", "user@-worker", "host name", "bad;id", "user@a\nb", "", None])
def test_reject_unsafe_target(arg):
    with pytest.raises(ValueError, match="host"):
        sdv.RemoteGPU(arg)


def test_ssh_defaults_require_verified_host_and_no_password_prompt():
    cmd = transport._ssh_command(TARGET, 123)
    assert "StrictHostKeyChecking=yes" in cmd and "BatchMode=yes" in cmd
    assert cmd[-5:-1] == ["-p", "2222", "--", TARGET.host]
    assert TARGET.host not in cmd[-1]
    for key, value in (("device", -1), ("port", 0), ("timeout", True), ("platform", "windows;cmd")):
        with pytest.raises(ValueError, match=key):
            sdv.RemoteGPU("worker", **{key: value})


@pytest.mark.parametrize("system,command", [
    ("linux", "exec sh -c "), ("windows", "powershell.exe "), ("wsl", "wsl.exe --exec sh -c "),
])
def test_bootstrap_platform_is_explicit_and_keeps_host_checking(system, command):
    target = sdv.RemoteGPU("test@worker.invalid", port=2233, platform=system)
    args = transport._ssh_command(target, 7654)
    assert args[-1].startswith(command)
    assert "7654" in args[-1] and "SDVBOOT1" in args[-1]
    assert args[-5:-1] == ["-p", "2233", "--", target.host]
    assert "StrictHostKeyChecking=yes" in args and "BatchMode=yes" in args
    assert target.host not in args[-1]


@pytest.mark.parametrize("arch", [75, 90])
def test_compile_pearson_and_online_ic_without_connecting(arch):
    # Regression for FP64 correlation clipping on Triton 3.9. The SM target
    # can differ from that of the controller, even on a single-GPU test host.
    from sandevistan import eval as evaluation
    from sandevistan._remote_program import _compile

    panel = transport.Buffer(0, 4, np.dtype("float32"))
    partials = transport.Buffer(1, 8, np.dtype("float64"))
    for fn, args, warps in (
        (evaluation._pearson_kernel, (panel, panel, panel, 64, 257, 64 * 257, 0), 8),
        (evaluation._online_ic_finish_kernel, (partials, panel, 64, 64, 0, 3), 1),
    ):
        binary, _ = _compile(fn, args, {}, arch, warps, False)
        assert binary.asm["cubin"].startswith(b"\x7fELF")
        assert f".target sm_{arch}" in binary.asm["ptx"]


@CUDA
def test_invalid_grids_fail_before_connecting(monkeypatch):
    def forbid(*unused):
        pytest.fail("invalid request tried to connect")

    monkeypatch.setattr(transport, "_ssh_command", forbid)
    with pytest.raises(ValueError, match="Cartesian"):
        sdv.cluster_grid_search(macd, {"slow": [3, 10], "fast": [2, 6]}, market(), remote_gpu=TARGET)
    with pytest.raises(ValueError, match="at least two"):
        sdv.cluster_grid_search(ema, {"period": [2]}, market(), remote_gpu=TARGET)
    with pytest.raises(ValueError, match="parameter-dependent"):
        sdv.cluster_grid_search(lambda d: sdv.rolling_max(ema(d), 3),
                                {"period": [2, 3]}, market(), remote_gpu=TARGET)
    with pytest.raises(ValueError, match="8192"):
        sdv.cluster_grid_search(ema, {"period": [2, 3]}, market(12, 8193),
                                metrics=("rank_ic",), remote_gpu=TARGET)


@CUDA
def test_interrupted_upload_preserves_previous_outputs(monkeypatch, tmp_path):
    path, side = tmp_path / "result.npy", tmp_path / "result.fields.npy"
    np.save(path, [42])
    np.save(side, [14])
    monkeypatch.setattr(transport, "_ssh_command", lambda *_: FAILED_COMMAND)
    with pytest.raises(RuntimeError, match="unavailable"):
        sdv.cluster_grid_search(ema, {"period": [2, 3]}, market(), remote_gpu=TARGET, out_memmap_path=path)
    np.testing.assert_array_equal(np.load(path), [42])
    np.testing.assert_array_equal(np.load(side), [14])
    assert not list(tmp_path.glob(".sdv-cluster-*"))


@CUDA
def test_interrupted_batch_preserves_prior_results(monkeypatch, tmp_path, local_worker):
    path, side = tmp_path / "result.npy", tmp_path / "result.fields.npy"
    np.save(path, [42])
    np.save(side, [14])
    download = transport._Channel.download
    calls = 0

    def interrupt(self, buffer, shape):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise EOFError("simulated disconnect")
        return download(self, buffer, shape)

    monkeypatch.setattr(transport._Channel, "download", interrupt)
    with pytest.raises(RuntimeError, match="CUDA worker failed"):
        sdv.cluster_grid_search(ema, {"period": [2, 3, 4, 5]}, market(), remote_gpu=local_worker,
                                out_memmap_path=path, scheduling="static", micro_batch_size=1)
    assert calls == 2
    np.testing.assert_array_equal(np.load(path), [42])
    np.testing.assert_array_equal(np.load(side), [14])
    assert not list(tmp_path.glob(".sdv-cluster-*"))


def test_window_compiler_rebinds_scalars_and_separates_target_and_launch_options(monkeypatch):
    from sandevistan import _remote_program as remote
    from sandevistan import eval as evaluation

    compile_fn = remote.triton.compile
    calls = []

    def compile_one(*args, **kwargs):
        calls.append(kwargs["target"].arch)
        return compile_fn(*args, **kwargs)

    monkeypatch.setattr(remote.triton, "compile", compile_one)
    session = remote.ResidentPrograms(SimpleNamespace(sm=86), {})
    p = transport.Buffer(0, 4, np.dtype("float32"))

    def build(width, arch=86, warps=8):
        args = (p, p, p, 64, width, 64 * width, 0)
        return remote._compile(evaluation._pearson_kernel, args, {}, arch, warps, False,
                               compiler=session.compile_kernel)

    first, a = build(256)
    second, b = build(257)
    assert first is second and a[4] == 256 and b[4] == 257 and calls == [86]
    build(257, warps=4)
    build(257, arch=75)
    assert calls == [86, 86, 75]
    assert session.compile_kernel.cache_info().maxsize == 32
