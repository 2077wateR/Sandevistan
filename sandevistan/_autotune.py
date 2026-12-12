"""Measure zero-spill launch candidates and persist results per CUDA device."""

from contextlib import contextmanager
from functools import lru_cache, partial
import json
import os
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile
from threading import RLock
from time import perf_counter

import torch
import triton
import triton.language as tl

from ._device_model import device_profile
from .partition import ParamSlot


_VERSION = 2
_LOCK = RLock()
_FALLBACK_PROFILES = {}


def _profile_path(device):
    directory = os.environ.get("SANDEVISTAN_PROFILE_DIR", "~/.cache/sandevistan/device_profiles")
    index = device if isinstance(device, int) else torch.device(device).index
    index = torch.cuda.current_device() if index is None else index
    return _device_path(index, directory)


def _enabled():
    return os.environ.get("SANDEVISTAN_AUTOTUNE", "1") != "0"


@lru_cache(maxsize=64)
def _read_profile(path, revision):
    try:
        payload = json.loads(path.read_text())
        if (isinstance(payload, dict) and payload.get("version") == _VERSION
                and payload.get("fingerprint") == path.stem):
            return payload
    except (OSError, ValueError):
        pass
    return {}


@lru_cache(maxsize=64)
def _loaded_profile(path):
    try:
        entry = path.stat()
    except OSError:
        return {}
    return _read_profile(path, (entry.st_ino, entry.st_mtime_ns))


@lru_cache(maxsize=64)
def _device_path(device, directory):
    return Path(directory).expanduser() / (device_profile(device).fingerprint + ".json")


def cached_profile(device):
    if not _enabled():
        return {}
    path = _profile_path(device)
    return _FALLBACK_PROFILES.get(path) or _loaded_profile(path)


def prefer_radix(device, width, rows, *, spearman):
    if not _enabled():
        return False
    profile = device_profile(device)
    if profile.arch < (8, 0) or profile.warp_size != 32 or not profile.resident_blocks(16, 96):
        return False

    section = "spearman" if spearman else "rank"
    tuning = cached_profile(device).get(section)
    if isinstance(tuning, dict):
        crossover = tuning.get("crossover")
        return bool(isinstance(crossover, list) and len(crossover) == 2
                    and all(type(value) is int and value > 0 for value in crossover)
                    and width >= crossover[0] and rows >= crossover[1])

    if spearman:
        return width > 4096 and rows >= 64
    # For the narrower crossover, give each SM about two row blocks of work.
    # Bound the estimate to the batch sizes used to validate this policy.
    rows_for_medium_width = max(64, min(256, triton.next_power_of_2(2 * profile.sm_count)))
    return (width >= 4096 and rows >= rows_for_medium_width) or (width >= 5718 and rows >= 64)


@contextmanager
def _profile_lock(path):
    if os.name == "nt":
        from filelock import FileLock

        with FileLock(str(path), timeout=60):
            yield
        return
    import fcntl

    with path.open("a") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        yield


def _publish(path, sections):
    # Serialize the read-modify-write across actors. Atomic replacement lets
    # launch sites read without locking or seeing a partially written file.
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with _profile_lock(path.with_suffix(".lock")):
            try:
                revision = path.stat()
                previous = _read_profile(path, (revision.st_ino, revision.st_mtime_ns))
            except FileNotFoundError:
                previous = {}
            profile = {"version": _VERSION, "fingerprint": path.stem, **previous, **sections}
            with NamedTemporaryFile(mode="w", dir=path.parent, prefix=".profile-", delete=False) as file:
                temp = Path(file.name)
                try:
                    json.dump(profile, file, allow_nan=False)
                    file.close()
                    os.replace(temp, path)
                finally:
                    temp.unlink(missing_ok=True)
            return profile
    except OSError:
        profile = {"version": _VERSION, "fingerprint": path.stem, **_FALLBACK_PROFILES.get(path, {}), **sections}
        _FALLBACK_PROFILES[path] = profile
        return profile


def _warm(candidates):
    warmed = {}
    for name, launch in candidates.items():
        try:
            binary = launch()
            spills = int(binary.n_spills)
            if not spills:
                launch()
                launch()
                warmed[name] = (launch, spills, int(binary.n_regs), int(binary.metadata.shared))
        except triton.OutOfResources:
            continue
    torch.cuda.current_stream().synchronize()
    return warmed


def _measure(warmed):
    measured = {}
    for name, (launch, spills, registers, shared) in warmed.items():
        events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(5)]
        for start, end in events:
            start.record()
            launch()
            end.record()
        events[-1][1].synchronize()
        elapsed = median(start.elapsed_time(end) for start, end in events)
        measured[name] = {"ms": elapsed, "spills": spills, "registers": registers, "shared_bytes": shared}
    return measured


@triton.jit
def _fp_rate_kernel(src, dst, WIDE: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr):
    cols = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    dtype = tl.float64 if WIDE else tl.float32
    x = tl.load(src + cols, cols < N, 0).to(dtype)
    y = x + 0.125
    for _ in range(256):
        x = tl.fma(x, 0.9991, y)
        y = tl.fma(y, 0.9973, x * 0.00047)
    tl.store(dst + cols, x, cols < N)


def _launch_candidates(device):
    from .codegen import _get_kernel
    from .ir import ema, param
    from .runtime import CompileConfig, _bind_parameter_vectors, _grid_plan

    rows, columns, batch = 64, 512, 8
    panel = torch.linspace(0, 2, rows * columns, device=device, dtype=torch.float32).view(rows, columns)
    periods = torch.full((batch,), 5, device=device, dtype=torch.int64)
    factor = torch.empty((batch, rows, columns), device=device)
    candidates = {}
    for precision in ("float32", "float64"):
        expr = ema(panel, param("period"))
        plan, config, _ = _grid_plan(expr, CompileConfig(compute_dtype=precision), prepare=False)
        stage = plan.stages[0]
        graph = stage.lowered
        bindings = _bind_parameter_vectors(plan, {"period": periods}, panel.device, config)
        bound = tuple(bindings[value] if isinstance(value, ParamSlot) else value for value in graph.param_values)
        entry = _get_kernel(graph, online_ic=True)
        for width in (128, 256):
            blocks = triton.cdiv(columns, width)
            partials = torch.empty((batch, rows, blocks, 6), dtype=torch.float64, device=device)
            for warps in (1, 2, 4):
                candidates[(precision, width, warps)] = partial(
                    entry.kernel_fn[(blocks, batch)], panel, panel, partials, rows, columns, batch, 0, rows,
                    blocks, *bound, BLOCK_N=width, num_warps=warps, enable_fp_fusion=precision == "float32",
                )
        if precision == "float64":
            normal = _get_kernel(graph).kernel_fn[(triton.cdiv(columns, 128), batch)]
            for warps in (4, 8):
                candidates[("normal", 128, warps)] = partial(
                    normal, panel, factor, rows, columns, batch, *bound,
                    BLOCK_N=128, num_warps=warps, enable_fp_fusion=False,
                )
    rate_input = panel.view(-1)
    # Give each SM multiple independent blocks to measure sustained issue rate.
    count = max(rate_input.numel(), triton.next_power_of_2(device_profile(device).sm_count * 1024))
    rate_input = rate_input.repeat(triton.cdiv(count, rate_input.numel()))[:count]
    rate_output = torch.empty_like(rate_input)
    for wide in (False, True):
        candidates["throughput64" if wide else "throughput32"] = partial(
            _fp_rate_kernel[(triton.cdiv(count, 256),)], rate_input, rate_output, wide, count, 256, num_warps=4,
        )
    return candidates


def _select_launch(measured):
    selected = {}
    width_options = [width for width in (128, 256)
                     if all(any(isinstance(key, tuple) and key[:2] == (kind, width) for key in measured)
                            for kind in ("float32", "float64"))]
    for width in width_options:
        for kind in ("float32", "float64"):
            choices = (key for key in measured if isinstance(key, tuple) and key[:2] == (kind, width))
            best = min(choices, key=lambda key: measured[key]["ms"])
            selected[(kind, width)] = dict(measured[best], warps=best[2])
    normal = [key for key in measured if isinstance(key, tuple) and key[0] == "normal"]
    if normal:
        key = min(normal, key=lambda value: measured[value]["ms"])
        selected["normal"] = dict(measured[key], warps=key[2])
    width = min(width_options, key=lambda w: sum(selected[(kind, w)]["ms"] for kind in ("float32", "float64")),
                default=128)
    picked = {kind: selected[(kind, width)] for kind in ("float32", "float64") if (kind, width) in selected}
    if "normal" in selected:
        picked["normal"] = selected["normal"]
    f32, f64 = (measured.get(key) for key in ("throughput32", "throughput64"))
    ratio = f32["ms"] / f64["ms"] if f32 and f64 and f64["ms"] > 0 else None
    return {"width": width, "fp64_fp32_ratio": ratio, "selected": picked}


def _rank_candidates(device, spearman):
    from . import cross_triton as cross, eval as evaluation

    candidates = {}
    widths = (4097, 5718) if spearman else (2048, 4096, 5718)
    for width in widths:
        block = triton.next_power_of_2(width)
        for rows in (64, 256):
            panel = torch.linspace(-1, 1, rows * width, device=device).sin().view(rows, width)
            if spearman:
                factors = panel.unsqueeze(0)
                returns = panel.flip((-1,))
                out = torch.empty((1, rows), device=device)
                args = (returns, out, rows, width, factors.stride(0))
                radix = partial(cross._launch_rank_radix, evaluation._wide_spearman_radix_kernel,
                                factors, rows, block, returns, out, rows, *args[2:], spearman=True)
                bitonic = partial(evaluation._wide_spearman_kernel[(rows,)], factors, *args,
                                  LOG=block.bit_length() - 1, num_warps=16, enable_fp_fusion=False)
            else:
                out = torch.empty_like(panel)
                args = (out, width, *panel.stride(), *cross.IDENTITY_EPILOGUE)
                radix = partial(cross._launch_rank_radix, cross._cs_rank_radix_kernel,
                                panel, rows, block, out, rows, *args[1:], AVERAGE=True)
                bitonic = partial(cross._cs_rank_kernel[(rows,)], panel, *args, AVERAGE=True,
                                  LOG=block.bit_length() - 1, num_warps=min(16, max(1, block // 128)),
                                  enable_fp_fusion=False)
            candidates[(width, rows, "bitonic")] = bitonic
            candidates[(width, rows, "radix")] = radix
    return candidates


def _select_rank(measured, candidates):
    shapes = sorted({(width, rows) for width, rows, _ in candidates})
    wins = {
        (width, rows): (radix is not None and (bitonic is None or radix["ms"] < 0.98 * bitonic["ms"]))
        for width, rows in shapes
        for radix, bitonic in [(measured.get((width, rows, "radix")), measured.get((width, rows, "bitonic")))]
    }
    thresholds = [
        (width, rows) for width, rows in shapes
        if all(won for (w, r), won in wins.items() if w >= width and r >= rows)
    ]
    winner = min(thresholds, default=None)
    return {"crossover": list(winner) if winner else None,
            "measurements": {f"{w}x{r}.{algo}": value for (w, r, algo), value in measured.items()}}


def calibrate_device(device, *, launch=True, rank=True, spearman=None):
    """Prewarm JIT candidates, then time warmed kernels with CUDA events.

    Compile/loading time and timed calibration are recorded independently.
    Existing profiles avoid both phases.
    """
    if not _enabled() or device_profile(device).arch < (8, 0):
        return {}
    with _LOCK, torch.cuda.device(device):
        device = torch.device("cuda", torch.cuda.current_device())
        path = _profile_path(device)
        current = cached_profile(device)
        if torch.cuda.is_current_stream_capturing():
            return current
        from .cross_triton import _HAS_GLUON_RANK
        requested = {"launch": launch, "rank": rank and _HAS_GLUON_RANK,
                     "spearman": (rank if spearman is None else spearman) and _HAS_GLUON_RANK}
        sections = {}
        for name, enabled in requested.items():
            if not enabled or name in current:
                continue
            start = perf_counter()
            try:
                candidates = (_launch_candidates(device) if name == "launch" else
                              _rank_candidates(device, name == "spearman"))
                warmed = _warm(candidates)
            except torch.OutOfMemoryError:
                # Leave the section uncalibrated on memory-constrained workers.
                continue
            warmup_ms = (perf_counter() - start) * 1000
            start = perf_counter()
            measured = _measure(warmed)
            timed_ms = (perf_counter() - start) * 1000
            selected = _select_launch(measured) if name == "launch" else _select_rank(measured, candidates)
            sections[name] = dict(selected, warmup_ms=warmup_ms, timed_ms=timed_ms)
        if not sections:
            return current
        profile = _publish(path, sections)
        _loaded_profile.cache_clear()
        return {**current, **profile}
