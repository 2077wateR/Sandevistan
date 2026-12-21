"""Alpha101 epilogue and host export measurements for the v1.3 benchmark."""

import json
import sys
from dataclasses import replace
from functools import partial
from hashlib import sha256
from importlib.metadata import distributions
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from statistics import median, pstdev
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

import sandevistan as sdv

from _v12_tri_common import alpha_panel
from _v12_tri_cuda import _compiler_trace, _observe_binaries


_MIB = 1 << 20
_BATCH_SIZE = 8
_PANELS = ((1000, 2048), (2000, 4096))
_COMPILE_OPTIONS = dict(pointwise_block=512, max_fused_nodes=32, max_stage_outputs=8)
_BASELINE = sdv.CompileConfig(**_COMPILE_OPTIONS, fuse_epilogues=False)
_FUSED = replace(_BASELINE, fuse_epilogues=True)


def _load_baseline_package(baseline_package):
    package = Path(baseline_package).expanduser().resolve()
    init = package / "__init__.py"
    versions = {dist.version for dist in distributions(name="sandevistan", path=[str(package.parent)])}
    if not init.is_file() or versions != {"1.2.1"}:
        raise ValueError(f"Expected an installed Sandevistan v1.2.1 package directory, got {package}")

    alias = f"_sandevistan_v121_{sha256(str(package).encode()).hexdigest()[:12]}"
    if alias in sys.modules:
        return sys.modules[alias]
    spec = spec_from_file_location(alias, init, submodule_search_locations=[str(package)])
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load the Sandevistan baseline from {init}")
    baseline = module_from_spec(spec)
    sys.modules[alias] = baseline
    # Alpha101 uses an absolute self-import and binds comparison defaults at import time.
    current = sys.modules["sandevistan"]
    sys.modules["sandevistan"] = baseline
    try:
        spec.loader.exec_module(baseline)
    except BaseException:
        for name in tuple(sys.modules):
            if name == alias or name.startswith(f"{alias}."):
                del sys.modules[name]
        raise
    finally:
        sys.modules["sandevistan"] = current
    return baseline


def _upload_panel(panel):
    return {name: value.cuda() for name, value in panel.items()}


def _roots(panel, package):
    return {name: factor(panel) for name, factor in package.ALPHA101.items()}


def _batches(roots):
    items = tuple(roots.items())
    for start in range(0, len(items), _BATCH_SIZE):
        yield dict(items[start:start + _BATCH_SIZE])


def _run_cuda(roots, config, package):
    for group in _batches(roots):
        package.compute(group, config=config)


def _run_pageable(panel, config, package):
    outputs = {}
    for group in _batches(_roots(_upload_panel(panel), package)):
        cuda = package.compute(group, config=config)
        outputs.update((name, value.cpu()) for name, value in cuda.items())
        del cuda
    return outputs


def _run_pipeline(panel):
    return sdv.compute_to_host(_roots(_upload_panel(panel), sdv), config=_FUSED, batch_size=_BATCH_SIZE)


def _measure(workloads, repeats, warmup):
    binary_counts = {}
    for name, workload in workloads.items():
        for _ in range(warmup - 1):
            workload()
            torch.cuda.synchronize()
        with _observe_binaries() as binaries:
            workload()
        torch.cuda.synchronize()
        spilled = {key: count for key, count in binaries.items() if count}
        if not binaries or spilled:
            raise RuntimeError(f"{name}: {len(binaries)} Triton binaries, spilled binaries {spilled}")
        binary_counts[name] = len(binaries)

    elapsed = {name: [] for name in workloads}
    peaks = {name: [] for name in workloads}
    active_peaks = {name: [] for name in workloads}
    names = tuple(workloads)
    with _compiler_trace() as hot_events:
        for trial in range(repeats):
            for name in (names if trial % 2 == 0 else reversed(names)):
                torch.cuda.synchronize()
                before = torch.cuda.memory_stats()
                torch.cuda.reset_peak_memory_stats()
                start = perf_counter()
                outputs = workloads[name]()
                torch.cuda.synchronize()
                elapsed[name].append(perf_counter() - start)
                after = torch.cuda.memory_stats()
                peaks[name].append((after["allocated_bytes.all.peak"] - before["allocated_bytes.all.current"]) / _MIB)
                active_peaks[name].append((after["active_bytes.all.peak"] - before["active_bytes.all.current"]) / _MIB)
                if outputs is not None and len(outputs) != len(sdv.ALPHA101):
                    raise RuntimeError(f"Incomplete Alpha101 export: {len(outputs)} outputs")
                del outputs
    if hot_events:
        raise RuntimeError(f"Alpha101 runs after warm-up triggered {len(hot_events)} Triton compiler visits")
    return {name: (elapsed[name], max(peaks[name]), max(active_peaks[name]), binary_counts[name]) for name in names}


def _timeline_overlap(panel):
    """Measure overlap on the GPU timeline in a separate untimed sweep."""
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], acc_events=True) as trace:
        _run_pipeline(panel)

    with TemporaryDirectory(prefix="sdv-v13-d2h-") as directory:
        path = Path(directory) / "trace.json"
        trace.export_chrome_trace(str(path))
        events = json.loads(path.read_text(encoding="utf-8"))["traceEvents"]

    kernels = sorted((event["ts"], event["ts"] + event["dur"]) for event in events
                     if event.get("cat") == "kernel" and "dur" in event)
    copies = [(event["ts"], event["ts"] + event["dur"]) for event in events
              if event.get("cat") == "gpu_memcpy" and "DtoH" in event.get("name", "") and "dur" in event]
    if len(copies) != len(sdv.ALPHA101) or not kernels:
        raise RuntimeError(f"Profiler recorded {len(copies)} D2H copies and {len(kernels)} kernels")
    merged = []
    for start, end in kernels:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    overlap_us = sum(max(0.0, min(end, kernel_end) - max(start, kernel_start))
                     for start, end in copies for kernel_start, kernel_end in merged)
    total_us = sum(end - start for start, end in copies)
    return len(copies), overlap_us / 1000, total_us / 1000


def _print_row(name, sample):
    elapsed, peak, active_peak, binaries = sample
    print(f"  {name:<27} median {median(elapsed):.6f} s  SD {pstdev(elapsed):.6f} s  "
          f"range {min(elapsed):.6f}–{max(elapsed):.6f} s  peak VRAM Δ {peak:.2f} MiB allocated, "
          f"{active_peak:.2f} MiB active  "
          f"{binaries} Triton binaries, 0 spills", flush=True)


def _bench_shape(t, n, repeats, warmup, *, trace_overlap=True, baseline=sdv, baseline_only=False):
    panel = {name: torch.from_numpy(values) for name, values in alpha_panel(t, n).items()}
    baseline_name = "v1.2" if baseline is sdv else "v1.2.1 wheel"
    baseline_config = _BASELINE if baseline is sdv else baseline.CompileConfig(**_COMPILE_OPTIONS)
    variants = {baseline_name: (baseline, baseline_config)}
    if not baseline_only:
        variants["v1.3"] = (sdv, _FUSED)
    cuda_panel = _upload_panel(panel)
    packages = {package for package, _ in variants.values()}
    resident = {package: _roots(cuda_panel, package) for package in packages}
    del cuda_panel
    factor_names = tuple(sdv.ALPHA101)
    if any(tuple(roots) != factor_names for roots in resident.values()):
        raise RuntimeError("Baseline and current runtime must use the same Alpha101 order")
    factor_count = len(factor_names)
    print(f"\n  [T,N]=[{t},{n}], {factor_count} factors, {_BATCH_SIZE} roots per graph, "
          f"host output payload {factor_count * t * n * 4 / _MIB:.2f} MiB", flush=True)
    stages = [sum(len(package.partition._partition(group, config).stages) for group in _batches(resident[package]))
              for package, config in variants.values()]
    if baseline_only:
        print(f"  Total plan stages: {stages[0]}", flush=True)
    else:
        print(f"  Total plan stages: {stages[0]} → {stages[1]} ({stages[0] - stages[1]} removed)", flush=True)
    resident_results = _measure({
        f"{name} GPU-only": partial(_run_cuda, resident[package], config, package)
        for name, (package, config) in variants.items()
    }, repeats, warmup)
    del resident
    for name, result in resident_results.items():
        _print_row(name, result)

    # Run pageable measurements before warming the pinned cache to avoid holding
    # both full CPU results in physical memory on the wider panel.
    pageable_results = _measure({
        f"{name} E2E pageable sync": partial(_run_pageable, panel, config, package)
        for name, (package, config) in variants.items()
    }, repeats, warmup)
    for name, result in pageable_results.items():
        _print_row(name, result)
    if baseline_only:
        return
    try:
        pipeline_result = _measure({"v1.3 E2E pinned async": lambda: _run_pipeline(panel)}, repeats, warmup)
        for name, result in pipeline_result.items():
            _print_row(name, result)
        baseline_gpu, fused_gpu = (median(result[0]) for result in resident_results.values())
        baseline_e2e, fused_sync = (median(result[0]) for result in pageable_results.values())
        fused_async = median(pipeline_result["v1.3 E2E pinned async"][0])
        print(f"  GPU-only speedup {baseline_gpu / fused_gpu:.3f}×; combined E2E speedup "
              f"{baseline_e2e / fused_async:.3f}×; pinned async vs fused pageable sync "
              f"{fused_sync / fused_async:.3f}× ({(fused_sync - fused_async) * 1000:+.2f} ms)", flush=True)
        if trace_overlap:
            try:
                copies, overlap_ms, total_ms = _timeline_overlap(panel)
            except RuntimeError as error:
                print(f"  CUDA timeline unavailable: {error}", flush=True)
            else:
                print(f"  CUDA timeline (untimed): {copies} D2H copies, {total_ms:.2f} ms total on copy "
                      f"engine, {overlap_ms:.2f} ms overlapped kernels ({100 * overlap_ms / total_ms:.1f}%)", flush=True)
    finally:
        empty_host_cache = getattr(torch._C, "_host_emptyCache", None)
        if empty_host_cache is not None:
            empty_host_cache()


def _print_protocol(repeats, warmup, baseline):
    if repeats < 1 or warmup < 1:
        raise ValueError("Alpha101 benchmark requires positive repeats and warmup")
    print(f"  {warmup} warm-ups, {repeats} timed repetitions per mode; synchronized wall time.", flush=True)
    if baseline is sdv:
        print("  The v1.2 comparison disables epilogue fusion in the current runtime.", flush=True)
    else:
        print(f"  Exact v1.2.1 wheel baseline loaded from {Path(baseline.__file__).parent}.", flush=True)
    print("  GPU-only starts with CUDA input panels; E2E starts with host inputs and retains all host outputs.", flush=True)
    print("  VRAM Δ is measured above allocations already resident before each timed run. "
          "Active VRAM also counts stream-delayed reuse. All modes check zero spills and no timed compiler visits.",
          flush=True)


def bench_alpha(repeats=5, warmup=3, baseline_package=None):
    """Run the full comparison, optionally against an installed v1.2.1 package directory."""
    baseline = sdv if baseline_package is None else _load_baseline_package(baseline_package)
    print("\nB. Alpha101 epilogues and dual-stream host export", flush=True)
    _print_protocol(repeats, warmup, baseline)
    for t, n in _PANELS:
        _bench_shape(t, n, repeats, warmup, baseline=baseline)


def bench_alpha_baseline(baseline_package, repeats=5, warmup=3):
    """Run only the wheel baseline using the main comparison's measurement protocol."""
    baseline = _load_baseline_package(baseline_package)
    print("\nB. Alpha101 v1.2.1 wheel baseline", flush=True)
    _print_protocol(repeats, warmup, baseline)
    for t, n in _PANELS:
        _bench_shape(t, n, repeats, warmup, baseline=baseline, baseline_only=True)
