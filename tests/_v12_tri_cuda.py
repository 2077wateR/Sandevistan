"""Synchronized CUDA measurements for the two v1.2 benchmark tracks."""

from contextlib import contextmanager
from collections import Counter
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import sandevistan as sdv
import torch
from sandevistan import codegen, cross_triton, ops_triton, rolling_triton, runtime
from sandevistan.alpha101 import ALPHA101
from sandevistan.eval import _daily_pearson, _pearson_kernel, _rank_sorted_kernel, _summarize
from triton import knobs
from triton.runtime.jit import JITFunction


_MIB = 1024**2
_CHUNK = 16
_ALPHA_CONFIG = sdv.CompileConfig(pointwise_block=512, max_fused_nodes=32, max_stage_outputs=8)
_ALPHA_KERNELS = (
    *cross_triton.KERNELS, *rolling_triton.KERNELS, ops_triton._rolling_kernel,
    ops_triton._cross_section_kernel, _rank_sorted_kernel,
)
_GRID_BINARIES = {}


def _copy_panel(panel):
    return {name: tensor.cuda() for name, tensor in panel.items()}


@contextmanager
def _compiler_trace(*, fresh=False):
    """Count real Triton compiler invocations and their internal elapsed time."""
    events = []

    def record(*, metadata, times, cache_hit, **_):
        events.append((metadata["hash"], times.total / 1e6, cache_hit))

    with knobs.compilation.scope(), knobs.cache.scope():
        knobs.compilation.listener = record
        if fresh:
            with TemporaryDirectory(prefix="sdv-tri-triton-") as directory:
                knobs.cache.dir = directory
                yield events
        else:
            yield events


@contextmanager
def _isolate_alpha_caches():
    """Give each Alpha101 mode a clean JIT while preserving other benchmark caches."""
    generated = codegen._KERNEL_CACHE.copy()
    standalone = [(kernel, kernel.device_caches.copy()) for kernel in _ALPHA_KERNELS]
    sdv.clear_cache()
    for kernel, _ in standalone:
        kernel.device_caches.clear()
    try:
        yield
    finally:
        sdv.clear_cache()
        codegen._KERNEL_CACHE.update(generated)
        for kernel, previous in standalone:
            kernel.device_caches.clear()
            kernel.device_caches.update(previous)


@contextmanager
def _observe_binaries():
    # Record actual launch returns, including warm cache hits, outside the timed samples.
    previous = JITFunction.run
    binaries = {}

    def record(kernel, *args, grid, warmup, **kwargs):
        binary = previous(kernel, *args, grid=grid, warmup=warmup, **kwargs)
        if not warmup and binary is not None:
            binaries[binary.hash] = binary.n_spills
        return binary

    JITFunction.run = record
    try:
        yield binaries
    finally:
        JITFunction.run = previous


def _first_run(workload):
    torch.cuda.synchronize()
    start = perf_counter()
    workload()
    torch.cuda.synchronize()
    return perf_counter() - start


def _measure(workload, repeats, *, measure_vram=False, retain=False):
    workload()  # Untimed warmup, including H2D and D2H when the mode uses them.
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated() if measure_vram else 0
    if measure_vram:
        torch.cuda.reset_peak_memory_stats()
    samples = []
    for index in range(repeats):
        torch.cuda.synchronize()
        start = perf_counter()
        output = workload()
        torch.cuda.synchronize()
        samples.append(perf_counter() - start)
        if not retain or index + 1 != repeats:
            del output
    peak = (torch.cuda.max_memory_allocated() - baseline) / _MIB if measure_vram else None
    return samples, peak, output if retain else None


def _row(mode, compile_s, compute, e2e, peak, binaries, notes, *, cold_s=None):
    spills = sum(binaries.values())
    if not binaries:
        status = "FAILED_CUDA_BINARY_COUNT"
    elif spills:
        status = "FAILED_SPILLS"
    else:
        status = "OK"
    return {
        "mode": mode, "compile_s": compile_s, "cold_s": cold_s, "compute_s": median(compute),
        "e2e_s": median(e2e), "mem_mib": peak, "spills": spills, "binary_count": len(binaries),
        "compute_samples": compute, "e2e_samples": e2e, "status": status, "notes": notes,
    }


def _alpha_sweep(panel, *, sequential, batch_size, transfer_all=False, selected=()):
    result = {}
    names = tuple(ALPHA101)
    for start in range(0, len(names), batch_size):
        batch = names[start:start + batch_size]
        if sequential:
            name, = batch
            outputs = {name: sdv.compute(ALPHA101[name](panel), config=_ALPHA_CONFIG)}
        else:
            outputs = sdv.compute({name: ALPHA101[name](panel) for name in batch}, config=_ALPHA_CONFIG)
        if transfer_all or selected:
            for name, factor in outputs.items():
                if name in selected:
                    result[name] = factor.cpu().numpy()
                elif transfer_all:
                    factor.cpu()
            del factor
        del outputs
    return result


def _alpha_live_bytes(host, batch_size):
    """Estimate the graph executor's live inputs and outputs before kernel workspace."""
    names = tuple(ALPHA101)
    peak = 0
    for start in range(0, len(names), batch_size):
        plan = runtime._partition(
            {name: ALPHA101[name](host) for name in names[start:start + batch_size]},
            _ALPHA_CONFIG,
        )
        roots = set(plan.root_gids)
        uses = Counter(gid for stage in plan.stages for gid in stage.input_gids if gid not in plan.inputs)
        live = set()
        for stage in plan.stages:
            live.update(stage.output_gids)
            peak = max(peak, len(live))
            for gid in stage.input_gids:
                if gid in uses:
                    uses[gid] -= 1
                    if uses[gid] == 0 and gid not in roots:
                        live.remove(gid)
    return 4 * host["close"].numel() * peak + sum(value.nbytes for value in host.values())


def _alpha_case(host, *, mode, batch_size, repeats, selected, memory_notes):
    sequential = mode == "sequential"
    resident = _copy_panel(host)

    def run_resident():
        return _alpha_sweep(resident, sequential=sequential, batch_size=batch_size)

    with _compiler_trace(fresh=True) as cold_events:
        cold_s = _first_run(run_resident)
    with _compiler_trace() as hot_events:
        compute, peak, _ = _measure(run_resident, repeats, measure_vram=True)
        with _observe_binaries() as binaries:
            result = _alpha_sweep(resident, sequential=sequential, batch_size=batch_size, selected=selected)
        torch.cuda.synchronize()
        del resident

        def run_e2e():
            return _alpha_sweep(_copy_panel(host), sequential=sequential, batch_size=batch_size, transfer_all=True)

        e2e, _, _ = _measure(run_e2e, repeats)

    compile_s = sum(seconds for _, seconds, hit in cold_events if not hit)
    cold_count = len({key for key, _, hit in cold_events if not hit})
    notes = (
        f"101 outputs, up to {batch_size} per graph; pointwise block 512, "
        "32 fused nodes and 8 stage outputs maximum. Resident materializes each graph on CUDA "
        "and releases it before the next, E2E uploads all inputs and copies all 101 outputs "
        f"to pageable host memory before releasing them. Cold sweep includes JIT "
        f"({cold_count} unique compiler cache misses); warm compiler visits={len(hot_events)}."
    )
    if memory_notes:
        notes += " " + " ".join(memory_notes)
    row = _row(mode, compile_s, compute, e2e, peak, binaries, notes, cold_s=cold_s)
    if hot_events:
        row["status"] = "FAILED_UNEXPECTED_JIT"
    return row, result


def run_alpha(panel, *, repeats, selected):
    """Measure 101 individual factor graphs and a shared multi-output CSE graph."""
    host = {name: torch.from_numpy(values) for name, values in panel.items()}
    selected = frozenset(selected)
    results = []
    for mode in ("sequential", "global_cse"):
        batch_size = 1 if mode == "sequential" else len(ALPHA101)
        memory_notes = []
        while True:
            if batch_size > 1:
                torch.cuda.empty_cache()
                free, _ = torch.cuda.mem_get_info()
                estimate = _alpha_live_bytes(host, batch_size)
                if estimate > free:
                    memory_notes.append(
                        f"{batch_size}-output graph preflight: {estimate / _MIB:.1f} MiB live tensors "
                        f"before workspace, {free / _MIB:.1f} MiB device free."
                    )
                    batch_size //= 2
                    continue
            try:
                with _isolate_alpha_caches():
                    result = _alpha_case(
                        host, mode=mode, batch_size=batch_size, repeats=repeats,
                        selected=selected, memory_notes=memory_notes,
                    )
            except torch.cuda.OutOfMemoryError as error:
                memory_notes.append(f"CUDA allocation failed at graph width {batch_size}. {str(error).splitlines()[0]}")
            else:
                results.append(result)
                break
            torch.cuda.empty_cache()
            if batch_size == 1:
                results.append(({
                    "mode": mode, "status": "OOM",
                    "notes": " ".join(memory_notes),
                }, {}))
                break
            batch_size //= 2
    return results


def _bind_grid(close, returns, params, config):
    expr = sdv.macd(close, sdv.param("fast"), sdv.param("slow"), sdv.param("signal"))[2]
    plan, config, prepared = runtime._grid_plan(expr, config)
    if len(plan.stages) != 1 or not isinstance(plan.stages[0], runtime.FusedStage):
        raise RuntimeError("Expected one fused MACD stage")
    count, bindings, start_idx = runtime._parameter_vectors(plan, params, prepared[1], config)
    t, _ = returns.shape

    def run():
        daily = torch.empty((count, t), device=returns.device, dtype=torch.float32)
        for start in range(0, count, _CHUNK):
            stop = min(start + _CHUNK, count)
            factor = runtime._grid_chunk(plan, config, prepared, bindings, start, stop)
            _daily_pearson(factor, returns, daily[start:stop])
            del factor
        return daily, _summarize(daily, {"all": (start_idx, t)})["all"]

    return run, plan.stages[0].lowered.struct_hash, start_idx


def _grid_binaries(graph_hash):
    entry = codegen._KERNEL_CACHE[graph_hash]
    pearson = (
        binary for cache, *_ in _pearson_kernel.device_caches.values() for binary in cache.values()
    )
    return {binary.hash: binary.n_spills for binary in (*entry.binaries, *pearson)}


@torch.no_grad()
def run_grid(close, fwd_ret, params, *, dtype, repeats):
    """Stream the real MACD kernel, daily Pearson IC, and shared-lookback summaries."""
    cpu_close, cpu_returns = torch.from_numpy(close), torch.from_numpy(fwd_ret)
    mode = f"{dtype} chunk=16"
    config = sdv.CompileConfig(compute_dtype=dtype)
    cold_s, compile_s, cold_count = None, 0.0, 0
    first = dtype not in _GRID_BINARIES
    try:
        resident, graph_hash, start_idx = _bind_grid(cpu_close.cuda(), cpu_returns.cuda(), params, config)
        if first:
            # Give both precision rows an independent true-cold measurement. Pearson uses
            # float32 factors in both modes and has the same binary hash for either precision.
            codegen._KERNEL_CACHE.pop(graph_hash, None)
            _pearson_kernel.device_caches.clear()
            with _compiler_trace(fresh=True) as cold_events:
                cold_s = _first_run(resident)
            compile_s = sum(seconds for _, seconds, hit in cold_events if not hit)
            cold_count = len([event for event in cold_events if not event[2]])
            _GRID_BINARIES[dtype] = _grid_binaries(graph_hash)

        with _compiler_trace() as hot_events:
            compute, peak, _ = _measure(resident, repeats, measure_vram=True)
            del resident

            def run_e2e():
                run, _, _ = _bind_grid(cpu_close.cuda(), cpu_returns.cuda(), params, config)
                daily, summary = run()
                return daily.cpu().numpy(), (
                    summary.ic_mean.cpu(), summary.ic_std.cpu(), summary.icir.cpu(),
                    summary.ic_win_rate.cpu(), summary.valid_days.cpu(),
                )

            e2e, _, (daily, _) = _measure(run_e2e, repeats, retain=True)
        binaries = _grid_binaries(graph_hash)
    except torch.cuda.OutOfMemoryError as error:
        return {"mode": mode, "status": "OOM", "notes": str(error).splitlines()[0]}, None

    notes = (
        f"Shared warmup starts at bar {start_idx}. Resident timing uses preloaded close, forward "
        "returns and periods. E2E uploads inputs and periods, and downloads daily IC and all five "
        "summary vectors. Both use PyTorch summary reductions; binary and spill counts cover Triton. "
        f"Cold compiler misses={cold_count}; warm compiler visits={len(hot_events)}."
    )
    row = _row(mode, compile_s, compute, e2e, peak, binaries, notes, cold_s=cold_s)
    if len(binaries) != 2 or (first and cold_count != 2):
        row["status"] = "FAILED_CUDA_BINARY_COUNT"
    elif hot_events or binaries != _GRID_BINARIES[dtype]:
        row["status"] = "FAILED_UNEXPECTED_JIT"
    return row, daily
