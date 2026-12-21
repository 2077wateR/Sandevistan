"""Full single-graph Alpha101 locality, replay, and transfer measurements."""

from collections import Counter
from dataclasses import replace
from functools import partial
from hashlib import blake2b
from statistics import median
from time import perf_counter
from weakref import ref

import torch

import sandevistan as sdv
from sandevistan import _cuda_graph, runtime
from _v12_tri_common import alpha_panel
from _v12_tri_cuda import _compiler_trace, _copy_panel, _observe_binaries


_MIB = 1 << 20
_FACTOR_NAMES = tuple(sdv.ALPHA101)
_PANELS = ((1000, 2048), (2000, 4096))
_EAGER = sdv.CompileConfig(pointwise_block=512, max_fused_nodes=32, max_stage_outputs=8)
_GRAPH = replace(_EAGER, use_cuda_graph=True)


def peak_live_panels(plan):
    """Peak simultaneously live materialized panels, excluding input and scratch memory."""
    uses = Counter(gid for stage in plan.stages for gid in stage.input_gids if gid not in plan.inputs)
    roots = set(plan.root_gids)
    live = set()
    peak = 0
    for stage in plan.stages:
        live.update(stage.output_gids)
        peak = max(peak, len(live))
        for gid in stage.input_gids:
            if gid in uses:
                uses[gid] -= 1
                if uses[gid] == 0 and gid not in roots:
                    live.remove(gid)
    return peak


def _roots(panel):
    return {name: build(panel) for name, build in sdv.ALPHA101.items()}


def alpha_plan_summary(shape, exprs=None):
    """Describe both ordering policies with the same global CSE root set."""
    t, n = shape
    if exprs is None:
        panel = {name: torch.empty(shape, device="meta") for name in
                 ("open", "high", "low", "close", "volume", "vwap", "returns", "cap")}
        panel.update({name: torch.empty(shape, device="meta", dtype=torch.int32) for name in
                      ("sector", "industry", "subindustry")})
        exprs = _roots(panel)

    rows = []
    for name, config in (("breadth", replace(_EAGER, locality_first=False)), ("locality", _EAGER)):
        plan = runtime._partition(exprs, config)
        panels = peak_live_panels(plan)
        stages = dict(Counter(type(stage).__name__ for stage in plan.stages))
        rows.append(f"  {name} | {len(plan.graph)} nodes | {len(plan.root_gids)} roots | "
                    f"{len(plan.stages)} stages {stages} | estimated live {panels} panels "
                    f"({panels * t * n * 4 / _MIB:.2f} MiB above resident inputs, before kernel scratch)")
    return "\n".join(rows)


def _fingerprints(outputs):
    if tuple(outputs) != _FACTOR_NAMES:
        raise RuntimeError("Incomplete or reordered Alpha101 export")
    return {name: blake2b(memoryview(panel.numpy()), digest_size=16).hexdigest()
            for name, panel in outputs.items()}


def _timed_call(workload, device, *, events=None):
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    if events is not None:
        events[0].record()
    outputs = workload()
    if events is not None:
        events[1].record()
    torch.cuda.synchronize(device)
    elapsed = perf_counter() - start
    stats = torch.cuda.memory_stats(device)
    peaks = tuple(stats[f"{kind}_bytes.all.peak"] / _MIB for kind in ("allocated", "active", "reserved"))
    gpu_ms = None if events is None else events[0].elapsed_time(events[1])
    return outputs, elapsed, gpu_ms, peaks


def _capture(device):
    entry = _cuda_graph._GRAPHS.get(device)
    return None if entry is None else entry[1]


def _measure(label, workload, device, *, warmup, repeats, gpu_only):
    _cuda_graph.clear()
    torch.cuda.empty_cache()
    label = f"{label:<17}"
    sources = torch.cuda.memory_allocated(device) / _MIB
    events = tuple(torch.cuda.Event(enable_timing=True) for _ in range(2)) if gpu_only else None
    try:
        with _observe_binaries() as binaries:
            outputs, cold, _, first_peak = _timed_call(workload, device, events=events)
        del outputs
        for _ in range(warmup - 1):
            workload()
            torch.cuda.synchronize(device)
        capture = _capture(device)
        capture_ref = None if capture is None else ref(capture)
        del capture
        steady = torch.cuda.memory_allocated(device) / _MIB
        pool_reserved = torch.cuda.memory_reserved(device) / _MIB
        wall, gpu, peaks = [], [], []
        hits = 0
        fingerprints = None
        with _compiler_trace() as compiler_visits:
            for trial in range(repeats):
                outputs, elapsed, gpu_ms, peak = _timed_call(workload, device, events=events)
                wall.append(elapsed)
                gpu.append(gpu_ms)
                peaks.append(peak)
                capture = _capture(device)
                hits += capture_ref is not None and capture is not None and capture_ref() is capture
                del capture
                if gpu_only and outputs != len(_FACTOR_NAMES):
                    raise RuntimeError(f"Incomplete Alpha101 GPU evaluation ({outputs} factors)")
                if not gpu_only and trial + 1 == repeats:
                    fingerprints = _fingerprints(outputs)
                del outputs

        peak_allocated, peak_active, peak_reserved = (max(values) for values in zip(*peaks))
        spills = sum(binaries.values())
        assert binaries and spills == 0, (label, len(binaries), spills)
        assert not compiler_visits, (label, len(compiler_visits))
        event_summary = f" | CUDA events {median(gpu):.2f} ms" if gpu_only else ""
        print(f"  {label} | wall median {median(wall):.6f} s "
              f"(range {min(wall):.6f}–{max(wall):.6f} s){event_summary} | replay hits {hits}/{repeats}\n"
              f"    Peak MiB {peak_allocated:.2f} allocated, {peak_active:.2f} active, {peak_reserved:.2f} reserved "
              f"| allocator growth above pre-mode inputs {peak_allocated - sources:.2f} MiB\n"
              f"    Inputs {sources:.2f} MiB | warm idle {steady:.2f} MiB allocated, {pool_reserved:.2f} MiB reserved "
              f"| first call {cold:.6f} s, peak {first_peak[0]:.2f} MiB allocated, {first_peak[2]:.2f} MiB reserved\n"
              f"    {len(binaries)} observed Triton binaries | {spills} spills | "
              f"{len(compiler_visits)} timed compiler visits", flush=True)
        return median(wall), peak_allocated - sources, hits, fingerprints
    finally:
        _cuda_graph.clear()
        torch.cuda.empty_cache()


def _gpu_readout(plan, prepared, metadata, config):
    if config.use_cuda_graph:
        count = _cuda_graph.run(plan, config, metadata, runtime._execute_plan, runtime._execute_stage, consume=len)
        if count is not None:
            return count
    return len(runtime._execute_plan(plan, config, runtime._execute_stage, prepared=prepared))


def _host_readout(panel, config):
    exprs = _roots(_copy_panel(panel))
    return sdv.compute_to_host(exprs, config=config, pin_memory=False, async_copy=False)


@torch.no_grad()
def bench_alpha(warmup=3, repeats=5, *, panels=_PANELS):
    device = torch.device("cuda", torch.cuda.current_device())
    print("\nD. Alpha101 locality and CUDA Graphs", flush=True)
    print(f"  {warmup} warmups and {repeats} timed runs per mode. GPU-only uses one bound plan "
          "and consumes all device results in place. The timing includes static input copies on replay.\n"
          "  E2E uploads all host fields, builds the expression, and exports all 101 results to "
          "pageable host tensors. Final output hashes are compared outside timing.\n"
          "  Historical split-graph allocation growth at [2000, 4096] was 4049.00 MiB.", flush=True)
    for shape in panels:
        panel = {name: torch.from_numpy(values) for name, values in alpha_panel(*shape).items()}
        print(f"\n  [T,N]={shape} | one graph | {_FACTOR_NAMES[0]} through {_FACTOR_NAMES[-1]} "
              f"| host result payload {len(_FACTOR_NAMES) * shape[0] * shape[1] * 4 / _MIB:.2f} MiB", flush=True)
        exprs = _roots(_copy_panel(panel))
        print(alpha_plan_summary(shape, exprs), flush=True)
        plan = runtime._partition(exprs, _EAGER)
        metadata = runtime._validate_plan_inputs(plan)
        prepared = runtime._prepare_inputs(plan, metadata)
        mode = {"warmup": warmup, "repeats": repeats}
        eager_gpu = _measure("eager GPU-only", partial(_gpu_readout, plan, prepared, metadata, _EAGER),
                             device, gpu_only=True, **mode)
        graph_gpu = _measure("graph GPU-only", partial(_gpu_readout, plan, prepared, metadata, _GRAPH),
                             device, gpu_only=True, **mode)
        del exprs, plan, prepared

        eager_host = _measure("eager E2E", partial(_host_readout, panel, _EAGER), device, gpu_only=False, **mode)
        graph_host = _measure("graph E2E", partial(_host_readout, panel, _GRAPH), device, gpu_only=False, **mode)
        different = [name for name in _FACTOR_NAMES if eager_host[3][name] != graph_host[3][name]]
        if different:
            raise RuntimeError(f"Eager/CUDA Graph output hash differences {different}")
        print(f"  All {len(_FACTOR_NAMES)} host output hashes match.", flush=True)
        if graph_gpu[2] == graph_host[2] == repeats:
            print(f"  Replay speedup {eager_gpu[0] / graph_gpu[0]:.3f}× GPU-only wall, "
                  f"{eager_host[0] / graph_host[0]:.3f}× E2E", flush=True)
        else:
            print("  Graph fell back to eager on one or more samples.", flush=True)
