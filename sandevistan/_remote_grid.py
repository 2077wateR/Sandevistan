"""Schedule a Cartesian grid between this CUDA device and one SSH worker."""

from concurrent.futures import ThreadPoolExecutor
import math
import socket
from threading import Event, Lock
import time

import numpy as np
import torch

from ._cluster_schedule import guided_size, updated_rate
from ._device_model import MIB
from ._remote_cuda import connect
from ._remote_plan import build_program, split_plan
from .backtest import PortfolioConfig, _portfolio_result
from .cluster import LazyParamChunker, _extract_field_block, _load_device_data, _positive_int
from .eval import GridSearchResult, SliceMetrics, _summarize
from .lookback import _read_periods, infer_lookback
from .partition import _period_inputs
from .runtime import (
    _PORTFOLIO_METRICS, _configure_grid_portfolio, _grid_online_mode, _grid_plan, _grid_search,
    _online_ic_stage, resolve_cluster_micro_batch,
)


def _grid_start(expr, plan, axes, warmup, windows):
    """Validate Cartesian extrema, including pairs that never share a batch."""
    expected = {slot.name for slot in plan.param_slots}
    if expected != axes.keys():
        raise ValueError(f"RemoteGPU expects parameter axes {sorted(expected)}, got {sorted(axes)}")
    periods = {slot.name: _read_periods(axes[slot.name], slot.name)
               for slot in plan.param_slots if slot.is_period}
    for name, values in axes.items():
        if not np.isfinite(values).all():
            raise ValueError(f"Parameter axis {name!r} must be finite")

    def extrema(gid, op):
        node = plan.graph[gid]
        return op(periods[node.attrs["name"]]).item() if node.op == "param" else node.attrs["val"]

    for node in plan.graph:
        deps = _period_inputs(node)
        if len(deps) == 2 and deps[0] != deps[1] and extrema(deps[0], torch.max) > extrema(deps[1], torch.min):
            raise ValueError("MACD fast period must be <= slow period for every Cartesian pair")
    if warmup is None:
        warmup = infer_lookback(expr, {name: value.max().reshape(1) for name, value in periods.items()})
    else:
        warmup = _positive_int(warmup, "warmup_bars", minimum=0)
    if not windows or any(end <= warmup for _, end in windows.values()):
        raise ValueError(f"Every slice must contain bars after the grid warmup of {warmup}")
    return warmup


def _summaries(outputs, device, portfolio, start, aligned):
    # Reduction on the worker avoids O(T) traffic for long IC histories.
    # Short windows and portfolio series use the regular grid reducers.
    target = device if portfolio is not None else "cpu"
    daily = {key: torch.from_numpy(value).to(target) for key, value in outputs.items()}

    def slices(metric):
        if metric in daily:
            return _summarize(daily[metric], aligned)
        if (packed := daily.get(metric + "_summary")) is not None:
            values = packed.view(-1, len(aligned), 5)
            return {name: SliceMetrics(*values[:, index].unbind(-1)) for index, name in enumerate(aligned)}
        return None

    stats = None
    if portfolio is not None:
        gross = daily["gross"]
        gross.add_(daily["turnover"], alpha=-float(portfolio.fee_rate))
        net = gross.new_zeros((len(gross), start + gross.shape[1]))
        turnover = torch.zeros_like(net)
        net[:, start:], turnover[:, start:] = gross, daily["turnover"]
        stats = _portfolio_result(net, turnover, portfolio.annual_periods, aligned)
    return GridSearchResult(
        daily.get("ic"), daily.get("rank_ic"),
        slices("ic"), slices("rank_ic"),
        effective_start_idx=start, portfolio=stats,
    )


def _dispatch(chunker, scheduling, capacities, jobs, sink, stats):
    """Reserve one first block per GPU, then distribute disjoint ranges."""
    total = chunker.total
    middle = (total + 1) // 2
    cursors = [0, middle]
    stops = (middle, total)
    rates = [1.0, 1.0]
    lock, stop = Lock(), Event()
    offset = 0

    def take(index):
        nonlocal offset
        if scheduling == "static":
            first = cursors[index]
            count = min(stops[index] - first, capacities[index])
            cursors[index] += count
        else:
            first = offset
            count = guided_size(index, total - offset, offset, capacities, rates)
            if first == 0:
                count = min(count, middle)
            offset += count
        return first, count

    initial = [take(0), take(1)]
    finishes = [None, None]

    def run(index):
        first, count = initial[index]
        stat = stats[index]
        stat.update(combos_done=0, batches_done=0, batch_size=capacities[index], compute_sec=0.0)
        try:
            while count and not stop.is_set():
                begin = time.perf_counter()
                params = chunker.block(first, count)
                block = jobs[index](params, count)
                if block.shape != (count, *sink.block_shape):
                    raise RuntimeError("Unexpected GPU summary shape")
                sink.write(slice(first, first + count), block)
                finishes[index] = time.perf_counter()
                elapsed = finishes[index] - begin
                stat["compute_sec"] += elapsed
                stat["combos_done"] += count
                stat["batches_done"] += 1
                with lock:
                    rate = count / max(elapsed, 1e-6)
                    rates[index] = rate if stat["batches_done"] == 1 else updated_rate(rates[index], count, elapsed)
                    first, count = take(index)
        except BaseException:
            stop.set()
            raise

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="sdv-cuda") as pool:
        remote = pool.submit(run, 1)
        run(0)
        remote.result()
    if sum(stat["combos_done"] for stat in stats) != total:
        raise RuntimeError("Incomplete local/remote grid")
    return finishes, time.perf_counter() - start


@torch.no_grad()
def run_grid(target, builder, axes, names, manifest, metrics, windows, fields, warmup,
             requested, margin, scheduling, options, sink):
    unsupported = set(options) - {"config", "fuse_online_ic", "portfolio_config", "param_chunk_size"}
    if unsupported:
        raise TypeError(f"RemoteGPU does not support options {sorted(unsupported)}")
    total = math.prod(map(len, axes))
    if total < 2:
        raise ValueError("RemoteGPU requires at least two parameter combinations")
    limit = min(total, requested or total, 65535)
    chunk_size = options.get("param_chunk_size", "auto")
    if chunk_size != "auto":
        limit = min(limit, _positive_int(chunk_size, "param_chunk_size"))
    data = _load_device_data(manifest)
    expr = builder(data)
    plan, config, prepared = _grid_plan(expr, options.get("config"))
    if prepared[0] != tuple(data.fwd_ret.shape) or prepared[1] != data.device:
        raise ValueError("Expression and data source must share shape and CUDA device")
    start = _grid_start(expr, plan, dict(zip(names, axes, strict=True)), warmup, windows)
    aligned = {name: (max(first, start), end) for name, (first, end) in windows.items()}
    portfolio = options.get("portfolio_config")
    if portfolio is None and any(metric in _PORTFOLIO_METRICS for metric in metrics):
        portfolio = PortfolioConfig(annual_periods=manifest.annual_periods)
    portfolio = _configure_grid_portfolio(metrics, portfolio, None, data.fwd_ret)
    mask = data.tradable_mask if portfolio is not None else None
    split = split_plan(plan, prepared, config, metrics, portfolio)
    mode = _grid_online_mode(config, options.get("fuse_online_ic"))
    eligible = _online_ic_stage(plan, metrics) is not None
    if mode is True and not eligible:
        raise ValueError("fuse_online_ic=True needs a single fused stage and metrics=('ic',)")
    # Use identical launch geometries on both sides of the grid.
    online = mode is True
    if mode == "auto" and eligible:
        t, n = prepared[0]
        online = n >= 128 and t * n * limit * 4 > torch.cuda.mem_get_info(data.device)[0] // 2
    kwargs = dict(metrics=metrics, config=config, fuse_online_ic=online, portfolio_config=portfolio,
                  tradable_mask=mask, vram_safety_margin_mb=margin)
    local_limit = resolve_cluster_micro_batch(expr, data.fwd_ret, limit, **kwargs)
    chunker = LazyParamChunker(names, axes, limit)

    def local(params, count):
        result = _grid_search(expr, params, data.fwd_ret, slices=windows, warmup_bars=start,
                              param_chunk_size=count, aligned_params=True, capture_param_metadata=False, **kwargs)
        return _extract_field_block(result, fields, windows)

    with connect(target) as worker:
        program, bindings, outputs = build_program(
            worker, plan, prepared, split, config, data, metrics, start, portfolio, online, aligned,
        )
        # Bound both the result transfer and controller-side reduction workspace.
        response_limit = max(1, (32 * MIB) // sum(buf.size for buf in outputs.values()))
        program.prepare(min(limit, response_limit), margin)
        stats = [
            dict(role="local", host=socket.gethostname(), phys_id=data.device.index,
                 gpu_name=torch.cuda.get_device_name(data.device), arch=torch.cuda.get_device_capability(data.device)),
            dict(role="remote", host=target.host, phys_id=target.device, gpu_name=worker.name,
                 arch=divmod(worker.sm, 10), total_vram_mb=worker.total / MIB,
                 allocated_mb=worker.allocated / MIB, driver_version=worker.driver),
        ]
        stream = torch.cuda.Stream(device=data.device)

        @torch.no_grad()
        def remote(params, count):
            batch = {buf: params[slot.name] for slot, buf in bindings.items()}
            values = program.run(count, batch, outputs)
            with torch.cuda.device(data.device), torch.cuda.stream(stream):
                result = _summaries(values, data.device, portfolio, start, aligned)
                return _extract_field_block(result, fields, windows)

        finishes, elapsed = _dispatch(chunker, scheduling, (local_limit, program.capacity),
                                      (local, remote), sink, stats)
        stats[1].update(bytes_sent=worker.sent, bytes_received=worker.received)
    return stats, finishes, elapsed
