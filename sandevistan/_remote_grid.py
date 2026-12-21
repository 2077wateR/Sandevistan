"""Schedule a Cartesian grid across selected local GPUs and native SSH workers."""

import math
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from threading import Event, Lock

import numpy as np
import torch

from ._cluster_schedule import guided_size, updated_rate
from ._device_model import MIB
from ._remote_cuda import connect
from ._remote_plan import build_program, split_plan
from .backtest import PortfolioConfig, _portfolio_result
from .cluster import (
    LazyParamChunker,
    _extract_field_block,
    _load_device_data,
    _positive_int,
)
from .eval import GridSearchResult, SliceMetrics, _summarize
from .lookback import _read_periods, infer_lookback
from .partition import _period_inputs
from .runtime import (
    _PORTFOLIO_METRICS,
    _configure_grid_portfolio,
    _grid_online_mode,
    _grid_plan,
    _grid_search,
    _online_ic_stage,
    resolve_cluster_micro_batch,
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


def _summaries(outputs, device, portfolio, start, aligned, *, reduction_rows=None):
    # Reduction on the worker avoids O(T) traffic for long IC histories.
    # Short windows and portfolio series use the regular grid reducers.
    target = device if portfolio is not None else "cpu"
    daily = {key: torch.from_numpy(value).to(target) for key, value in outputs.items()}

    def slices(metric):
        if metric in daily:
            return _summarize(daily[metric], aligned, reduction_rows=reduction_rows)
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
        stats = _portfolio_result(net, turnover, portfolio.annual_periods, aligned, reduction_rows=reduction_rows)
    return GridSearchResult(
        daily.get("ic"), daily.get("rank_ic"),
        slices("ic"), slices("rank_ic"),
        effective_start_idx=start, portfolio=stats,
    )


def _dispatch(chunker, scheduling, workers, sink):
    """Start work as each GPU becomes ready, reserving a probe for every device."""
    total, size = chunker.total, len(workers)
    share, spare = divmod(total, size)
    boundaries = [i * share + min(i, spare) for i in range(size + 1)]
    cursors = boundaries[:-1]
    # The capacity is known only after the SSH handshake and memory check.
    probes = [min(share + int(i < spare), max(8, share // 8)) for i in range(size)]
    reserved = sum(probes)
    capacities = [1] * size
    rates = [0.0] * size
    finishes = [None] * size
    lock, stop = Lock(), Event()
    offset = 0

    def take(index):
        nonlocal offset, reserved
        if scheduling == "static":
            first = cursors[index]
            count = min(boundaries[index + 1] - first, capacities[index])
            cursors[index] += count
            return first, count

        first = offset
        if not rates[index]:
            reserved -= probes[index]
            count = min(capacities[index], probes[index])
        else:
            # Treat unmeasured GPUs as peers of the fastest measured device
            # until we have a rate for their own first batch.
            fastest = max(rates)
            weights = [rate or fastest for rate in rates]
            count = guided_size(index, total - offset - reserved, offset, capacities, weights)
        offset += count
        return first, count

    def run(index):
        try:
            with workers[index] as (job, capacity, stat):
                stat.update(combos_done=0, batches_done=0, batch_size=capacity, compute_sec=0.0,
                            ready_sec=time.perf_counter() - start)
                with lock:
                    capacities[index] = capacity
                    first, count = take(index)
                while count and not stop.is_set():
                    begin = time.perf_counter()
                    block = job(chunker.block(first, count), count)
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
                        rates[index] = rate if not rates[index] else updated_rate(rates[index], count, elapsed)
                        first, count = take(index)
                return stat
        except BaseException:
            stop.set()
            raise

    start = time.perf_counter()
    if size == 1:
        stats = [run(0)]
    else:
        with ThreadPoolExecutor(max_workers=size - 1, thread_name_prefix="sdv-cuda") as pool:
            tasks = [pool.submit(run, i) for i in range(1, size)]
            stats = [run(0), *(future.result() for future in tasks)]
    if sum(stat["combos_done"] for stat in stats) != total or any(end is None for end in finishes):
        raise RuntimeError("Incomplete local/remote grid")
    return stats, finishes, max(finishes) - start


@torch.no_grad()
def run_grid(targets, builder, axes, names, manifest, metrics, windows, fields, warmup,
             requested, margin, scheduling, options, sink, *, extra_devices=()):
    unsupported = set(options) - {"config", "fuse_online_ic", "portfolio_config", "param_chunk_size"}
    if unsupported:
        raise TypeError(f"Direct GPU grids do not support options {sorted(unsupported)}")
    total = math.prod(map(len, axes))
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
    costs = None
    if targets:
        from ._remote_cost import GridCosts

        inputs = {id(t): t for t in (*prepared[2].values(), data.fwd_ret)}
        if portfolio is not None and data.tradable_mask is not None:
            inputs[id(data.tradable_mask)] = data.tradable_mask
        payload = sum(t.numel() * t.element_size() for t in inputs.values())
        costs = GridCosts((data.device.index, *extra_devices), prepared[0], metrics, payload, total,
                          (prepared[0], payload, names))
        if scheduling == "auto":
            targets = costs.select(targets)
    if targets:
        split = split_plan(plan, prepared, config, metrics, portfolio)
    mode = _grid_online_mode(config, options.get("fuse_online_ic"))
    eligible = _online_ic_stage(plan, metrics) is not None
    if mode is True and not eligible:
        raise ValueError("fuse_online_ic=True needs a single fused stage and metrics=('ic',)")
    # Use identical launch geometries across the grid.
    online = mode is True
    if mode == "auto" and eligible:
        t, n = prepared[0]
        online = n >= 128 and t * n * limit * 4 > torch.cuda.mem_get_info(data.device)[0] // 2
    chunker = LazyParamChunker(names, axes, limit)

    def local_worker(market, expression):
        # Set up the builder on the calling thread. Each CUDA stream and its
        # tensors then stay together, including when dispatch uses a new thread.
        device = market.device
        stream = torch.cuda.current_stream(device)
        kwargs = dict(metrics=metrics, config=config, fuse_online_ic=online, portfolio_config=portfolio,
                      tradable_mask=market.tradable_mask if portfolio is not None else None,
                      vram_safety_margin_mb=margin)
        capacity = resolve_cluster_micro_batch(expression, market.fwd_ret, limit, **kwargs)
        stat = dict(role="local", host=socket.gethostname(), phys_id=device.index,
                    gpu_name=torch.cuda.get_device_name(device), arch=torch.cuda.get_device_capability(device))

        @torch.no_grad()
        def local(params, count):
            with torch.cuda.device(device), torch.cuda.stream(stream):
                result = _grid_search(expression, params, market.fwd_ret, slices=windows, warmup_bars=start,
                                      param_chunk_size=count, aligned_params=True,
                                      capture_param_metadata=False, **kwargs)
                return _extract_field_block(result, fields, windows)

        return nullcontext((local, capacity, stat))

    producer = torch.cuda.current_stream(data.device)
    compile_lock = Lock()
    worker_count = len(targets) + len(extra_devices) + 1
    # A worker can process several batches. Avoid allocating the whole grid
    # independently on every device just to run a fraction of it at once.
    batch_limit = min(limit, (total + worker_count - 1) // worker_count)

    @torch.no_grad()
    def prepare_remote(worker):
        # Keep compilation serialized, but overlap SSH startup and panel uploads.
        # Torch's current device and stream are thread-local.
        with torch.cuda.device(data.device), torch.cuda.stream(producer):
            with compile_lock:
                program, bindings, outputs = build_program(
                    worker, plan, prepared, split, config, data, metrics, start, portfolio, online, aligned,
                )
            response_limit = max(1, (32 * MIB) // sum(buf.size for buf in outputs.values()))
            program.prepare(min(batch_limit, response_limit), margin)
        stream = torch.cuda.Stream(device=data.device)

        @torch.no_grad()
        def remote(params, count):
            batch = {buf: params[slot.name] for slot, buf in bindings.items()}
            values = program.run(count, batch, outputs)
            with torch.cuda.device(data.device), torch.cuda.stream(stream):
                result = _summaries(values, data.device, portfolio, start, aligned)
                return _extract_field_block(result, fields, windows)

        return remote, program.capacity

    @contextmanager
    def remote_worker(target):
        with connect(target) as worker:
            job, capacity = prepare_remote(worker)
            stat = dict(role="remote", host=target.host, port=target.port, platform=target.platform,
                        phys_id=target.device, gpu_name=worker.name, arch=divmod(worker.sm, 10),
                        total_vram_mb=worker.total / MIB, allocated_mb=worker.allocated / MIB,
                        driver_version=worker.driver)
            yield job, capacity, stat
            stat.update(bytes_sent=worker.sent, bytes_received=worker.received)
            stat["transfer"] = worker.transfer_stats()

    workers = [local_worker(data, expr)]
    for ordinal in extra_devices:
        with torch.cuda.device(ordinal):
            market = _load_device_data(manifest)
            workers.append(local_worker(market, builder(market)))
    workers.extend(remote_worker(target) for target in targets)
    stats, finishes, elapsed = _dispatch(chunker, scheduling, workers, sink)
    if costs is not None:
        costs.observe(targets, stats)
        if costs.decision is not None:
            stats[0]["scheduling"] = costs.decision
    return stats, finishes, elapsed
