"""Parameter sweeps across independent CUDA workers on one Ray node."""

from __future__ import annotations

import io
import math
import os
import socket
import time
from contextlib import nullcontext
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .easy import MarketData, _infer_annual_periods
from .io import _PANEL_FIELDS, load_aligned_panels
from .ir import Param
from .lookback import _read_periods, infer_lookback
from .runtime import _PORTFOLIO_METRICS, _grid_plan, _validate_slices, grid_search


@dataclass(slots=True)
class ClusterGridResult:
    """Summaries indexed by parameter axes, slice order, and metric order."""

    summary: np.ndarray
    param_names: tuple[str, ...]
    param_values: tuple[tuple[Any, ...], ...]
    elapsed_sec: float
    total_combos: int
    throughput_combos_per_sec: float
    worker_stats: list[dict[str, Any]]
    slice_names: tuple[str, ...] = ()
    metric_names: tuple[str, ...] = ()


class LazyParamChunker:
    """Decode flattened C-order grid ranges into aligned parameter columns."""

    def __init__(self, param_names: tuple[str, ...], param_axes: tuple[np.ndarray, ...], chunk_size: int):
        self.param_names = param_names
        self.param_axes = tuple(np.asarray(axis) for axis in param_axes)
        if not self.param_axes or len(param_names) != len(self.param_axes):
            raise ValueError("Expected one nonempty parameter axis per name")
        if any(axis.ndim != 1 or not axis.size for axis in self.param_axes):
            raise ValueError("Parameter axes must be nonempty one-dimensional arrays")
        self.sizes = tuple(len(axis) for axis in self.param_axes)
        self._strides = tuple(math.prod(self.sizes[i + 1:]) for i in range(len(self.sizes)))
        self.total = math.prod(self.sizes)
        self.chunk_size = _positive_int(chunk_size, "chunk_size")
        if self.total > np.iinfo(np.int64).max:
            raise OverflowError("The parameter grid exceeds the int64 indexing limit")

    def _coordinates(self, offset, length):
        remainder = np.arange(offset, offset + length, dtype=np.int64)
        coordinates = {}
        for name, stride in zip(self.param_names, self._strides, strict=True):
            coordinates[name], remainder = np.divmod(remainder, stride)
        return coordinates

    def block(self, offset, length):
        coordinates = self._coordinates(offset, length)
        return {name: axis[coordinates[name]] for name, axis in zip(self.param_names, self.param_axes, strict=True)}

    def output_indices(self, names, offset, length):
        coordinates = self._coordinates(offset, length)
        sizes = dict(zip(self.param_names, self.sizes, strict=True))
        return np.ravel_multi_index(tuple(coordinates[name] for name in names), tuple(sizes[name] for name in names))

    def __iter__(self):
        for offset in range(0, self.total, self.chunk_size):
            length = min(self.chunk_size, self.total - offset)
            yield offset, length, self.block(offset, length)


def _param_axis_order(plan, names):
    """Place parameters used by early stages on the slower-moving axes."""
    from .runtime import _batch_sensitive_stage

    if any(_batch_sensitive_stage(stage) for stage in plan.stages):
        return names, False
    depth_by_gid = {}
    first_use = dict.fromkeys(names, math.inf)
    expensive_use = dict.fromkeys(names, math.inf)
    has_prefix = False
    for stage, signature in zip(plan.stages, plan.stage_params, strict=True):
        depth = 1 + max((depth_by_gid.get(gid, -1) for gid in stage.input_gids), default=-1)
        depth_by_gid.update(dict.fromkeys(stage.output_gids, depth))
        if "__prebatched__" in signature:
            continue
        signature = signature.intersection(first_use)
        has_prefix |= 0 < len(signature) < len(names)
        expensive = (
            getattr(stage, "op", "") in ("cs_rank", "cs_group_demean", "cs_neutralize", "cs_winsorize")
            or bool(getattr(stage, "stateful_count", 0)) or hasattr(stage, "window")
        )
        for name in signature:
            first_use[name] = min(first_use[name], depth)
            if expensive:
                expensive_use[name] = min(expensive_use[name], depth)
    order = tuple(sorted(names, key=lambda name: (first_use[name], expensive_use[name]))) if has_prefix else names
    return order, has_prefix


def _chunk_geometry(batch, fast_axis, total, workers):
    # Preserve complete prefix groups when possible, while giving each worker
    # a group on grids with only a few long inner axes.
    if fast_axis <= batch:
        batch -= batch % fast_axis
        return batch, batch
    return batch, fast_axis if total // fast_axis >= workers else batch


@dataclass(frozen=True, slots=True)
class _Panel:
    path: str
    shape: tuple[int, ...]
    dtype: str


@dataclass(frozen=True, slots=True)
class _Manifest:
    inputs: dict[str, _Panel]
    returns: _Panel
    mask: _Panel | None
    dates: _Panel | None
    codes: _Panel | None
    annual_periods: int


def _positive_int(value, name, *, minimum=1):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _open_panel(panel: _Panel) -> np.memmap:
    array = np.load(panel.path, mmap_mode="r", allow_pickle=False)
    if not isinstance(array, np.memmap) or array.shape != panel.shape or array.dtype.str != panel.dtype:
        raise ValueError(f"Panel changed after its manifest was prepared: {panel.path}")
    return array


def _panel(value, scratch: Path, name: str) -> _Panel:
    if isinstance(value, (str, os.PathLike)):
        path = Path(value).expanduser().resolve()
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if not isinstance(array, np.memmap):
            if hasattr(array, "close"):
                array.close()
            raise ValueError(f"Expected a .npy array for {name!r}: {path}")
    else:
        if isinstance(value, torch.Tensor):
            if value.device.type != "cpu":
                raise ValueError(f"Panel {name!r} must be CPU-resident or a .npy path")
            value = value.detach().resolve_conj().resolve_neg().numpy()
        array = np.asarray(value)
        # A view into a mapped array may have a different shape or offset.
        # Only ingestion passes full .npy paths directly.
        path = scratch / f"{name}.npy"
        np.save(path, array, allow_pickle=False)
    return _Panel(str(path), array.shape, array.dtype.str)


def _mapping_manifest(source, scratch: Path) -> _Manifest:
    inputs = source.get("inputs")
    if not isinstance(inputs, Mapping) or not inputs or any(not isinstance(k, str) or not k for k in inputs):
        raise ValueError("data_source['inputs'] must map field names to host arrays or .npy files")
    if "fwd_ret" not in source:
        raise ValueError("data_source must include 'fwd_ret'")
    panels = {name: _panel(value, scratch, f"input_{i}") for i, (name, value) in enumerate(inputs.items())}
    returns = _panel(source["fwd_ret"], scratch, "fwd_ret")
    mask, dates, codes = (
        _panel(source[key], scratch, key) if source.get(key) is not None else None
        for key in ("tradable_mask", "dates", "codes")
    )
    if len(returns.shape) != 2 or not all(returns.shape):
        raise ValueError("fwd_ret must be a nonempty [T, N] panel")
    if any(panel.shape != returns.shape or np.dtype(panel.dtype).kind not in "iuf"
           for panel in (*panels.values(), returns)):
        raise ValueError("Input and return panels must be real numeric arrays of the same shape")
    if mask is not None and (mask.shape != returns.shape or np.dtype(mask.dtype).kind != "b"):
        raise ValueError("tradable_mask must be a bool panel of the input shape")
    if dates is not None and dates.shape != (returns.shape[0],):
        raise ValueError("dates must match the input time axis")
    if codes is not None and codes.shape != (returns.shape[1],):
        raise ValueError("codes must match the input instrument axis")
    annual = source.get("annual_periods")
    if annual is None:
        annual = _infer_annual_periods(_open_panel(dates)) if dates is not None and np.dtype(dates.dtype).kind == "M" else 252
    return _Manifest(panels, returns, mask, dates, codes, _positive_int(annual, "annual_periods"))


def _source_manifest(source, load_kwargs, scratch: Path, mask_override) -> _Manifest:
    options = dict(load_kwargs or {})
    if isinstance(source, Mapping) and "sources" not in source:
        if options:
            raise ValueError("load_kwargs apply to CSV/Parquet sources")
        arrays = dict(source)
    else:
        if isinstance(source, Mapping):
            options = {**source, **options}
            source = options.pop("sources")
        # Use the same alignment and cache as load(device="cpu"), without
        # copying read-only mappings into writable CPU tensors.
        device = options.pop("device", "cpu")
        if torch.device(device).type != "cpu":
            raise ValueError("Cluster source ingestion must use device='cpu'")
        options.setdefault("fields", _PANEL_FIELDS)
        options.setdefault("date_col", None)
        options.setdefault("auto_column_map", options.get("column_map") is None)
        options.setdefault("allow_missing_fields", True)
        if options.get("cache_dir", ".sdv_cache") is None:
            options["cache_dir"] = scratch / "cache"
        options.setdefault("cache_dir", ".sdv_cache")
        panels = load_aligned_panels(source, **options)
        if not isinstance(panels.fwd_ret, np.memmap):
            # The first scan publishes the cache, but returns the in-memory
            # arrays used to create it. Reopen the cache for direct worker use.
            del panels
            cache_options = {**options, "export_parquet": None}
            panels = load_aligned_panels(source, **cache_options)

        def reference(array):
            return array.filename if isinstance(array, np.memmap) else array

        arrays = {
            "inputs": {key: reference(value) for key, value in panels.inputs.items()},
            "fwd_ret": reference(panels.fwd_ret),
            "tradable_mask": reference(panels.tradable_mask),
            "dates": reference(panels.dates),
            "codes": reference(panels.codes),
            "annual_periods": _infer_annual_periods(panels.dates, options.get("freq"),
                                                  options.get("session", "calendar")),
        }
    if mask_override is not None:
        arrays["tradable_mask"] = mask_override
    return _mapping_manifest(arrays, scratch)


_UPLOAD_BUFFER_BYTES = 64 * 1024**2
_INTEGER_INPUT_DTYPES = {("i", 4): torch.int32, ("i", 8): torch.int64}


class _UploadBuffers:
    """Two reusable pinned slabs and a dedicated H2D stream for one load."""

    def __init__(self):
        self.pinned = tuple(
            torch.empty(_UPLOAD_BUFFER_BYTES // 4, dtype=torch.float32, device="cpu", pin_memory=True)
            for _ in range(2)
        )
        self.stream = torch.cuda.Stream(device="cuda:0")
        self.events = (torch.cuda.Event(), torch.cuda.Event())
        self.armed = [False, False]
        self.slot = 0

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            torch.cuda.current_stream(self.stream.device).wait_stream(self.stream)
        finally:
            # Drain pending copies even if opening or casting a later panel fails.
            self.stream.synchronize()
            self.pinned = ()

    def copy(self, output: torch.Tensor, source: np.ndarray) -> None:
        slot = self.slot
        event = self.events[slot]
        if self.armed[slot]:
            event.synchronize()
        # Reinterpret the same pinned storage for numeric panels and bool masks.
        stage = self.pinned[slot].view(output.dtype)[:source.size].view(source.shape)
        try:
            np.copyto(stage.numpy(), source, casting="same_kind")
            output.copy_(stage, non_blocking=True)
        finally:
            # A retained exception traceback must not keep this slab alive.
            del stage
        event.record(self.stream)
        self.armed[slot] = True
        self.slot ^= 1


def _upload(panel: _Panel, dtype: torch.dtype, buffers: _UploadBuffers | None = None) -> torch.Tensor:
    source = _open_panel(panel)
    with (_UploadBuffers() if buffers is None else nullcontext(buffers)) as transfer:
        output = torch.empty(source.shape, device=transfer.stream.device, dtype=dtype)
        # The CUDA allocator can reuse storage previously used on the allocation stream.
        transfer.stream.wait_stream(torch.cuda.current_stream(output.device))
        output.record_stream(transfer.stream)
        capacity = _UPLOAD_BUFFER_BYTES // output.element_size()
        with torch.cuda.stream(transfer.stream):
            if output.shape[1] > capacity:
                # Keep the same pinned memory bound when a single row exceeds one slab.
                for row in range(len(output)):
                    for start in range(0, output.shape[1], capacity):
                        stop = start + capacity
                        transfer.copy(output[row, start:stop], source[row, start:stop])
            else:
                rows = max(1, min(len(output), capacity // output.shape[1]))
                for start in range(0, len(output), rows):
                    stop = start + rows
                    transfer.copy(output[start:stop], source[start:stop])
        return output


def _load_device_data(manifest: _Manifest) -> MarketData:
    rows, cols = manifest.returns.shape
    with _UploadBuffers() as buffers:
        mask = None if manifest.mask is None else _upload(manifest.mask, torch.bool, buffers)
        inputs = {}
        for name, panel in manifest.inputs.items():
            dtype = np.dtype(panel.dtype)
            upload_dtype = _INTEGER_INPUT_DTYPES.get((dtype.kind, dtype.itemsize), torch.float32)
            inputs[name] = _upload(panel, upload_dtype, buffers)
        return MarketData(
            dates=np.arange(rows) if manifest.dates is None else _open_panel(manifest.dates),
            codes=np.arange(cols) if manifest.codes is None else _open_panel(manifest.codes),
            inputs=inputs,
            fwd_ret=_upload(manifest.returns, torch.float32, buffers),
            tradable_mask=mask,
            annual_periods=manifest.annual_periods,
        )


def _compact_pickle(ray, builders, options) -> bytes:
    """Serialize only code and small scalar configuration to Ray."""
    class MetadataPickler(ray.cloudpickle.CloudPickler):
        def persistent_id(self, value):
            if isinstance(value, torch.Tensor):
                raise TypeError("Build expressions using actor data. Builders and options cannot capture tensors")
            if isinstance(value, np.ndarray) and value.nbytes > 64 * 1024:
                raise TypeError("Put data panels in data_source rather than capturing them in a builder")
            return None

    buffer = io.BytesIO()
    MetadataPickler(buffer).dump((builders, options))
    if buffer.tell() > 1024**2:
        raise ValueError("Cluster builders and options exceed the 1 MiB metadata limit")
    return buffer.getvalue()


def _summary(result, metrics, windows):
    columns = []
    for metric in metrics:
        if metric in ("ic", "rank_ic"):
            stats = result.ic_slices if metric == "ic" else result.rank_ic_slices
            column = [stats[key].ic_mean for key in windows]
        else:
            column = [result.portfolio.summary[key].sharpe for key in windows]
        columns.append(torch.stack(column, dim=-1))
    return torch.stack(columns, dim=-1).detach().cpu().numpy()


class A100GridActor:
    """A Ray worker that owns its input data and one visible CUDA device."""

    def __init__(self, manifest, payload, options, maxima, total, requested, margin, *, factor_mode):
        import ray

        gpu_ids = ray.get_gpu_ids()
        if len(gpu_ids) != 1:
            raise RuntimeError(f"A cluster worker needs one Ray CUDA device, got {gpu_ids}")
        pid = str(gpu_ids[0])
        self.phys_id = int(pid) if pid.isdecimal() else pid
        self.host = socket.gethostname()
        torch.cuda.set_device(0)
        properties = torch.cuda.get_device_properties(0)
        arch = properties.major, properties.minor
        self.peak_limit = 34000 if arch == (8, 0) and properties.total_memory < 48 * 1024**3 else None
        self.margin = margin
        self.cache = Path("/tmp/sdv_triton_cache") / f"{self.host}_sm{arch[0]}{arch[1]}_phys{pid}"
        self.cache.mkdir(parents=True, exist_ok=True)
        os.environ["TRITON_CACHE_DIR"] = str(self.cache)
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        self.data = _load_device_data(manifest)
        self.load_sec = time.perf_counter() - started
        self.builders, self.gs_kwargs = ray.cloudpickle.loads(payload)
        self.metrics, self.windows, self.warmup = options
        self.mask = self.data.tradable_mask if any(key in _PORTFOLIO_METRICS for key in self.metrics) else None
        self.factor_mode = factor_mode
        self.batch_size = 1
        self.batches_done = 0
        self.combos_done = 0
        self.compute_sec = 0.0
        self.prefix_cache = None
        self.param_order = tuple(maxima)
        self.group_prefixes = False
        if not factor_mode:
            self.expr = self.builders(self.data)
            plan, config, _ = _grid_plan(self.expr, self.gs_kwargs.get("config"), prepare=False)
            periods = {
                slot.name: _read_periods([maxima[slot.name]], slot.name)
                for slot in plan.param_slots if slot.is_period and slot.name in maxima
            }
            missing = {slot.name for slot in plan.param_slots}.difference(maxima)
            if missing:
                raise KeyError(f"Missing parameters: {', '.join(sorted(missing))}")
            if self.warmup is None:
                self.warmup = infer_lookback(self.expr, periods)
            self.batch_size = self._batch_budget(self.expr, min(total, requested or total))
            if config.reuse_param_subgraphs:
                from .runtime import _GridPrefixCache

                self.prefix_cache = _GridPrefixCache()
                self.param_order, self.group_prefixes = _param_axis_order(plan, self.param_order)

    def _batch_budget(self, expr, count):
        from .runtime import resolve_cluster_micro_batch

        return resolve_cluster_micro_batch(
            expr, self.data.fwd_ret, count,
            metrics=self.metrics, config=self.gs_kwargs.get("config"),
            fuse_online_ic=self.gs_kwargs.get("fuse_online_ic"), tradable_mask=self.mask,
            portfolio_config=self.gs_kwargs.get("portfolio_config"),
            vram_safety_margin_mb=self.margin, peak_vram_mb=self.peak_limit,
        )

    def ready(self):
        return self.batch_size, self.param_order, self.group_prefixes, self.prefix_cache is not None

    def run_chunk(self, offset, params, next_params=None):
        start = time.perf_counter()
        if self.factor_mode:
            expr = self.builders[params](self.data)
            self._batch_budget(expr, 1)
            params = {"__sdv_factor__": (0,)}
        else:
            expr = self.expr
            # Ray exposes deserialized NumPy objects as read-only views.
            params = {name: np.require(axis, requirements="W") for name, axis in params.items()}
            if next_params is not None:
                next_params = {name: np.require(axis, requirements="W") for name, axis in next_params.items()}
        size = len(next(iter(params.values())))
        options = dict(self.gs_kwargs)
        options.setdefault("param_chunk_size", min(size, self.batch_size))
        search = grid_search
        if self.prefix_cache is not None:
            from .runtime import _grid_search

            search = _grid_search
            options.update(prefix_cache=self.prefix_cache, next_params=next_params,
                           vram_safety_margin_mb=self.margin, peak_vram_mb=self.peak_limit)
        try:
            result = search(expr, params, self.data.fwd_ret, aligned_params=True, metrics=self.metrics,
                            slices=self.windows, warmup_bars=self.warmup, tradable_mask=self.mask, **options)
        finally:
            if self.prefix_cache is not None and next_params is None:
                self.prefix_cache.clear()
        if self.windows:
            summary = _summary(result, self.metrics, self.windows)
        else:
            summary = np.empty((size, 0, len(self.metrics)), dtype=np.float32)
            torch.cuda.synchronize()
        self.compute_sec += time.perf_counter() - start
        self.batches_done += 1
        self.combos_done += size
        return offset, summary

    def get_stats(self):
        return {
            "phys_gpu_id": self.phys_id,
            "hostname": self.host,
            "triton_cache_dir": str(self.cache),
            "batches_done": self.batches_done,
            "combos_done": self.combos_done,
            "load_sec": round(self.load_sec, 4),
            "compute_sec": round(self.compute_sec, 4),
            "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1024**2, 2),
            "micro_batch_size": self.batch_size,
            "prefix_cache_hits": self.prefix_cache.hits if self.prefix_cache is not None else 0,
        }


def _run_cluster(builders, axes, names, metadata_values, data_source, *, load_kwargs, metrics, warmup_bars, slices,
                 micro_batch_size, num_gpus, vram_safety_margin_mb, out_memmap_path, gs_kwargs, factor_mode):
    try:
        import ray
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
    except ImportError as exc:
        raise ImportError("Cluster execution requires Ray. Install sandevistan[cluster].") from exc

    started = time.perf_counter()
    num_gpus = _positive_int(num_gpus, "num_gpus")
    margin = _positive_int(vram_safety_margin_mb, "vram_safety_margin_mb", minimum=0)
    requested = None if micro_batch_size is None else _positive_int(micro_batch_size, "micro_batch_size")
    metrics = tuple(metrics)
    if not metrics or any(metric not in ("ic", "rank_ic", *_PORTFOLIO_METRICS) for metric in metrics):
        raise ValueError("Expected 'ic', 'rank_ic' or a portfolio metric")
    if slices is not None and not isinstance(slices, Mapping):
        slices = {str(i): window for i, window in enumerate(slices)}
    override_mask = gs_kwargs.pop("tradable_mask", None)
    if "aligned_params" in gs_kwargs:
        raise TypeError("Cluster parameter chunks always use aligned_params internally")
    payload = _compact_pickle(ray, builders, gs_kwargs)
    shape = tuple(len(axis) for axis in metadata_values)
    total = math.prod(shape)
    if total > np.iinfo(np.int64).max:
        raise OverflowError("The parameter grid exceeds the int64 indexing limit")
    maxima = {} if factor_mode else {name: axis.max().item() for name, axis in zip(names, axes, strict=True)}
    owns_ray = not ray.is_initialized()
    workers = []
    output_staging = None
    with TemporaryDirectory(prefix="sdv-cluster-") as folder:
        manifest = _source_manifest(data_source, load_kwargs, Path(folder), override_mask)
        windows = _validate_slices(slices, manifest.returns.shape[0])
        try:
            if owns_ray:
                ray.init(include_dashboard=False)
            node_id = ray.get_runtime_context().get_node_id()
            node = next(node for node in ray.nodes() if node["NodeID"] == node_id and node["Alive"])
            if node["Resources"].get("GPU", 0) < num_gpus:
                raise ValueError(f"Requested {num_gpus} GPU(s), but the local Ray node has {node['Resources'].get('GPU', 0):g}")
            actor = ray.remote(num_gpus=1, max_restarts=1)(A100GridActor)
            placement = NodeAffinitySchedulingStrategy(node_id, soft=False)
            for _ in range(num_gpus):
                workers.append(actor.options(scheduling_strategy=placement).remote(
                    manifest, payload, (metrics, windows, warmup_bars), maxima, total, requested, margin,
                    factor_mode=factor_mode,
                ))
            ready = ray.get([worker.ready.remote() for worker in workers])
            chunk_size = min(info[0] for info in ready)
            internal_order, group_prefixes, reuse = ready[0][1:]
            if any(info[1:] != ready[0][1:] for info in ready[1:]):
                raise RuntimeError("Cluster workers compiled inconsistent parameter dependencies")
            if factor_mode:
                group_size = chunk_size
            else:
                axes_by_name = dict(zip(names, axes, strict=True))
                internal_axes = tuple(axes_by_name[name] for name in internal_order)
                if group_prefixes:
                    chunk_size = min(chunk_size, (total + num_gpus - 1) // num_gpus)
                fast_axis = len(internal_axes[-1]) if group_prefixes else 1
                chunk_size, group_size = _chunk_geometry(chunk_size, fast_axis, total, num_gpus)
                chunker = LazyParamChunker(internal_order, internal_axes, chunk_size)
            summary_shape = (*shape, len(windows), len(metrics))
            if out_memmap_path is None:
                summary = np.empty(summary_shape, dtype=np.float64)
            else:
                result_path = Path(out_memmap_path).expanduser().resolve()
                input_paths = {Path(panel.path) for panel in (*manifest.inputs.values(), manifest.returns,
                                                                manifest.mask, manifest.dates, manifest.codes)
                               if panel is not None}
                if result_path in input_paths:
                    raise ValueError("out_memmap_path must be different from input panel paths")
                with NamedTemporaryFile(prefix=".sdv-cluster-", suffix=".npy", dir=result_path.parent,
                                        delete=False) as staging:
                    output_staging = Path(staging.name)
                summary = np.lib.format.open_memmap(output_staging, mode="w+", dtype=np.float64, shape=summary_shape)
            flat = summary.reshape(total, len(windows), len(metrics))
            pending = {}
            groups = iter(range(0, total, group_size))
            worker_ranges = dict.fromkeys(workers, (0, 0))

            def reserve(worker):
                offset, end = worker_ranges[worker]
                if offset == end:
                    offset = next(groups, None)
                    if offset is None:
                        return None
                    end = min(offset + group_size, total)
                stop = min(end, offset + chunk_size)
                worker_ranges[worker] = stop, end
                return offset, stop - offset

            following = {worker: reserve(worker) for worker in workers}

            def submit(worker):
                item = following[worker]
                if item is None:
                    return
                offset, length = item
                following[worker] = next_item = reserve(worker)
                params = metadata_values[0][offset] if factor_mode else chunker.block(offset, length)
                next_params = chunker.block(*next_item) if reuse and next_item is not None else None
                pending[worker.run_chunk.remote(offset, params, next_params)] = worker, offset, length

            for _ in range(2):
                for worker in workers:
                    submit(worker)
            while pending:
                completed, _ = ray.wait(list(pending), num_returns=1)
                task = completed[0]
                worker, offset, length = pending.pop(task)
                returned_offset, block = ray.get(task)
                if returned_offset != offset or block.shape != (length, len(windows), len(metrics)):
                    raise RuntimeError("A cluster worker returned a mismatched summary block")
                output = (slice(offset, offset + length) if factor_mode or internal_order == names else
                          chunker.output_indices(names, offset, length))
                flat[output] = block
                submit(worker)
            stats = ray.get([worker.get_stats.remote() for worker in workers])
            if output_staging is not None:
                summary.flush()
                del flat, summary
                output_staging.replace(result_path)
                summary = np.load(result_path, mmap_mode="r+", allow_pickle=False)
        finally:
            if output_staging is not None:
                output_staging.unlink(missing_ok=True)
            for worker in workers:
                ray.kill(worker)
            if owns_ray and ray.is_initialized():
                ray.shutdown()
    elapsed = time.perf_counter() - started
    return ClusterGridResult(summary, names, metadata_values, elapsed, total, total / elapsed,
                             stats, tuple(windows), metrics)


def cluster_grid_search(
    expr: Any,
    params: Mapping[Any, Sequence[Any]],
    data_source: str | Mapping[str, Any],
    *,
    load_kwargs: Mapping[str, Any] | None = None,
    metrics: Sequence[str] = ("ic",),
    warmup_bars: int | None = None,
    slices: Sequence[tuple[int, int]] | Mapping[str, tuple[int, int]] | None = None,
    micro_batch_size: int | None = None,
    num_gpus: int = 2,
    vram_safety_margin_mb: int = 4096,
    out_memmap_path: str | None = None,
    **gs_kwargs: Any,
) -> ClusterGridResult:
    """Evaluate the Cartesian grid using a callable that builds an Expr from worker data.

    Give the callable worker data such as `data.close` or `data["close"]`.
    `data_source` accepts CSV/Parquet sources (with `load_kwargs`), or
    an `inputs` mapping plus `fwd_ret` and optional `tradable_mask`, `dates`,
    `codes`, and `annual_periods`. Panels may be CPU arrays or .npy paths.
    Signed int32 and int64 inputs retain their dtype for uses such as group labels.

    The summary uses input axis order, then slice order, then metric order.
    IC columns hold mean IC and portfolio columns hold Sharpe. The output
    .npy file, when requested, can be reopened with `np.load(..., mmap_mode="r")`.
    """
    if not callable(expr):
        raise TypeError("expr must be a callable that builds an Expr from worker data")
    if not isinstance(params, Mapping) or not params:
        raise ValueError("params must be a nonempty mapping of parameter names to axes")
    names, axes = [], []
    for key, value in params.items():
        name = key.attrs["name"] if isinstance(key, Param) else key
        if not isinstance(name, str) or not name or name in names:
            raise ValueError("Parameter names must be unique nonempty strings or Param objects")
        if isinstance(value, torch.Tensor) and value.device.type != "cpu":
            raise ValueError(f"Parameter axis {name!r} must be CPU-resident")
        axis = np.asarray(value)
        if (axis.ndim != 1 or not axis.size or axis.dtype.kind not in "iuf"
                or isinstance(value, Sequence) and any(isinstance(v, (bool, np.bool_)) for v in value)):
            raise ValueError(f"Parameter axis {name!r} must be a nonempty vector of real numbers")
        names.append(name)
        axes.append(axis)
    return _run_cluster(expr, tuple(axes), tuple(names), tuple(tuple(axis.tolist()) for axis in axes),
                        data_source, load_kwargs=load_kwargs, metrics=metrics, warmup_bars=warmup_bars,
                        slices=slices, micro_batch_size=micro_batch_size, num_gpus=num_gpus,
                        vram_safety_margin_mb=vram_safety_margin_mb, out_memmap_path=out_memmap_path,
                        gs_kwargs=gs_kwargs, factor_mode=False)


def cluster_eval_factors(
    factors: Mapping[str, Any],
    data_source: str | Mapping[str, Any],
    *,
    load_kwargs: Mapping[str, Any] | None = None,
    metrics: Sequence[str] = ("ic",),
    warmup_bars: int | None = None,
    slices: Sequence[tuple[int, int]] | Mapping[str, tuple[int, int]] | None = None,
    num_gpus: int = 2,
    vram_safety_margin_mb: int = 4096,
    out_memmap_path: str | None = None,
    **gs_kwargs: Any,
) -> ClusterGridResult:
    """Evaluate named factor builders using the same data sources as `cluster_grid_search`."""
    if not isinstance(factors, Mapping) or not factors or any(
        not isinstance(name, str) or not name or not callable(builder) for name, builder in factors.items()
    ):
        raise ValueError("factors must map nonempty names to callables that build an Expr from worker data")
    return _run_cluster(dict(factors), (), ("factor",), (tuple(factors),), data_source,
                        load_kwargs=load_kwargs, metrics=metrics, warmup_bars=warmup_bars, slices=slices,
                        micro_batch_size=None, num_gpus=num_gpus, vram_safety_margin_mb=vram_safety_margin_mb,
                        out_memmap_path=out_memmap_path, gs_kwargs=gs_kwargs, factor_mode=True)
