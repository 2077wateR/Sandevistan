"""Parameter sweeps across local devices, explicit SSH hosts or Ray actors."""

from __future__ import annotations

import io
import math
import os
import re
import socket
import sys
import time
from collections import deque
from contextlib import ExitStack, contextmanager, nullcontext
from errno import EBADF, ENOLCK, ENOSYS, ENOTSUP
from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path
from shutil import copyfile
from tempfile import NamedTemporaryFile, TemporaryDirectory, gettempdir
from threading import Lock
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import torch

from ._cluster_schedule import earliest_worker, factor_groups, guided_size, updated_rate
from ._device_model import MIB, device_profile
from ._grid_report import FIELD_LABELS, FULL_FIELDS, GridReport, field_tensor, primary_fields
from ._labels import ReturnLabel, label_of
from ._remote_cuda import RemoteGPU
from ._slices import _resolve_slices
from .backtest import PortfolioConfig
from .easy import MarketData, _infer_annual_periods
from .io import _PANEL_FIELDS, load_aligned_panels
from .ir import Param
from .lookback import _read_periods, infer_lookback
from .runtime import _PORTFOLIO_METRICS, _grid_plan


@dataclass(slots=True)
class ClusterGridResult(GridReport):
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
    dispatch_elapsed_sec: float = 0.0
    field_names: tuple[str, ...] = ()
    field_summary: np.ndarray | None = None

    def field(self, name: str, slice_name: str | None = None) -> np.ndarray:
        """Return a field view over all slices or one selected slice."""
        names = self._report_field_names()
        if name not in names:
            raise KeyError(f"Field {name!r} is unavailable. Enable it through metrics and summary_fields.")
        data = self.field_summary if self.field_summary is not None else self.summary
        column = data[..., names.index(name)]
        if slice_name is None:
            return column
        slices, _ = self._report_slices()
        if slice_name not in slices:
            raise KeyError(f"Unknown slice {slice_name!r}. Available: {slices}")
        return column[..., slices.index(slice_name)]

    def __getattr__(self, name):
        if name in FIELD_LABELS:
            return self.field(name)
        raise AttributeError(name)

    def _report_field_names(self):
        return self.field_names if self.field_summary is not None else primary_fields(self.metric_names)

    def _report_slices(self):
        slices = self.slice_names or tuple("all" if self.summary.shape[-2] == 1 else str(i)
                                          for i in range(self.summary.shape[-2]))
        return slices, slices

    def _report_params(self):
        shape = self.summary.shape[:-2]
        return self.param_names, self.param_values, shape, True

    def _report_field(self, field, name):
        return self.field(field, name)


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
    label: ReturnLabel


def _positive_int(value, name, *, minimum=1):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _open_panel(panel: _Panel) -> np.ndarray:
    array = np.load(panel.path, mmap_mode="r", allow_pickle=False)
    if not isinstance(array, np.memmap) or array.shape != panel.shape or array.dtype.str != panel.dtype:
        raise ValueError(f"Panel changed after its manifest was prepared: {panel.path}")
    if os.name == "nt" and array.ndim == 1:
        # The small calendar and instrument axes may outlive the scratch
        # directory in a worker or exception traceback. Don't pin its files.
        return np.array(array)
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
    label = label_of(source["fwd_ret"])
    label = ReturnLabel(source.get("fwd_horizon", label.horizon), source.get("price_mode", label.price_mode))
    return _Manifest(panels, returns, mask, dates, codes, _positive_int(annual, "annual_periods"), label)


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
        annual = options.pop("annual_periods", None)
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
            "fwd_horizon": options.get("fwd_horizon", 1),
            "price_mode": options.get("price_mode", "close_to_close"),
            "tradable_mask": reference(panels.tradable_mask),
            "dates": reference(panels.dates),
            "codes": reference(panels.codes),
            "annual_periods": annual if annual is not None else _infer_annual_periods(
                panels.dates, options.get("freq"), options.get("session", "calendar"),
            ),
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
        # Ray masks each actor to cuda:0. An SSH controller may be using a
        # different current device on a workstation with several GPUs.
        self.stream = torch.cuda.Stream(device=torch.cuda.current_device())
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
    with ExitStack() as cleanup:
        if os.name == "nt":
            # Only CPU copies read this mapping. The CUDA stream reads pinned
            # staging buffers, so it is safe to release even on an upload error.
            cleanup.callback(source._mmap.close)
        transfer = cleanup.enter_context(_UploadBuffers() if buffers is None else nullcontext(buffers))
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
            fwd_horizon=manifest.label.horizon, price_mode=manifest.label.price_mode,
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


def _select_summary_fields(metrics, requested):
    legacy = primary_fields(metrics)
    enabled = tuple(dict.fromkeys(name for metric in metrics
                                  for name in FULL_FIELDS[metric if metric in ("ic", "rank_ic") else "portfolio"]))
    if isinstance(requested, str):
        if requested == "compact":
            return legacy
        if requested == "full":
            return tuple(name for name in FIELD_LABELS if name in enabled)
    elif isinstance(requested, Sequence) and requested and all(isinstance(name, str) for name in requested):
        for name in requested:
            if name not in enabled:
                raise ValueError(f"Field {name!r} is unavailable for metrics={metrics!r}. Available fields: {enabled}")
        return tuple(dict.fromkeys(requested))
    raise ValueError("summary_fields must be 'full', 'compact' or a nonempty sequence of field names")


def _extract_field_block(result, fields, windows):
    def columns(window):
        for name in fields:
            value = field_tensor(result, name, window)
            # This also promotes the other columns so counts survive the stack.
            yield value.double() if name in ("valid_days", "rank_valid_days") else value

    return torch.stack(
        [torch.stack(tuple(columns(window)), dim=-1) for window in windows], dim=1,
    ).detach().cpu().numpy()


def _summary(result, metrics, windows):
    return _extract_field_block(result, primary_fields(metrics), windows)


class GPUGridActor:
    """A Ray worker that owns its input data and one CUDA device."""

    def __init__(self, manifest, payload, options, maxima, total, requested, margin, *, factor_mode,
                 memory_fraction=1.0):
        import ray

        gpu_ids = ray.get_gpu_ids()
        if len(gpu_ids) != 1:
            raise RuntimeError(f"A cluster worker needs one Ray CUDA device, got {gpu_ids}")
        pid = str(gpu_ids[0])
        self.phys_id = int(pid) if pid.isdecimal() else pid
        self.host = socket.gethostname()
        torch.cuda.set_device(0)
        self.device = device_profile(0)
        if self.device.arch < (8, 0):
            raise RuntimeError(f"Sandevistan requires NVIDIA sm_80 or newer; found {self.device.name}")
        self.peak_limit = self.device.peak_bytes(margin) // MIB
        self.margin = margin
        self.memory_fraction = memory_fraction
        if memory_fraction < 1:
            torch.cuda.set_per_process_memory_fraction(memory_fraction, 0)
        major, minor = self.device.arch
        temp = Path(gettempdir()) if os.name == "nt" else Path("/tmp")
        self.cache = temp / "sdv_triton_cache" / f"{self.host}_sm{major}{minor}_phys{pid}"
        self.cache.mkdir(parents=True, exist_ok=True)
        os.environ["TRITON_CACHE_DIR"] = str(self.cache)
        if os.name == "nt":
            from triton import knobs

            knobs.cache.dir = str(self.cache)

        started = time.perf_counter()
        self.metrics, self.windows, self.warmup, self.fields = options
        self.builders, self.gs_kwargs = ray.cloudpickle.loads(payload)
        if any(key in _PORTFOLIO_METRICS for key in self.metrics) and self.gs_kwargs.get("portfolio_config") is None:
            self.gs_kwargs["portfolio_config"] = PortfolioConfig(annual_periods=manifest.annual_periods)
        self.kernel_spills = {}
        self.kernels_observed = 0
        record_kernel_spills = self.gs_kwargs.pop("record_kernel_spills", False)
        self.factor_mode = factor_mode
        self.data = _load_device_data(manifest)
        self.mask = self.data.tradable_mask if any(key in _PORTFOLIO_METRICS for key in self.metrics) else None
        self.load_sec = time.perf_counter() - started
        self.batch_size = 1
        self.batches_done = 0
        self.combos_done = 0
        self.compute_sec = 0.0
        self.batch_min = 0
        self.batch_max = 0
        self.oom_retries = 0
        self.stage_totals = [0, 0]
        self.factor_cache_peak_mb = 0.0
        self.time_chunked_factors = self.column_chunked_factors = 0
        self.factor_names = tuple(self.builders) if factor_mode else ()
        self._rank_order_ready = False
        self._rank_order = None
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
            if config.reuse_param_subgraphs:
                from .runtime import _GridPrefixCache

                self.prefix_cache = _GridPrefixCache()
                self.param_order, self.group_prefixes = _param_axis_order(plan, self.param_order)
            cap = self.gs_kwargs.pop("param_chunk_size", "auto")
            if cap != "auto":
                requested = min(requested or total, _positive_int(cap, "param_chunk_size"))

        torch.cuda.synchronize()
        if record_kernel_spills:
            self._observe_launches()
        torch.cuda.reset_peak_memory_stats()
        if not factor_mode:
            self.batch_size = self._batch_budget(self.expr, min(total, requested or total))
        self.initial_batch_size = self.batch_size

    def _observe_launches(self):
        from triton.runtime.jit import JITFunction

        original = JITFunction.run
        seen = set()

        def observe(kernel, *args, **kwargs):
            binary = original(kernel, *args, **kwargs)
            if binary is not None and not kwargs.get("warmup", False) and binary.hash not in seen:
                seen.add(binary.hash)
                self.kernels_observed += 1
                if binary.n_spills:
                    self.kernel_spills[binary.name] = max(binary.n_spills, self.kernel_spills.get(binary.name, 0))
            return binary

        JITFunction.run = observe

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
        return self.batch_size, self.param_order, self.group_prefixes, self.prefix_cache is not None, {
            "throughput_weight": self.device.throughput_weight,
            "gpu_name": self.device.name,
            "arch": self.device.arch,
            "total_vram_mb": self.device.total_memory / MIB,
            "peak_limit_mb": self.peak_limit,
        }

    def _ensure_rank_order(self):
        if self._rank_order_ready:
            return self._rank_order
        self._rank_order_ready = True
        if "rank_ic" not in self.metrics:
            return None
        from .runtime import _prepare_factor_rank_order

        portfolio = self.gs_kwargs.get("portfolio_config")
        self._rank_order = _prepare_factor_rank_order(
            self.data.fwd_ret.contiguous(), margin=self.margin, required=portfolio is not None,
        )
        return self._rank_order

    def describe_factors(self):
        from ._factor_cse import stage_output_costs, stage_output_keys
        from .runtime import _device_room, _grid_memory, _grid_reuse_workspace

        stages = []
        heavy = []
        rank_ic = "rank_ic" in self.metrics
        portfolio = self.gs_kwargs.get("portfolio_config")
        shape = tuple(self.data.fwd_ret.shape)
        device = self.data.fwd_ret.device
        available = _device_room(device, _grid_memory(device), self.margin)
        if rank_ic and not self._rank_order_ready:
            # Account for the persistent return-order buffers when estimating
            # whether a factor will trigger chunked fallback on this device.
            self._ensure_rank_order()
            available = _device_room(device, _grid_memory(device), self.margin)
        # Reuse identity tokens only for data tensors kept alive throughout
        # all calls. Builders may create temporary tensors and views.
        for builder in self.builders.values():
            expr = builder(self.data)
            plan, config, _ = _grid_plan(expr, self.gs_kwargs.get("config"), prepare=False)
            if plan.param_slots:
                raise ValueError("cluster_eval_factors requires non-parameterized factors")
            stages.append({key: cost for keys, costs in zip(stage_output_keys(plan, config),
                                                             stage_output_costs(plan), strict=True)
                           for key, cost in zip(keys, costs, strict=True)})
            ws = _grid_reuse_workspace(
                plan, shape, 1, rank_ic=rank_ic, portfolio_config=portfolio, masked=self.mask is not None,
            )
            heavy.append(portfolio is None and ws > available)
        return stages, heavy

    def run_factors(self, indices):
        from .runtime import eval_factors

        started = time.perf_counter()
        names = tuple(self.factor_names[index] for index in indices)
        options = dict(self.gs_kwargs, vram_safety_margin_mb=self.margin)
        subset = {name: self.builders[name] for name in names}
        rank_order = self._ensure_rank_order()
        result = eval_factors(subset, self.data.fwd_ret, data=self.data, metrics=self.metrics, slices=self.windows,
                              warmup_bars=self.warmup, tradable_mask=self.mask, _rank_order=rank_order, **options)
        if self.fields == primary_fields(self.metrics):
            block = result.summary.cpu().numpy()
        elif self.windows:
            block = _extract_field_block(result, self.fields, self.windows)
        else:
            torch.cuda.synchronize()
            block = np.empty((len(names), 0, len(self.fields)), dtype=np.float64)
        self.stage_totals[0] += result.cache_stats["stages_total"]
        self.stage_totals[1] += result.cache_stats["stages_skipped"]
        self.factor_cache_peak_mb = max(self.factor_cache_peak_mb, result.cache_stats["peak_cache_mb"])
        self.oom_retries += result.cache_stats["memory_retries"]
        self.time_chunked_factors += result.cache_stats["time_chunked_factors"]
        self.column_chunked_factors += result.cache_stats["column_chunked_factors"]
        elapsed = self._record_batch(len(indices), started)
        return tuple(indices), block, elapsed

    def _record_batch(self, size, start):
        elapsed = time.perf_counter() - start
        self.compute_sec += elapsed
        self.batches_done += 1
        self.combos_done += size
        self.batch_min = min(self.batch_min or size, size)
        self.batch_max = max(self.batch_max, size)
        return elapsed

    def _run_grid_batch(self, params, following):
        from .runtime import _grid_search

        size = len(next(iter(params.values())))
        options = dict(self.gs_kwargs, param_chunk_size=size, prefix_cache=self.prefix_cache,
                       next_params=following, vram_safety_margin_mb=self.margin, peak_vram_mb=self.peak_limit,
                       capture_param_metadata=False)
        result = _grid_search(self.expr, params, self.data.fwd_ret, aligned_params=True, metrics=self.metrics,
                              slices=self.windows, warmup_bars=self.warmup, tradable_mask=self.mask, **options)
        if self.windows:
            return _extract_field_block(result, self.fields, self.windows)
        torch.cuda.synchronize()
        return np.empty((size, 0, len(self.fields)), dtype=np.float64)

    def run_chunk(self, offset, params, next_params=None):
        started = time.perf_counter()
        # Ray deserializes NumPy arrays as read-only views.
        params = {name: np.require(axis, requirements="W") for name, axis in params.items()}
        if next_params is not None:
            next_params = {name: np.require(axis, requirements="W") for name, axis in next_params.items()}
        size = len(next(iter(params.values())))
        chunks, start = [], 0
        while start < size:
            stop = min(start + self.batch_size, size)
            following = ({name: values[stop:stop + self.batch_size] for name, values in params.items()}
                         if stop < size else next_params)
            pre = time.perf_counter()
            try:
                block = self._run_grid_batch({name: values[start:stop] for name, values in params.items()}, following)
            except torch.OutOfMemoryError:
                if self.prefix_cache is not None:
                    self.prefix_cache.clear()
                if stop - start == 1:
                    raise
                self.batch_size = max(1, (stop - start) // 2)
                self.oom_retries += 1
            else:
                chunks.append(block)
                self._record_batch(stop - start, pre)
                start = stop
                continue
            # The failed launch traceback has been released before retrying.
            torch.cuda.empty_cache()
        if self.prefix_cache is not None and next_params is None:
            self.prefix_cache.clear()
        return offset, np.concatenate(chunks, axis=0) if len(chunks) > 1 else chunks[0], (
            time.perf_counter() - started), self.batch_size

    def get_stats(self):
        return {
            **self.ready()[4],
            "phys_gpu_id": self.phys_id,
            "hostname": self.host,
            "triton_cache_dir": str(self.cache),
            "batches_done": self.batches_done,
            "combos_done": self.combos_done,
            "load_sec": round(self.load_sec, 4),
            "compute_sec": round(self.compute_sec, 4),
            "peak_vram_mb": round(torch.cuda.max_memory_allocated() / MIB, 2),
            "micro_batch_size": self.batch_size,
            "initial_micro_batch_size": self.initial_batch_size,
            "batch_min": self.batch_min,
            "batch_max": self.batch_max,
            "memory_fraction": self.memory_fraction,
            "alloc_conf": _allocator_conf(),
            "oom_retries": self.oom_retries,
            "prefix_cache_hits": self.prefix_cache.hits if self.prefix_cache is not None else 0,
            "measured_combos_per_sec": self.combos_done / self.compute_sec if self.compute_sec else 0.0,
            "stages_total": self.stage_totals[0],
            "stages_skipped": self.stage_totals[1],
            "stage_skip_ratio": self.stage_totals[1] / self.stage_totals[0] if self.stage_totals[0] else 0.0,
            "factor_cache_peak_mb": self.factor_cache_peak_mb,
            "time_chunked_factors": self.time_chunked_factors,
            "column_chunked_factors": self.column_chunked_factors,
            "kernel_spills": self.kernel_spills,
            "kernels_observed": self.kernels_observed,
        }


A100GridActor = GPUGridActor


@dataclass(slots=True)
class _ClusterOutput:
    summary: np.ndarray
    fields: np.ndarray
    legacy_indices: tuple[int, ...]
    field_indices: tuple[int, ...]
    block_shape: tuple[int, int]

    def write(self, rows, block):
        if self.summary is self.fields:
            self.summary[rows] = block
        else:
            self.summary[rows] = block[..., self.legacy_indices]
            self.fields[rows] = block[..., self.field_indices]


def _allocate_summary(path, shape, cleanup):
    if path is None:
        return np.empty(shape, dtype=np.float64), None
    with NamedTemporaryFile(prefix=".sdv-cluster-", suffix=".npy", dir=path.parent, delete=False) as staging:
        temporary = Path(staging.name)
    cleanup.callback(temporary.unlink, missing_ok=True)
    array = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float64, shape=shape)
    if os.name == "nt":
        # Close before unlink even if a failed dispatch retains the output
        # views in a traceback. mmap.close() is idempotent.
        cleanup.callback(array._mmap.close)
    return array, temporary


_OUTPUT_LOCK = Lock()


@contextmanager
def _output_directory_lock(directory):
    # Directory locks serialize publication without leaving a lock file behind.
    if os.name == "nt":
        from filelock import FileLock

        with FileLock(str(directory / ".sdv-publish.lock"), timeout=60):
            yield
        return
    if os.name == "posix":
        from fcntl import LOCK_EX, flock

        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            try:
                flock(fd, LOCK_EX)
            except OSError as exc:
                if exc.errno not in (EBADF, ENOLCK, ENOSYS, ENOTSUP):
                    raise
            else:
                yield
                return
        finally:
            os.close(fd)
    with _OUTPUT_LOCK:
        yield


def _check_compact_output(primary):
    companion = primary.with_name(primary.stem + ".fields.npy")
    if companion.exists() or companion.is_symlink():
        raise FileExistsError(
            f"Compact output would leave stale fields at {companion}. Choose a new out_memmap_path."
        )


def _publish_summaries(staged_primary, primary, staged_fields, fields):
    with _output_directory_lock(primary.parent), ExitStack() as cleanup:
        if staged_fields is None:
            # A full writer could have published since the preflight.
            _check_compact_output(primary)
            staged_primary.replace(primary)
            summary = np.load(primary, mmap_mode="r+", allow_pickle=False)
            return summary, summary

        previous = None
        if fields.exists() or fields.is_symlink():
            folder = cleanup.enter_context(TemporaryDirectory(prefix=".sdv-cluster-", dir=primary.parent))
            previous = Path(folder) / "fields.npy"
            try:
                os.link(fields, previous, follow_symlinks=False)
            except (OSError, NotImplementedError):
                copyfile(fields, previous, follow_symlinks=False)
        staged_fields.replace(fields)
        try:
            staged_primary.replace(primary)
        except OSError:
            if previous is None:
                fields.unlink()
            else:
                previous.replace(fields)
            raise
        return (np.load(primary, mmap_mode="r+", allow_pickle=False),
                np.load(fields, mmap_mode="r+", allow_pickle=False))


def _run_grid_workers(ray, workers, ready, total, axes, names, sink, scheduling):
    capacities = [item[0] for item in ready]
    internal_order, group_prefixes, reuse = ready[0][1:4]
    if any(item[1:4] != ready[0][1:4] for item in ready[1:]):
        raise RuntimeError("Cluster workers compiled inconsistent parameter dependencies")
    axes_by_name = dict(zip(names, axes, strict=True))
    internal_axes = tuple(axes_by_name[name] for name in internal_order)
    fast_axis = len(internal_axes[-1]) if group_prefixes else 1
    chunker = LazyParamChunker(internal_order, internal_axes, 1)
    fixed = (_chunk_geometry(min(capacities), fast_axis, total, len(workers))[0]
             if scheduling == "static" else None)
    rates = [item[4]["throughput_weight"] for item in ready]
    weight = min(rates)
    rates = [rate / weight for rate in rates]
    measured = [False] * len(workers)
    boundaries = [0] * len(workers)
    offsets = [0] * len(workers)
    finishes = [None] * len(workers)
    pending = {}
    cursor = 0

    def submit(index, *, probe=False):
        nonlocal cursor
        cap = capacities[index]
        if offsets[index] < boundaries[index]:
            offset = offsets[index]
            size = min(cap, boundaries[index] - offset)
            offsets[index] += size
        else:
            offset = cursor
            remaining = total - offset
            if not remaining:
                return
            local_prefix = (
                fast_axis > cap and total // fast_axis >= len(workers)
                and (scheduling == "static" or remaining > 2 * sum(capacities))
            )
            if scheduling == "static":
                size = min(remaining, cap, fixed)
            elif probe:
                size = min(remaining, cap, 8, max(1, total // len(workers)))
            else:
                size = guided_size(index, remaining, offset, capacities, rates, fast_axis=fast_axis)
            if local_prefix:
                # If a prefix exceeds the worker's cap, reserve its remaining
                # rows for that worker using bounded dispatches.
                boundary = min(total, (offset // fast_axis + 1) * fast_axis)
                size = min(size, boundary - offset)
                offsets[index], boundaries[index] = offset + size, boundary
                cursor = boundary
            else:
                cursor += size
        next_offset = offset + size
        next_end = min(boundaries[index] if next_offset < boundaries[index] else total, next_offset + cap)
        # A speculative continuation is safe: prefix entries are always
        # checked against the incoming keys before they can be reused.
        following = chunker.block(next_offset, next_end - next_offset) if reuse and next_offset < next_end else None
        task = workers[index].run_chunk.remote(offset, chunker.block(offset, size), following)
        pending[task] = index, offset, size

    for index in range(len(workers)):
        submit(index, probe=scheduling == "guided")
    while pending:
        completed, _ = ray.wait(list(pending), num_returns=1)
        task = completed[0]
        index, offset, size = pending.pop(task)
        returned, block, elapsed, capacity = ray.get(task)
        if returned != offset or block.shape != (size, *sink.block_shape):
            raise RuntimeError("A cluster worker returned a mismatched grid summary")
        output = (slice(offset, offset + size) if internal_order == names else
                  chunker.output_indices(names, offset, size))
        sink.write(output, block)
        rates[index] = updated_rate(rates[index], size, elapsed) if measured[index] else size / max(elapsed, 1e-6)
        if not measured[index]:
            for other, item in enumerate(ready):
                if other != index and not measured[other]:
                    rates[other] = rates[index] * item[4]["throughput_weight"] / ready[index][4]["throughput_weight"]
        measured[index] = True
        capacities[index] = capacity
        finishes[index] = time.perf_counter()
        submit(index)
    return finishes


def _run_factor_workers(ray, workers, ready, total, sink, reuse):
    if reuse:
        # Query the tightest-memory worker so factors that trigger chunked
        # fallback on any device are scheduled individually for load balance.
        tightest = min(range(len(workers)), key=lambda i: ready[i][4]["peak_limit_mb"])
        metadata, heavy = ray.get(workers[tightest].describe_factors.remote())
        groups = deque(factor_groups(metadata, len(workers), heavy=heavy))
    else:
        groups = deque((1, (index,)) for index in range(total))
    count = len(workers)
    weights = [item[4]["throughput_weight"] for item in ready]
    rates = [weight / min(weights) for weight in weights]
    measured = [False] * count
    queued = [0] * count
    depth = [0] * count
    finishes = [None] * count
    pending = {}

    def dispatch(*, initial=False):
        while groups:
            idle = [index for index in range(count) if not depth[index]]
            if not idle:
                break
            cost, indices = groups[0]
            # Start each device before comparing predicted finish times. Once
            # sampled, a fast worker may finish a queued job before an idle
            # slow worker. Bound each queue to one running and one waiting job.
            choices = (idle if initial or not reuse else
                       [index for index in range(count) if depth[index] < 2])
            index = earliest_worker(choices, queued, rates, cost)
            groups.popleft()
            queued[index] += cost
            depth[index] += 1
            pending[workers[index].run_factors.remote(indices)] = index, cost, indices

    dispatch(initial=True)
    while pending:
        completed, _ = ray.wait(list(pending), num_returns=1)
        # If several workers finished, consider all before assigning the next
        # factor group to the device predicted to finish it earliest.
        more, _ = ray.wait([task for task in pending if task != completed[0]],
                           num_returns=len(pending) - 1, timeout=0) if len(pending) > 1 else ([], [])
        for task in (*completed, *more):
            index, cost, indices = pending.pop(task)
            returned, block, elapsed = ray.get(task)
            if returned != indices or block.shape != (len(indices), *sink.block_shape):
                raise RuntimeError("A cluster worker returned a mismatched factor summary")
            sink.write(list(indices), block)
            rates[index] = updated_rate(rates[index], cost, elapsed) if measured[index] else cost / max(elapsed, 1e-6)
            if not measured[index]:
                for other, weight in enumerate(weights):
                    if other != index and not measured[other]:
                        rates[other] = rates[index] * weight / weights[index]
            measured[index] = True
            queued[index] -= cost
            depth[index] -= 1
            finishes[index] = time.perf_counter()
        dispatch()
    return finishes


_ALLOC_CONF_KEYS = ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF")


def _allocator_conf() -> str | None:
    return next((os.environ[key] for key in _ALLOC_CONF_KEYS if key in os.environ), None)


def _worker_runtime_env(job_env=None) -> dict | None:
    if job_env and any(key in job_env.get("env_vars", {}) for key in _ALLOC_CONF_KEYS):
        return None
    env = {key: os.environ[key] for key in _ALLOC_CONF_KEYS if key in os.environ}
    if not env and sys.platform == "linux" and torch.version.cuda is not None:
        version = re.match(r"(\d+)\.(\d+)", torch.__version__)
        modern = version is not None and tuple(map(int, version.groups())) >= (2, 10)
        env[_ALLOC_CONF_KEYS[int(modern)]] = "expandable_segments:True"
    return {"env_vars": env} if env else None


def _ray_workers(cleanup, manifest, panels, private_folder, placement, fractions, builders, kwargs,
                 options, maxima, total, requested, margin, factor_mode):
    """Acquire actors under the caller's cleanup stack, including partial startup failures."""
    try:
        import ray
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
    except ImportError as exc:
        raise ImportError("Cluster execution requires Ray. Install sandevistan[cluster].") from exc

    payload = _compact_pickle(ray, builders, kwargs)
    num_gpus = len(fractions)
    if not ray.is_initialized():
        ray.init(include_dashboard=False)
        cleanup.callback(ray.shutdown)
    context = ray.get_runtime_context()
    node_id = context.get_node_id()
    nodes = [node for node in ray.nodes() if node["Alive"]]
    local_gpus = next(node["Resources"].get("GPU", 0) for node in nodes if node["NodeID"] == node_id)
    cluster_gpus = sum(node["Resources"].get("GPU", 0) for node in nodes)
    local = placement == "local" or local_gpus >= num_gpus
    available = local_gpus if local else cluster_gpus
    if available < num_gpus:
        scope = "local Ray node" if local else "Ray cluster"
        raise ValueError(f"Requested {num_gpus} GPU(s), but the {scope} has {available:g}")
    if not local and private_folder is not None and any(
        panel is not None and Path(panel.path).is_relative_to(private_folder) for panel in panels
    ):
        raise ValueError("Cross-node panels must be shared .npy files or use a shared_dir")
    actor = ray.remote(num_gpus=1)(GPUGridActor)
    runtime_env = _worker_runtime_env(getattr(context, "runtime_env", None))
    actor_options = {}
    if runtime_env is not None:
        actor_options["runtime_env"] = runtime_env
    if local:
        actor_options["scheduling_strategy"] = NodeAffinitySchedulingStrategy(node_id, soft=False)
    if actor_options:
        actor = actor.options(**actor_options)
    workers = []
    for fraction in fractions:
        worker = actor.remote(
            manifest, payload, options, maxima, total, requested, margin,
            factor_mode=factor_mode, memory_fraction=float(fraction),
        )
        cleanup.callback(ray.kill, worker)
        workers.append(worker)
    ready = ray.get([worker.ready.remote() for worker in workers])
    return ray, workers, ready


def _remote_targets(value):
    if isinstance(value, RemoteGPU):
        return (value,)
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise TypeError("remote_gpu must be a RemoteGPU or a sequence of RemoteGPU objects")
    targets = tuple(value)
    if not targets or not all(isinstance(target, RemoteGPU) for target in targets):
        raise ValueError("remote_gpu requires a nonempty sequence of RemoteGPU objects")
    endpoints = {(t.host.rsplit("@", 1)[-1].lower(), t.port or 22, t.device) for t in targets}
    if len(endpoints) != len(targets):
        raise ValueError("Duplicate remote GPU host, port and device")
    return targets


def _local_ordinals(value):
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise TypeError("local_devices must be a sequence of CUDA ordinals")
    devices = tuple(value)
    if not devices or any(type(index) is not int or index < 0 for index in devices):
        raise ValueError("local_devices requires a nonempty sequence of nonnegative CUDA ordinals")
    if len(set(devices)) != len(devices):
        raise ValueError("Duplicate CUDA ordinal in local_devices")
    count = torch.cuda.device_count()
    if max(devices) >= count:
        raise ValueError(f"local_devices contains an unavailable CUDA ordinal. Visible CUDA devices: {count}")
    return devices


def _run_cluster(builders, axes, names, metadata_values, data_source, *, load_kwargs, metrics, warmup_bars, slices,
                 micro_batch_size, num_gpus, vram_safety_margin_mb, out_memmap_path, gs_kwargs, factor_mode,
                 placement, shared_dir, worker_memory_fractions, scheduling, summary_fields, remote_gpu=None,
                 local_devices=None):
    direct = remote_gpu is not None or local_devices is not None
    if direct:
        targets = () if remote_gpu is None else _remote_targets(remote_gpu)
        devices = () if local_devices is None else _local_ordinals(local_devices)
        if factor_mode or placement != "auto" or worker_memory_fractions is not None:
            raise ValueError("Direct GPU grids do not use Ray placement or allocator fractions")
        expected = (len(devices) or 1) + len(targets)
        if num_gpus is None:
            num_gpus = expected
        elif num_gpus != expected:
            raise ValueError(f"num_gpus must be {expected} for the selected local and remote GPUs")
    elif num_gpus is None and not factor_mode:
        num_gpus = 2

    started = time.perf_counter()
    num_gpus = _positive_int(num_gpus, "num_gpus")
    margin = (None if vram_safety_margin_mb is None else
              _positive_int(vram_safety_margin_mb, "vram_safety_margin_mb", minimum=0))
    if placement not in ("auto", "local"):
        raise ValueError("placement must be 'auto' or 'local'")
    if scheduling not in ("guided", "static") and not (scheduling == "auto" and direct and targets):
        raise ValueError("scheduling must be 'guided' or 'static', or 'auto' with remote_gpu")
    fractions = (1.0,) * num_gpus if worker_memory_fractions is None else tuple(worker_memory_fractions)
    if len(fractions) != num_gpus or any(
        isinstance(value, bool) or not isinstance(value, Real) or not 0 < value <= 1
        for value in fractions
    ):
        raise ValueError("worker_memory_fractions must contain one fraction in (0, 1] per GPU")
    requested = None if micro_batch_size is None else _positive_int(micro_batch_size, "micro_batch_size")
    metrics = tuple(metrics)
    if not metrics or any(metric not in ("ic", "rank_ic", *_PORTFOLIO_METRICS) for metric in metrics):
        raise ValueError("Expected 'ic', 'rank_ic' or a portfolio metric")
    field_names = _select_summary_fields(metrics, summary_fields)
    legacy_fields = primary_fields(metrics)
    compact = isinstance(summary_fields, str) and summary_fields == "compact"
    transport_fields = legacy_fields if compact else tuple(dict.fromkeys((*legacy_fields, *field_names)))
    if slices is not None and not isinstance(slices, Mapping):
        slices = {str(i): window for i, window in enumerate(slices)}
    override_mask = gs_kwargs.pop("tradable_mask", None)
    if "aligned_params" in gs_kwargs:
        raise TypeError("Cluster parameter chunks always use aligned_params internally")
    shape = tuple(len(axis) for axis in metadata_values)
    total = math.prod(shape)
    if total > np.iinfo(np.int64).max:
        raise OverflowError("The parameter grid exceeds the int64 indexing limit")
    if direct:
        required = (len(devices) or 1) if scheduling == "auto" else num_gpus
        if total < required:
            minimum = "two" if required == 2 else str(required)
            raise ValueError(f"Direct grids require at least {minimum} parameter combinations, one per GPU")
    with TemporaryDirectory(prefix="sdv-cluster-", dir=shared_dir) as folder, ExitStack() as cleanup:
        manifest = _source_manifest(data_source, load_kwargs, Path(folder), override_mask)
        windows = _resolve_slices(
            slices, manifest.returns.shape[0],
            load_dates=None if manifest.dates is None else lambda: _open_panel(manifest.dates),
        )
        panels = (*manifest.inputs.values(), manifest.returns, manifest.mask, manifest.dates, manifest.codes)
        result_path = None if out_memmap_path is None else Path(out_memmap_path).expanduser().resolve()
        fields_path = None
        if result_path is not None:
            input_paths = {Path(panel.path) for panel in panels if panel is not None}
            if compact:
                _check_compact_output(result_path)
            else:
                fields_path = result_path.with_name(result_path.stem + ".fields.npy")
            for output_path in (result_path, fields_path):
                if output_path is None:
                    continue
                destination = output_path.resolve()
                if destination in input_paths:
                    raise ValueError("out_memmap_path must be different from input panel paths"
                                     if output_path == result_path else ".fields.npy must differ from input panel paths")
                if output_path == fields_path and destination == result_path:
                    raise ValueError(".fields.npy must differ from out_memmap_path")
                if output_path.is_dir():
                    raise IsADirectoryError(output_path)
        summary, summary_staging = _allocate_summary(result_path, (*shape, len(windows), len(metrics)), cleanup)
        share_summary = compact or (result_path is None and legacy_fields == field_names)
        if share_summary:
            field_summary, fields_staging = summary, None
        else:
            field_summary, fields_staging = _allocate_summary(
                fields_path, (*shape, len(windows), len(field_names)), cleanup,
            )
        summary_rows = summary.reshape(total, len(windows), len(metrics))
        field_rows = summary_rows if share_summary else field_summary.reshape(total, len(windows), len(field_names))
        sink = _ClusterOutput(summary_rows, field_rows,
                              tuple(transport_fields.index(name) for name in legacy_fields),
                              tuple(transport_fields.index(name) for name in field_names),
                              (len(windows), len(transport_fields)))
        if direct:
            from ._remote_grid import run_grid

            with torch.cuda.device(devices[0]) if devices else nullcontext():
                stats, finishes, dispatch_elapsed = run_grid(
                    targets, builders, axes, names, manifest, metrics, windows, transport_fields, warmup_bars,
                    requested, margin, scheduling, gs_kwargs, sink, extra_devices=devices[1:],
                )
        else:
            maxima = {} if factor_mode else {name: axis.max().item() for name, axis in zip(names, axes, strict=True)}
            ray, workers, ready = _ray_workers(
                cleanup, manifest, panels, folder if shared_dir is None else None, placement, fractions,
                builders, gs_kwargs, (metrics, windows, warmup_bars, transport_fields),
                maxima, total, requested, margin, factor_mode,
            )
            dispatch_start = time.perf_counter()
            if factor_mode:
                finishes = _run_factor_workers(ray, workers, ready, total, sink,
                                               gs_kwargs.get("reuse_factor_stages") is not False)
            else:
                finishes = _run_grid_workers(ray, workers, ready, total, axes, names, sink, scheduling)
            dispatch_elapsed = time.perf_counter() - dispatch_start
            stats = ray.get([worker.get_stats.remote() for worker in workers])
        earliest = min(finish for finish in finishes if finish is not None)
        for worker, finish in zip(stats, finishes, strict=True):
            worker["work_share_pct"] = 100 * worker["combos_done"] / total
            worker["finish_offset_sec"] = None if finish is None else finish - earliest
        if summary_staging is not None:
            summary.flush()
            if fields_staging is not None:
                field_summary.flush()
            # Release every mapping before renaming, including on Windows.
            if os.name == "nt":
                summary._mmap.close()
                if fields_staging is not None:
                    field_summary._mmap.close()
            del sink, summary_rows, field_rows, summary, field_summary
            summary, field_summary = _publish_summaries(summary_staging, result_path, fields_staging, fields_path)
    elapsed = time.perf_counter() - started
    return ClusterGridResult(summary, names, metadata_values, elapsed, total, total / elapsed,
                             stats, tuple(windows), metrics, dispatch_elapsed, field_names, field_summary)


def cluster_grid_search(
    expr: Any,
    params: Mapping[Any, Sequence[Any]],
    data_source: str | Mapping[str, Any],
    *,
    load_kwargs: Mapping[str, Any] | None = None,
    metrics: Sequence[str] = ("ic",),
    warmup_bars: int | None = None,
    slices: Sequence[slice | tuple[int, int] | tuple[str, str]]
    | Mapping[str, slice | tuple[int, int] | tuple[str, str]] | None = None,
    summary_fields: Literal["full", "compact"] | Sequence[str] = "full",
    micro_batch_size: int | None = None,
    num_gpus: int | None = None,
    local_devices: Sequence[int] | None = None,
    remote_gpu: RemoteGPU | Sequence[RemoteGPU] | None = None,
    vram_safety_margin_mb: int | None = None,
    placement: str = "auto",
    shared_dir: str | os.PathLike | None = None,
    worker_memory_fractions: Sequence[float] | None = None,
    out_memmap_path: str | None = None,
    scheduling: str = "guided",
    **gs_kwargs: Any,
) -> ClusterGridResult:
    """Evaluate the Cartesian grid using a callable that builds an Expr from worker data.

    Give the callable worker data such as `data.close` or `data["close"]`.
    `data_source` accepts CSV/Parquet sources (with `load_kwargs`), or
    an `inputs` mapping plus `fwd_ret` and optional `tradable_mask`, `dates`,
    `codes`, and `annual_periods`. Panels may be CPU arrays or .npy paths.
    Signed int32 and int64 inputs retain their dtype for uses such as group labels.
    Automatic placement can span Ray nodes when the local node lacks GPUs.
    Ray workers need access to the same panel paths. Use a shared directory for
    temporary panels created from host arrays. Worker memory fractions set
    process-local PyTorch allocator limits. Use static scheduling for comparison.
    With remote_gpu, scheduling="auto" can skip a remote before SSH if its
    predicted speedup does not cover setup and transfer. Set RemoteGPU(cache=True)
    only on trusted Linux/WSL targets to opt into persistent input/kernel reuse.

    Pass local_devices=[0, 1] to use visible CUDA ordinals without Ray. The
    builder runs once per selected GPU and must build the same expression.
    Optionally add remote_gpu=RemoteGPU("user@host") or a sequence of trusted
    targets. The first local device (by default, the current device) compiles
    kernels for the SSH workers. num_gpus defaults to the total selected
    device count in direct mode and two in Ray mode. No remote
    Python, Ray or shared filesystem is required. The controller uploads compiled kernels,
    input panels and labels, and receives IC summaries or series of per-bar
    metrics for short histories and portfolios. Provide at least one parameter
    combination per GPU, or per local GPU with scheduling="auto". Unsupported
    remote stages raise before connecting to any selected worker.

    The summary uses input axis order, then slice order, then metric order.
    IC columns hold mean IC and portfolio columns hold Sharpe. The output
    .npy file, when requested, can be reopened with `np.load(..., mmap_mode="r")`.
    All scalar fields are returned by default. Use `summary_fields="compact"`
    for only the original metrics or pass field names to choose the extended
    columns. Extended disk-backed data is written to a companion `.fields.npy`.
    Date string pairs in `slices` use the source calendar.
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
                        gs_kwargs=gs_kwargs, factor_mode=False, scheduling=scheduling, placement=placement,
                        shared_dir=shared_dir, worker_memory_fractions=worker_memory_fractions,
                        summary_fields=summary_fields, remote_gpu=remote_gpu, local_devices=local_devices)


def cluster_eval_factors(
    factors: Mapping[str, Any],
    data_source: str | Mapping[str, Any],
    *,
    load_kwargs: Mapping[str, Any] | None = None,
    metrics: Sequence[str] = ("ic",),
    warmup_bars: int | None = None,
    slices: Sequence[slice | tuple[int, int] | tuple[str, str]]
    | Mapping[str, slice | tuple[int, int] | tuple[str, str]] | None = None,
    summary_fields: Literal["full", "compact"] | Sequence[str] = "full",
    num_gpus: int = 2,
    vram_safety_margin_mb: int | None = None,
    placement: str = "auto",
    shared_dir: str | os.PathLike | None = None,
    worker_memory_fractions: Sequence[float] | None = None,
    out_memmap_path: str | None = None,
    reuse_factor_stages: bool | str = True,
    **gs_kwargs: Any,
) -> ClusterGridResult:
    """Evaluate named factor builders using the same data sources as `cluster_grid_search`.

    Related factors are grouped by shared stages and evaluated together.
    Disable reuse to dispatch each factor independently as a comparison.
    Summary rows always follow the caller's factor order. Date slices and
    `summary_fields` use the same rules as `cluster_grid_search`.
    """
    if not isinstance(factors, Mapping) or not factors or any(
        not isinstance(name, str) or not name or not callable(builder) for name, builder in factors.items()
    ):
        raise ValueError("factors must map nonempty names to callables that build an Expr from worker data")
    if not isinstance(reuse_factor_stages, bool) and reuse_factor_stages != "auto":
        raise ValueError("reuse_factor_stages must be True, False, or 'auto'")
    return _run_cluster(dict(factors), (), ("factor",), (tuple(factors),), data_source,
                        load_kwargs=load_kwargs, metrics=metrics, warmup_bars=warmup_bars, slices=slices,
                        micro_batch_size=None, num_gpus=num_gpus, vram_safety_margin_mb=vram_safety_margin_mb,
                        out_memmap_path=out_memmap_path, gs_kwargs=dict(gs_kwargs, reuse_factor_stages=reuse_factor_stages),
                        factor_mode=True, scheduling="guided", placement=placement, shared_dir=shared_dir,
                        worker_memory_fractions=worker_memory_fractions, summary_fields=summary_fields)
