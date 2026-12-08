"""CUDA Graph capture with replaceable inputs and owned public results."""

from collections.abc import Mapping
from dataclasses import fields, replace
from functools import partial
import struct
from threading import RLock

import torch

from .partition import FusedStage, StandaloneStage


_LOCK = RLock()
# Each device holds one (device index, architecture, graph signature) entry
# to bound the graph-private allocator footprint.
_GRAPHS = {}


def _static_key(value):
    if isinstance(value, torch.Tensor):
        return tuple(value.shape), value.dtype
    if isinstance(value, Mapping):
        return tuple((name, _static_key(item)) for name, item in sorted(value.items()))
    if isinstance(value, tuple):
        return tuple(map(_static_key, value))
    if isinstance(value, float):
        return struct.pack("=d", value)
    return value


def _layout(plan, config):
    stages = []
    tensors = list(plan.inputs.values())
    # The same tensor may appear as both numeric input and integer group IDs.
    # Only share auxiliary slots, whose native dtype is preserved.
    copies = {}
    updates, integers, float_bits = [], [], []
    # Native float packing follows the same narrowing as a direct kernel argument,
    # including signed zero and overflow to infinity.
    float_format, bit_format = ("@f", "=i") if config.compute_dtype == "float32" else ("=d", "=q")

    def add(value):
        index = copies.get(id(value))
        if index is None:
            index = len(tensors)
            tensors.append(value)
            copies[id(value)] = index
        return index

    for stage in plan.stages:
        if isinstance(stage, FusedStage):
            graph = stage.lowered
            stages.append((FusedStage, stage.input_gids, stage.output_gids, graph.struct_hash))
            offsets = len(integers), len(float_bits)
            for value in graph.param_values:
                if isinstance(value, int):
                    integers.append(value)
                else:
                    float_bits.append(struct.unpack(bit_format, struct.pack(float_format, value))[0])
            clocks = tuple(add(tf.bar_close_mask) for tf in graph.timeframes)
            updates.append((offsets, clocks))
        else:
            stages.append((type(stage), *(_static_key(getattr(stage, field.name)) for field in fields(stage))))
            updates.append(tuple((name, add(value)) for name, value in getattr(stage, "attrs", {}).items()
                                 if isinstance(value, torch.Tensor)))

    key = (config, tuple(plan.inputs), plan.root_gids, plan.output_type, plan.output_keys,
           _static_key(plan.root_literals), tuple(stages), tuple(updates), tuple(map(_static_key, tensors)))
    return key, tensors, updates, (tuple(integers), tuple(float_bits))


def _owned_outputs(output):
    if isinstance(output, torch.Tensor):
        return output.clone()
    copies = {}

    def clone(value):
        if id(value) not in copies:
            copies[id(value)] = value.clone()
        return copies[id(value)]

    if isinstance(output, dict):
        return {name: clone(value) for name, value in output.items()}
    return type(output)(map(clone, output))


class _Capture:
    def __init__(self, plan, config, metadata, sources, updates, bits, execute_plan, execute_stage):
        shape, device, batch = metadata
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        self.graph = torch.cuda.CUDAGraph()
        self.done = None
        self.bits = (), ()
        stages, dynamic = [], {}
        with torch.cuda.stream(stream):
            self.slots = [torch.empty(source.shape, device=device,
                                      dtype=torch.float32 if i < len(plan.inputs) else source.dtype)
                          for i, source in enumerate(sources)]
            float_bits_dtype = torch.int32 if config.compute_dtype == "float32" else torch.int64
            self.scalars = (
                torch.empty(len(bits[0]), device=device, dtype=torch.int64),
                torch.empty(len(bits[1]), device=device, dtype=float_bits_dtype),
            )
            for stage, update in zip(plan.stages, updates):
                if isinstance(stage, FusedStage):
                    offsets, clocks = update
                    values = (*self.scalars, *offsets) if stage.lowered.param_values else None
                    dynamic[id(stage)] = (values, tuple(self.slots[index] for index in clocks))
                elif update:
                    stage = replace(stage, attrs=dict(stage.attrs) | {name: self.slots[index] for name, index in update})
                stages.append(stage)
            static_plan = replace(plan, stages=tuple(stages))
            prepared = shape, device, dict(zip(plan.inputs, self.slots)), batch

            def launch(stage, env, shape, device, config):
                scalar_args, clocks = dynamic.get(id(stage), (None, None))
                return execute_stage(stage, env, shape, device, config, batch=batch or 1,
                                     scalar_args=scalar_args, clock_args=clocks)

            evaluate = partial(execute_plan, static_plan, config, launch, prepared=prepared)
            self._update(sources, bits)
            evaluate()
        stream.synchronize()
        with torch.cuda.graph(self.graph, stream=stream, capture_error_mode="thread_local"):
            self.outputs = evaluate()

    def _update(self, sources, bits):
        for destination, source in zip(self.slots, sources):
            destination.copy_(source, non_blocking=True)
        for destination, values, previous in zip(self.scalars, bits, self.bits):
            if values != previous:
                host = torch.tensor(values, device="cpu", dtype=destination.dtype, pin_memory=True)
                destination.copy_(host, non_blocking=True)
        self.bits = bits

    def replay(self, sources, bits, device, consume):
        stream = torch.cuda.current_stream(device)
        if self.done is not None:
            stream.wait_event(self.done)
        try:
            self._update(sources, bits)
            self.graph.replay()
            return _owned_outputs(self.outputs) if consume is None else consume(self.outputs)
        finally:
            self.done = stream.record_event()

    def wait(self):
        if self.done is not None:
            self.done.synchronize()


def run(plan, config, metadata, execute_plan, execute_stage, *, consume=None):
    """Return None when a graph cannot be captured for this plan."""
    _, device, _ = metadata
    if any(isinstance(stage, StandaloneStage) and stage.op == "cs_neutralize" for stage in plan.stages):
        return None
    with _LOCK, torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            return None
        graph_sig, sources, updates, bits = _layout(plan, config)
        key = (device.index, torch.cuda.get_device_capability(device), graph_sig)
        previous = _GRAPHS.get(device)
        if previous is not None and previous[0] != key:
            previous[1].wait()
            del _GRAPHS[device], previous
            previous = None
        try:
            if previous is None:
                capture = _Capture(plan, config, metadata, sources, updates, bits, execute_plan, execute_stage)
                _GRAPHS[device] = (key, capture)
            else:
                capture = previous[1]
        except torch.cuda.OutOfMemoryError:
            return None
        except RuntimeError as exc:
            if "captur" not in str(exc).lower():
                raise
            return None
        try:
            return capture.replay(sources, bits, device, consume)
        except torch.cuda.OutOfMemoryError:
            capture.wait()
            del _GRAPHS[device]
            return None


def clear() -> None:
    """Release cached CUDA Graph captures and their retained buffers."""
    with _LOCK:
        for _, capture in _GRAPHS.values():
            capture.wait()
        _GRAPHS.clear()
