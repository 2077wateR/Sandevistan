"""Prepare fixed CUDA launch sequences locally for one remote SM target."""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass, replace
from functools import lru_cache
from weakref import ref

import numpy as np
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from ._device_model import memory_reserve
from ._remote_cuda import Buffer

# Launch dimensions and explicit kernel arguments can depend on the final
# (possibly partial) batch. All other dimensions are fixed for the sweep.
BATCH = object()
_POINTER = {
    "float32": "*fp32", "float64": "*fp64", "int64": "*i64",
    "int32": "*i32", "bool": "*i1", "uint8": "*u8",
}
_SCALAR = {"i64": "q", "i32": "i", "fp64": "d", "fp32": "f"}


def _compile(fn, arguments, constants, arch, warps, fp_fusion, *, compiler=None):
    signature = {}
    operands = []
    runtime = [p for p in fn.params if not p.is_constexpr]
    if {p.name for p in fn.params if p.is_constexpr} != constants.keys():
        raise ValueError(f"Unexpected compile-time arguments for {fn.__name__}")
    for param, arg in zip(runtime, arguments, strict=True):
        if isinstance(arg, Buffer):
            signature[param.name] = _POINTER[arg.dtype.name]
            operands.append(arg)
        else:
            ty = param.annotation or "i64"
            signature[param.name] = ty
            if arg is BATCH:
                operands.append(BATCH)
            else:
                operands.append(int.from_bytes(struct.pack("<" + _SCALAR[ty], arg), "little"))
    signature.update(dict.fromkeys(constants, "constexpr"))
    # Runtime operands (including offsets and scalar bits) always belong to
    # this launch. Only cache kernels with simple, typed compile-time flags.
    if compiler is None or not all(type(v) in (bool, int) for v in constants.values()):
        compiler = _compile_kernel
    flags = tuple((name, type(value), value) for name, value in constants.items())
    binary, extra = compiler(fn, tuple(signature.items()), flags, arch, warps, fp_fusion)
    return binary, (*operands, *(0 for _ in range(extra)))


def _compile_kernel(fn, signature, flags, arch, warps, fp_fusion):
    signature = dict(signature)
    constants = {name: value for name, _, value in flags}
    src = ASTSource(fn, signature=signature, constexprs=constants)
    binary = triton.compile(src, target=GPUTarget("cuda", arch, 32),
                            options={"num_warps": warps, "enable_fp_fusion": fp_fusion})
    meta = binary.metadata
    if (meta.num_ctas != 1 or getattr(meta, "global_scratch_size", 0)
            or getattr(meta, "profile_scratch_size", 0)):
        raise ValueError("RemoteGPU cannot launch clustered or scratch-allocating kernels")
    # The driver reads the argument array using the cubin ABI. Triton releases
    # differ in the number of trailing scratch pointers. Validate the compiled
    # signature before handing it to the native process.
    prototype = re.search(r"\.entry\s+" + re.escape(binary.name) + r"\s*\((.*?)\)", binary.asm["ptx"], re.DOTALL)
    if prototype is None:
        raise RuntimeError(f"Missing PTX entry for {binary.name}")
    types = re.findall(r"\.param\s+\.(\w+)", prototype[1])
    widths = [int(re.search(r"\d+$", ty)[0]) for ty in types]
    expected = [64 if ty.startswith("*") else 8 * struct.calcsize(_SCALAR[ty])
                for ty in signature.values() if ty != "constexpr"]
    extra = len(widths) - len(expected)
    if extra not in (0, 1, 2) or widths != expected + [64] * extra:
        raise RuntimeError(f"Unsupported Triton kernel ABI for {binary.name}")
    return binary, extra


@dataclass(frozen=True)
class _Launch:
    kernel: int
    grid: tuple
    args: tuple

    def run(self, worker, count):
        grid = tuple(dim(count) if callable(dim) else dim for dim in self.grid)
        args = tuple(count if arg is BATCH else arg for arg in self.args)
        worker.launch(self.kernel, grid, args)


@dataclass
class _FixedState:
    # Slot tokens contain only weak tensor references and mutation counters.
    panels: dict
    stages: dict
    complete: bool = False


class ResidentPrograms:
    """Keep one compatible native program layout in VRAM for one market window.

    Collect module requests while building the next launch sequence. The kernel
    binaries, not just their names, must match. Scalar arguments and launch
    dimensions are always taken from the new sequence.
    """

    def __init__(self, worker, stats):
        self.worker = worker
        self.sm = worker.sm
        self.stats = stats
        self.compile_kernel = lru_cache(maxsize=32)(_compile_kernel)
        self.pending = []
        self.layout = None
        self.panels = {}
        self.state = None

    def module(self, *args):
        self.pending.append(args)
        return len(self.pending) - 1

    def close(self):
        self.state = None
        if self.layout is not None:
            self.worker.reset()
            self.layout = None
            self.panels.clear()

    def _bind(self, buf, panel):
        # Only read-only panels can be remapped. Reuse the original slot
        # first, then bounded spare VRAM for alternating fixed-period ranks.
        versions = self.panels.setdefault(buf, {})
        version = None if panel.is_inference() else panel._version
        vacant = None
        for slot, (previous, old) in versions.items():
            if previous() is panel:
                if version is not None and old == version:
                    versions[slot] = versions.pop(slot)
                    self.stats["residentBytes"] = self.stats.get("residentBytes", 0) + buf.size
                    return slot
                vacant = slot
                break
            if previous() is None:
                vacant = slot
        if not versions:
            # Program.prepare uploads all initial panels.
            slot = buf
        else:
            if vacant is not None:
                slot = vacant
            elif self.spares and self.budget >= buf.size:
                slot = self.worker.allocate(buf.size // buf.dtype.itemsize, buf.dtype)
                self.budget -= buf.size
                self.spares -= 1
            else:
                slot = next(iter(versions))
            self.worker.upload_panel(slot, panel)
            versions.pop(slot, None)
        # Weak references never keep an evicted controller tensor alive or
        # confuse a recycled CUDA address with its former contents.
        versions[slot] = ref(panel), version
        return slot

    def _layout(self, program):
        return self.pending, tuple((b, panel is None, b.id in program._fixed) for b, panel in program._buffers)

    def fits(self, program):
        """Test one combination without uploading the candidate modules."""
        required = sum(buf.size for buf, _ in program._buffers)
        if required <= self.worker.free - memory_reserve(self.worker.total):
            return True
        self.pending.clear()
        return False

    def can_chain(self, program, limit):
        """A queued program must finish before reset, allocation or panel replacement."""
        if self._layout(program) != self.layout or limit > self.limit:
            return False
        for buf, panel in program._buffers:
            if panel is not None and (panel.is_inference() or not any(
                previous() is panel and version == panel._version
                for previous, version in self.panels[buf].values()
            )):
                return False
        return True

    def prepare(self, program, limit, *, queued=None):
        prior, self.state = self.state, None
        worker = program.worker = self.worker
        layout = self._layout(program)
        modules, self.pending = self.pending, []
        reuse = layout == self.layout and limit <= self.limit
        if not reuse:
            self.close()
            for i, args in enumerate(modules):
                if worker.module(*args) != i:
                    raise RuntimeError("Inconsistent worker kernel numbering")
        else:
            self.stats["residentPrograms"] = self.stats.get("residentPrograms", 0) + 1

        bindings, tokens = {}, {}
        for buf, panel in program._buffers:
            if panel is not None:
                slot = self._bind(buf, panel)
                # _bind keeps this exact tuple only on a live identity and
                # version hit. A new upload (also into an old slot) replaces it.
                tokens[buf.id] = self.panels[buf][slot]
                if slot != buf:
                    bindings[buf.id] = slot.id
        state = _FixedState(tokens, program._stages)
        # A preceding producer in the same ordered queue is safe to use.
        # Across submissions only successfully downloaded results count.
        if reuse and prior is not None and (prior.complete or prior is queued) and program._stages:
            valid = {i for i, token in tokens.items() if prior.panels.get(i) is token}
            skip = set()
            for i, stage in program._stages.items():
                _, inputs, outputs, rank = stage
                if inputs <= valid and prior.stages.get(i) == stage:
                    valid.update(outputs)
                    skip.add(i)
                    self.stats["fixedStagesReused"] = self.stats.get("fixedStagesReused", 0) + 1
                    if rank:
                        self.stats["fixedRanksReused"] = self.stats.get("fixedRanksReused", 0) + 1
            program._launches = [op for i, op in enumerate(program._launches) if i not in skip]
        if reuse:
            if bindings:
                def remap(arg):
                    if isinstance(arg, Buffer) and arg.id in bindings:
                        return replace(arg, id=bindings[arg.id])
                    return arg

                program._launches = [
                    _Launch(op.kernel, op.grid, tuple(map(remap, op.args)))
                    for op in program._launches
                ]
            if worker.cache:
                worker.cache.flush()
            program.capacity = self.capacity
            program._buffers.clear()
        else:
            self.spares = min(24, 4096 - len(program._buffers))
            program.prepare(limit, None)
            room = worker.free - worker.allocated - memory_reserve(worker.total)
            self.budget = min(256 << 20, room // 4)
            self.capacity, self.limit, self.layout = program.capacity, limit, layout
        self.state = state
        program._resident = self, state


class Program:
    """Build once, budget all buffers, then replay with new parameter vectors."""

    def __init__(self, worker):
        self.worker = worker
        self._buffers = []
        self._panels = {}
        self._fixed = set()
        self._zero = []
        self._launches = []
        self._modules = {}
        self._stages = {}
        self._resident = None

    def _reserve(self, elements, dtype, panel=None):
        dtype = np.dtype(dtype)
        buf = Buffer(len(self._buffers), int(elements) * dtype.itemsize, dtype)
        self._buffers.append((buf, panel))
        return buf

    def panel(self, tensor):
        key = id(tensor)
        if key not in self._panels:
            dtype = tensor.detach().new_empty(0, device="cpu").numpy().dtype
            self._panels[key] = self._reserve(tensor.numel(), dtype, tensor)
        return self._panels[key]

    def array(self, elements, dtype=np.float32, *, clear=False, fixed=False):
        buf = self._reserve(elements, dtype)
        if fixed:
            self._fixed.add(buf.id)
        if clear:
            self._zero.append(buf)
        return buf

    def add(self, fn, grid, *arguments, warps=4, fp_fusion=False, **constants):
        compiler = self.worker.compile_kernel if isinstance(self.worker, ResidentPrograms) else None
        binary, args = _compile(fn, arguments, constants, self.worker.sm, warps, fp_fusion, compiler=compiler)
        if binary.hash not in self._modules:
            self._modules[binary.hash] = self.worker.module(
                binary.asm["cubin"], binary.name, binary.metadata.num_warps, binary.metadata.shared,
            )
        self._launches.append(_Launch(self._modules[binary.hash], (*grid, 1)[:3], args))

    def mark_fixed(self, first, inputs, outputs, *, rank=False):
        """Track only single, pure launches with fully known dependencies."""
        if (not isinstance(self.worker, ResidentPrograms) or not inputs or not outputs
                or len(self._launches) != first + 1):
            return
        op = self._launches[first]
        src, dst = frozenset(b.id for b in inputs), frozenset(b.id for b in outputs)
        if (not dst <= self._fixed or src & dst or any(b.id in dst for b in self._zero)
                or any(callable(dim) for dim in op.grid) or any(arg is BATCH for arg in op.args)
                or {arg.id for arg in op.args if isinstance(arg, Buffer)} != src | dst):
            return
        self._stages[first] = op, src, dst, rank

    def prepare(self, limit, margin):
        worker = self.worker
        fixed = sum(b.size for b, panel in self._buffers if panel is not None or b.id in self._fixed)
        per_combo = sum(b.size for b, panel in self._buffers if panel is None and b.id not in self._fixed)
        room = worker.free - memory_reserve(worker.total, margin) - fixed
        self.capacity = min(limit, 65535, room // per_combo)
        if self.capacity < 1:
            raise MemoryError(f"Remote GPU has insufficient free VRAM for {fixed + per_combo:,} bytes plus reserve")
        for buf, panel in self._buffers:
            size = buf.size * (self.capacity if panel is None and buf.id not in self._fixed else 1)
            actual = worker.allocate(size // buf.dtype.itemsize, buf.dtype)
            if actual.id != buf.id:
                raise RuntimeError("Inconsistent worker buffer numbering")
            if panel is not None:
                worker.upload_panel(actual, panel)
        if getattr(worker, "cache", None):
            worker.cache.flush()
        self._buffers.clear()

    def issue(self, target, count, parameters, outputs):
        if not 0 < count <= self.capacity:
            raise ValueError("Invalid remote batch size")
        if self._resident is not None:
            resident, state = self._resident
            if resident.state is not state:
                raise RuntimeError("Remote program is no longer resident")
            # Only a completed download confirms execution of every producer.
            state.complete = False
        for buffer, values in parameters.items():
            target.upload(self._batch(buffer, count), values)
        for buf in self._zero:
            target.clear(buf)
        for op in self._launches:
            op.run(target, count)
        return [(self._batch(buf, count), (count, buf.size // buf.dtype.itemsize))
                for buf in outputs.values()]

    def run(self, count, parameters, outputs):
        requests = self.issue(self.worker, count, parameters, outputs)
        if 1 < len(outputs) <= 32:
            result = dict(zip(outputs, self.worker.download_many(requests), strict=True))
        else:
            result = {name: self.worker.download(*request)
                      for name, request in zip(outputs, requests, strict=True)}
        if self._resident is not None:
            self._resident[1].complete = True
        return result

    @staticmethod
    def _batch(buffer, count):
        return Buffer(buffer.id, buffer.size * count, buffer.dtype)
