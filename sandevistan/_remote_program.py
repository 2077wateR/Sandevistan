"""Prepare fixed CUDA launch sequences locally for one remote SM target."""

from __future__ import annotations

from dataclasses import dataclass
import re
import struct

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


def _compile(fn, arguments, constants, arch, warps, fp_fusion):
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
    prototype = re.search(r"\.entry\s+" + re.escape(binary.name) + r"\s*\((.*?)\)", binary.asm["ptx"], re.S)
    if prototype is None:
        raise RuntimeError(f"Missing PTX entry for {binary.name}")
    types = re.findall(r"\.param\s+\.(\w+)", prototype[1])
    widths = [int(re.search(r"\d+$", ty)[0]) for ty in types]
    expected = [64 if ty.startswith("*") else 8 * struct.calcsize(_SCALAR[ty])
                for ty in signature.values() if ty != "constexpr"]
    extra = len(widths) - len(expected)
    if extra not in (0, 1, 2) or widths != expected + [64] * extra:
        raise RuntimeError(f"Unsupported Triton kernel ABI for {binary.name}")
    return binary, (*operands, *(0 for _ in range(extra)))


@dataclass(frozen=True)
class _Launch:
    kernel: int
    grid: tuple
    args: tuple

    def run(self, worker, count):
        grid = tuple(dim(count) if callable(dim) else dim for dim in self.grid)
        args = tuple(count if arg is BATCH else arg for arg in self.args)
        worker.launch(self.kernel, grid, args)


class Program:
    """Build once, budget all buffers, then replay with new parameter vectors."""

    def __init__(self, worker):
        self.worker = worker
        self._buffers = []
        self._panels = {}
        self._zero = []
        self._launches = []
        self._modules = {}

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

    def array(self, elements, dtype=np.float32, *, clear=False):
        buf = self._reserve(elements, dtype)
        if clear:
            self._zero.append(buf)
        return buf

    def add(self, fn, grid, *arguments, warps=4, fp_fusion=False, **constants):
        binary, args = _compile(fn, arguments, constants, self.worker.sm, warps, fp_fusion)
        if binary.hash not in self._modules:
            self._modules[binary.hash] = self.worker.module(
                binary.asm["cubin"], binary.name, binary.metadata.num_warps, binary.metadata.shared,
            )
        self._launches.append(_Launch(self._modules[binary.hash], (*grid, 1)[:3], args))

    def prepare(self, limit, margin):
        worker = self.worker
        fixed = sum(b.size for b, panel in self._buffers if panel is not None)
        per_combo = sum(b.size for b, panel in self._buffers if panel is None)
        room = worker.free - memory_reserve(worker.total, margin) - fixed
        self.capacity = min(limit, 65535, room // per_combo)
        if self.capacity < 1:
            raise MemoryError(f"Remote GPU has insufficient free VRAM for {fixed + per_combo:,} bytes plus reserve")
        for buf, panel in self._buffers:
            size = buf.size * (self.capacity if panel is None else 1)
            actual = worker.allocate(size // buf.dtype.itemsize, buf.dtype)
            if actual.id != buf.id:
                raise RuntimeError("Inconsistent worker buffer numbering")
            if panel is not None:
                worker.upload_panel(actual, panel)
        if getattr(worker, "cache", None):
            worker.cache.flush()
        self._buffers.clear()

    def run(self, count, parameters, outputs):
        if not 0 < count <= self.capacity:
            raise ValueError("Invalid remote batch size")
        for buffer, values in parameters.items():
            self.worker.upload(self._batch(buffer, count), values)
        for buf in self._zero:
            self.worker.clear(buf)
        for op in self._launches:
            op.run(self.worker, count)
        if getattr(self.worker, "cache", None) and 1 < len(outputs) <= 32:
            requests = [(self._batch(buf, count), (count, buf.size // buf.dtype.itemsize))
                        for buf in outputs.values()]
            return dict(zip(outputs, self.worker.download_many(requests), strict=True))
        return {name: self.worker.download(self._batch(buf, count), (count, buf.size // buf.dtype.itemsize))
                for name, buf in outputs.items()}

    @staticmethod
    def _batch(buffer, count):
        return Buffer(buffer.id, buffer.size * count, buffer.dtype)
