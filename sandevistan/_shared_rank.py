"""Optional block-local ranking for wide Studio sweeps, compiled on the controller."""

import ctypes
import hashlib
import logging
from functools import cache
from os import getenv
from pathlib import Path
from threading import Lock
from typing import NamedTuple

import torch
from triton.runtime.cache import get_cache_manager

from .epilogue import ABSOLUTE, FP32, MULTIPLY, NEGATE

_LOCK = Lock()
_LOG = logging.getLogger(__name__)


class _Kernel(NamedTuple):
    image: bytes
    name: str
    warps: int
    shared: int


def _check(result):
    status, *values = result
    if int(status):
        raise RuntimeError(str(status))
    return values[0] if len(values) == 1 else tuple(values)


def _compile(nvrtc, source, options):
    program = _check(nvrtc.nvrtcCreateProgram(source, b"_shared_rank.cu", 0, [], []))
    try:
        result = nvrtc.nvrtcCompileProgram(program, len(options), options)
        if int(result[0]):
            log = bytearray(_check(nvrtc.nvrtcGetProgramLogSize(program)))
            _check(nvrtc.nvrtcGetProgramLog(program, log))
            raise RuntimeError(log.rstrip(b"\0").decode(errors="replace"))
        image = bytearray(_check(nvrtc.nvrtcGetCUBINSize(program)))
        _check(nvrtc.nvrtcGetCUBIN(program, image))
        return bytes(image)
    finally:
        _check(nvrtc.nvrtcDestroyProgram(program))


@cache
def _kernel(sm, warps, items, name):
    try:
        from cuda.bindings import nvrtc

        if sm not in _check(nvrtc.nvrtcGetSupportedArchs()):
            return None
        source = Path(__file__).with_suffix(".cu").read_bytes()
        options = [f"--gpu-architecture=sm_{sm}".encode(), b"--std=c++17", b"--fmad=false",
                   f"-DTHREADS={warps * 32}".encode(), f"-DITEMS={items}".encode()]
        if name.endswith("64"):
            options.append(b"-DWIDE_DOUBLE")
        if name in ("portfolio_order", "portfolio_order64"):
            options.append(b"-DPORTFOLIO")
        elif name in ("factor_rank", "factor_rank64"):
            options.append(b"-DFACTOR")
        elif name == "sort64":
            options.append(b"-DPERMUTE")
        elif name == "return_order64":
            options.append(b"-DORDER")
        elif name not in ("ordered_spearman", "pair_rank64", "pair_portfolio_order64"):
            raise ValueError(f"Unknown rank kernel {name}")
        # Each Studio job has a fresh process. Reuse Triton's atomic file
        # cache across jobs, including the compiler version in the key.
        version = str(_check(nvrtc.nvrtcVersion())).encode()
        key = hashlib.sha256(b"\0".join([source, version, *options])).hexdigest()
        files = get_cache_manager(key)
        filename = ("pair_rank64" if name == "pair_portfolio_order64" else name) + ".cubin"
        if path := files.get_file(filename):
            image = Path(path).read_bytes()
        else:
            image = _compile(nvrtc, source, options)
            files.put(image, filename)
        return _Kernel(image, name, warps, warps * 32 * items * 6)
    except (ImportError, OSError, RuntimeError) as exc:
        # Some Torch distributions omit CUDA Python or the matching NVRTC.
        # Never fall back after launching a kernel or submitting a batch.
        _LOG.debug("CUDA shared ranking unavailable for sm_%s: %s", sm, exc)
        return None


def shared_rank(sm, width, name="ordered_spearman", *, required=False):
    valid_width = 0 < width < 8192 if name.endswith("64") else 4096 < width <= 8192
    if not required and getenv("SANDEVISTAN_RANK_ALGO", "auto") != "auto":
        return None
    kernel = None
    if valid_width and sm >= 75:
        items = 12 if width <= 6144 else 16
        stripe = 32 * items
        with _LOCK:
            kernel = _kernel(sm, (width + stripe - 1) // stripe, items, name)
    if kernel is None and required:
        if not valid_width:
            raise ValueError(f"当前股票池有 {width:,} 只标的。远端 FP64 排序要求少于 8,192 只。")
        raise ValueError(
            f"远端 CUDA FP64 排序不可用（{name}, SM {sm}）。"
            "请检查控制端 cuda.bindings、NVRTC 和远端显卡架构，或使用本机 GPU。"
        )
    return kernel


@cache
def _load(driver, context, kernel):
    # Modules belong to a CUDA context. Keep one per tile in that context
    # for its lifetime, just like the other compiled evaluation kernels.
    module = _check(driver.cuModuleLoadData(kernel.image))
    try:
        return _check(driver.cuModuleGetFunction(module, kernel.name.encode()))
    except Exception:
        _check(driver.cuModuleUnload(module))
        raise


def _local_kernel(factor, name):
    batch, days, width = factor.shape
    dtype, minimum_days = (torch.float64, 1) if name.endswith("64") else (torch.float32, 64)
    if (not factor.is_cuda or not 0 < batch <= 65535 or days < minimum_days or factor.dtype != dtype
            or factor.stride()[1:] != (width, 1) or factor.is_neg()):
        return None
    major, minor = torch.cuda.get_device_capability(factor.device)
    with torch.cuda.device(factor.device):
        if torch.cuda.is_current_stream_capturing():
            return None
    kernel = shared_rank(major * 10 + minor, width, name)
    if kernel is None:
        return None
    try:
        from cuda.bindings import driver
    except (ImportError, OSError):
        return None
    return driver, kernel


def _launch(compiled, rows, tensors, dims):
    driver, kernel = compiled
    factor = tensors[0]
    with torch.cuda.device(factor.device):
        with _LOCK:
            fn = _load(driver, int(_check(driver.cuCtxGetCurrent())), kernel)
        stream = driver.CUstream(torch.cuda.current_stream().cuda_stream)
        values = (*(x.data_ptr() for x in tensors), *dims)
        types = (ctypes.c_void_p,) * len(tensors) + (ctypes.c_longlong,) * len(dims)
        _check(driver.cuLaunchKernel(fn, rows, len(factor), 1, 32 * kernel.warps, 1, 1,
                                     kernel.shared, stream, (values, types), 0))


def factor_options(average, epilogue, *, fp64=False):
    scale, _, flags = epilogue
    if fp64:
        # Nonmissing percentile ranks are positive. x * -1 and -x have
        # the same FP64 bits, including when a formula writes -1 on the left.
        if flags == ABSOLUTE:
            return int(average), 0
        if flags == MULTIPLY and scale in (-1., 1.):
            return int(average), int(scale < 0)
        if flags & FP32:
            return None
    # Other scalar transforms require the original Triton epilogue, which
    # can include an intervening FP64 computation and another FP32 rounding.
    if flags & ~(NEGATE | FP32):
        return None
    return int(average), int(bool(flags & NEGATE))


def try_factor_rank(x, out, average, epilogue):
    options = factor_options(average, epilogue, fp64=x.dtype == torch.float64)
    if (options is None or not x.is_contiguous() or not out.is_contiguous()
            or out.device != x.device or out.dtype != x.dtype or out.shape != x.shape):
        return False
    panel = x.unsqueeze(0)
    compiled = _local_kernel(panel, "factor_rank64" if x.dtype == torch.float64 else "factor_rank")
    if compiled is None:
        return False
    _launch(compiled, len(x), (panel, out), (*x.shape, *options))
    return True


def sorted_scores(scores, descending):
    """Stable finite scores for paired ranks. Both consumers ignore non-finite values."""
    if scores.is_contiguous() and (compiled := _local_kernel(scores, "sort64")):
        _, days, width = scores.shape
        values = torch.empty_like(scores)
        indices = torch.empty_like(scores, dtype=torch.int32)
        _launch(compiled, days, (scores, values, indices), (days, width, int(descending)))
        return values, indices
    return scores.contiguous().sort(dim=-1, descending=descending, stable=True)


def try_spearman(factor, returns, bounds, indices, out):
    batch, days, width = factor.shape
    panels = (returns, bounds, indices)
    if (bounds is None or returns.dtype != torch.float32 or out.dtype != torch.float32
            or bounds.dtype != torch.int32 or indices.dtype != torch.int32 or out.shape != (batch, days)
            or any(t.shape != (days, width) for t in panels)
            or any(t.device != factor.device or not t.is_contiguous() for t in (*panels, out))):
        return False
    compiled = _local_kernel(factor, "ordered_spearman")
    if compiled is None:
        return False
    _launch(compiled, days, (factor, returns, bounds, indices, out), (days, width, factor.stride(0)))
    return True


def masked_kernel(factor, mask):
    if (mask.dtype == torch.bool and mask.device == factor.device and mask.is_contiguous()
            and mask.shape == factor.shape[1:] and factor.stride(0) % factor.shape[2] == 0):
        return _local_kernel(factor, "portfolio_order")
    return None


def masked_ranks(compiled, factor, mask, start, period, rows, top):
    width = factor.shape[2]
    ranks = torch.empty((len(factor), rows, width), dtype=torch.int32, device=factor.device)
    counts = ranks.new_empty((len(factor), rows))
    # The factor may be a scored suffix of a larger, contiguous factor panel.
    dims = (factor.stride(0) // width, width, start, period, rows, 1, int(top))
    _launch(compiled, rows, (factor, mask, ranks, ranks, counts), dims)
    return counts, ranks
