"""Hardware limits and workload sizing shared by local and Ray runtimes."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256

import torch
import triton


MIB = 1024**2


def memory_reserve(total, margin_mb=None):
    reserve = max(768 * MIB, (12 * total + 99) // 100)
    return max(reserve, (margin_mb or 0) * MIB)


def memory_headroom(memory, *, margin_mb=None, peak_bytes=None, fraction=1.0):
    """Additional usable bytes, counting unoccupied blocks in our allocator."""
    free, total, reserved, allocated = memory
    room = free + max(0, reserved - allocated) - memory_reserve(total, margin_mb)
    if peak_bytes is not None:
        room = min(room, peak_bytes - (total - free) + max(0, reserved - allocated))
    if fraction < 1.0:
        room = min(room, int(total * fraction) - allocated)
    return max(0, room)


def active_blocks(max_threads, registers_per_sm, shared_per_sm, *, threads,
                  registers, shared, max_blocks=32, warp_size=32):
    """Estimate CTA residency with register allocations rounded per warp."""
    registers_per_warp = triton.cdiv(registers * warp_size, 256) * 256
    per_block = registers_per_warp * triton.cdiv(threads, warp_size)
    return min(max_blocks, max_threads // threads,
               registers_per_sm // per_block if per_block else max_blocks,
               shared_per_sm // shared if shared else max_blocks)


def wave_batch_size(width, block_n, sm_count, blocks_per_sm, waves):
    return max(1, triton.cdiv(waves * sm_count * blocks_per_sm, triton.cdiv(width, block_n)))


@dataclass(frozen=True)
class DeviceProfile:
    name: str
    arch: tuple[int, int]
    sm_count: int
    total_memory: int
    regs_per_multiprocessor: int
    max_threads_per_multi_processor: int
    shared_memory_per_multiprocessor: int
    l2_cache_size: int
    clock_rate: int = 0
    warp_size: int = 32

    @property
    def fingerprint(self):
        identity = (self.name, self.arch, self.sm_count, self.total_memory, triton.__version__)
        return sha256(repr(identity).encode("utf-8")).hexdigest()

    def resident_blocks(self, warps, registers, shared=0):
        return active_blocks(self.max_threads_per_multi_processor, self.regs_per_multiprocessor,
                             self.shared_memory_per_multiprocessor, threads=warps * self.warp_size,
                             registers=registers, shared=shared, warp_size=self.warp_size)

    def peak_bytes(self, margin_mb=None):
        return max(0, self.total_memory - memory_reserve(self.total_memory, margin_mb))

    @property
    def throughput_weight(self):
        return self.sm_count * (self.clock_rate or 1_000_000)


def device_profile(device):
    if isinstance(device, int):
        index = device
    else:
        index = torch.device(device).index
    return _physical_profile(torch.cuda.current_device() if index is None else index)


@lru_cache(maxsize=None)
def _physical_profile(index):
    props = torch.cuda.get_device_properties(index)
    return DeviceProfile(
        props.name, (props.major, props.minor), props.multi_processor_count, props.total_memory,
        getattr(props, "regs_per_multiprocessor", 65536),
        getattr(props, "max_threads_per_multi_processor", 1024),
        getattr(props, "shared_memory_per_multiprocessor", 48 * 1024),
        getattr(props, "L2_cache_size", getattr(props, "l2_cache_size", 0)),
        getattr(props, "clock_rate", 0), getattr(props, "warp_size", 32),
    )


def memory_fraction(device):
    getter = getattr(torch.cuda, "get_per_process_memory_fraction", None)
    return 1.0 if getter is None else getter(device)
