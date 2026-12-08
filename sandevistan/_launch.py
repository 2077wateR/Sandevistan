"""Static launch profiles. Shape changes only affect the number of blocks."""

from functools import lru_cache

import torch


@lru_cache(maxsize=None)
def _profile(device):
    props = torch.cuda.get_device_properties(device)
    # (base online width, ordinary warps, online FP64 warps, online FP32 warps).
    # On lower-SM Ada GPUs, warp-local reductions leave more room for CTAs.
    if (props.major, props.minor) == (8, 9) and props.multi_processor_count <= 48:
        return 128, 4, 1, 1
    if props.major >= 9 and props.multi_processor_count >= 80:
        return 256, 4, 2, 4
    if props.major >= 8:
        return 128, 4, 2, 4
    return 128, 4, 2, 2


def online_width(device, width, stage):
    preferred, *_ = _profile(device)
    return preferred if width == 128 and stage.state_regs < 32 else width


def launch_warps(device, width, stage, *, online=False):
    preferred, normal, online64, online32 = _profile(device)
    if not online:
        if width >= 1024 and not stage.lowered.is_stateful and stage.lowered.compute_dtype == "float64":
            # Reduce elements per thread so wide FP64 kernels can keep their
            # intermediate values in registers without another stage store.
            return max(normal, 8)
        return normal
    requested = online64 if stage.lowered.compute_dtype == "float64" else online32
    minimum = 2 if stage.state_regs >= 32 and width >= 128 else 1
    return min(32, max(minimum, requested * width // preferred))
