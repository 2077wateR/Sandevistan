"""Select stable launch geometries from CUDA resources and the device profile."""

from functools import lru_cache

from ._autotune import cached_profile
from ._device_model import device_profile


@lru_cache(maxsize=32)
def _analytical(profile):
    # One warp is sufficient for a 128-column online tile when several lane
    # values fit in registers. Use a second warp when that estimate does not fit.
    # The sm_86 FP64 path uses the verified two-warp geometry.
    online64 = 1 if profile.arch != (8, 6) and profile.resident_blocks(1, 96) >= 12 else 2
    online32 = 1 if profile.resident_blocks(1, 64) >= 12 else 2
    return 128, 4, online64, online32


def _profile(device):
    width, normal, online64, online32 = _analytical(device_profile(device))
    tune = cached_profile(device).get("launch", {})
    if not isinstance(tune, dict) or tune.get("width") not in (128, 256):
        return width, normal, online64, online32
    selected = tune.get("selected")

    def calibrated(name, default, choices):
        record = selected.get(name) if isinstance(selected, dict) else None
        if isinstance(record, dict) and record.get("spills") == 0 and record.get("warps") in choices:
            return record["warps"]
        return default

    return (tune["width"], calibrated("normal", normal, (4, 8)),
            calibrated("float64", online64, (1, 2, 4)), calibrated("float32", online32, (1, 2, 4)))


def online_width(device, width, stage):
    preferred, *_ = _profile(device)
    return preferred if width == 128 and stage.state_regs < 32 else width


def launch_warps(device, width, stage, *, online=False, target_sm=None):
    preferred, normal, online64, online32 = _profile(device)
    if not online:
        if width >= 512 and not stage.lowered.is_stateful and stage.lowered.compute_dtype == "float64":
            # Turing spills temporaries when a thread holds four independent
            # FP64 pow operations. Limit each thread to two elements at the default block size.
            turing = device_profile(device).arch == (7, 5) if target_sm is None else target_sm == 75
            if turing and any(op in ("power", "signedpower") for op, _, _ in stage.lowered.nodes):
                return max(normal, min(32, width // 64))
            if width >= 1024:
                return max(normal, 8)
        return normal
    requested = online64 if stage.lowered.compute_dtype == "float64" else online32
    minimum = 2 if stage.state_regs >= 32 and width >= 128 else 1
    return min(32, max(minimum, requested * width // preferred))
