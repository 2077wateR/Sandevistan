"""Run a local CUDA and numerical smoke test with synthetic market data."""

import argparse
import platform
import sys

import numpy as np
import torch
import triton

from .cluster import cluster_grid_search
from .ir import ema, param


def _reference(close, period):
    """A dense, finite panel with a simple-average seed."""
    values = close.astype(np.float64)
    out = np.full_like(values, np.nan)
    out[period - 1] = values[:period].mean(axis=0)
    for row in range(period, len(close)):
        out[row] = out[row - 1] + (values[row] - out[row - 1]) * (2 / (period + 1))
    return out.astype(np.float32)


def _mean_ic(factor, returns):
    x = factor.astype(np.float64)
    y = returns.astype(np.float64)
    x -= x.mean(axis=1, keepdims=True)
    y -= y.mean(axis=1, keepdims=True)
    return np.mean((x * y).sum(axis=1) / np.sqrt((x * x).sum(axis=1) * (y * y).sum(axis=1)))


def run(devices):
    print(f"{platform.system()} {platform.machine()} | Python {platform.python_version()} | "
          f"torch {torch.__version__} | CUDA {torch.version.cuda} | Triton {triton.__version__}", flush=True)
    if not torch.version.cuda:
        raise RuntimeError("CPU-only PyTorch detected. Install a CUDA wheel. On Windows run install-windows.cmd.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check the NVIDIA driver and CUDA_VISIBLE_DEVICES.")
    if len(set(devices)) != len(devices) or not devices:
        raise ValueError("Choose one or more distinct CUDA ordinals.")
    rng = np.random.default_rng(72)
    close = rng.normal(100, 5, (96, 129)).astype(np.float32)
    returns = rng.normal(0, .01, close.shape).astype(np.float32)
    for index in devices:
        if not 0 <= index < torch.cuda.device_count():
            raise ValueError(f"CUDA device {index} is not visible.")
        props = torch.cuda.get_device_properties(index)
        if sys.platform == "win32" and (props.major, props.minor) == (7, 5):
            print(f"GPU {index}: experimental Windows SM 7.5 support", flush=True)
        elif props.major < 8:
            raise RuntimeError(f"GPU {index} has SM {props.major}.{props.minor}. SM 8.0 or newer is required.")
        with torch.cuda.device(index):
            actual = ema(torch.from_numpy(close).cuda(), 7).compute().cpu().numpy()
        np.testing.assert_allclose(actual, _reference(close, 7), rtol=1e-6, atol=1e-5, equal_nan=True)
        print(f"GPU {index}: {props.name}, SM {props.major}.{props.minor} | EMA passed", flush=True)

    periods = list(range(2, 2 + max(6, 2 * len(devices))))
    start = max(periods)
    result = cluster_grid_search(
        lambda data: ema(data.close, param("period")), {"period": periods},
        {"inputs": {"close": close}, "fwd_ret": returns}, local_devices=devices,
        warmup_bars=start, micro_batch_size=2, scheduling="static",
    )
    expected = [_mean_ic(_reference(close, p)[start:], returns[start:]) for p in periods]
    np.testing.assert_allclose(result.field("ic_mean", "all"), expected, rtol=1e-5, atol=1e-7)
    counts = {row["phys_id"]: row["combos_done"] for row in result.worker_stats}
    if set(counts) != set(devices) or not all(counts.values()) or sum(counts.values()) != len(periods):
        raise RuntimeError(f"Incomplete grid distribution: {counts}")
    print(f"PASS | IC agrees with NumPy | combinations per GPU: {counts}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs="+", type=int, default=[0], help="Visible CUDA indices, e.g. 0 1")
    args = parser.parse_args()
    try:
        run(args.devices)
    except (AssertionError, RuntimeError, ValueError, OSError, ImportError) as exc:
        print(f"FAIL | {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
