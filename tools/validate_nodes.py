"""Check Sandevistan GPU scheduling and numerics with deterministic synthetic data.

Run with the installed package's Python. There is no network access by default.
An explicit --remote sends only this test's data and kernels to a trusted SSH
worker. Configure key authentication and verify the host key beforehand.

    python validate_nodes.py --devices 0 1
    python validate_nodes.py --devices 0 --remote user@host --platform windows
"""

import argparse
import json
from pathlib import Path

import numpy as np


def cases(sdv):
    rng = np.random.default_rng(20261212)
    close = rng.integers(-10, 11, size=(96, 77)).astype("f")
    close[2::19, 3::7] = np.nan
    returns = rng.integers(-9, 10, size=close.shape).astype("f") / 1000
    returns[3::13, ::4] = np.nan
    returns[-1] = np.nan
    data = dict(inputs={"close": close}, fwd_ret=returns, tradable_mask=rng.random(close.shape) > .15)
    wide = rng.integers(-23, 24, size=(36, 5718)).astype("f")
    labels = rng.integers(-15, 16, size=wide.shape).astype("f") / 1000
    wide[2::7, ::11] = np.nan
    labels[1::9, ::13] = np.nan
    labels[-1] = np.nan
    masked = dict(inputs={"close": wide}, fwd_ret=labels, tradable_mask=rng.random(wide.shape) > .1)

    def ema(d):
        return sdv.ema(d.close, sdv.param("period"))

    def macd(d):
        return sdv.macd(d.close, fast=sdv.param("fast"), slow=sdv.param("slow"), signal=4)[2]

    def rank(d):
        return sdv.cs_rank(ema(d))

    def power(d):
        return sdv.power(1 + sdv.abs(d.close) * .1, sdv.param("exponent"))

    periods = {"period": list(range(2, 14))}
    portfolio = ("ic", "rank_ic", "long_short")
    yield "ema", ema, periods, data, ("ic",)
    yield "macd", macd, {"fast": [2, 3, 4, 5], "slow": [8, 10, 12]}, data, portfolio
    yield "rank", rank, periods, data, ("ic", "rank_ic")
    yield "power", power, {"exponent": [.5, 1.25, 2., 3.5]}, data, ("ic",)
    yield "wide", ema, {"period": [1, 3, 4, 6]}, masked, portfolio
    yield "online", ema, {"period": [2, 4, 6, 9]}, data, ("ic",)
    yield "topk", ema, {"period": [3, 6, 9, 12]}, data, ("ic", "rank_ic", "top_k")


def difference(a, b, name):
    np.testing.assert_equal(a.shape, b.shape)
    np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-7, equal_nan=True, err_msg=name)
    finite = np.isfinite(a) & np.isfinite(b)
    return float(np.max(np.abs(a[finite] - b[finite]), initial=0.0))


def verify(sdv, devices, remote):
    """Compare all summary fields against the first selected local GPU."""
    report = {}
    for name, builder, axes, data, metrics in cases(sdv):
        t = data["fwd_ret"].shape[0]
        slices = {"all": (0, t), "early": (0, t // 2), "late": (t // 2, t)}
        mode = "guided" if name == "rank" else "static"
        total = int(np.prod([len(axis) for axis in axes.values()]))
        batch = 3 if total == 12 else 2
        options = dict(metrics=metrics, scheduling=mode, slices=slices,
                       config=sdv.CompileConfig(compute_dtype="float64"),
                       fuse_online_ic=True if name == "online" else "auto")
        # On a single card still exercise two different batch sizes.
        reference = sdv.cluster_grid_search(
            builder, axes, data, local_devices=devices[:1],
            micro_batch_size=1 if len(devices) == 1 and remote is None else batch, **options,
        )
        result = sdv.cluster_grid_search(
            builder, axes, data, local_devices=devices, remote_gpu=remote,
            micro_batch_size=batch, **options,
        )
        workers = result.worker_stats
        counts = [w["combos_done"] for w in workers]
        expected = [("local", d) for d in devices]
        if remote is not None:
            expected.append(("remote", remote.device))
        if ([(w["role"], w["phys_id"]) for w in workers] != expected
                or min(counts) < 1 or sum(counts) != total or result.total_combos != total):
            raise RuntimeError(f"{name} did not distribute the full grid across all selected GPUs")
        if not np.isfinite(result.field("ic_mean", "all")).all():
            raise RuntimeError(f"{name} returned non-finite mean IC")
        delta = max(difference(reference.summary, result.summary, name),
                    difference(reference.field_summary, result.field_summary, name))
        report[name] = dict(shape=data["fwd_ret"].shape, devices=[w["gpu_name"] for w in workers],
                            metrics=metrics, mode=mode, combos=counts, max_diff=delta,
                            fields=result.field_summary.shape)
        print(f"PASS {name:<7} combinations {counts}   max difference {delta:.5g}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--devices", type=int, nargs="+", default=[0], help="Visible local CUDA indices")
    parser.add_argument("--remote", help="One trusted SSH alias or user@host")
    parser.add_argument("--platform", choices=["windows", "linux", "wsl"], help="Remote operating system")
    parser.add_argument("--port", type=int, help="Optional SSH port")
    parser.add_argument("--remote-device", type=int, help="Remote CUDA ordinal, defaults to 0")
    parser.add_argument("--output", type=Path, help="Save a JSON summary with GPU names and no host names")
    args = parser.parse_args()
    if not args.remote and any(v is not None for v in (args.port, args.platform, args.remote_device)):
        parser.error("Remote settings require --remote")
    if args.remote and not args.platform:
        parser.error("Specify --platform for the selected remote")
    if len(args.devices) + bool(args.remote) > 4:
        parser.error("The smallest diagnostic grids have four combinations. Test at most four GPUs per run.")
    if len(set(args.devices)) != len(args.devices) or min(args.devices) < 0:
        parser.error("Select distinct non-negative CUDA indices")

    import sandevistan as sdv

    remote = None
    if args.remote:
        remote = sdv.RemoteGPU(args.remote, platform=args.platform, device=args.remote_device or 0,
                               port=args.port, timeout=260)
    report = verify(sdv, args.devices, remote)
    print("GPUs", report["ema"]["devices"])
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
