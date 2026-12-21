"""50,000-bar rolling accuracy, workspace and timing measurements."""

import numpy as np
import torch

import sandevistan as sdv
from sandevistan import rolling_triton


_MIB = 1024**2
_CORR = ("rolling_corr",)
_EXTREMA = ("rolling_max", "ts_argmax")
_EVENTS = ((8191, 0, 1e12), (16403, 1, -1e12), (24823, 2, np.nan),
           (32761, 3, np.inf), (48871, 4, -np.inf))


def _inputs(shape):
    rng = np.random.default_rng(14103)
    x, y = (rng.standard_normal(shape, dtype=np.float32) for _ in range(2))
    for start in range(0, shape[0], 1024):
        block = slice(start, start + 1024)
        y[block] += 0.35 * x[block]
    x += 100
    y += 100
    # Stress cancellation and reanchoring with small moves on a large offset.
    x[:, :12] = 1e6 + 0.1 * (x[:, :12] - 100)
    y[:, :12] = 1e6 + 0.1 * (y[:, :12] - 100)
    for row, col, value in _EVENTS:
        x[row, col] = value
    return x, y


def _sample_errors(x, y, d, operations, gpu):
    t, n = x.shape
    rng = np.random.default_rng(14104)
    days = np.r_[np.arange(d - 1, t, 11), t - 1]
    columns = rng.integers(0, n, size=days.size)
    stressed = np.arange(d - 1, t, 67)
    stressed_columns = np.arange(12)
    days = np.r_[days, np.repeat(stressed, stressed_columns.size)]
    columns = np.r_[columns, np.tile(stressed_columns, stressed.size)]
    for row, col, _ in _EVENTS:
        days = np.r_[days, row + np.asarray([-1, 0, 1, d - 1, d, d + 1])]
        columns = np.r_[columns, np.full(6, col)]

    offsets = days[:, None] + np.arange(1 - d, 1)
    a = x[offsets, columns[:, None]].astype(np.float64)
    valid = np.isfinite(a).all(axis=1)
    if operations == _CORR:
        b = y[offsets, columns[:, None]].astype(np.float64)
        valid &= np.isfinite(b).all(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            a -= a.mean(axis=1, keepdims=True)
            b -= b.mean(axis=1, keepdims=True)
            xx = np.einsum("ij,ij->i", a, a)
            yy = np.einsum("ij,ij->i", b, b)
            xy = np.einsum("ij,ij->i", a, b)
            valid &= (xx > d * 1e-15) & (yy > d * 1e-15)
            references = (np.where(valid, xy / np.sqrt(xx * yy), np.nan),)
        tolerance = 1e-5
    else:
        references = (np.where(valid, a.max(axis=1), np.nan), np.where(valid, a.argmax(axis=1), np.nan))
        tolerance = 0
    errors = []
    device_index = (torch.from_numpy(days).cuda(), torch.from_numpy(columns).cuda())
    for output, expected in zip(gpu, references, strict=True):
        observed = output[device_index].cpu().numpy()
        np.testing.assert_allclose(observed, expected, atol=tolerance, rtol=0, equal_nan=True)
        assert output[:d - 1].isnan().all().item()
        errors.append(float(np.max(np.abs(observed[valid] - expected[valid]))))
    return max(errors), int(valid.sum()), days.size


def _evaluate(operands, operations, d):
    if operations == _CORR:
        roots = (sdv.rolling_corr(*operands, d),)
    else:
        x, = operands
        roots = (sdv.rolling_max(x, d), sdv.ts_argmax(x, d))
    return sdv.compute(roots)


def bench_rolling(measure):
    """Measure resident and host round-trip execution at d=60 and d=250."""
    t, n = shape = (50_000, 2048)
    x, y = _inputs(shape)
    host_x, host_y = torch.from_numpy(x), torch.from_numpy(y)
    for d in (60, 250):
        for operations, hosts in ((_CORR, (host_x, host_y)), (_EXTREMA, (host_x,))):
            mode = f"{'+'.join(operations)}-d{d}"
            print(f"C Sandevistan {mode}, T={t}, N={n}", flush=True)
            device = tuple(panel.cuda() for panel in hosts)
            baseline = torch.cuda.memory_allocated()
            resident = measure(lambda: _evaluate(device, operations, d), retain=True)
            gpu = resident.pop("output")
            output_mib = (torch.cuda.memory_allocated() - baseline) / _MIB
            workspace_mib = max(0.0, resident["peak_mib"] - output_mib)
            error, finite, tested = _sample_errors(x, y, d, operations, gpu)
            del device, gpu
            notes = f"NumPy FP64: {tested:,} sampled windows ({finite:,} finite); warm-up bars and nonfinite windows checked."
            if operations == _EXTREMA:
                full_bytes = ((t - 1) // d) * d * n * 13  # One FP32 value, int64 index and bool per cell.
                payload = rolling_triton.extrema_scratch_bytes(shape, d, operations)
                assert workspace_mib <= 64, (d, workspace_mib)
                notes += (f" Suffix peak {workspace_mib:.2f} MiB, payload {payload / _MIB:.2f} MiB, "
                          f"vs v1.4 unchunked theoretical {full_bytes / _MIB:.2f} MiB. "
                          "Value and earliest-index errors are both zero.")
            else:
                notes += f" FP64 reanchored moments; measured workspace {workspace_mib:.2f} MiB."

            def roundtrip():
                inputs = tuple(panel.cuda() for panel in hosts)
                return tuple(out.cpu() for out in _evaluate(inputs, operations, d))

            e2e = measure(roundtrip)
            assert resident["binaries"] == e2e["binaries"] == 1
            assert resident["spills"] == e2e["spills"] == 0
            assert resident["timed_jit"] == e2e["timed_jit"] == e2e["warm_jit"] == 0
            if d != 60:
                assert resident["warm_jit"] == 0
            yield dict(
                track="C", engine="Sandevistan", mode=mode, T=t, N=n, d=d,
                compile_s=resident["compile_s"], compute_s=resident["median_s"], compute_std_s=resident["std_s"],
                compute_trials=len(resident["samples"]), compute_samples=resident["samples"],
                e2e_s=e2e["median_s"], e2e_std_s=e2e["std_s"], e2e_trials=len(e2e["samples"]),
                e2e_samples=e2e["samples"], mem_mib=resident["peak_mib"], mem_type="VRAM",
                e2e_mem_mib=e2e["peak_mib"], binaries=resident["binaries"], spills=0,
                max_err=error, status="OK", notes=notes,
            )
