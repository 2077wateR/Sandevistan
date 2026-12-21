"""Benchmark streamed parameter search on the same OHLCV panel as v0.4."""

import argparse

import torch
import triton

import sandevistan as sdv
from sandevistan.codegen import _KERNEL_CACHE
from sandevistan.eval import _daily_pearson, _daily_spearman, _summarize
from bench_macd import average_cuda_ms
from bench_v02 import torch_ema
from bench_v03_batch import SHAPE, make_panel


WARMUP = 3
REPEATS = 10
SLICES = {"all": (0, 2000), "bull": (0, 700), "bear": (700, 1400)}


def build_factor(x, fast, slow, signal, *, mixed=False):
    dif = sdv.ema(x, fast) - sdv.ema(x, slow)
    macd = 2 * (dif - sdv.ema(dif, signal))
    if mixed:
        return sdv.cs_zscore(macd / (sdv.rolling_std(dif, 20) + 1e-6))
    return macd


def parameters(count):
    return {"fast": [5 + k % 12 for k in range(count)],
            "slow": [21 + k // 12 for k in range(count)],
            "signal": [5 + k % 7 for k in range(count)]}


def _results(factor_fns, returns, *, ranked):
    p, t = len(factor_fns), returns.shape[0]
    daily_ic = torch.empty((p, t), device=returns.device, dtype=torch.float32)
    daily_rank = torch.empty_like(daily_ic) if ranked else None
    for index, evaluate in enumerate(factor_fns):
        panel = evaluate()[None]
        _daily_pearson(panel, returns, daily_ic[index:index + 1])
        if ranked:
            _daily_spearman(panel, returns, daily_rank[index:index + 1])
        del panel
    return daily_ic, daily_rank, _summarize(daily_ic, SLICES), (
        _summarize(daily_rank, SLICES) if ranked else None
    )


def _eager_factor(x, fast, slow, signal):
    dif = torch_ema(x, fast) - torch_ema(x, slow)
    return 2 * (dif - torch_ema(dif, signal))


def _measure(fn, device):
    ms = average_cuda_ms(fn, warmup=WARMUP, repeats=REPEATS)
    before = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    result = fn()
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device) - before
    del result
    return ms, peak / (1024 ** 2)


def _case(x, returns, *, count, chunk, mixed):
    p = parameters(count)
    expr = build_factor(x, *(sdv.param(name) for name in p), mixed=mixed)
    values = list(zip(*p.values()))
    factors = [build_factor(x, *v, mixed=mixed) for v in values]

    def batch():
        return sdv.grid_search(
            expr, p, returns, metrics=("ic", "rank_ic") if mixed else ("ic",),
            slices=SLICES, param_chunk_size=chunk,
        )

    def sequential():
        return _results([factor.compute for factor in factors], returns, ranked=mixed)

    expected = sequential()
    actual = batch()
    torch.testing.assert_close(actual.daily_ic, expected[0], rtol=1e-4, atol=1e-5, equal_nan=True)
    if mixed:
        torch.testing.assert_close(actual.daily_rank_ic, expected[1], rtol=1e-4, atol=1e-5, equal_nan=True)
    del expected, actual

    ms_batch, mem_batch = _measure(batch, x.device)
    ms_seq, mem_seq = _measure(sequential, x.device)
    print(f"Grid search:           {ms_batch:9.3f} ms   peak increase {mem_batch:.1f} MiB", flush=True)
    print(f"Sandevistan loop:      {ms_seq:9.3f} ms   peak increase {mem_seq:.1f} MiB", flush=True)
    print(f"Speedup vs loop:       {ms_seq / ms_batch:9.2f}x", flush=True)

    if not mixed:
        eager_fns = [lambda v=v: _eager_factor(x, *v) for v in values[:16]]
        def eager():
            return _results(eager_fns, returns, ranked=False)

        eager_ic, *_ = eager()
        compare = sdv.grid_search(expr, {k: v[:16] for k, v in p.items()}, returns)
        torch.testing.assert_close(compare.daily_ic, eager_ic, rtol=1e-4, atol=1e-5, equal_nan=True)
        del eager_ic, compare, _
        eager_16, _ = _measure(eager, x.device)
        projected = eager_16 * count / 16
        print(f"Eager PyTorch (16):    {eager_16:9.3f} ms", flush=True)
        print(f"Eager PyTorch ({count}, projected linearly): {projected:.3f} ms", flush=True)
        print(f"Speedup vs projected eager: {projected / ms_batch:.2f}x", flush=True)

    kernels = [
        binary for entry in _KERNEL_CACHE.values()
        if "pid_b = tl.program_id(1)" in entry.source_code for binary in entry.binaries
    ]
    print(f"2D generated binaries with register spills: {sum(binary.n_spills != 0 for binary in kernels)}/{len(kernels)}", flush=True)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--case", choices=("a", "b", "both"), default="both")
    args = parser.parse_args()
    if args.plan:
        x = torch.empty(SHAPE, device="meta")
        placeholders = [sdv.param(name) for name in parameters(1)]
        print("A. Parameterized MACD\n")
        print(sdv.inspect_plan(build_factor(x, *placeholders)))
        print("\nB. Parameterized mixed factor\n")
        print(sdv.inspect_plan(build_factor(x, *placeholders, mixed=True)))
        return

    if not torch.cuda.is_available():
        raise SystemExit("This benchmark requires CUDA")
    close = make_panel()["close"]
    returns = torch.full_like(close, torch.nan)
    returns[:-5] = close[5:] / close[:-5] - 1
    print(f"Device: {torch.cuda.get_device_name()}", flush=True)
    print(f"PyTorch {torch.__version__}, Triton {triton.__version__}, [T, N] = {SHAPE}", flush=True)
    print(f"CUDA-event timing: warmup={WARMUP}, repeats={REPEATS}", flush=True)
    if args.case in ("a", "both"):
        print("\nA. MACD, P=256, chunk=16, IC, three slices", flush=True)
        _case(close, returns, count=256, chunk=16, mixed=False)
    if args.case in ("b", "both"):
        print("\nB. Mixed factor, P=128, chunk=16, IC and RankIC, three slices", flush=True)
        _case(close, returns, count=128, chunk=16, mixed=True)


if __name__ == "__main__":
    main()
