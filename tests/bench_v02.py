"""Benchmark the v0.2 branched factor against eager CUDA PyTorch."""

import torch
import triton

import sandevistan as sdv
from sandevistan.ops_torch import cs_zscore, rolling_std

from bench_macd import average_cuda_ms


def build_factor(close):
    dif = sdv.ema(close, 12) - sdv.ema(close, 26)
    dea = sdv.ema(dif, 9)
    vol = sdv.rolling_std(dif, 20)
    return sdv.cs_zscore((dif - dea) / (vol + 1e-6))


def torch_ema(x, span):
    alpha = 2.0 / (span + 1.0)
    state = torch.zeros_like(x[0], dtype=torch.float64)
    counts = torch.zeros_like(x[0], dtype=torch.int64)
    output = torch.empty_like(x)
    for row, dest in zip(x.double().unbind(), output.unbind()):
        valid = row.isfinite()
        warming = counts < span
        counts = counts + (valid & warming)
        seed = torch.where(counts == span, (state + row) / span, state + row)
        state = torch.where(valid, torch.where(warming, seed, (row - state) * alpha + state), state)
        dest.copy_(torch.where(counts >= span, state, torch.nan))
    return output


def torch_factor(close):
    dif = torch_ema(close, 12) - torch_ema(close, 26)
    dea = torch_ema(dif, 9)
    vol = rolling_std(dif, 20, ddof=1)
    return cs_zscore((dif - dea) / (vol + 1e-6))


@torch.no_grad()
def main():
    if not torch.cuda.is_available():
        raise SystemExit("This benchmark requires CUDA")
    generator = torch.Generator(device="cuda").manual_seed(120269)
    close = torch.randn((2000, 4096), device="cuda", generator=generator) * 10 + 100
    factor = build_factor(close)
    torch.testing.assert_close(factor.compute(), torch_factor(close), rtol=1e-4, atol=1e-5, equal_nan=True)

    warmup, repeats = 3, 10
    hybrid = average_cuda_ms(factor.compute, warmup=warmup, repeats=repeats)
    eager = average_cuda_ms(lambda: torch_factor(close), warmup=warmup, repeats=repeats)
    print(f"Device: {torch.cuda.get_device_name()}")
    print(f"PyTorch {torch.__version__}, Triton {triton.__version__}, [T, N] = {tuple(close.shape)}")
    print("Factor: cs_zscore((dif - ema(dif, 9)) / (rolling_std(dif, 20) + 1e-6))")
    print("dif = ema(close, 12) - ema(close, 26)")
    print(f"CUDA events: {warmup} warmups, mean of {repeats} runs per implementation")
    print("Output agrees with eager PyTorch (rtol=1e-4, atol=1e-5, equal_nan=True)")
    print(f"Sandevistan v0.2:           {hybrid:.3f} ms")
    print(f"Eager PyTorch:              {eager:.3f} ms")
    print(f"Speedup (eager / hybrid):   {eager / hybrid:.2f}x")


if __name__ == "__main__":
    main()
