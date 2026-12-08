"""Compare batch fusion, individual fusion, and eager PyTorch for 20 factors."""

import argparse
from types import SimpleNamespace

import torch
import triton

import sandevistan as sdv
from sandevistan import ops_torch
from sandevistan.codegen import _KERNEL_CACHE

from bench_macd import average_cuda_ms
from bench_v02 import torch_ema


SHAPE = (2000, 4096)
PANEL_FIELDS = ("open", "high", "low", "close", "volume")
EAGER = SimpleNamespace(
    ema=torch_ema,
    rolling_mean=ops_torch.rolling_mean,
    rolling_std=ops_torch.rolling_std,
    cs_demean=ops_torch.cs_demean,
    cs_rank=ops_torch.cs_rank,
    cs_zscore=ops_torch.cs_zscore,
)


def make_panel():
    generator = torch.Generator(device="cuda").manual_seed(3020)
    opening = 10 + 2 * torch.rand(SHAPE, device="cuda", generator=generator)
    close = opening + torch.randn(SHAPE, device="cuda", generator=generator)
    high = torch.maximum(opening, close) + torch.rand(SHAPE, device="cuda", generator=generator)
    low = torch.minimum(opening, close) - torch.rand(SHAPE, device="cuda", generator=generator)
    volume = 100 + 1000 * torch.rand(SHAPE, device="cuda", generator=generator)
    return dict(zip(PANEL_FIELDS, (opening, high, low, close, volume)))


def factor_recipes(panel, ops):
    opening, high, low, close, volume = (panel[key] for key in PANEL_FIELDS)
    eps = 1e-6

    def macd(fast, signal):
        dif = ops.ema(close, fast) - ops.ema(close, 26)
        vol = ops.rolling_std(close, 20, 1)
        return ops.cs_zscore((dif - ops.ema(dif, signal)) / (vol + eps))

    def mean_deviation(window):
        mean = ops.rolling_mean(close, window)
        return ops.cs_zscore((close - mean) / (ops.rolling_std(close, 20, 1) + eps))

    def range_impulse(window):
        spread = high - low
        typical_range = ops.rolling_mean(spread, 20)
        rel_volume = volume / (ops.rolling_mean(volume, window) + eps)
        return ops.cs_demean(spread / (typical_range + eps) * rel_volume)

    def pressure_rank(weight):
        return ops.cs_rank((high - low) * weight + volume * 0.001)

    def trend_gap(span):
        return ops.cs_demean(ops.ema(close, span) - ops.ema(opening, span))

    recipes = {}
    for fast, signal in ((5, 7), (8, 9), (12, 11), (16, 13)):
        recipes[f"macd_{fast}_26_{signal}"] = lambda fast=fast, signal=signal: macd(fast, signal)
    for window in (8, 16, 24, 32):
        recipes[f"mean_deviation_{window}"] = lambda window=window: mean_deviation(window)
        recipes[f"range_impulse_{window}"] = lambda window=window: range_impulse(window)
    for weight in (1, 2, 3, 4):
        recipes[f"pressure_rank_{weight}"] = lambda weight=weight: pressure_rank(weight)
    for span in (5, 8, 12, 16):
        recipes[f"trend_gap_{span}"] = lambda span=span: trend_gap(span)
    return recipes


def build_factors(panel):
    leaves = {key: sdv.shift(tensor, 0) for key, tensor in panel.items()}
    return {key: recipe() for key, recipe in factor_recipes(leaves, sdv).items()}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="Print the plan and generated kernels")
    if parser.parse_args().plan:
        metadata = {key: torch.empty(SHAPE, device="meta") for key in PANEL_FIELDS}
        print(sdv.inspect_plan(build_factors(metadata)))
        return
    if not torch.cuda.is_available():
        raise SystemExit("This benchmark requires CUDA")

    panel = make_panel()
    factors = build_factors(panel)
    recipes = factor_recipes(panel, EAGER)
    assert len(factors) == 20
    assert factors.keys() == recipes.keys()

    batch = sdv.compute(factors)
    batch_binaries = tuple(binary for entry in _KERNEL_CACHE.values() for binary in entry.binaries)
    for name, result in batch.items():
        expected = recipes[name]()
        torch.testing.assert_close(result, expected, rtol=1e-4, atol=1e-5, equal_nan=True, msg=lambda e: f"{name}: {e}")
        torch.testing.assert_close(sdv.compute(factors[name]), expected, rtol=1e-4, atol=1e-5, equal_nan=True)
    del batch, result, expected

    def compute_individually():
        return [sdv.compute(expr) for expr in factors.values()]

    def eager_individually():
        return [recipe() for recipe in recipes.values()]

    warmup, repeats = 3, 10
    combined = average_cuda_ms(lambda: sdv.compute(factors), warmup=warmup, repeats=repeats)
    individual = average_cuda_ms(compute_individually, warmup=warmup, repeats=repeats)
    eager = average_cuda_ms(eager_individually, warmup=warmup, repeats=repeats)
    print(f"Device: {torch.cuda.get_device_name()}")
    print(f"PyTorch {torch.__version__}, Triton {triton.__version__}, [T, N] = {SHAPE}")
    print("Factors: 20 over shared open, high, low, close, and volume")
    print(f"CUDA events: {warmup} warmups, mean of {repeats} runs after compilation")
    print("Batch and individual outputs agree with eager PyTorch (rtol=1e-4, atol=1e-5, equal_nan=True)")
    print(f"Batch kernels with register spills: {sum(binary.n_spills != 0 for binary in batch_binaries)}/{len(batch_binaries)}")
    print(f"Sandevistan v0.3 batch:       {combined:.3f} ms")
    print(f"Sandevistan one by one:      {individual:.3f} ms")
    print(f"Eager PyTorch one by one:    {eager:.3f} ms")
    print(f"Speedup vs one by one:       {individual / combined:.2f}x")
    print(f"Speedup vs eager PyTorch:    {eager / combined:.2f}x")


if __name__ == "__main__":
    main()
