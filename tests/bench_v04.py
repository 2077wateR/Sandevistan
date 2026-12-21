"""Measure the new rolling kernels and the same twenty factors as v0.3."""

import argparse

import torch
import triton

import sandevistan as sdv
from sandevistan import ops_torch, runtime
from sandevistan.partition import StandaloneStage, _partition

from bench_macd import average_cuda_ms
from bench_v03_batch import EAGER, PANEL_FIELDS, SHAPE, build_factors, factor_recipes, make_panel


WARMUP = 3
REPEATS = 10


def _execute_v03_stage(stage, env, shape, device, config):
    if isinstance(stage, StandaloneStage):
        if stage.scalar_input is None:
            x = env[stage.input_gids[0]]
        else:
            x = torch.full((), stage.scalar_input, dtype=torch.float32, device=device).expand(shape)
        return (ops_torch.STANDALONE_OPS[stage.op](x, **stage.attrs).contiguous(),)
    return runtime._execute_stage(stage, env, shape, device, config)


def _compute_v03(factors):
    config = sdv.CompileConfig()
    plan = _partition(factors, config, batch_cross_sections=False)
    return runtime._execute_plan(plan, config, _execute_v03_stage)


def _check(actual, expected, label):
    torch.testing.assert_close(
        actual, expected, rtol=1e-4, atol=1e-5, equal_nan=True, msg=lambda e: f"{label}: {e}",
    )


def _time(fn):
    return average_cuda_ms(fn, warmup=WARMUP, repeats=REPEATS)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="Print the plan and generated fused kernels")
    if parser.parse_args().plan:
        metadata = {key: torch.empty(SHAPE, device="meta") for key in PANEL_FIELDS}
        print(sdv.inspect_plan(build_factors(metadata)))
        return
    if not torch.cuda.is_available():
        raise SystemExit("This benchmark requires CUDA")

    panel = make_panel()
    close = panel["close"]
    print(f"Device: {torch.cuda.get_device_name()}", flush=True)
    print(f"PyTorch {torch.__version__}, Triton {triton.__version__}, [T, N] = {SHAPE}")
    print(f"CUDA events: {WARMUP} warmups, mean of {REPEATS} runs after compilation")
    print("Tolerance: rtol=1e-4, atol=1e-5, equal_nan=True")
    print()
    print("A. rolling_std (ddof=1)")
    for window in (60, 250):
        expr = sdv.rolling_std(close, window)
        def reference():
            return ops_torch.rolling_std(close, window, ddof=1)

        _check(expr.compute(), reference(), f"rolling_std window={window}")
        triton_ms = _time(expr.compute)
        torch_ms = _time(reference)
        print(
            f"window={window:<3}  v0.4 Triton: {triton_ms:8.3f} ms"
            f"  PyTorch unfold: {torch_ms:8.3f} ms  Speedup: {torch_ms / triton_ms:.2f}x",
            flush=True,
        )

    factors = build_factors(panel)
    recipes = factor_recipes(panel, EAGER)
    assert len(factors) == 20 and factors.keys() == recipes.keys()
    batch = sdv.compute(factors)
    old = _compute_v03(factors)
    for name, recipe in recipes.items():
        expected = recipe()
        _check(batch[name], expected, f"v0.4 {name}")
        _check(old[name], expected, f"v0.3 {name}")
    del batch, old, expected

    def eager():
        return [recipe() for recipe in recipes.values()]

    updated_ms = _time(lambda: sdv.compute(factors))
    old_ms = _time(lambda: _compute_v03(factors))
    eager_ms = _time(eager)
    print()
    print("B. Twenty shared OHLCV factors")
    print("Both batch engines agree with eager PyTorch for all factors.")
    print(f"Sandevistan v0.4 batch:       {updated_ms:.3f} ms")
    print(f"Sandevistan v0.3 logic:       {old_ms:.3f} ms  (same fused kernels, PyTorch standalone)")
    print(f"Eager PyTorch one by one:    {eager_ms:.3f} ms")
    print(f"Speedup vs v0.3:             {old_ms / updated_ms:.2f}x")
    print(f"Speedup vs eager PyTorch:    {eager_ms / updated_ms:.2f}x")


if __name__ == "__main__":
    main()
