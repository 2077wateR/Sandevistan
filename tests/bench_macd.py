"""Compare fused MACD with separate Triton EMAs and PyTorch arithmetic."""

import torch
import triton
import triton.language as tl

import sandevistan as sdv


@triton.jit
def standalone_ema(x_ptr, y_ptr, T, N, period, alpha: tl.float64, BLOCK_N: tl.constexpr):
    cols = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = cols < N
    state = tl.full((BLOCK_N,), 0.0, tl.float64)
    count = tl.full((BLOCK_N,), 0, tl.int32)
    for t in range(T):
        offset = t.to(tl.int64) * N + cols
        x = tl.load(x_ptr + offset, mask=mask, other=0.0).to(tl.float64)
        valid = tl.abs(x) < float("inf")
        warming = count < period
        count += (valid & warming).to(tl.int32)
        summed = state + x
        seed = tl.where(count == period, summed / period.to(tl.float64), summed)
        candidate = tl.where(warming, seed, (x - state) * alpha + state)
        state = tl.where(valid, candidate, state)
        tl.store(y_ptr + offset, tl.where(count >= period, state, float("nan")), mask=mask)


def ema(x, span):
    t, n = x.shape
    out = torch.empty_like(x, dtype=torch.float64)
    standalone_ema[(triton.cdiv(n, 128),)](
        x, out, t, n, span, 2.0 / (span + 1.0), BLOCK_N=128, enable_fp_fusion=False,
    )
    return out


def unfused_macd(close):
    dif = ema(close, 12) - ema(close, 26)
    return (2 * (dif - ema(dif, 9))).float()


def average_cuda_ms(fn, warmup=3, repeats=10):
    for _ in range(warmup):
        fn()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / repeats


def main():
    if not torch.cuda.is_available():
        raise SystemExit("This benchmark requires CUDA")

    generator = torch.Generator(device="cuda").manual_seed(120269)
    close = torch.randn((2000, 4096), generator=generator, device="cuda") * 10 + 100
    dif = sdv.ema(close, 12) - sdv.ema(close, 26)
    expr = 2 * (dif - sdv.ema(dif, 9))
    torch.testing.assert_close(expr.compute(), unfused_macd(close), rtol=1e-4, atol=1e-5, equal_nan=True)

    fused = average_cuda_ms(expr.compute)
    unfused = average_cuda_ms(lambda: unfused_macd(close))
    print(f"Device: {torch.cuda.get_device_name()}")
    print(f"PyTorch {torch.__version__}, Triton {triton.__version__}, [T, N] = {tuple(close.shape)}")
    print(f"Fused MACD:   {fused:.3f} ms (1 kernel)")
    print(f"Unfused MACD: {unfused:.3f} ms (separate EMA, arithmetic, and output cast)")
    print(f"Speedup: {unfused / fused:.2f}x")


if __name__ == "__main__":
    main()
