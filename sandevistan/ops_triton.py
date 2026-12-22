"""Rolling windows and row-wise CUDA reductions."""

import struct
from threading import Lock

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .epilogue import EPILOGUE_ARGS, IDENTITY_EPILOGUE, _finish, _finish_as


_ROLLING_LOCK = Lock()
_ROW_LOCK = Lock()
_MEAN_EPILOGUE_ARGS = tuple(f"mean_{name}" for name in EPILOGUE_ARGS)


@triton.jit
def _accumulate(total, residual, value):
    # Error-free two-sum update. The residual retains increments that round
    # away while a large sample is still in the window.
    updated = total + value
    delta = updated - total
    error = (total - (updated - delta)) + (value - delta)
    return updated, residual + error


@triton.jit
def _float32_sqrt(variance):
    # A float32 output only needs a float32 mantissa. Scale before casting
    # so squaring a very large or very small input does not narrow its range.
    high = variance > 2.0**126
    low = variance < 2.0**-126
    scale = tl.where(high, tl.full((), 2.0**-160, tl.float64), tl.where(low, tl.full((), 2.0**192, tl.float64), 1.0))
    unscale = tl.where(high, 2.0**80, tl.where(low, 2.0**-96, 1.0))
    return tl.sqrt((variance * scale).to(tl.float32)) * unscale


@triton.jit
def _compensated_variance(total, total_err, square, square_err, w, inv_w, inv_dof):
    total_sq = total * total
    numerator = tl.fma(square, w, -total_sq)
    error = square_err * w - tl.fma(total, total, -total_sq) - total_err * (2.0 * total + total_err)
    return (numerator + error) * inv_w * inv_dof


@triton.jit
def _rolling_pass(
    in_ptr, out_ptr, mean_ptr, T, N, window, ddof, lag, epilogue, mean_epilogue, BLOCK_N: tl.constexpr,
    STD: tl.constexpr, BOTH: tl.constexpr, COMPENSATED: tl.constexpr,
):
    cols = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = cols < N
    w = window.to(tl.float64)
    inv_w = 1.0 / w
    total = tl.zeros((BLOCK_N,), tl.float64)
    nan_count = tl.zeros((BLOCK_N,), tl.int32)
    if COMPENSATED:
        total_err = tl.zeros((BLOCK_N,), tl.float64)
    else:
        largest = tl.zeros((BLOCK_N,), tl.float64)
        uncertain = tl.zeros((BLOCK_N,), tl.int1)
        # Leave headroom for accumulation error before it approaches the
        # float32 output tolerance. Columns with cancellation get replayed.
        roundoff_limit = T.to(tl.float64) * 1e-9
    if STD:
        inv_dof = 1.0 / (window - ddof).to(tl.float64)
        anchor = tl.zeros((BLOCK_N,), tl.float64)
        has_anchor = tl.zeros((BLOCK_N,), tl.int1)
        square = tl.zeros((BLOCK_N,), tl.float64)
        previous = tl.zeros((BLOCK_N,), tl.float32)
        last_change = tl.zeros((BLOCK_N,), tl.int64)
        if COMPENSATED:
            square_err = tl.zeros((BLOCK_N,), tl.float64)
    if not STD or (BOTH and COMPENSATED):
        pos_inf_count = tl.zeros((BLOCK_N,), tl.int32)
        neg_inf_count = tl.zeros((BLOCK_N,), tl.int32)
    if BOTH and COMPENSATED:
        raw_total = tl.zeros((BLOCK_N,), tl.float64)
        raw_err = tl.zeros((BLOCK_N,), tl.float64)
        raw_square = tl.zeros((BLOCK_N,), tl.float64)
        raw_square_err = tl.zeros((BLOCK_N,), tl.float64)

    for t in range(T - lag):
        row = t.to(tl.int64)
        offset = row * N + cols
        x = tl.load(in_ptr + offset, mask=mask, other=0.0)
        old = tl.load(in_ptr + offset - window * N, mask=mask & (row >= window), other=0.0)
        magnitude = tl.abs(x)
        x_finite = magnitude < float("inf")
        old_finite = tl.abs(old) < float("inf")
        if not STD or (BOTH and COMPENSATED):
            pos_inf_count += (x == float("inf")).to(tl.int32) - (old == float("inf")).to(tl.int32)
            neg_inf_count += (x == -float("inf")).to(tl.int32) - (old == -float("inf")).to(tl.int32)
        if BOTH:
            if COMPENSATED:
                # After an extreme price-level change, adding the old anchor
                # back can erase the mean even with compensated differences.
                raw_old = tl.where(old_finite, old.to(tl.float64), 0.0)
                raw_new = tl.where(x_finite, x.to(tl.float64), 0.0)
                raw_total, raw_err = _accumulate(raw_total, raw_err, -raw_old)
                raw_total, raw_err = _accumulate(raw_total, raw_err, raw_new)
                # Float32 inputs square exactly in FP64 before accumulation.
                raw_square, raw_square_err = _accumulate(raw_square, raw_square_err, -(raw_old * raw_old))
                raw_square, raw_square_err = _accumulate(raw_square, raw_square_err, raw_new * raw_new)
            else:
                uncertain |= magnitude == float("inf")

        if STD:
            x64 = x.to(tl.float64)
            anchor = tl.where(~has_anchor & x_finite, x64, anchor)
            has_anchor = has_anchor | x_finite
            incoming = tl.where(x_finite, x64 - anchor, 0.0)
            outgoing = tl.where((row >= window) & old_finite, old.to(tl.float64) - anchor, 0.0)
            nan_count += (~x_finite).to(tl.int32) - (~old_finite).to(tl.int32)
            new_sq = incoming * incoming
            old_sq = outgoing * outgoing
            if COMPENSATED:
                square, square_err = _accumulate(square, square_err, -old_sq)
                square, square_err = _accumulate(square, square_err, new_sq)
                square_err += tl.fma(incoming, incoming, -new_sq) - tl.fma(outgoing, outgoing, -old_sq)
            else:
                square += new_sq - old_sq
                largest = tl.maximum(largest, new_sq)
            last_change = tl.where(x == previous, last_change, row)
            previous = x
        else:
            incoming = tl.where(x_finite, x.to(tl.float64), 0.0)
            outgoing = tl.where(old_finite, old.to(tl.float64), 0.0)
            nan_count += (x != x).to(tl.int32) - (old != old).to(tl.int32)
            if not COMPENSATED:
                largest = tl.maximum(largest, tl.abs(incoming))

        if COMPENSATED:
            total, total_err = _accumulate(total, total_err, -outgoing)
            total, total_err = _accumulate(total, total_err, incoming)
        else:
            total += incoming - outgoing

        ready = (row >= window - 1) & (nan_count == 0)
        if STD:
            constant = row - last_change >= window - 1
            if COMPENSATED:
                # W * sum(d²) - sum(d)², including the low components.
                variance = _compensated_variance(total, total_err, square, square_err, w, inv_w, inv_dof)
                if BOTH:
                    raw_mean = (raw_total + raw_err) * inv_w
                    raw_variance = _compensated_variance(
                        raw_total, raw_err, raw_square, raw_square_err, w, inv_w, inv_dof,
                    )
                    # Use the better-conditioned origin once large prices
                    # have left the window and only a small regime remains.
                    variance = tl.where(tl.abs(raw_mean) < tl.abs(anchor) * 0.125, raw_variance, variance)
            else:
                variance = tl.fma(-total, total * inv_w, square) * inv_dof
                uncertain |= ready & ~constant & (variance <= largest * roundoff_limit)
            value = tl.where(constant, 0.0, _float32_sqrt(tl.maximum(variance, 0.0)))
        else:
            if COMPENSATED:
                value = (total + total_err) * inv_w
            else:
                value = total * inv_w
                finite_window = (pos_inf_count == 0) & (neg_inf_count == 0)
                uncertain |= ready & finite_window & (largest > 0.0) & (tl.abs(value) <= largest * roundoff_limit)
            value = tl.where(pos_inf_count > 0, float("inf"), value)
            value = tl.where(neg_inf_count > 0, -float("inf"), value)
            value = tl.where((pos_inf_count > 0) & (neg_inf_count > 0), float("nan"), value)
        out = tl.where(ready, value, float("nan"))
        store_offset = offset + lag * N
        tl.store(out_ptr + store_offset, _finish(out, epilogue[0], epilogue[1], epilogue[2]), mask=mask)
        if BOTH:
            if COMPENSATED:
                mean = (raw_total + raw_err) * inv_w
                mean = tl.where(pos_inf_count > 0, float("inf"), mean)
                mean = tl.where(neg_inf_count > 0, -float("inf"), mean)
                complete = (row >= window - 1) & (nan_count == pos_inf_count + neg_inf_count)
                complete &= (pos_inf_count == 0) | (neg_inf_count == 0)
            else:
                mean = tl.fma(total, inv_w, anchor)
                scale = tl.maximum(anchor * anchor, largest)
                uncertain |= ready & (scale > 0) & (mean * mean <= scale * roundoff_limit * roundoff_limit)
                complete = ready
            mean = tl.where(complete, mean, float("nan"))
            tl.store(mean_ptr + store_offset, _finish(mean, mean_epilogue[0], mean_epilogue[1], mean_epilogue[2]), mask=mask)

    if not COMPENSATED:
        return tl.sum((uncertain & mask).to(tl.int32), 0) > 0


@triton.jit
def _rolling_double(
    src, dst, mean_dst, T, N, window, ddof, lag, epilogue, mean_epilogue,
    BLOCK_N: tl.constexpr, STD: tl.constexpr, BOTH: tl.constexpr, state=None, begin=0,
):
    # Use the same origin and summation order for each complete window,
    # independent of how much warmup preceded the current date block.
    blocks = tl.cdiv(N, BLOCK_N)
    index = tl.program_id(0).to(tl.int64)
    rows = tl.num_programs(0) // blocks
    row = index // blocks
    cols = (index % blocks) * BLOCK_N + tl.arange(0, BLOCK_N)
    batch = tl.program_id(1).to(tl.int64)
    offset = (batch * rows + row) * N + cols
    # The prefix is context only. Do not allocate or write its outputs.
    source_row = T - rows + row
    mask = cols < N
    if source_row < window - 1 + lag:
        tl.store(dst + offset, float("nan"), mask)
        if BOTH:
            tl.store(mean_dst + offset, float("nan"), mask)
        return

    start = (batch * T + source_row - (window - 1 + lag)) * N + cols
    total = tl.zeros((BLOCK_N,), tl.float64)
    residual = tl.zeros((BLOCK_N,), tl.float64)
    if STD:
        origin = tl.load(src + start, mask, 0.)
        square = tl.zeros((BLOCK_N,), tl.float64)
        square_err = tl.zeros((BLOCK_N,), tl.float64)
        centered = tl.zeros((BLOCK_N,), tl.float64)
        center_err = tl.zeros((BLOCK_N,), tl.float64)
    if BOTH or not STD:
        positive = tl.zeros((BLOCK_N,), tl.int1)
        negative = tl.zeros((BLOCK_N,), tl.int1)
    if state is not None:
        base = state + start
        stride = T * N
        if begin > 0:
            if STD:
                centered = tl.load(base, mask, 0.)
                center_err = tl.load(base + stride, mask, 0.)
                square = tl.load(base + 2 * stride, mask, 0.)
                square_err = tl.load(base + 3 * stride, mask, 0.)
            else:
                total = tl.load(base, mask, 0.)
                residual = tl.load(base + stride, mask, 0.)
                positive = tl.load(base + 2 * stride, mask, 0.) != 0.
                negative = tl.load(base + 3 * stride, mask, 0.) != 0.
    for i in range(begin, window):
        x = tl.load(src + start + i * N, mask, 0.)
        if BOTH or not STD:
            positive |= x == float("inf")
            negative |= x == -float("inf")
            total, residual = _accumulate(total, residual, tl.where(tl.abs(x) == float("inf"), 0., x))
        if STD:
            delta = x - origin
            centered, center_err = _accumulate(centered, center_err, delta)
            product = delta * delta
            square, square_err = _accumulate(square, square_err, product)
            square_err += tl.fma(delta, delta, -product)
    if state is not None:
        if STD:
            tl.store(base, centered, mask)
            tl.store(base + stride, center_err, mask)
            tl.store(base + 2 * stride, square, mask)
            tl.store(base + 3 * stride, square_err, mask)
        else:
            tl.store(base, total, mask)
            tl.store(base + stride, residual, mask)
            tl.store(base + 2 * stride, positive.to(tl.float64), mask)
            tl.store(base + 3 * stride, negative.to(tl.float64), mask)
    w = window.to(tl.float64)
    if BOTH or not STD:
        mean = libdevice.div_rn(total + residual, w)
        mean = tl.where(positive, float("inf"), tl.where(negative, -float("inf"), mean))
        mean = tl.where((positive & negative) | libdevice.isnan(total), float("nan"), mean)
        if not STD and window == 1:
            # The static one-bar mean preserves the original value and signed zero.
            mean = tl.load(src + start, mask, 0.)
        if BOTH:
            tl.store(mean_dst + offset, _finish_as(mean, mean_epilogue[0], mean_epilogue[1],
                                                   mean_epilogue[2], tl.float64), mask)
    if STD:
        variance = _compensated_variance(centered, center_err, square, square_err, w, 1. / w,
                                         1. / (window - ddof).to(tl.float64))
        value = tl.where(variance < 0., 0., libdevice.sqrt_rn(variance))
    else:
        value = mean
    tl.store(dst + offset, _finish_as(value, epilogue[0], epilogue[1], epilogue[2], tl.float64), mask)


@triton.jit(
    do_not_specialize=("T", "N", "window", "ddof", "lag", *EPILOGUE_ARGS, *_MEAN_EPILOGUE_ARGS),
    do_not_specialize_on_alignment=("in_ptr", "out_ptr", "mean_ptr"),
)
def _rolling_kernel(
    in_ptr, out_ptr, mean_ptr, T: tl.int64, N: tl.int64, window: tl.int64, ddof: tl.int64, lag: tl.int64,
    epilogue_scale: tl.float64, epilogue_bias: tl.float64, epilogue_flags: tl.int32,
    mean_epilogue_scale: tl.float64, mean_epilogue_bias: tl.float64, mean_epilogue_flags: tl.int32,
    BLOCK_N: tl.constexpr, STD: tl.constexpr, BOTH: tl.constexpr,
):
    epilogue = (epilogue_scale, epilogue_bias, epilogue_flags)
    mean_epilogue = (mean_epilogue_scale, mean_epilogue_bias, mean_epilogue_flags)
    if out_ptr.dtype.element_ty == tl.float64:
        _rolling_double(in_ptr, out_ptr, mean_ptr, T, N, window, ddof, lag, epilogue, mean_epilogue,
                        BLOCK_N, STD, BOTH)
    else:
        start = tl.program_id(1).to(tl.int64) * T * N
        in_ptr += start
        out_ptr += start
        if BOTH:
            mean_ptr += start
        cols = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
        for row in range(lag):
            offset = row.to(tl.int64) * N + cols
            tl.store(out_ptr + offset, float("nan"), mask=cols < N)
            if BOTH:
                tl.store(mean_ptr + offset, float("nan"), mask=cols < N)
        retry = _rolling_pass(in_ptr, out_ptr, mean_ptr, T, N, window, ddof, lag, epilogue, mean_epilogue,
                              BLOCK_N, STD, BOTH, False)
        if retry:
            _rolling_pass(in_ptr, out_ptr, mean_ptr, T, N, window, ddof, lag, epilogue, mean_epilogue,
                          BLOCK_N, STD, BOTH, True)


@triton.jit
def _reduce_cached_row(src, dst, N, scale, bias, flags, ZSCORE: tl.constexpr):
    # Keep a medium-width row in registers across the reduction passes.
    # Other widths still use the bounded tiled reduction.
    cols = tl.arange(0, 4096).to(tl.int64)
    mask = cols < N
    values = tl.load(src + cols, mask=mask, other=float("nan")).to(tl.float64)
    valid = values == values
    count = tl.sum(valid.to(tl.int32), 0)
    mean = libdevice.div_rn(
        tl.sum(tl.where(valid, values, 0.0), 0), tl.maximum(count, 1).to(tl.float64),
    )
    centered = values - mean
    if ZSCORE:
        squares = tl.where(valid, centered * centered, 0.0)
        std = tl.sqrt(tl.sum(squares, 0) / tl.maximum(count - 1, 1).to(tl.float64))
        row_valid = (count >= 2) & (std > 0.0) & (std < float("inf"))
        inv_std = 1.0 / tl.where(row_valid, std, 1.0)
        centered = tl.where(row_valid, centered * inv_std, float("nan"))
    tl.store(dst + cols, _finish_as(centered, scale, bias, flags, dst.dtype.element_ty), mask=mask)


@triton.jit(
    do_not_specialize=("N", *EPILOGUE_ARGS),
    do_not_specialize_on_alignment=("in_ptr", "out_ptr"),
)
def _cross_section_kernel(
    in_ptr, out_ptr, N: tl.int64, epilogue_scale: tl.float64, epilogue_bias: tl.float64, epilogue_flags: tl.int32,
    BLOCK_N: tl.constexpr, BATCHED: tl.constexpr, ZSCORE: tl.constexpr, DOUBLE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if BATCHED:
        DTYPE: tl.constexpr = tl.float64 if DOUBLE else tl.float32
        batch = tl.program_id(1)
        stride = tl.num_programs(1)
        src = tl.load(in_ptr + batch).to(tl.pointer_type(DTYPE))
        dst = tl.load(in_ptr + stride + batch).to(tl.pointer_type(DTYPE))
        epilogue_scale = tl.load(in_ptr + 2 * stride + batch).to(tl.float64, bitcast=True)
        epilogue_bias = tl.load(in_ptr + 3 * stride + batch).to(tl.float64, bitcast=True)
        epilogue_flags = tl.load(in_ptr + 4 * stride + batch).to(tl.int32)
    else:
        src = in_ptr
        dst = out_ptr
    src += row * N
    dst += row * N
    if (N > BLOCK_N) & (N <= 4096):
        _reduce_cached_row(src, dst, N, epilogue_scale, epilogue_bias, epilogue_flags, ZSCORE)
    else:
        lanes = tl.arange(0, BLOCK_N).to(tl.int64)
        sums = tl.zeros((BLOCK_N,), tl.float64)
        counts = tl.zeros((BLOCK_N,), tl.int32)
        for start in range(0, N, BLOCK_N):
            cols = start + lanes
            x = tl.load(src + cols, mask=cols < N, other=float("nan"))
            valid = x == x
            sums += tl.where(valid, x.to(tl.float64), 0.0)
            counts += valid.to(tl.int32)
        count = tl.sum(counts, 0)
        mean = libdevice.div_rn(tl.sum(sums, 0), tl.maximum(count, 1).to(tl.float64))

        if ZSCORE:
            squares = tl.zeros((BLOCK_N,), tl.float64)
            for start in range(0, N, BLOCK_N):
                cols = start + lanes
                x = tl.load(src + cols, mask=cols < N, other=float("nan"))
                centered = tl.where(x == x, x.to(tl.float64) - mean, 0.0)
                squares += centered * centered
            std = tl.sqrt(tl.sum(squares, 0) / tl.maximum(count - 1, 1).to(tl.float64))
            row_valid = (count >= 2) & (std > 0.0) & (std < float("inf"))
            inv_std = 1.0 / tl.where(row_valid, std, 1.0)

        for start in range(0, N, BLOCK_N):
            cols = start + lanes
            mask = cols < N
            x = tl.load(src + cols, mask=mask, other=float("nan"))
            centered = x.to(tl.float64) - mean
            if ZSCORE:
                centered = tl.where(row_valid, centered * inv_std, float("nan"))
            result = _finish_as(centered, epilogue_scale, epilogue_bias, epilogue_flags, dst.dtype.element_ty)
            tl.store(dst + cols, result, mask=mask)


def _rolling(
    x: torch.Tensor, window: int, ddof: int, *, std: bool, block_n: int, both: bool = False, lag: int = 0,
    epilogue=IDENTITY_EPILOGUE, mean_epilogue=IDENTITY_EPILOGUE, output_rows=None,
):
    t, n = x.shape[-2:]
    rows = output_rows or t
    shape = (*x.shape[:-2], rows, n)
    batch = x.shape[0] if x.ndim == 3 else 1
    if window + lag > t:
        out = x.new_full(shape, torch.nan)
        return (torch.full_like(out, torch.nan), out) if both else out
    if window == 1 and not std and not lag and rows == t and epilogue == IDENTITY_EPILOGUE:
        return x

    out = x.new_empty(shape)
    mean = x.new_empty(shape) if both else None
    with _ROLLING_LOCK, torch.cuda.device(x.device):
        parallel = rows if x.dtype == torch.float64 else 1
        _rolling_kernel[(parallel * triton.cdiv(n, block_n), batch)](
            x, out, mean, t, n, window, ddof, lag, *epilogue, *mean_epilogue,
            BLOCK_N=block_n, STD=std, BOTH=both, enable_fp_fusion=False,
        )
    return (mean, out) if both else out


def rolling_mean(
    x: torch.Tensor, window: int, *, block_n: int = 128, lag: int = 0, epilogue=IDENTITY_EPILOGUE,
    output_rows=None,
) -> torch.Tensor:
    return _rolling(x, window, 0, std=False, block_n=block_n, lag=lag, epilogue=epilogue,
                    output_rows=output_rows)


def rolling_std(
    x: torch.Tensor, window: int, ddof: int, *, block_n: int = 128, epilogue=IDENTITY_EPILOGUE,
    output_rows=None,
) -> torch.Tensor:
    return _rolling(x, window, ddof, std=True, block_n=block_n, epilogue=epilogue,
                    output_rows=output_rows)


def rolling_mean_std(x: torch.Tensor, window: int, ddof: int = 0, *, block_n: int = 128, epilogues=(), output_rows=None):
    """Share the rolling moment updates between mean and standard deviation."""
    mean, std = epilogues or (IDENTITY_EPILOGUE, IDENTITY_EPILOGUE)
    return _rolling(x, window, ddof, std=True, both=True, block_n=block_n, epilogue=std, mean_epilogue=mean,
                    output_rows=output_rows)


def _double_bits(value):
    return struct.unpack("=q", struct.pack("=d", value))[0]


def _pointer_table(inputs, outputs, epilogues=()):
    # Only addresses and scalar arguments cross PCIe. The pinned host allocation remains
    # protected by PyTorch's allocator until the asynchronous copy completes.
    values = [tensor.data_ptr() for tensor in (*inputs, *outputs)]
    epilogues = epilogues or (IDENTITY_EPILOGUE,) * len(outputs)
    values.extend(_double_bits(epilogue.scale) for epilogue in epilogues)
    values.extend(_double_bits(epilogue.bias) for epilogue in epilogues)
    values.extend(epilogue.flags for epilogue in epilogues)
    host = torch.tensor(values, dtype=torch.int64, pin_memory=True)
    return host.to(device=inputs[0].device, non_blocking=True)


def cross_sectional(inputs: tuple[torch.Tensor, ...], *, zscore: bool, epilogues=()) -> tuple[torch.Tensor, ...]:
    t, n = inputs[0].shape
    outputs = tuple(torch.empty_like(x) for x in inputs)
    batched = len(inputs) > 1
    device = inputs[0].device
    with torch.cuda.device(device):
        if batched:
            src = _pointer_table(inputs, outputs, epilogues) if epilogues else _pointer_table(inputs, outputs)
            dst = None
            grid = (t, len(inputs))
        else:
            src, dst = inputs[0], outputs[0]
            grid = (t,)
        epilogue = epilogues[0] if epilogues and not batched else IDENTITY_EPILOGUE
        with _ROW_LOCK:
            _cross_section_kernel[grid](
                src, dst, n, *epilogue,
                BLOCK_N=1024, BATCHED=batched, ZSCORE=zscore,
                DOUBLE=inputs[0].dtype == torch.float64,
                num_warps=8, enable_fp_fusion=False,
            )
        if batched:
            stream = torch.cuda.current_stream(device)
            for tensor in inputs:
                tensor.record_stream(stream)
    return outputs
