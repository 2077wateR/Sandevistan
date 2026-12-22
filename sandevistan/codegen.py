"""Source generation and caching for fused Triton kernels."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import stat
import tempfile
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from threading import Lock

from .ir import Expr
from .partition import (
    BatchedStandaloneStage, CompileConfig, EwmSlot, Exprs, FusedStage, LoweredFusedStage, ParamSlot,
    RollingMeanStdStage, RollingWindowStage, _partition,
)


_BINARY = {"add": "+", "sub": "-", "mul": "*"}
_COMPARISONS = {"gt": ">", "lt": "<", "ge": ">=", "le": "<=", "eq": "==", "ne": "!="}
_LOGICAL = {"logical_and": "&", "logical_or": "|"}
_UNARY = {"abs", "exp", "sqrt"}


def _elementwise(op: str, args: tuple[str, ...], dtype: str) -> str:
    if op in _BINARY:
        a, b = args
        return f"{a} {_BINARY[op]} {b}"
    if op in _COMPARISONS:
        a, b = args
        return f"({a} {_COMPARISONS[op]} {b}).to({dtype})"
    if op in _LOGICAL:
        a, b = args
        return f"(~({a} == 0.0) {_LOGICAL[op]} ~({b} == 0.0)).to({dtype})"
    if op == "logical_not":
        return f"({args[0]} == 0.0).to({dtype})"
    if op in ("div", "drawdown"):
        a, b = args
        quotient = f"{_divide(dtype)}({a}, {b})"
        if op == "drawdown":
            return f'tl.where({b} == 0.0, float("nan"), {quotient} - 1.0)'
        return quotient
    if op == "mask_like":
        value, mask = args
        return f'tl.where({mask} == {mask}, {value}, float("nan"))'
    if op == "neg":
        return f"-{args[0]}"
    if op in _UNARY:
        return f"tl.{op}({args[0]})"
    if op == "log":
        (x,) = args
        log = "libdevice.log" if dtype == "tl.float64" else "tl.log"
        return f'tl.where(({x} > 0.0) & ({x} < float("inf")), {log}({x}), float("nan"))'
    if op == "sign":
        return _sign(args[0])
    if op in ("power", "signedpower"):
        x, exponent = args
        if op == "signedpower":
            return f"{_sign(x)} * libdevice.pow(tl.abs({x}), {exponent})"
        integer = f'(({exponent} == tl.floor({exponent})) & (tl.abs({exponent}) < float("inf")))'
        return f'tl.where(({x} < 0.0) & ~{integer}, float("nan"), libdevice.pow({x}, {exponent}))'
    if op == "where":
        cond, a, b = args
        return f"tl.where(~({cond} == 0.0), {a}, {b})"
    if op in ("maximum", "minimum"):
        a, b = args
        return f"tl.{op}({a}, {b}, propagate_nan=tl.PropagateNan.ALL)"
    raise ValueError(f"Unsupported expression op: {op!r}")


def _sign(x):
    return f"tl.where({x} > 0.0, 1.0, tl.where({x} < 0.0, -1.0, tl.where({x} == 0.0, 0.0, {x})))"


def _divide(dtype):
    return "libdevice.div_rn" if dtype == "tl.float64" else "tl.div_rn"


def _kernel_name(graph: LoweredFusedStage, *, online_ic: bool = False, scalar_buffer: bool = False,
                 batch_maps: tuple[int, ...] = ()) -> str:
    prefix = "fused_kernel" if graph.is_stateful else "pointwise_kernel"
    if online_ic:
        return f"{prefix}_online_ic_{graph.struct_hash}"
    if scalar_buffer:
        return f"{prefix}_graph_{graph.struct_hash}"
    if batch_maps:
        indices = "_".join(map(str, batch_maps))
        return f"{prefix}_bmap_{indices}_{graph.struct_hash}"
    return f"{prefix}_{graph.struct_hash}"


def _bucket_prices(source, body, idx, args, dtype, edge, buckets):
    """Accumulate finite OHLC values through this minute and reset on the edge."""
    names = []
    reducers = ("last",) if len(args) == 1 else ("max", "min", "last")
    initial = {"max": '-float("inf")', "min": 'float("inf")', "last": 'float("nan")'}
    for reduction, arg in zip(reducers, args):
        key = (arg, edge, reduction)
        if key in buckets:
            names.append(buckets[key])
            continue
        state = f"bucket_{reduction}_{idx}"
        current = f"current_{reduction}_{idx}"
        init = initial[reduction]
        update = arg
        if reduction in ("max", "min"):
            op = "maximum" if reduction == "max" else "minimum"
            update = f"tl.{op}({state}, {arg})"
        source.append(f"    {state} = tl.full([BLOCK_N], {init}, {dtype})")
        body.append(f'        {current} = tl.where(tl.abs({arg}) < float("inf"), {update}, {state})')
        body.append(f"        {state} = tl.where({edge}, {init}, {current})")
        buckets[key] = current
        names.append(current)
    return tuple(names)


def _emit_wilder(source, body, idx, op, args, slot, dtype, edge):
    """Add previous-bar state and, where needed, a Wilder seed/recurrence."""
    prev = f"prev_{idx}"
    valid, step = f"valid_{idx}", f"step_{idx}"
    source.append(f'    {prev} = tl.full([BLOCK_N], float("nan"), {dtype})')
    if op == "rsi":
        (close,) = args
        body.append(f'        {valid} = tl.abs({close}) < float("inf")')
    else:
        high, low, close = args
        body.append(
            f'        {valid} = (tl.abs({high}) < float("inf")) & '
            f'(tl.abs({low}) < float("inf")) & (tl.abs({close}) < float("inf"))'
        )
    body.append(f"        {step} = {valid} & ({prev} == {prev})")
    if op == "rsi":
        body.append(f"        delta_{idx} = {close} - {prev}")
        inputs = ((f"gain_{idx}", f"tl.maximum(delta_{idx}, 0.0)"),
                  (f"loss_{idx}", f"tl.maximum(-delta_{idx}, 0.0)"))
    else:
        body.append(
            f"        tr_{idx} = tl.maximum(tl.maximum({high} - {low}, tl.abs({high} - {prev})), "
            f"tl.abs({low} - {prev}))"
        )
        inputs = ((f"atr_{idx}", f"tr_{idx}"),)
    commit = f"({valid} & {edge})" if edge is not None else valid
    body.append(f"        {prev} = tl.where({commit}, {close}, {prev})")
    if op == "trange":
        body.append(f'        v{idx} = tl.where({step}, tr_{idx}, float("nan"))')
        return

    period, count, inv = f"p{slot}", f"count_{idx}", f"inv_{idx}"
    source.extend([
        f"    {count} = tl.full([BLOCK_N], 0, tl.int32)",
        f"    {inv} = libdevice.div_rn(tl.full((), 1.0, {dtype}), {period}.to({dtype}))",
        f"    prior_{idx} = ({period} - 1).to({dtype})",
    ])
    next_count = f"next_{count}" if edge is not None else count
    body.extend([
        f"        warm_{idx} = {count} < {period}",
        f"        {next_count} = {count} + ({step} & warm_{idx}).to(tl.int32)",
    ])
    if edge is not None:
        body.append(f"        {count} = tl.where({edge}, {next_count}, {count})")
    states = []
    for state, observation in inputs:
        next_state = f"updated_{state}" if edge is not None else state
        states.append(next_state)
        source.append(f"    {state} = tl.full([BLOCK_N], 0.0, {dtype})")
        body.extend([
            f"        obs_{state} = {observation}",
            f"        sum_{state} = {state} + obs_{state}",
            f"        seed_{state} = tl.where({next_count} == {period}, sum_{state} * {inv}, sum_{state})",
            f"        next_{state} = ({state} * prior_{idx} + obs_{state}) * {inv}",
            f"        {next_state} = tl.where({step}, tl.where(warm_{idx}, seed_{state}, next_{state}), {state})",
        ])
        if edge is not None:
            body.append(f"        {state} = tl.where({edge}, {next_state}, {state})")

    ready = f"{next_count} >= {period}"
    if op == "rsi":
        gain, loss = states
        body.extend([
            f"        total_{idx} = {gain} + {loss}",
            f"        denom_{idx} = tl.where(total_{idx} == 0.0, 1.0, total_{idx})",
            f"        rsi_{idx} = 100.0 * libdevice.div_rn({gain}, denom_{idx})",
        ])
        value = f"rsi_{idx}"
    else:
        (value,) = states
        ready = f"({ready}) & (({period} != 1) | {step})"
    body.append(f'        v{idx} = tl.where({ready}, {value}, float("nan"))')


def _emit_ema(source, body, idx, x, slot, dtype, edge):
    state, count = f"s_{idx}", f"count_{idx}"
    period_slot, end_slot = slot
    source.extend([
        f"    period_{idx} = p{period_slot}",
        f"    end_{idx} = p{end_slot}",
        f"    skip_{idx} = end_{idx} - period_{idx}",
        f"    inv_{idx} = libdevice.div_rn(tl.full((), 1.0, {dtype}), period_{idx}.to({dtype}))",
        f"    alpha_{idx} = libdevice.div_rn(tl.full((), 2.0, {dtype}), period_{idx}.to({dtype}) + 1.0)",
        f"    {state} = tl.full([BLOCK_N], 0.0, {dtype})",
        f"    {count} = tl.full([BLOCK_N], 0, tl.int32)",
    ])
    valid = f'tl.abs({x}) < float("inf")'
    next_count = f"next_{count}" if edge is not None else count
    next_state = f"updated_{state}" if edge is not None else state
    body.extend([
        f"        valid_{idx} = {valid}",
        f"        warm_{idx} = {count} < end_{idx}",
        f"        add_{idx} = valid_{idx} & warm_{idx} & ({count} >= skip_{idx})",
        f"        {next_count} = {count} + (valid_{idx} & warm_{idx}).to(tl.int32)",
        f"        acc_{idx} = {state} + {x}",
        f"        seed_{idx} = tl.where({next_count} == end_{idx}, acc_{idx} * inv_{idx}, acc_{idx})",
        f"        next_{idx} = tl.where(period_{idx} == 1, {x}, ({x} - {state}) * alpha_{idx} + {state})",
        f"        {next_state} = tl.where(add_{idx}, seed_{idx}, tl.where(valid_{idx} & ~warm_{idx}, next_{idx}, {state}))",
        f'        v{idx} = tl.where({next_count} >= end_{idx}, {next_state}, float("nan"))',
    ])
    if edge is not None:
        body.extend([
            f"        {count} = tl.where({edge}, {next_count}, {count})",
            f"        {state} = tl.where({edge}, {next_state}, {state})",
        ])


def _emit_indicator(source, body, idx, op, args, slot, dtype, edge, mode, buckets):
    if edge is not None:
        args = _bucket_prices(source, body, idx, args, dtype, edge, buckets)
    closed = mode == "closed"
    update = [] if closed else body
    live_edge = None if closed else edge
    if op == "ema":
        _emit_ema(source, update, idx, args[0], slot, dtype, live_edge)
    else:
        _emit_wilder(source, update, idx, op, args, slot, dtype, live_edge)
    if closed:
        # A clock is uniform across the program. Skip the compressed recurrence
        # on interior minutes and carry that bucket's last emitted output.
        source.append(f'    v{idx} = tl.full([BLOCK_N], float("nan"), {dtype})')
        body.append(f"        if {edge}:")
        body.extend(f"    {line}" for line in update)


def _emit_ewm(source, body, x, slot, dtype, variance, unbiased):
    """Maintain normalized central moments, decaying pending weight on gaps."""
    group = slot.group
    count = f"ewm_count_{group}"
    weight = f"ewm_weight_{group}"
    mean = f"ewm_mean_{group}"
    var = f"ewm_var_{group}"
    correction = f"ewm_correction_{group}"
    valid, first = f"valid_{group}", f"first_{group}"
    alpha, decay = f"p{slot.alpha}", f"p{slot.decay}"
    added = "1.0" if slot.adjust else alpha
    divide = _divide(dtype)

    source.extend([
        f"    {count} = tl.full([BLOCK_N], 0, tl.int32)",
        f"    {weight} = tl.full([BLOCK_N], 0.0, {dtype})",
        f"    {mean} = tl.full([BLOCK_N], 0.0, {dtype})",
    ])
    body.extend([
        f'        {valid} = tl.abs({x}) < float("inf")',
        f"        {first} = {count} == 0",
        f"        {count} += {valid}.to(tl.int32)",
        f"        old_weight_{group} = {decay} * {weight}",
        f"        total_weight_{group} = old_weight_{group} + {added}",
        f"        inverse_{group} = {divide}(tl.full((), 1.0, {dtype}), total_weight_{group})",
        f"        old_frac_{group} = old_weight_{group} * inverse_{group}",
        f"        new_frac_{group} = {added} * inverse_{group}",
        f"        delta_{group} = {x} - {mean}",
        f"        updated_{group} = tl.where(old_frac_{group} >= new_frac_{group}, "
        f"{mean} + new_frac_{group} * delta_{group}, {x} - old_frac_{group} * delta_{group})",
        f"        {mean} = tl.where({valid}, tl.where({first}, {x}, updated_{group}), {mean})",
    ])
    new_weight = f"total_weight_{group}" if slot.adjust else "1.0"
    skipped_weight = weight if slot.ignore_na else f"old_weight_{group}"
    body.append(f"        {weight} = tl.where({valid}, tl.where({first}, 1.0, {new_weight}), {skipped_weight})")
    if variance:
        source.append(f"    {var} = tl.full([BLOCK_N], 0.0, {dtype})")
        body.extend([
            f"        next_var_{group} = old_frac_{group} * "
            f"({var} + new_frac_{group} * delta_{group} * delta_{group})",
            f"        {var} = tl.where({valid} & ~{first}, next_var_{group}, {var})",
        ])
    if unbiased:
        # Update 1 - sum(normalized weights²) directly to avoid cancellation.
        source.append(f"    {correction} = tl.full([BLOCK_N], 0.0, {dtype})")
        body.extend([
            f"        next_correction_{group} = old_frac_{group} * "
            f"(old_frac_{group} * {correction} + 2.0 * new_frac_{group})",
            f"        {correction} = tl.where({valid} & ~{first}, next_correction_{group}, {correction})",
        ])


def _emit_ewm_output(body, idx, op, slot, dtype):
    group = slot.group
    count = f"ewm_count_{group}"
    ready = f"({count} >= p{slot.minimum})"
    if op == "ewm_var":
        value = f"ewm_var_{group}"
        if not slot.bias:
            correction = f"ewm_correction_{group}"
            ready += f" & ({count} >= 2) & ({correction} > 1e-15)"
            value = f"{_divide(dtype)}({value}, {correction})"
    else:
        value = f"ewm_mean_{group}"
    body.append(f'        v{idx} = tl.where({ready}, {value}, float("nan"))')


def _emit_path(source, body, idx, op, x, slot, dtype):
    state = f"path_state_{idx}"
    initial = '-float("inf")' if op == "cummax" else 'float("nan")'
    source.append(f"    {state} = tl.full([BLOCK_N], {initial}, {dtype})")
    if op == "ffill":
        source.append(f"    streak_{idx} = tl.full([BLOCK_N], 0, tl.int32)")
        body.extend([
            f"        valid_{idx} = {x} == {x}",
            f"        {state} = tl.where(valid_{idx}, {x}, {state})",
            f"        streak_{idx} = tl.where(valid_{idx}, 0, streak_{idx} + 1)",
            f'        v{idx} = tl.where((p{slot} < 0) | (streak_{idx} <= p{slot}), {state}, float("nan"))',
        ])
    elif op == "cummax":
        body.extend([
            f"        valid_{idx} = {x} == {x}",
            f"        {state} = tl.where(valid_{idx}, tl.maximum({state}, {x}), {state})",
            f'        v{idx} = tl.where(valid_{idx}, {state}, float("nan"))',
        ])
    else:
        change = f"{x} - {state}" if op == "diff1" else f"{_divide(dtype)}({x}, {state}) - 1.0"
        body.extend([f"        v{idx} = {change}", f"        {state} = {x}"])


def _tile_states(graph):
    """Live variables in Studio's daily recurrences, in register order."""
    states = []
    for i, (op, _, _) in enumerate(graph.nodes):
        if op == "ema":
            states.extend((f"s_{i}", f"count_{i}"))
        elif op == "rsi":
            states.extend((f"prev_{i}", f"count_{i}", f"gain_{i}", f"loss_{i}"))
        elif op in ("diff1", "pct_change1"):
            states.append(f"path_state_{i}")
        elif op in ("ewm_mean", "ewm_var", "cummax", "ffill", "atr", "trange") or graph.timeframes:
            raise ValueError(f"Unsupported tiled recurrence: {op}")
    if not states:
        raise ValueError("Missing tiled recurrence state")
    return states


def _generate_source(graph: LoweredFusedStage, *, online_ic: bool = False, scalar_buffer: bool = False,
                     batch_maps: tuple[int, ...] = (), carry: bool = False) -> str:
    inputs = [f"in{i}_ptr" for i in range(graph.input_count)]
    mappings = [f"in{i}_bmap" for i in batch_maps]
    outputs = (
        ["returns_ptr", "partials_ptr"] if online_ic
        else [f"out{i}_ptr" for i in range(len(graph.out_ids))]
    )
    dtype = f"tl.{graph.compute_dtype}"
    scalars = [
        f"p{i}_ptr" if isinstance(value, ParamSlot) else f"p{i}"
        for i, value in enumerate(graph.param_values)
    ]
    clocks = [f"clock{i}_ptr" for i in range(len(graph.timeframes))]
    path_ops = ("ffill", "cummax", "diff1", "pct_change1")
    ewm_vars = {slot.group for op, _, slot in graph.nodes if op == "ewm_var"}
    ewm_unbiased = {slot.group for op, _, slot in graph.nodes if op == "ewm_var" and not slot.bias}
    shifted_rows = graph.has_shifted_inputs and not graph.is_stateful and not online_ic
    if shifted_rows:
        dimensions = ("T: tl.int64", "N: tl.int64", "grid_x: tl.int32")
        block = "BLOCK_N"
        decorator = (
            f"@triton.jit(do_not_specialize={('T', 'N', 'grid_x', *scalars)!r}, "
            f"do_not_specialize_on_alignment={tuple(inputs)!r})"
        )
    elif graph.is_stateful:
        dimensions = ("T", "N")
        block = "BLOCK_N"
        decorator = f"@triton.jit(do_not_specialize={(*dimensions, *scalars)!r})"
        if clocks or any(op in path_ops or isinstance(slot, EwmSlot) for op, _, slot in graph.nodes):
            dimensions = ("T: tl.int64", "N: tl.int64")
            pointers = (*inputs, *outputs, *clocks)
            decorator = (
                f"@triton.jit(do_not_specialize={('T', 'N', *scalars)!r}, "
                f"do_not_specialize_on_alignment={pointers!r})"
            )
    else:
        dimensions = ("total: tl.int64",)
        block = "BLOCK_SIZE"
        # A contiguous input can still be an unaligned view with a storage offset.
        decorator = (
            f"@triton.jit(do_not_specialize={('total', *scalars)!r}, "
            f"do_not_specialize_on_alignment={tuple(inputs)!r})"
        )
    if graph.is_batched or online_ic:
        if online_ic:
            dim_names = ("T", "N", "B", "start", "stop", "grid_x")
            block = "BLOCK_N"
        else:
            dim_names = ("T", "N", "grid_x", "B") if shifted_rows else (
                ("T", "N", "B") if graph.is_stateful else ("total", "B")
            )
        dimensions = tuple(f"{name}: tl.int64" for name in dim_names)
        pointers = (*inputs, *outputs, *clocks, *mappings, *(name for name in scalars if name.endswith("_ptr")))
        decorator = (
            f"@triton.jit(do_not_specialize={(*dim_names, *scalars)!r}, "
            f"do_not_specialize_on_alignment={pointers!r})"
        )
    scalar_args = [
        name if isinstance(value, ParamSlot) else f"{name}: {'tl.int64' if isinstance(value, int) else dtype}"
        for name, value in zip(scalars, graph.param_values)
    ]
    if scalar_buffer:
        scalar_args = ["integer_values", "float_bits", "integer_offset: tl.int64", "float_offset: tl.int64"]
        dim_names = ("T", "N", "grid_x") if shifted_rows else (("T", "N") if graph.is_stateful else ("total",))
        if graph.is_batched:
            dim_names += ("B",)
        dimensions = tuple(f"{name}: tl.int64" for name in dim_names)
        pointers = (*inputs, *outputs, *clocks, *mappings, "integer_values", "float_bits")
        decorator = (f"@triton.jit(do_not_specialize={(*dim_names, 'integer_offset', 'float_offset')!r}, "
                     f"do_not_specialize_on_alignment={pointers!r})")
    state_args = ["state_ptr", "resume: tl.int32"] if carry else []
    signature = ", ".join([*inputs, *outputs, *dimensions, *scalar_args, *clocks, *mappings,
                           *state_args, f"{block}: tl.constexpr"])
    source = [
        "import triton",
        "import triton.language as tl",
        "from triton.language.extra.cuda import libdevice",
    ]
    if online_ic:
        source.append("from sandevistan.eval import _store_online_ic")
    source.extend([
        "",
        decorator,
        f"def {_kernel_name(graph, online_ic=online_ic, scalar_buffer=scalar_buffer, batch_maps=batch_maps)}({signature}):",
        "    pid = tl.program_id(0)",
    ])
    if scalar_buffer:
        integer_index = float_index = 0
        for index, value in enumerate(graph.param_values):
            if isinstance(value, int):
                scalar = f"tl.load(integer_values + integer_offset + {integer_index})"
                integer_index += 1
            else:
                scalar = f"tl.load(float_bits + float_offset + {float_index}).to({dtype}, bitcast=True)"
                float_index += 1
            source.append(f"    p{index} = {scalar}")
    if online_ic:
        source.extend([
            "    pid_b = tl.program_id(1)",
            "    partial_batch = pid_b.to(tl.int64) * (stop - start)",
        ])
        if not graph.is_stateful:
            source.extend([
                "    t = start + pid.to(tl.int64) // grid_x",
                "    pid = pid.to(tl.int64) % grid_x",
            ])
    if shifted_rows:
        source.extend(["    t = (pid // grid_x).to(tl.int64)", "    pid = pid % grid_x"])
    if graph.is_batched:
        volume = "T * N" if graph.is_stateful or online_ic or shifted_rows else "total"
        if not online_ic:
            source.append("    pid_b = tl.program_id(1)")
        if not online_ic or any(graph.batched_inputs):
            source.append(f"    batch_offset = pid_b.to(tl.int64) * {volume}")
        for i in batch_maps:
            source.append(f"    batch_offset_{i} = tl.load(in{i}_bmap + pid_b).to(tl.int64) * {volume}")
        for i, value in enumerate(graph.param_values):
            if isinstance(value, ParamSlot):
                other = "0" if value.is_period else "0.0"
                source.append(f"    p{i} = tl.load(p{i}_ptr + pid_b, mask=pid_b < B, other={other})")
    if graph.is_stateful or online_ic or shifted_rows:
        source.extend([
            "    offs_n = pid.to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)",
            "    mask = (offs_n < N) & (pid_b < B)"
            if graph.is_batched or online_ic else "    mask = offs_n < N",
        ])
        if graph.is_stateful:
            limit = "stop" if online_ic else "T"
            body = [f"    for t in range({limit}):", "        offset = t.to(tl.int64) * N + offs_n"]
            body.extend(f"        edge_{i} = tl.load({clock} + t)" for i, clock in enumerate(clocks))
            indent = "        "
        else:
            body = ["    offset = t * N + offs_n"]
            indent = "    "
    else:
        source.extend([
            "    offset = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)",
            "    mask = (offset < total) & (pid_b < B)" if graph.is_batched else "    mask = offset < total",
        ])
        body = []
        indent = "    "
    bindings = {idx: (f"edge_{axis}", mode) for idx, axis, mode in graph.timeframe_nodes}
    buckets = {}
    direct_uses = set(graph.out_ids)
    direct_uses.update(dep for op, deps, _ in graph.nodes if op != "shifted_input" for dep in deps)

    def batch_base(slot):
        if slot in batch_maps:
            return f"batch_offset_{slot} + "
        return "batch_offset + " if graph.batched_inputs[slot] else ""

    for idx, (op, in_ids, slot) in enumerate(graph.nodes):
        edge, mode = bindings.get(idx, (None, None))
        if op in ("const", "param"):
            source.append(f"    v{idx} = tl.full([{block}], p{slot}, {dtype})")
        elif op == "input":
            if idx in direct_uses:
                base = batch_base(slot)
                body.append(f"{indent}v{idx} = tl.load(in{slot}_ptr + {base}offset, mask=mask, other=0.0).to({dtype})")
        elif op == "shifted_input":
            (src,) = in_ids
            input_slot = graph.nodes[src][2]
            base = batch_base(input_slot)
            body.append(
                f"{indent}v{idx} = tl.load(in{input_slot}_ptr + {base}(t.to(tl.int64) - p{slot}) * N + offs_n, "
                f"mask=mask & (t >= p{slot}), other=float('nan')).to({dtype})"
            )
        elif isinstance(slot, EwmSlot):
            if idx == slot.group:
                _emit_ewm(source, body, f"v{in_ids[0]}", slot, dtype,
                          slot.group in ewm_vars, slot.group in ewm_unbiased)
            _emit_ewm_output(body, idx, op, slot, dtype)
        elif op in path_ops:
            _emit_path(source, body, idx, op, f"v{in_ids[0]}", slot, dtype)
        elif op in ("ema", "rsi", "atr", "trange"):
            args = tuple(f"v{i}" for i in in_ids)
            _emit_indicator(source, body, idx, op, args, slot, dtype, edge, mode, buckets)
        else:
            rhs = _elementwise(op, tuple(f"v{i}" for i in in_ids), dtype)
            body.append(f"{indent}v{idx} = {rhs}")
    if online_ic:
        (out_id,) = graph.out_ids
        if graph.is_stateful:
            body.append("        if t >= start:")
            indent += "    "
        body.extend([
            f"{indent}# Match the float32 output of the materialized factor.",
            f"{indent}partial_idx = ((partial_batch + t - start) * grid_x + pid) * 6",
            f"{indent}_store_online_ic(v{out_id}.to(tl.float32), returns_ptr + offset, "
            "mask, partials_ptr + partial_idx)",
        ])
    else:
        base = "batch_offset + " if graph.is_batched else ""
        for pointer, out_id in zip(outputs, graph.out_ids):
            body.append(f"{indent}tl.store({pointer} + {base}offset, v{out_id}, mask=mask)")
    if carry:
        # First tile starts from the normal kernel seeds. Subsequent tiles
        # resume the exact register state, including sparse warm-up counts.
        states = _tile_states(graph)
        base = f"pid_b.to(tl.int64) * {len(states)} + " if graph.is_batched else ""
        source.append("    if resume != 0:")
        for slot, name in enumerate(states):
            ptr = f"state_ptr + ({base}{slot}) * N + offs_n"
            ty = "tl.int32" if name.startswith("count_") else dtype
            source.append(f"        {name} = tl.load({ptr}, mask=mask, other=0.).to({ty})")
            body.append(f"    tl.store({ptr}, {name}, mask=mask)")
    return "\n".join([*source, *body, ""])


@dataclass
class CompiledKernel:
    kernel_fn: object
    source_code: str
    binaries: set = field(default_factory=set, repr=False)
    launch_lock: Lock = field(default_factory=Lock, init=False, repr=False, compare=False)

    def record_binary(self, binary: object) -> None:
        with _CACHE_LOCK:
            self.binaries.add(binary)

    @property
    def compile_count(self) -> int:
        """Number of distinct Triton compiled binaries returned by launches."""
        with _CACHE_LOCK:
            return len(self.binaries)


_KERNEL_CACHE: dict[str, CompiledKernel] = {}
_CACHE_LOCK = Lock()


@lru_cache(maxsize=1)
def _windows_source_cache():
    # Keep a fresh directory alive for the lifetime of our JIT functions.
    # NTFS has no POSIX uid/mode check. Never import from a predictable shared
    # directory or replace a module that a different worker may be importing.
    return tempfile.TemporaryDirectory(prefix="sdv-jit-")


def _cache_directory() -> Path:
    if os.name == "nt":
        return Path(_windows_source_cache().name)
    directory = Path(tempfile.gettempdir()) / "sandevistan_cache"
    directory.mkdir(mode=0o700, exist_ok=True)
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o022:
        raise PermissionError(f"Unsafe generated source cache directory: {directory}")
    return directory


def _load_kernel(source: str, name: str):
    directory = _cache_directory()
    source_hash = hashlib.sha256(source.encode("utf-8")).hexdigest()
    # A generated name may include a long parameter map. The digest alone
    # identifies the source and keeps Windows paths below legacy path limits.
    filename = f"sdv_{source_hash}.py" if os.name == "nt" else f"{name}_{source_hash}.py"
    path = directory / filename
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=directory, suffix=".tmp", delete=False
    ) as temp_file:
        temporary = Path(temp_file.name)
        try:
            temp_file.write(source)
            temp_file.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, name)


def _get_kernel(graph: LoweredFusedStage, *, online_ic: bool = False, scalar_buffer: bool = False,
                batch_maps: tuple[int, ...] = (), carry: bool = False) -> CompiledKernel:
    suffix = ":online_ic" if online_ic else ":scalar_buffer" if scalar_buffer else ""
    key = graph.struct_hash + suffix + (":carry" if carry else "")
    if batch_maps:
        key += f":batch_maps:{batch_maps}"
    with _CACHE_LOCK:
        entry = _KERNEL_CACHE.get(key)
        if entry is None:
            source = _generate_source(graph, online_ic=online_ic, scalar_buffer=scalar_buffer,
                                      batch_maps=batch_maps, carry=carry)
            entry = CompiledKernel(_load_kernel(source, _kernel_name(graph, online_ic=online_ic,
                                                                   scalar_buffer=scalar_buffer,
                                                                   batch_maps=batch_maps)), source)
            _KERNEL_CACHE[key] = entry
        return entry


def inspect_code(
    exprs: Exprs | None = None, *, config: CompileConfig | None = None, expr: Expr | None = None,
) -> str:
    """Return generated Triton source, or an empty string if no stages are fused."""
    sources = []
    for index, stage in enumerate(_partition(exprs, config, expr=expr).stages):
        if isinstance(stage, FusedStage):
            if sources:
                sources.append(f"# Fused stage {index}\n{_generate_source(stage.lowered)}")
            else:
                sources.append(_generate_source(stage.lowered))
    return "\n".join(sources)


def inspect_plan(
    exprs: Exprs | None = None, *, config: CompileConfig | None = None, expr: Expr | None = None,
) -> str:
    """Describe stage dependencies and show the generated Triton source."""
    plan = _partition(exprs, config, expr=expr)
    lines = [f"Inputs: {tuple(plan.inputs)}", f"Outputs: {plan.root_gids}"]
    if plan.output_keys:
        lines.append(f"Output keys: {plan.output_keys}")
    if plan.root_literals:
        lines.append(f"Output literals: {plan.root_literals}")
    if plan.param_slots:
        lines.append(f"Parameters: {tuple(dict.fromkeys(slot.name for slot in plan.param_slots))}")
    lines.append("Stages:")
    kernels = []
    for index, stage in enumerate(plan.stages):
        bindings = f"inputs={stage.input_gids} outputs={stage.output_gids}"
        if isinstance(stage, FusedStage):
            name = _kernel_name(stage.lowered)
            mode = "stateful" if stage.lowered.is_stateful else "pointwise"
            grid = " grid=2D" if stage.lowered.is_batched else ""
            lines.append(
                f"  {index}: FusedStage[{mode}] {name}{grid} {bindings} "
                f"dtype={stage.lowered.compute_dtype} node_count={len(stage.node_gids)} "
                f"stateful_count={stage.stateful_count} state_weight={stage.state_weight} state_regs={stage.state_regs} nodes={stage.node_gids}"
            )
            if stage.lowered.timeframes:
                lines.append(f"    timeframe_bindings={stage.lowered.timeframe_nodes}")
            if stage.lowered.is_batched:
                dynamic = tuple((i, p.name, "period" if p.is_period else "value")
                                for i, p in enumerate(stage.lowered.param_values) if isinstance(p, ParamSlot))
                lines.append(f"    batched_inputs={stage.lowered.batched_inputs} parameter_slots={dynamic}")
            kernels.append(f"Stage {index}: {name}\n{_generate_source(stage.lowered)}")
        elif isinstance(stage, BatchedStandaloneStage):
            lines.append(
                f"  {index}: BatchedStandaloneStage {stage.op} "
                f"batch_size={len(stage.input_gids)} {bindings} attrs={dict(stage.attrs)}"
            )
        elif isinstance(stage, RollingWindowStage):
            grid = " grid=2D" if stage.is_batched else ""
            lines.append(
                f"  {index}: {type(stage).__name__} STANDALONE_TS {'+'.join(stage.operations)} {bindings}"
                f" window={stage.window} ddof={stage.ddof}{grid}"
            )
        elif isinstance(stage, RollingMeanStdStage):
            lines.append(f"  {index}: RollingMeanStdStage rolling_mean_std {bindings} attrs={dict(stage.attrs)}")
        else:
            attrs = {
                name: f"{value.dtype} {tuple(value.shape)}" if name in ("group_id", "exposures") else value
                for name, value in stage.attrs.items()
            }
            if stage.scalar_input is not None:
                attrs["scalar_input"] = stage.scalar_input
            lines.append(
                f"  {index}: StandaloneStage {stage.category.name} {stage.op} "
                f"{bindings} attrs={attrs}"
            )
        if epilogues := getattr(stage, "epilogues", ()):
            lines.append(f"    epilogues={epilogues}")
    if kernels:
        lines.extend(("", "Triton source:", "\n".join(kernels).rstrip("\n")))
    return "\n".join(lines)


def clear_cache() -> None:
    """Drop the process-local cache of generated kernels."""
    from . import _cuda_graph

    _cuda_graph.clear()
    with _CACHE_LOCK:
        _KERNEL_CACHE.clear()
