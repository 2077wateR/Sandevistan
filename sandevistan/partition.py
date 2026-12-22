"""Partition canonical factor graphs at standalone operator boundaries."""

import hashlib
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from heapq import heappop, heappush
from typing import Literal

import torch

from .epilogue import ABSOLUTE, ADD, FP32, IDENTITY_EPILOGUE, MULTIPLY, NEGATE, REVERSE_SUBTRACT, SIGN, Epilogue
from .ir import Expr, GraphNode, OpCategory, _EXTREMA_OPS, _PAIR_WINDOW_OPS, _WINDOW_OPS, _canonicalize
from .timeframe import TimeframeIndex


Exprs = Expr | list[Expr] | tuple[Expr, ...] | Mapping[str, Expr]
_STATE_WEIGHTS = {"ema": 1, "trange": 1, "atr": 2, "rsi": 3}
_MTF_STATE_WEIGHTS = {"ema": 1, "trange": 2, "atr": 3, "rsi": 3}
MAX_STATE_REGS = 48
_STATE_REGS = {"ema": 2, "trange": 2, "atr": 5, "rsi": 7, "ffill": 4, "cummax": 3, "diff1": 2, "pct_change1": 2}
_MTF_STATE_REGS = {"ema": 6, "trange": 10, "atr": 12, "rsi": 11}
_PERIOD_START = {"ema": 1, "rsi": 1, "atr": 3}
_ROLLING_PROJECTIONS = {"mean_projection", "std_projection"}


@dataclass(frozen=True)
class CompileConfig:
    """Launch widths, graph budgets, and the precision of fused stages.

    Standalone rolling and cross-sectional reductions retain FP64 accumulation.
    Disable locality_first to use the depth-ordered stage schedule.
    """

    block_n: int = 128
    pointwise_block: int = 1024
    max_stateful_ops: int | None = None
    max_fused_nodes: int = 64
    max_stage_outputs: int = 16
    compute_dtype: str | torch.dtype = "float64"
    fuse_epilogues: bool = True
    fuse_online_ic: bool | Literal["auto"] = "auto"
    use_cuda_graph: bool = False
    locality_first: bool = True
    reuse_param_subgraphs: bool = True
    fuse_shifts: bool = True

    def __post_init__(self):
        dtype = self.compute_dtype
        if dtype in ("float64", "fp64", torch.float64):
            dtype = "float64"
        elif dtype in ("float32", "fp32", torch.float32):
            dtype = "float32"
        else:
            raise ValueError("compute_dtype must be float64 or float32")
        object.__setattr__(self, "compute_dtype", dtype)
        if self.max_stateful_ops is None:
            object.__setattr__(self, "max_stateful_ops", 6 if dtype == "float64" else 12)
        for name, minimum in (("block_n", 16), ("pointwise_block", 64)):
            value = getattr(self, name)
            if not isinstance(value, int) or value < minimum or value & (value - 1):
                raise ValueError(f"{name} must be a power of two and at least {minimum}")
        for name in ("max_stateful_ops", "max_fused_nodes", "max_stage_outputs"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.fuse_online_ic, bool) and self.fuse_online_ic != "auto":
            raise ValueError('fuse_online_ic must be True, False, or "auto"')
        for name in ("use_cuda_graph", "locality_first", "reuse_param_subgraphs", "fuse_shifts"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a bool")


@dataclass(frozen=True)
class ParamSlot:
    name: str
    is_period: bool = False
    force_fp64: bool = False


@dataclass(frozen=True)
class EwmSlot:
    group: int
    alpha: int
    decay: int
    minimum: int
    adjust: bool
    ignore_na: bool
    bias: bool


@dataclass(frozen=True)
class LoweredFusedStage:
    nodes: tuple[tuple[str, tuple[int, ...], int | tuple[int, int] | EwmSlot | None], ...]
    out_ids: tuple[int, ...]
    input_count: int
    param_values: tuple[int | float | ParamSlot, ...]
    struct_hash: str
    is_stateful: bool
    is_batched: bool
    batched_inputs: tuple[bool, ...]
    compute_dtype: str
    timeframes: tuple[TimeframeIndex, ...]
    timeframe_nodes: tuple[tuple[int, int, str], ...]
    has_shifted_inputs: bool = False


@dataclass(frozen=True)
class FusedStage:
    node_gids: tuple[int, ...]
    input_gids: tuple[int, ...]
    output_gids: tuple[int, ...]
    lowered: LoweredFusedStage
    stateful_count: int
    state_weight: int
    state_regs: int


@dataclass(frozen=True)
class StandaloneStage:
    op: str
    category: OpCategory
    input_gids: tuple[int, ...]
    output_gid: int
    attrs: Mapping[str, int | float | str | torch.Tensor | ParamSlot]
    scalar_input: float | ParamSlot | None = None
    is_batched: bool = False
    epilogues: tuple[Epilogue, ...] = ()

    @property
    def output_gids(self) -> tuple[int, ...]:
        return (self.output_gid,)


@dataclass(frozen=True)
class BatchedStandaloneStage:
    op: str
    input_gids: tuple[int, ...]
    output_gids: tuple[int, ...]
    attrs: Mapping[str, int] = field(default_factory=dict)
    is_batched: bool = False
    epilogues: tuple[Epilogue, ...] = ()


@dataclass(frozen=True)
class RollingMeanStdStage:
    input_gids: tuple[int, ...]
    output_gids: tuple[int, int]
    attrs: Mapping[str, int]
    scalar_input: float | ParamSlot | None = None
    is_batched: bool = False
    epilogues: tuple[Epilogue, ...] = ()


@dataclass(frozen=True)
class RollingWindowStage:
    operations: tuple[str, ...]
    operands: tuple[int | float | ParamSlot, ...]
    output_gids: tuple[int, ...]
    window: int
    ddof: int
    is_batched: bool
    epilogues: tuple[Epilogue, ...] = ()

    @property
    def input_gids(self) -> tuple[int, ...]:
        return tuple(dict.fromkeys(value for value in self.operands if isinstance(value, int)))


@dataclass(frozen=True)
class RollingExtremaStage(RollingWindowStage):
    """Share a window scan across extreme values and their oldest positions."""


Stage = FusedStage | StandaloneStage | BatchedStandaloneStage | RollingMeanStdStage | RollingWindowStage


@dataclass(frozen=True)
class Plan:
    root_gids: tuple[int, ...]
    inputs: dict[int, torch.Tensor]
    stages: tuple[Stage, ...]
    output_type: type
    output_keys: tuple[str, ...]
    root_literals: dict[int, float]
    param_slots: tuple[ParamSlot, ...]
    batched_gids: frozenset[int]
    graph: tuple[GraphNode, ...]
    gid_params: tuple[frozenset[str], ...] = ()
    stage_params: tuple[frozenset[str], ...] = ()


def _lower_fused(
    graph: tuple[GraphNode, ...],
    node_gids: tuple[int, ...],
    input_gids: tuple[int, ...],
    output_gids: tuple[int, ...],
    is_stateful: bool,
    is_batched: bool,
    batched_gids: set[int],
    compute_dtype: str,
    shifted_inputs: tuple[int, ...] = (),
) -> LoweredFusedStage:
    literals = {
        dep for gid in node_gids for dep in _value_inputs(graph[gid])
        if graph[dep].op in ("const", "param")
    }
    gids = sorted(literals.union(node_gids, input_gids, shifted_inputs))
    local = {gid: idx for idx, gid in enumerate(gids)}
    input_slots = {gid: idx for idx, gid in enumerate(input_gids)}
    nodes = []
    params = []
    dynamic_slots = {}
    timeframes = {}
    timeframe_nodes = []
    ewm_groups = {}

    def bind(value):
        if isinstance(value, ParamSlot):
            if value not in dynamic_slots:
                dynamic_slots[value] = len(params)
                params.append(value)
            return dynamic_slots[value]
        index = len(params)
        params.append(value)
        return index

    def bind_period(gid):
        period = graph[gid]
        return bind(ParamSlot(period.attrs["name"], is_period=True) if period.op == "param" else period.attrs["val"])

    for gid in gids:
        if gid in input_slots:
            nodes.append(("input", (), input_slots[gid]))
            continue
        node = graph[gid]
        clock = node.attrs.get("timeframe")
        if clock is not None:
            axis = timeframes.setdefault(clock, len(timeframes))
            timeframe_nodes.append((local[gid], axis, node.attrs["mtf_mode"]))
        op, slot = node.op, None
        if gid in shifted_inputs:
            op = "shifted_input"
            slot = bind(node.attrs["periods"])
        elif node.op == "const":
            slot = bind(node.attrs["val"])
        elif node.op == "param":
            slot = bind(ParamSlot(node.attrs["name"]))
        elif "alpha" in node.attrs:
            key = _ewm_key(node)
            attrs = node.attrs
            if key not in ewm_groups:
                coefficient = attrs["alpha"]
                ewm_groups[key] = (local[gid], bind(coefficient), bind(1.0 - coefficient))
            group, alpha, decay = ewm_groups[key]
            slot = EwmSlot(group, alpha, decay, bind(attrs["min_periods"]),
                           attrs["adjust"], attrs["ignore_na"], attrs.get("bias", False))
            # The minimum gates outputs only, including when the frontend
            # selects the recursive EMA route at min_periods=1.
            if op == "ewm_mean" and not slot.adjust and not slot.ignore_na:
                op = "ema"
        elif node.op == "ffill":
            slot = bind(node.attrs["limit"])
        elif node.op == "ema":
            period = bind_period(node.input_gids[1])
            end = bind_period(node.input_gids[2]) if len(node.input_gids) == 3 else period
            slot = (period, end)
        elif node.op in ("rsi", "atr"):
            slot = bind_period(node.input_gids[-1])
        nodes.append((op, tuple(local[dep] for dep in _value_inputs(node)), slot))

    nodes = tuple(nodes)
    out_ids = tuple(local[gid] for gid in output_gids)
    batched_inputs = tuple(gid in batched_gids for gid in input_gids)
    slot_types = tuple(("ptr", p.is_period) if isinstance(p, ParamSlot) else type(p).__name__ for p in params)
    structure = (is_stateful, nodes, out_ids, compute_dtype, is_batched, batched_inputs, slot_types)
    if timeframe_nodes:
        structure += (tuple(timeframe_nodes),)
    struct_hash = hashlib.sha256(repr(structure).encode("ascii")).hexdigest()[:16]
    return LoweredFusedStage(
        nodes, out_ids, len(input_gids), tuple(params), struct_hash, is_stateful, is_batched, batched_inputs,
        compute_dtype, tuple(timeframes), tuple(timeframe_nodes), bool(shifted_inputs),
    )


def _value_inputs(node: GraphNode) -> tuple[int, ...]:
    return node.input_gids[:_PERIOD_START.get(node.op)]


def _period_inputs(node: GraphNode) -> tuple[int, ...]:
    return node.input_gids[_PERIOD_START.get(node.op, len(node.input_gids)):]


def _ewm_key(node):
    return (node.input_gids[0], node.attrs["alpha"], node.attrs["adjust"], node.attrs["ignore_na"])


def _normalize_roots(exprs):
    keys = ()
    if isinstance(exprs, Expr):
        return (exprs,), Expr, keys
    if isinstance(exprs, Mapping):
        items = tuple(exprs.items())
        keys = tuple(key for key, _ in items)
        if not all(isinstance(key, str) for key in keys):
            raise TypeError("exprs mapping keys must be strings")
        roots = tuple(root for _, root in items)
        output_type = dict
    elif isinstance(exprs, (list, tuple)):
        roots = tuple(exprs)
        output_type = tuple if isinstance(exprs, tuple) else list
    else:
        raise TypeError("Expected an Expr, list, tuple, or mapping of Expr")
    if not roots:
        raise ValueError("exprs must not be empty")
    if not all(isinstance(root, Expr) for root in roots):
        raise TypeError("exprs values must be Expr instances")
    return roots, output_type, keys


def _order_group_min_live(graph, group, consumers, root_gids):
    """Order stateless group nodes to release local intermediates as early as possible."""
    group_set = set(group)
    deps_in = {gid: {dep for dep in _value_inputs(graph[gid]) if dep in group_set} for gid in group}
    succ_in = defaultdict(list)
    for gid, deps in deps_in.items():
        for dep in deps:
            succ_in[dep].append(gid)
    pending = {gid: len(deps) for gid, deps in deps_in.items()}
    rem_local = {gid: len(consumers[gid] & group_set) for gid in group}
    ext_set = {gid for gid in group if gid in root_gids or bool(consumers[gid] - group_set)}
    ready = [gid for gid in group if pending[gid] == 0]
    ordered = []
    while ready:
        best = min(
            ready,
            key=lambda gid: (
                (1 if (rem_local[gid] > 0 or gid in ext_set) else 0)
                - sum(1 for dep in deps_in[gid] if rem_local[dep] == 1 and dep not in ext_set),
                gid,
            ),
        )
        ready.remove(best)
        ordered.append(best)
        for dep in deps_in[best]:
            rem_local[dep] -= 1
        for succ in succ_in[best]:
            pending[succ] -= 1
            if pending[succ] == 0:
                ready.append(succ)
    return ordered


def _split_stateless_group(graph, group, consumers, root_gids, config):
    """Split a stateless pointwise group to minimize spilled intermediates and wide outputs."""
    group_set = set(group)
    ext_outs = [gid for gid in group if gid in root_gids or bool(consumers[gid] - group_set)]
    if not ext_outs:
        return None
    cones = {}
    shifts_of = {}
    for out in ext_outs:
        seen = set()
        shifts = set()
        stack = [out]
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            for dep in _value_inputs(graph[current]):
                if dep in group_set:
                    stack.append(dep)
                elif graph[dep].op == "shift":
                    shifts.add(dep)
        cones[out] = seen
        shifts_of[out] = shifts

    # Linear long chains whose single output cone exceeds max_fused_nodes (e.g.
    # multi-lag rank loops) use min-live ordering with shift-aware chunk budgets.
    if any(len(cones[out]) + len(shifts_of[out]) > config.max_fused_nodes for out in ext_outs):
        ordered = _order_group_min_live(graph, group, consumers, root_gids)
        last_local_use = {
            gid: max(idx for idx, candidate in enumerate(ordered) if candidate in consumers[gid])
            for gid in ordered
            if gid not in root_gids and consumers[gid] and consumers[gid] <= group_set
        }
        chunks = []
        chunk = []
        outputs = set()
        shifts = set()
        for pos, gid in enumerate(ordered):
            node = graph[gid]
            completed = {dep for dep in node.input_gids if dep in outputs and last_local_use.get(dep) == pos}
            node_shifts = {dep for dep in _value_inputs(node) if graph[dep].op == "shift"}
            new_shifts = node_shifts - shifts
            if chunk and (
                len(chunk) + 1 + len(shifts) + len(new_shifts) > config.max_fused_nodes
                or len(outputs) - len(completed) + 1 > config.max_stage_outputs
            ):
                chunks.append((tuple(chunk), tuple(g for g in chunk if g in outputs), 0, 0))
                chunk, outputs, shifts = [], set(), set()
                new_shifts = node_shifts
            else:
                outputs.difference_update(completed)
            chunk.append(gid)
            outputs.add(gid)
            shifts.update(new_shifts)
        if chunk:
            chunks.append((tuple(chunk), tuple(g for g in chunk if g in outputs), 0, 0))
        return chunks

    all_shifts = set().union(*shifts_of.values())
    if len(ext_outs) <= 4 and len(group) + len(all_shifts) <= config.max_fused_nodes:
        return [(tuple(group), tuple(ext_outs), 0, 0)]

    # Cluster outputs by shared downstream consumers or strong cone overlap so
    # independent branches stay decoupled and no half-computed intermediates spill.
    ext_consumers = {out: frozenset(consumers[out] - group_set) for out in ext_outs}
    max_cluster_outs = min(8, config.max_stage_outputs)
    remaining = list(ext_outs)
    clusters = []
    while remaining:
        seed = remaining.pop(0)
        c_outs = [seed]
        c_nodes = set(cones[seed])
        c_shifts = set(shifts_of[seed])
        c_cons = set(ext_consumers[seed])
        changed = True
        while changed and remaining and len(c_outs) < max_cluster_outs:
            changed = False
            best_i = None
            best_score = (0, 0.0)
            for idx, cand in enumerate(remaining):
                new_nodes = c_nodes | cones[cand]
                new_shifts = c_shifts | shifts_of[cand]
                if len(new_nodes) + len(new_shifts) > config.max_fused_nodes:
                    continue
                shared_cons = len(c_cons & ext_consumers[cand])
                shared_cone = len(c_nodes & cones[cand])
                min_cone = min(len(c_nodes), len(cones[cand]))
                if shared_cons == 0 and shared_cone * 2 < min_cone:
                    continue
                score = (int(shared_cons > 0), shared_cone / max(len(new_nodes), 1))
                if score > best_score:
                    best_score = score
                    best_i = idx
            if best_i is not None:
                cand = remaining.pop(best_i)
                c_outs.append(cand)
                c_nodes |= cones[cand]
                c_shifts |= shifts_of[cand]
                c_cons |= ext_consumers[cand]
                changed = True
        clusters.append((tuple(sorted(c_nodes)), tuple(sorted(c_outs)), 0, 0))
    return clusters


def _split_group(graph, group, consumers, root_gids, config):
    if (
        config.locality_first
        and len(group) > 4
        and config.max_fused_nodes > 2
        and config.max_stage_outputs > 1
        and not any(
            "alpha" in graph[gid].attrs or graph[gid].op in _STATE_REGS or "timeframe" in graph[gid].attrs
            for gid in group
        )
    ):
        stateless_chunks = _split_stateless_group(graph, group, consumers, root_gids, config)
        if stateless_chunks is not None:
            yield from stateless_chunks
            return
    group_set = set(group)
    last_local_use = {
        gid: max(consumers[gid])
        for gid in group
        if gid not in root_gids and consumers[gid] and consumers[gid] <= group_set
    }
    chunk = []
    outputs = set()
    states = registers = 0
    ewm_regs = {}
    for gid in group:
        node = graph[gid]
        weights = _MTF_STATE_WEIGHTS if "timeframe" in node.attrs else _STATE_WEIGHTS
        new_state = weights.get(node.op, 0)
        ewm_key = None
        if "alpha" in node.attrs:
            ewm_key = _ewm_key(node)
            cost = 9 if node.op == "ewm_var" else 5
            added_regs = max(0, cost - ewm_regs.get(ewm_key, 0))
            new_state = 0
        else:
            reg_costs = _MTF_STATE_REGS if "timeframe" in node.attrs else _STATE_REGS
            added_regs = reg_costs.get(node.op, 0)
        if new_state > config.max_stateful_ops:
            raise ValueError(f"{node.op} requires max_stateful_ops >= {new_state}")
        # A dependency can stop being an output once its last consumer joins
        # this chunk, provided no other depth or root needs it.
        completed = {dep for dep in node.input_gids if dep in outputs and last_local_use.get(dep) == gid}
        if chunk and (
            states + new_state > config.max_stateful_ops
            or registers + added_regs > MAX_STATE_REGS
            or len(chunk) + 1 > config.max_fused_nodes
            or len(outputs) - len(completed) + 1 > config.max_stage_outputs
        ):
            yield tuple(chunk), tuple(g for g in chunk if g in outputs), states, registers
            chunk, outputs, states, registers = [], set(), 0, 0
            ewm_regs.clear()
            if ewm_key is not None:
                added_regs = cost
        else:
            outputs.difference_update(completed)
        chunk.append(gid)
        outputs.add(gid)
        states += new_state
        registers += added_regs
        if ewm_key is not None:
            ewm_regs[ewm_key] = max(cost, ewm_regs.get(ewm_key, 0))
    if chunk:
        yield tuple(chunk), tuple(g for g in chunk if g in outputs), states, registers


_BATCHABLE = {"cs_demean", "cs_zscore"}
_EPILOGUE_STANDALONE = _BATCHABLE | {"rolling_mean", "rolling_std", "cs_rank", "cs_scale"}


class EpilogueFusePass:
    """Attach scalar pointwise chains to their exclusive standalone producers."""

    def __init__(self, graph, consumers, roots, groups, compute_dtype):
        self.graph = graph
        self.consumers = consumers
        self.roots = roots
        self.chunks_of = defaultdict(list)
        for chunks in groups.values():
            for nodes, *_ in chunks:
                for gid in nodes:
                    self.chunks_of[gid].append(nodes)
        self.precision = FP32 if compute_dtype == "float32" else 0

    def _extend(self, source, target, epilogue):
        node = self.graph[target]
        scale, bias, flags = epilogue
        if flags & (ABSOLUTE | SIGN):
            return None
        if node.op == "abs":
            return Epilogue(scale, bias, flags | ABSOLUTE)
        if node.op == "sign":
            return Epilogue(scale, bias, flags | SIGN)
        if node.op == "neg" and flags == 0:
            return Epilogue(scale, bias, NEGATE)
        if node.op not in ("add", "sub", "mul"):
            return None
        left, right = node.input_gids
        scalar_on_left = source == right
        literal = self.graph[left if scalar_on_left else right]
        if literal.op != "const":
            return None
        value = literal.attrs["val"]
        if not isinstance(value, (int, float)):
            # Placeholder scalars become launch parameters in the pointwise
            # stage. Avoid compile-time transforms or constant folding.
            return None
        if node.op == "mul":
            return Epilogue(value, bias, MULTIPLY) if flags == 0 else None
        if flags & (ADD | REVERSE_SUBTRACT):
            return None
        if node.op == "sub" and scalar_on_left:
            return Epilogue(scale, value, flags | REVERSE_SUBTRACT)
        return Epilogue(scale, -value if node.op == "sub" else value, flags | ADD)

    def _chain(self, gid):
        absorbed = []
        best = (), IDENTITY_EPILOGUE
        epilogue = IDENTITY_EPILOGUE
        chunk = None
        exact = True
        while gid not in self.roots and len(self.consumers[gid]) == 1:
            (successor,) = self.consumers[gid]
            candidates = self.chunks_of.get(successor)
            if not candidates or len(candidates) != 1:
                break
            (next_chunk,) = candidates
            if chunk is not None and next_chunk is not chunk:
                break
            epilogue = self._extend(gid, successor, epilogue)
            if epilogue is None:
                break
            absorbed.append(successor)
            gid, chunk = successor, next_chunk
            exact &= self.graph[gid].op in ("neg", "abs", "sign")
            # Other nodes in the same fused kernel previously saw an
            # unrounded value. Only exact results can move that store earlier.
            if exact or all(chunk not in self.chunks_of.get(use, ()) for use in self.consumers[gid]):
                best = tuple(absorbed), epilogue._replace(flags=epilogue.flags | self.precision)
        return best

    def run(self, scheduled, groups):
        absorbed = set()
        for index, (depth, order, stage) in enumerate(scheduled):
            if isinstance(stage, StandaloneStage) and (
                stage.op not in _EPILOGUE_STANDALONE
                or (stage.op == "rolling_mean" and stage.attrs["window"] == 1)
            ):
                continue
            output_gids, epilogues = [], []
            for gid in stage.output_gids:
                chain, epilogue = self._chain(gid)
                output_gids.append(chain[-1] if chain else gid)
                epilogues.append(epilogue)
                absorbed.update(chain)
            if tuple(output_gids) != stage.output_gids:
                outputs = {"output_gid": output_gids[0]} if isinstance(stage, StandaloneStage) else {
                    "output_gids": tuple(output_gids),
                }
                scheduled[index] = depth, order, replace(stage, **outputs, epilogues=tuple(epilogues))
        # Keep the original groups and their storage boundaries.
        return {
            key: tuple(
                (remaining, tuple(gid for gid in outputs if gid not in absorbed), states, registers)
                for nodes, outputs, states, registers in chunks
                if (remaining := tuple(gid for gid in nodes if gid not in absorbed))
            )
            for key, chunks in groups.items()
        }


def _cross_section_batches(scheduled):
    groups = defaultdict(list)
    for depth, _, stage in scheduled:
        if isinstance(stage, StandaloneStage) and stage.op in _BATCHABLE and stage.input_gids:
            groups[(depth, stage.op, stage.is_batched)].append(stage)

    for depth, _, stage in scheduled:
        if not (isinstance(stage, StandaloneStage) and stage.op in _BATCHABLE and stage.input_gids):
            yield stage
            continue
        same_op = groups.pop((depth, stage.op, stage.is_batched), ())
        if len(same_op) > 1:
            yield BatchedStandaloneStage(
                stage.op,
                tuple(member.input_gids[0] for member in same_op),
                tuple(member.output_gid for member in same_op),
                is_batched=stage.is_batched,
                epilogues=tuple((member.epilogues or (IDENTITY_EPILOGUE,))[0] for member in same_op)
                if any(member.epilogues for member in same_op) else (),
            )
        elif same_op:
            yield stage


def _window_stages(graph, depths, groups, batched_gids):
    for (deps, window, family), members in groups.items():
        operands = []
        for dep in deps:
            node = graph[dep]
            if node.op == "const":
                operands.append(node.attrs["val"])
            elif node.op == "param":
                operands.append(ParamSlot(node.attrs["name"]))
            else:
                operands.append(dep)
        depth = max(depths[dep] for dep in deps) + 1
        batched = any(dep in batched_gids for dep in deps)
        if family == "pair":
            covariances = [gid for gid in members if graph[gid].op == "rolling_cov"]
            correlations = [gid for gid in members if graph[gid].op == "rolling_corr"]
            chunks = [(gid,) for gid in covariances[1:]] + [(*covariances[:1], *correlations)]
        else:
            chunks = [tuple(members)]
        cls = RollingExtremaStage if family == "extrema" else RollingWindowStage
        for chunk in chunks:
            operations = tuple(graph[gid].op for gid in chunk)
            ddof = graph[chunk[0]].attrs.get("ddof", 0)
            yield depth, 0, cls(operations, tuple(operands), chunk, window, ddof, batched)


def _stage_producers(stages):
    return {gid: index for index, stage in enumerate(stages) for gid in stage.output_gids}


def _split_pointwise_branches(stages, graph, batched_gids):
    """Keep disconnected pointwise branches with the same readiness together."""
    producers = _stage_producers(stages)
    for stage in stages:
        if not isinstance(stage, FusedStage) or stage.lowered.is_stateful or len(stage.output_gids) < 2:
            yield stage
            continue

        parents = {gid: gid for gid in stage.node_gids}

        def find(gid):
            while gid != parents[gid]:
                parents[gid] = parents[parents[gid]]
                gid = parents[gid]
            return gid

        for gid in stage.node_gids:
            for dep in _value_inputs(graph[gid]):
                if dep in parents:
                    parents[find(gid)] = find(dep)
        components = defaultdict(list)
        for gid in stage.node_gids:
            components[find(gid)].append(gid)
        if len(components) == 1:
            yield stage
            continue

        groups = defaultdict(list)
        for nodes in components.values():
            dependencies = frozenset(
                producers[dep] for gid in nodes for dep in _value_inputs(graph[gid])
                if dep in producers and dep not in parents
            )
            groups[dependencies].extend(nodes)
        if len(groups) == 1:
            yield stage
            continue

        # Keep every existing data boundary inside each component, so the
        # generated arithmetic retains its original precision and stores.
        for nodes in groups.values():
            node_gids = tuple(sorted(nodes))
            members = set(node_gids)
            dependencies = {dep for gid in node_gids for dep in _value_inputs(graph[gid])}
            input_gids = tuple(gid for gid in stage.input_gids if gid in dependencies)
            output_gids = tuple(gid for gid in stage.output_gids if gid in members)
            if output_gids:
                lowered = _lower_fused(
                    graph, node_gids, input_gids, output_gids, False,
                    stage.lowered.is_batched, batched_gids, stage.lowered.compute_dtype,
                )
                yield replace(stage, node_gids=node_gids, input_gids=input_gids,
                              output_gids=output_gids, lowered=lowered)


def _absorb_shifts(stages, graph, roots, batched_gids, config):
    """Replace lag-only buffers while preserving existing FP32 store boundaries."""
    uses = defaultdict(list)
    for index, stage in enumerate(stages):
        for gid in stage.input_gids:
            uses[gid].append(index)
    clocked = set()
    for gid, node in enumerate(graph):
        if "timeframe" in node.attrs or any(dep in clocked for dep in node.input_gids):
            clocked.add(gid)
    elided = {}
    bindings = defaultdict(list)
    for stage in stages:
        if not isinstance(stage, StandaloneStage) or stage.op != "shift" or not stage.input_gids:
            continue
        gid = stage.output_gid
        (source,) = stage.input_gids
        consumers = uses[gid]
        if (gid in roots or gid in clocked or not consumers or source in elided
                or not isinstance(stage.attrs["periods"], int) or stage.attrs["periods"] >= 2**63):
            continue
        if any(
            not isinstance(stages[index], FusedStage)
            or stages[index].lowered.timeframes
            or len(stages[index].node_gids) + len(bindings[index]) >= config.max_fused_nodes
            for index in consumers
        ):
            continue
        elided[gid] = source
        for index in consumers:
            bindings[index].append(gid)

    for index, stage in enumerate(stages):
        if isinstance(stage, StandaloneStage) and stage.output_gid in elided:
            continue
        shifted = tuple(bindings.get(index, ()))
        if shifted:
            input_gids = tuple(dict.fromkeys(elided.get(gid, gid) for gid in stage.input_gids))
            lowered = _lower_fused(
                graph, stage.node_gids, input_gids, stage.output_gids, stage.lowered.is_stateful,
                stage.lowered.is_batched, batched_gids, stage.lowered.compute_dtype, shifted,
            )
            stage = replace(stage, input_gids=input_gids, lowered=lowered)
        yield stage


def _locality_ranks(dependencies, outputs, root_stages):
    # Sethi–Ullman priorities estimate how many panels each prerequisite
    # needs, assuming earlier prerequisites leave one result live.
    pressure = []
    for deps, stage_outputs in zip(dependencies, outputs, strict=True):
        costs = sorted((pressure[dep] for dep in deps), reverse=True)
        pressure.append(max((cost + held for held, cost in enumerate(costs)), default=stage_outputs))

    def priority(index):
        return -pressure[index], index

    # Iterative postorder traversal also handles long dependency chains.
    ranks = {}
    seen = set()
    stack = list(reversed(tuple(range(len(outputs)))))
    stack.extend(sorted(set(root_stages), key=priority, reverse=True))
    while stack:
        index = stack.pop()
        if index < 0:
            ranks[~index] = len(ranks)
        elif index not in seen:
            seen.add(index)
            stack.append(~index)
            stack.extend(sorted(dependencies[index], key=priority, reverse=True))
    return ranks


def _locality_schedule(stages, roots):
    """Follow a dependency branch and prioritize ready last-use consumers."""
    producers = _stage_producers(stages)
    if not any(gid in producers for stage in stages for gid in stage.input_gids):
        yield from stages
        return

    inputs = [tuple(dict.fromkeys(gid for gid in stage.input_gids if gid in producers)) for stage in stages]
    dependencies = [tuple(dict.fromkeys(producers[gid] for gid in deps)) for deps in inputs]
    temporary_inputs = [tuple(gid for gid in deps if gid not in roots) for deps in inputs]
    outputs = [len(stage.output_gids) for stage in stages]
    ranks = _locality_ranks(dependencies, outputs, (producers[gid] for gid in roots if gid in producers))
    remaining_uses = defaultdict(set)
    successors = [[] for _ in stages]
    for index, (deps, temps) in enumerate(zip(dependencies, temporary_inputs, strict=True)):
        for dep in deps:
            successors[dep].append(index)
        for gid in temps:
            remaining_uses[gid].add(index)

    pending = [len(deps) for deps in dependencies]
    finished_at = [-1] * len(stages)
    ready = []

    def prefer_release(index):
        temps = temporary_inputs[index]
        released = sum(len(remaining_uses[gid]) == 1 for gid in temps)
        if released and released >= outputs[index]:
            newest = max(finished_at[producers[gid]] for gid in temps)
            heappush(ready, (0, -newest, -released, ranks[index], index))

    def add_ready(index):
        heappush(ready, (1, 0, 0, ranks[index], index))
        prefer_release(index)

    for index, count in enumerate(pending):
        if count == 0:
            add_ready(index)
    for order in range(len(stages)):
        while finished_at[ready[0][-1]] >= 0:
            heappop(ready)
        index = heappop(ready)[-1]
        finished_at[index] = order
        yield stages[index]

        for gid in temporary_inputs[index]:
            remaining = remaining_uses[gid]
            remaining.remove(index)
            if len(remaining) == 1:
                (consumer,) = remaining
                if pending[consumer] == 0:
                    prefer_release(consumer)
        for consumer in successors[index]:
            pending[consumer] -= 1
            if pending[consumer] == 0:
                add_ready(consumer)


def _partition(
    exprs: Exprs | None,
    config: CompileConfig | None = None,
    *,
    expr: Expr | None = None,
    batch_cross_sections: bool = True,
    allow_inputless: bool = False,
) -> Plan:
    if expr is not None:
        if exprs is not None:
            raise TypeError("Specify only one of exprs and expr")
        exprs = expr
    roots, output_type, output_keys = _normalize_roots(exprs)
    if config is None:
        config = CompileConfig()
    elif not isinstance(config, CompileConfig):
        raise TypeError("config must be a CompileConfig")
    graph, root_gids, consumers = _canonicalize(roots)
    root_set = set(root_gids)
    root_literals = {gid: graph[gid].attrs["val"] for gid in root_set if graph[gid].op == "const"}
    inputs = {gid: node.attrs["tensor"] for gid, node in enumerate(graph) if node.op == "input"}
    if not inputs and not allow_inputless:
        raise ValueError("An expression must reference at least one input tensor")

    depths: list[int] = []
    fused_groups = defaultdict(list)
    scheduled: list[tuple[int, int, Stage]] = []
    rolling_pairs = defaultdict(dict)
    window_groups = defaultdict(list)
    batched_gids: set[int] = set()
    param_slots: dict[ParamSlot, None] = {}
    gid_params: list[frozenset[str]] = []

    for gid, node in enumerate(graph):
        deps = node.input_gids
        attrs = node.attrs
        scale_param = attrs.get("scale_param")
        dependencies = frozenset().union(*(gid_params[dep] for dep in deps))
        if node.op == "param":
            dependencies |= {attrs["name"]}
        if attrs.get("batched_input", False):
            dependencies |= {"__prebatched__"}
        if scale_param is not None:
            dependencies |= {scale_param}
        gid_params.append(dependencies)
        if scale_param is not None:
            coefficient = ParamSlot(scale_param, force_fp64=True)
            param_slots[coefficient] = None
            attrs = {"a": coefficient}
        is_batched = (node.op == "param" or node.attrs.get("batched_input", False)
                      or scale_param is not None or any(dep in batched_gids for dep in deps))
        if is_batched:
            batched_gids.add(gid)
        if node.op == "param":
            param_slots[ParamSlot(node.attrs["name"])] = None
        for dep in _period_inputs(node):
            if graph[dep].op == "param":
                param_slots[ParamSlot(graph[dep].attrs["name"], is_period=True)] = None
        depth = max((depths[dep] for dep in deps), default=0)
        category = node.category
        if category in (OpCategory.STANDALONE_TS, OpCategory.CROSS_SECTIONAL):
            depth += 1
            if node.op in _WINDOW_OPS:
                family = node.op
                if node.op in _EXTREMA_OPS:
                    family = "extrema"
                elif node.op in _PAIR_WINDOW_OPS:
                    family = "pair"
                window_groups[(deps, node.attrs["window"], family)].append(gid)
                depths.append(depth)
                continue
            (dep,) = deps
            if node.op in _ROLLING_PROJECTIONS:
                key = (depth, dep, node.attrs["window"], node.attrs["ddof"])
                rolling_pairs[key][node.op] = gid
                depths.append(depth)
                continue
            scalar = graph[dep].attrs["val"] if graph[dep].op == "const" else None
            if graph[dep].op == "param":
                scalar = ParamSlot(graph[dep].attrs["name"])
            stage = StandaloneStage(
                node.op, category, deps if scalar is None else (), gid, attrs, scalar, is_batched,
            )
            scheduled.append((depth, 0, stage))
        elif category in (OpCategory.FUSABLE, OpCategory.ELEMENTWISE) and node.op not in ("const", "period") and (node.op != "param" or gid in root_set):
            fused_groups[(depth, is_batched)].append(gid)
        depths.append(depth)

    for (depth, dep, window, ddof), projections in rolling_pairs.items():
        source = graph[dep]
        scalar = source.attrs["val"] if source.op == "const" else None
        if source.op == "param":
            scalar = ParamSlot(source.attrs["name"])
        deps = (dep,) if scalar is None else ()
        batched = dep in batched_gids
        attrs = {"window": window, "ddof": ddof}
        if len(projections) == 2:
            outputs = (projections["mean_projection"], projections["std_projection"])
            stage = RollingMeanStdStage(deps, outputs, attrs, scalar, batched)
        else:
            (op, gid), = projections.items()
            operation = "rolling_mean" if op == "mean_projection" else "rolling_std"
            if operation == "rolling_mean":
                del attrs["ddof"]
            stage = StandaloneStage(operation, OpCategory.STANDALONE_TS, deps, gid, attrs, scalar, batched)
        scheduled.append((depth, 0, stage))

    scheduled.extend(_window_stages(graph, depths, window_groups, batched_gids))

    groups = {
        key: tuple(_split_group(graph, group, consumers, root_set, config))
        for key, group in fused_groups.items()
    }
    if (not scheduled and len(root_gids) == 1 and groups.keys() == {(0, False), (0, True)}
            and any("timeframe" in node.attrs or node.op in (
                "power", "signedpower", "eq", "ne", "logical_and", "logical_or", "logical_not",
            ) for node in graph)):
        # When the whole factor fits, run fixed-period branches in the same
        # parameter program and avoid materializing base-aligned intermediates.
        combined = sorted(fused_groups[(0, False)] + fused_groups[(0, True)])
        merged = tuple(_split_group(graph, combined, consumers, root_set, config))
        if len(merged) == 1:
            groups = {(0, True): merged}

    if config.fuse_epilogues and scheduled:
        groups = EpilogueFusePass(graph, consumers, root_set, groups, config.compute_dtype).run(scheduled, groups)

    for (depth, is_batched), chunks in groups.items():
        for node_gids, output_gids, states, registers in chunks:
            members = set(node_gids)
            input_gids = tuple(dict.fromkeys(
                dep for gid in node_gids for dep in _value_inputs(graph[gid])
                if dep not in members and graph[dep].op not in ("const", "param")
            ))
            lowered = _lower_fused(
                graph, node_gids, input_gids, output_gids, registers > 0, is_batched, batched_gids, config.compute_dtype,
            )
            count = sum(slot.group == idx if isinstance(slot, EwmSlot) else op in _STATE_REGS
                        for idx, (op, _, slot) in enumerate(lowered.nodes))
            stage = FusedStage(node_gids, input_gids, output_gids, lowered, count, states, registers)
            scheduled.append((depth, 2 if is_batched else 1, stage))

    # At each depth, a fusion group can consume barriers at that same depth.
    scheduled.sort(key=lambda entry: (entry[0], entry[1]))
    stages = tuple(_cross_section_batches(scheduled)) if batch_cross_sections else tuple(
        stage for _, _, stage in scheduled
    )
    if config.locality_first and len(stages) > 1:
        stages = tuple(_split_pointwise_branches(stages, graph, batched_gids))
    if config.fuse_shifts and any(node.op == "shift" for node in graph):
        stages = tuple(_absorb_shifts(stages, graph, root_set, batched_gids, config))
    if config.locality_first and len(stages) > 1:
        stages = tuple(_locality_schedule(stages, root_set))
    stage_params = tuple(
        frozenset().union(*(gid_params[gid] for gid in (
            stage.node_gids if isinstance(stage, FusedStage) else stage.output_gids
        ))) for stage in stages
    )
    return Plan(root_gids, inputs, stages, output_type, output_keys, root_literals,
                tuple(param_slots), frozenset(batched_gids), graph, tuple(gid_params), stage_params)
