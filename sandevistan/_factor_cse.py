"""Call-local reuse of the FP32 stores already emitted by a factor plan."""

from collections import Counter, OrderedDict, defaultdict, deque
from collections.abc import Mapping
from hashlib import sha256
from struct import pack

import torch

from .epilogue import IDENTITY_EPILOGUE
from .partition import BatchedStandaloneStage, EwmSlot, FusedStage, ParamSlot, RollingWindowStage
from .timeframe import TimeframeIndex


_MIB = 1024**2


def tensor_identity_token(tensor):
    """Identify a tensor view and the version of its storage within a call."""
    try:
        version = tensor._version
    except RuntimeError:
        # Inference tensors have no counter and are matched by object only.
        version = ("inference", id(tensor))
    return (
        tensor.data_ptr(), version, tensor.storage_offset(), tensor.stride(), tuple(tensor.shape),
        str(tensor.dtype), str(tensor.device), str(tensor.layout), tensor.is_conj(), tensor.is_neg(),
    )


def _tensor_token(tensor, tensor_tokens):
    key = id(tensor)
    if key not in tensor_tokens:
        tensor_tokens[key] = tensor_identity_token(tensor)
    return tensor_tokens[key]


def _literal(value, tensor_tokens):
    if isinstance(value, float):
        return ("f64", pack(">d", value))
    if isinstance(value, torch.Tensor):
        return ("tensor", _tensor_token(value, tensor_tokens))
    if isinstance(value, TimeframeIndex):
        return ("clock", value.length, _tensor_token(value.bar_close_mask, tensor_tokens))
    if isinstance(value, ParamSlot):
        raise ValueError("Cross-factor CSE requires non-parameterized expressions")
    if isinstance(value, Mapping):
        return tuple((name, _literal(item, tensor_tokens)) for name, item in sorted(value.items()))
    if isinstance(value, tuple):
        return tuple(_literal(item, tensor_tokens) for item in value)
    if value is None or isinstance(value, (bool, int, str)):
        return value
    raise TypeError(f"Unsupported stage key attribute: {type(value).__name__}")


def _digest(*parts):
    return sha256(repr(parts).encode("utf-8")).digest()


def _fused_keys(stage, input_keys, config_key, tensor_tokens):
    lowered = stage.lowered
    params = tuple(_literal(value, tensor_tokens) for value in lowered.param_values)
    clocks = {node: (_literal(lowered.timeframes[axis], tensor_tokens), mode)
              for node, axis, mode in lowered.timeframe_nodes}
    context = (config_key, lowered.compute_dtype, lowered.is_stateful, lowered.is_batched)
    keys = []
    for index, (op, inputs, slot) in enumerate(lowered.nodes):
        if op == "input":
            key = _digest("fused-input", input_keys[slot], lowered.batched_inputs[slot])
        else:
            if isinstance(slot, EwmSlot):
                scalar = (params[slot.alpha], params[slot.decay], params[slot.minimum],
                          slot.adjust, slot.ignore_na, slot.bias)
            elif isinstance(slot, tuple):
                scalar = tuple(params[parameter] for parameter in slot)
            else:
                scalar = None if slot is None else params[slot]
            key = _digest(op, tuple(keys[dep] for dep in inputs), scalar, clocks.get(index))
        keys.append(key)

    if lowered.compute_dtype == "float32":
        # Contraction can depend on the other users of a multiply in its
        # kernel. Require the same FP32 kernel and bindings, even if a smaller
        # closure for one output alone would otherwise look identical.
        kernel = _digest(lowered.nodes, lowered.out_ids, lowered.batched_inputs,
                         params, input_keys, tuple(clocks.items()))
        context += (kernel,)
    return tuple(_digest("fused", context, keys[out]) for out in lowered.out_ids)


def _standalone_keys(stage, graph_keys, config_key, tensor_tokens):
    context = type(stage).__name__, config_key, stage.is_batched
    epilogues = stage.epilogues or (IDENTITY_EPILOGUE,) * len(stage.output_gids)
    transforms = tuple(_literal(epilogue, tensor_tokens) for epilogue in epilogues)

    if isinstance(stage, RollingWindowStage):
        operands = tuple(graph_keys[value] if isinstance(value, int) else _literal(value, tensor_tokens)
                         for value in stage.operands)
        # A companion output can select a different scan or workspace layout.
        context += (stage.operations, stage.window, stage.ddof, operands)
        return tuple(_digest(context, op, transform)
                     for op, transform in zip(stage.operations, transforms, strict=True))

    dependencies = tuple(graph_keys[gid] for gid in stage.input_gids)
    attributes = _literal(stage.attrs, tensor_tokens)
    if isinstance(stage, BatchedStandaloneStage):
        context += (stage.op, attributes)
        return tuple(_digest(context, dependency, transform)
                     for dependency, transform in zip(dependencies, transforms, strict=True))

    context += (getattr(stage, "op", None), attributes, dependencies, _literal(stage.scalar_input, tensor_tokens))
    return tuple(_digest(context, index, transform) for index, transform in enumerate(transforms))


def stage_output_keys(plan, config, tensor_tokens=None):
    """Return SHA-256 keys in stage order, aligned with every stage's output gids."""
    tokens = {} if tensor_tokens is None else tensor_tokens
    graph_keys = {gid: _digest("input", _tensor_token(tensor, tokens),
                               plan.graph[gid].attrs.get("batched_input", False))
                  for gid, tensor in plan.inputs.items()}
    config_key = (config.compute_dtype, config.block_n, config.pointwise_block)
    results = []
    for stage in plan.stages:
        if isinstance(stage, FusedStage):
            keys = _fused_keys(stage, tuple(graph_keys[gid] for gid in stage.input_gids), config_key, tokens)
        else:
            keys = _standalone_keys(stage, graph_keys, config_key, tokens)
        graph_keys.update(zip(stage.output_gids, keys, strict=True))
        results.append(keys)
    return tuple(results)


def stage_output_costs(plan):
    """Assign relative launch costs for residency and locality decisions."""
    result = []
    for stage in plan.stages:
        if isinstance(stage, FusedStage):
            cost = 4 if stage.lowered.is_stateful else 2
        elif isinstance(stage, RollingWindowStage):
            cost = 8
        elif getattr(stage, "op", None) == "shift":
            cost = 1
        elif getattr(stage, "op", None) in ("cs_rank", "cs_neutralize", "cs_winsorize"):
            cost = 12
        else:
            cost = 5
        result.append((cost,) * len(stage.output_gids))
    return tuple(result)


def schedule_factor_order(factor_stage_keys, costs=None, grouped_keys=None):
    """Greedily cluster related factors using shared stage-output keys."""
    keys = tuple(frozenset(values) for values in factor_stage_keys)
    owners = defaultdict(set)
    for index, outputs in enumerate(keys):
        for key in outputs:
            owners[key].add(index)
    costs = {} if costs is None else costs
    ordered = (tuple(tuple(sorted(outputs)) for outputs in keys) if grouped_keys is None else
               tuple(tuple(key for group in groups for key in group) for groups in grouped_keys))
    pending = set(range(len(keys)))
    recent = OrderedDict()
    schedule = []
    while pending:
        hot = set(recent)
        candidates = set().union(*(owners[key] for key in hot))
        candidates.intersection_update(pending)
        if candidates:
            def score(index):
                common = keys[index] & hot
                # Prefer batches that reuse much of their work and give
                # shorter dependency chains a modest locality advantage.
                count = len(common)
                return (count / (10 + len(keys[index]))**0.25, count,
                        sum(costs.get(key, 1) for key in common), -index)

            current = max(candidates, key=score)
        else:
            current = min(pending)
        for key in ordered[current]:
            saved_for = owners[key]
            saved_for.discard(current)
            if saved_for:
                recent[key] = None
                recent.move_to_end(key)
            else:
                recent.pop(key, None)
        while len(recent) > 20:
            recent.popitem(last=False)
        pending.remove(current)
        schedule.append(current)
    return tuple(schedule)


class FactorStageCache:
    """Keep shared stage stores within the local budget and remaining lifetimes."""

    def __init__(self, remaining_uses, budget_bytes, entry_cost=None, *, future_factors=None):
        self.entries = {}
        self.remaining_uses = Counter(remaining_uses)
        self.entry_cost = {} if entry_cost is None else entry_cost
        self.current_bytes = 0
        self.budget_bytes = max(0, budget_bytes)
        self._limit = self.budget_bytes
        self._sizes = {}
        self._pending_uses = None
        if future_factors is not None:
            self._pending_uses = defaultdict(deque)
            for position, keys in enumerate(future_factors):
                for key in set(keys):
                    self._pending_uses[key].append(position)
        self._position = 0
        self._requested = set()
        self.stages_total = 0
        self.stages_skipped = 0
        self.stage_outputs_reused = 0
        self.cache_evictions = 0
        self.peak_cache_bytes = 0

    def lookup(self, keys):
        self.stages_total += 1
        self._requested.update(keys)
        if not all(key in self.entries for key in keys):
            return None
        self.stages_skipped += 1
        self.stage_outputs_reused += len(keys)
        return tuple(self.entries[key] for key in keys)

    def _priority(self, key):
        uses = self.remaining_uses[key] - 1
        cost = self.entry_cost.get(key, 1)
        value = uses * cost, uses, cost
        if self._pending_uses is None:
            return value
        pending = self._pending_uses[key]
        in_current = pending[0] == self._position
        if in_current and key not in self._requested:
            # A factor in flight should keep inputs it has yet to look up.
            return 0, uses, cost
        future = pending[in_current] if len(pending) > in_current else float("inf")
        # Prefer imminently reused outputs, then those that save more work.
        return self._position - future, uses, cost

    def _remove(self, key):
        del self.entries[key]
        self.current_bytes -= self._sizes.pop(key)

    def _evict(self, key):
        self._remove(key)
        self.cache_evictions += 1

    def trim(self, budget_bytes):
        """Apply a caller's current device-headroom limit to cache residency."""
        self._limit = max(0, min(self.budget_bytes, budget_bytes))
        while self.current_bytes > self._limit:
            self._evict(min(self.entries, key=self._priority))

    def admit(self, keys, outputs):
        if not self._limit:
            return
        for key, output in zip(keys, outputs, strict=True):
            if key in self.entries or self.remaining_uses[key] <= 1:
                continue
            # Count the whole backing storage, including a possible view.
            size = output.untyped_storage().nbytes()
            if size > self._limit:
                continue
            shortage = self.current_bytes + size - self._limit
            if shortage > 0:
                priority = self._priority(key)
                victim = min(self.entries, key=self._priority)
                if self._priority(victim) > priority:
                    continue
                if self._sizes[victim] >= shortage:
                    self._evict(victim)
                elif not self._make_room(shortage, priority):
                    continue
            self.entries[key] = output
            self._sizes[key] = size
            self.current_bytes += size
            self.peak_cache_bytes = max(self.peak_cache_bytes, self.current_bytes)

    def _make_room(self, shortage, priority):
        # Retain existing entries if several cannot make enough room without
        # displacing one of higher priority than the candidate.
        victims = []
        for key in sorted(self.entries, key=self._priority):
            if self._priority(key) > priority:
                break
            victims.append(key)
            shortage -= self._sizes[key]
            if shortage <= 0:
                for victim in victims:
                    self._evict(victim)
                return True
        return False

    def finish_factor(self, keys):
        for key in set(keys):
            self.remaining_uses[key] -= 1
            if self._pending_uses is not None:
                self._pending_uses[key].popleft()
            if not self.remaining_uses[key]:
                del self.remaining_uses[key]
                if self._pending_uses is not None:
                    del self._pending_uses[key]
                if key in self.entries:
                    self._remove(key)
        self._requested.clear()
        self._position += 1

    def stats(self):
        return {
            "stages_total": self.stages_total,
            "stages_skipped": self.stages_skipped,
            "stage_outputs_reused": self.stage_outputs_reused,
            "cache_hits": self.stages_skipped,
            "hit_ratio": self.stages_skipped / self.stages_total if self.stages_total else 0.0,
            "evictions": self.cache_evictions,
            "cache_evictions": self.cache_evictions,
            "peak_cache_bytes": self.peak_cache_bytes,
            "peak_cache_mb": self.peak_cache_bytes / _MIB,
            "budget_bytes": self.budget_bytes,
        }

    def clear(self):
        self.entries.clear()
        self._sizes.clear()
        self.remaining_uses.clear()
        if self._pending_uses is not None:
            self._pending_uses.clear()
        self._requested.clear()
        self.current_bytes = 0
