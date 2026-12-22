"""Bounded worker-side storage for parameter-independent factor branches."""

from collections import OrderedDict

import numpy as np

from ._remote_cuda import Buffer


def _unused_inputs(program, skip, candidates):
    """Don't rebuild the inputs of a cached branch unless another launch needs them."""
    if candidates <= skip:
        return set()
    live = set(program.cache_inputs)
    unused = set()
    for index in reversed(range(len(program._launches))):
        if index in skip:
            continue
        if index not in program._stages:
            live.update(b.id for b in program._launches[index].args if isinstance(b, Buffer))
            continue
        _, inputs, outputs, _ = program._stages[index]
        if index in candidates and live.isdisjoint(outputs):
            unused.add(index)
        else:
            live.update(inputs)
    return unused


class FactorCache:
    """Store reusable fixed branches in a bounded, layout-local LRU.

    An entry names a byte range in one device allocation. All writes and
    subsequent reads are issued in program order on the same compute stream.
    No cache data or extra commands need to cross SSH between programs.
    """

    def __init__(self, worker, program, room, stats):
        self.entries = OrderedDict()
        self.arena = None
        self.stats = stats
        if not program.cache_inputs:
            return
        # The two-axis scheduler visits 16 inner periods at a time. Leave
        # space for the other branch, and never spend the VRAM safety margin.
        self.stride = max(b.size for b in program.cache_inputs.values())
        budget = 512 << 20
        if all(b.dtype == np.float64 for b in program.cache_inputs.values()):
            # Leave space for a working set of FP64 axes without crowding
            # out the computation or reserving a fixed amount on small GPUs.
            budget = min(1 << 30, max(budget, 24 * self.stride))
        self.capacity = min(32, min(budget, room // 4) // self.stride)
        if self.capacity <= len(program.cache_inputs):
            return
        size = self.stride * self.capacity
        self.arena = worker.allocate(size, np.dtype(np.uint8))
        stats["factorCacheBytes"] = max(stats.get("factorCacheBytes", 0), size)

    def bind(self, program, same_panels, bindings, skip):
        if self.arena is None:
            return set()
        if not same_panels:
            self.entries.clear()
        # Exact, transitive launch signatures include scalar bits, offsets,
        # dimensions and module IDs within this one binary-checked layout.
        # An untracked producer breaks the chain and cannot enter the cache.
        paths = {b.id: frozenset() for b in program._panels.values()}
        candidates = set()
        for index, (_, inputs, outputs, _) in program._stages.items():
            if not inputs <= paths.keys():
                continue
            path = frozenset([index]).union(*(paths[i] for i in inputs))
            paths.update(dict.fromkeys(outputs, path))
            if len(outputs) != 1 or not outputs <= program.cache_inputs.keys():
                continue
            key = tuple((i, program._stages[i]) for i in sorted(path))
            slot = self.entries.pop(key, None)
            if slot is None:
                # At least one slot per possible output is reserved. Moving
                # each binding to the end pins it through this entire group.
                if len(self.entries) == self.capacity:
                    _, slot = self.entries.popitem(last=False)
                else:
                    slot = len(self.entries)
                skip.discard(index)
                stat = "factorCacheMisses"
            else:
                if index not in skip:
                    self.stats["factorCacheRevisits"] = self.stats.get("factorCacheRevisits", 0) + 1
                skip.add(index)
                candidates.update(path)
                stat = "factorCacheHits"
            self.stats[stat] = self.stats.get(stat, 0) + 1
            self.entries[key] = slot
            bindings[next(iter(outputs))] = (self.arena.id, slot * self.stride)
        return _unused_inputs(program, skip, candidates)
