"""Weighted range sizing and locality-aware scheduling of independent factor jobs."""

from collections import Counter

from ._factor_cse import schedule_factor_order


def guided_size(worker, remaining, offset, capacities, rates, *, fast_axis=1):
    capacity = capacities[worker]
    minimum = min(8, capacity)
    size = min(capacity, max(minimum, int(0.5 * remaining * rates[worker] / sum(rates))))
    if fast_axis <= capacity and remaining > 2 * sum(capacities):
        # End on a prefix boundary even when a probe ended mid-prefix.
        aligned = (offset + max(size, fast_axis)) // fast_axis * fast_axis - offset
        if 0 < aligned <= capacity:
            size = aligned
    return min(size, remaining)


def factor_groups(metadata, workers, *, reuse=True):
    if not reuse:
        return [(max(1, sum(stages.values())), (index,)) for index, stages in enumerate(metadata)]
    costs = {key: cost for stages in metadata for key, cost in stages.items()}
    order = schedule_factor_order(metadata, costs, tuple((tuple(stages),) for stages in metadata))
    group_size = min(32, max(2, (len(order) + 2 * workers - 1) // (2 * workers)))
    groups = []
    for start in range(0, len(order), group_size):
        indices = order[start:start + group_size]
        counts = Counter(key for i in indices for key in metadata[i])
        # Shared work is generally performed once, but still costs something
        # to look up and may be recomputed under cache pressure.
        cost = sum(costs[key] * (1 + 0.25 * (count - 1)) for key, count in counts.items())
        groups.append((max(1, cost) + len(indices), indices))
    return sorted(groups, key=lambda group: -group[0])


def earliest_worker(workers, queued_cost, rates, cost):
    return min(workers, key=lambda worker: ((queued_cost[worker] + cost) / rates[worker], worker))


def updated_rate(previous, cost, elapsed):
    return 0.65 * previous + 0.35 * cost / max(elapsed, 1e-6)
