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


def factor_groups(metadata, workers, *, reuse=True, heavy=None):
    if not reuse:
        return [(max(1, sum(stages.values())), (index,)) for index, stages in enumerate(metadata)]
    heavy_flags = tuple(bool(flag) for flag in heavy) if heavy is not None else (False,) * len(metadata)
    groups = []
    normal = []
    for index, stages in enumerate(metadata):
        if heavy_flags[index]:
            # Factors exceeding single-pass workspace skip CSE and execute via
            # chunked fallback; schedule them individually heaviest-first so no
            # single worker accumulates a disproportionate tail of heavy jobs.
            cost = max(1, sum(stages.values())) * 3 + 1
            groups.append((cost, (index,)))
        else:
            normal.append(index)

    if normal:
        normal_meta = [metadata[index] for index in normal]
        costs = {key: cost for stages in normal_meta for key, cost in stages.items()}
        local_order = schedule_factor_order(normal_meta, costs, tuple((tuple(stages),) for stages in normal_meta))
        order = [normal[pos] for pos in local_order]
        # Pack CSE-friendly factors into ~4 coherent groups per worker (capped
        # at 160) so cross-factor stage reuse stays high without creating dozens
        # of small batches that repeatedly clear cache.
        target_groups = max(2 * workers, min(4 * workers, (len(order) + 15) // 16))
        group_size = min(160, max(2, (len(order) + target_groups - 1) // target_groups))
        for start in range(0, len(order), group_size):
            indices = tuple(order[start:start + group_size])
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
