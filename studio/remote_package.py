"""Run a confirmed Studio job through one authenticated native CUDA worker."""

import hashlib
import shlex
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from types import SimpleNamespace

from . import devices


def bootstrap(image, platform="linux"):
    """Only the length and digest of our own binary enter the remote shell."""
    digest = hashlib.sha256(image).hexdigest()
    if platform == "windows":
        from sandevistan._remote_windows import bootstrap as windows_bootstrap

        return windows_bootstrap(len(image), digest=digest)
    if platform != "linux":
        raise ValueError("不支持的远端运行环境")
    # Never use a configured project path for writes. Read the binary only
    # after a cache miss and publish it atomically, even across concurrent jobs.
    script = f"""set -eu
umask 077
unset CDPATH
case "$HOME" in /*) ;; *) exit 1 ;; esac
[ "$(uname -sm)" = "Linux x86_64" ]
cd "$HOME"
for dir in .cache sandevistan studio; do
    [ ! -L "$dir" ]
    mkdir -p "$dir"
    [ -O "$dir" ]
    cd "./$dir"
done
hash={digest}
file="./worker-$hash"
valid() {{
    [ -f "$1" ] && [ ! -L "$1" ] && [ -O "$1" ] &&
        [ "$(sha256sum <"$1")" = "$hash  -" ]
}}
if [ -x "$file" ] && valid "$file"; then
    printf SDVREUSE
else
    tmp=$(mktemp .upload.XXXXXXXX)
    trap 'rm -f "$tmp"' EXIT
    trap 'exit 1' HUP INT TERM
    printf SDVWRITE
    head -c {len(image)} >"$tmp"
    valid "$tmp" || exit 1
    chmod 700 "$tmp"
    mv -fT "$tmp" "$file"
    trap - EXIT HUP INT TERM
fi
printf SDVBOOT1
exec "$file"
"""
    return "exec sh -c " + shlex.quote(script)


@contextmanager
def session(package):
    from sandevistan._remote_cuda import RemoteGPU, connect

    node = devices.check_profile(package["node"])
    if not devices.auto_prepare(node):
        raise ValueError("该节点仅使用已有项目，请重新检测")
    platform = devices.node_platform(node)
    target = RemoteGPU(node["host"], port=node["port"], device=package["ordinal"],
                       platform=platform, cache=package.get("cache", False))

    def launch(image):
        return devices.ssh_command(node, bootstrap(image, platform))

    try:
        with connect(target, cached_command=launch) as worker:
            if worker.device_uuid() != package["uuid"].lower():
                raise ValueError("远端显卡顺序已变化，请重新检测并选择显卡")
            if worker.sm < 75:
                raise ValueError("远端轻量运行包需要计算能力 7.5 及以上")
            yield worker
    except (OSError, RuntimeError) as exc:
        # Never reflect arbitrary SSH stderr or authentication prompts to the UI.
        reason = str(exc)
        if "daily snapshot" in reason or "daily panel" in reason or "daily slice" in reason:
            raise ValueError("远端行情切片校验失败，请重新同步") from None
        if "Cannot build" in reason or "cross-compile" in reason:
            if platform == "windows" and "MinGW" in reason:
                raise ValueError("编译 Windows 运行包失败，请检查本机 MinGW-w64 x86-64 GCC 和 binutils") from None
            raise ValueError("本机编译运行包失败，请检查编译器和 Sandevistan 安装") from None
        if "Permission denied (" in reason or "Host key verification failed" in reason:
            raise ValueError("SSH 认证失败，请检查账号、登录方式和主机指纹") from None
        if "out of memory" in reason.lower() or "CUDA_ERROR_OUT_OF_MEMORY" in reason:
            raise ValueError("显存不足，请缩短回测时间或释放显存后重试") from None
        folder = r"Windows %LOCALAPPDATA%\Sandevistan" if platform == "windows" else "Linux 用户缓存目录"
        raise ValueError(f"远端运行包启动或执行失败，请检查 SSH、{folder}的写入与执行权限和 NVIDIA 驱动") from None


_SUMMARY_AHEAD = 8
_SUMMARY_BYTES = 8 << 20


def run_batches(worker, tasks, fwd, mask, start, portfolio, *, resident, signals=None,
                prefetch=None, stats=None, fixed_windows=False, period_grid=None, publish=None):
    """Run native batches. Studio can publish results on a separate thread."""
    import numpy as np

    from sandevistan._remote_batch import BatchQueue, ScoreGroups, ScoreRows
    from sandevistan._remote_grid import _summaries

    # CUDA scans and moments reduce each row independently. Amortize
    # controller launches without changing the durable batch limit.
    queue = BatchQueue(resident, pipeline=True, chunked=prefetch is not None,
                       result_rows=32 if fwd.is_cuda and signals is None else 0)
    aligned = {"all": (start, len(fwd))}
    if signals is None:
        data = SimpleNamespace(fwd_ret=fwd.contiguous(), tradable_mask=mask.contiguous())
        metrics = ("ic", "rank_ic", portfolio.mode)
    else:
        data = signals
        metrics = ("signals",)

    def enqueue(assignment):
        if resident.order_ids:
            hits, misses = [], []
            for task in assignment:
                (hits if len(task[1]) == 1 and task[1][0] in resident.order_ids else misses).append(task)
            if hits:
                # Lower only one representative. It supplies this request's
                # period, sizes, cutoffs and fee-independent portfolio kernel.
                programs = _programs(resident, *hits[0], data, metrics, start, portfolio,
                                     replay=True, fixed_windows=fixed_windows)
                built = next(programs, None)
                if built is not None:
                    (program, _, outputs), _, _ = built
                    keys = [ids[0] for _, ids, _ in hits]
                    stats["factorHits"] += len(keys)
                    for first in range(0, len(keys), program.capacity):
                        part = ScoreRows(keys[first:first + program.capacity], 1)
                        yield from queue.submit(program, part, {program.order_keys: part}, outputs)
                    assignment = misses
        score_limit = 32 if period_grid and period_grid.summary_preview else 16
        scores = ScoreGroups(queue, limit=score_limit)
        for expr, indices, vectors in assignment:
            programs = (_programs(
                resident, expr, indices, vectors, data, metrics, start, portfolio, fixed_windows=fixed_windows,
            ) if period_grid is None else ((period_grid.bind(expr), indices, vectors),))
            for built, group, params in programs:
                program, bindings, outputs = built
                rules = bindings.pop("rules", None)
                values = {buf: params[slot.name] for slot, buf in bindings.items()}
                if rules is not None:
                    values[rules] = signals.rules(group)
                if program.order_keys is not None:
                    values[program.order_keys] = group
                yield from scores.add(program, group, values, outputs)
                if period_grid is not None and getattr(worker, "daily", None) is not None:
                    worker.daily.stats["remoteFactors"] += len(group)
                if program.order_keys is not None:
                    # IDs are unique within a window. Only a fully committed
                    # job can hand its session to the next request.
                    resident.order_ids.update(group)
                    stats["factorStores"] += len(group)
        yield from scores.finish()

    def responses(reserve):
        assignment = tasks
        try:
            while assignment:
                # Reserve the successor before preparing the first packet.
                # The parameter expressions themselves stay lazy until that
                # packet is on the wire. Only one reservation may be pending.
                predecessor = queue.flight
                early = reserve() if reserve is not None and queue.pipeline and predecessor is None else None
                yield from enqueue(assignment)
                lookahead = reserve is not None
                yield from queue.dispatch(prefetch=lookahead, continuing=queue.chunked)
                if early is not None:
                    assignment = early
                elif queue.flight is not None:
                    # The next reservation becomes legal once the preceding
                    # assignment is published. The current one can stay queued.
                    yield from queue.drain_through(predecessor)
                    assignment = reserve()
                else:
                    break
            yield from queue.flush()
        finally:
            queue.close()

    def summarize(part, result):
        if "summaryMetrics" in result:
            return result
        if signals is not None:
            import torch

            from sandevistan.signals import _summarize

            return _summarize(torch.as_tensor(result["totals"], device=fwd.device), fwd.shape[1])
        if start:
            for key in ("ic", "rank_ic"):
                full = np.full((len(part), len(fwd)), np.nan, dtype=result[key].dtype)
                full[:, start:] = result[key]
                result[key] = full
        # The controller's FP64 CUDA scans and moments are row independent.
        # Preserve the old reduction width on CPU.
        rows = None if fwd.is_cuda else getattr(part, "reduction_rows", None)
        return _summaries(result, fwd.device, portfolio, start, aligned, reduction_rows=rows)

    def summaries():
        with closing(responses(prefetch)) as replies:
            for part, result in replies:
                yield part, summarize(part, result)

    if publish is None:
        return summaries()
    if queue.chunked and fwd.is_cuda and signals is None:
        _publish_async(responses, prefetch, summarize, publish, fwd.device, resident.stats)
    else:
        with closing(summaries()) as results:
            for part, result in results:
                publish(part, result)
    return None


def _publish_async(responses, prefetch, summarize, publish, device, stats):
    """Keep the planner, SSH reader, ordered result sink and writer independent."""
    import torch

    pending = deque()
    pending_bytes = 0
    stream = torch.cuda.Stream(device=device)

    def complete(part, result):
        with torch.no_grad(), torch.cuda.stream(stream):
            publish(part, summarize(part, result))

    def consume():
        nonlocal pending_bytes
        future, size = pending.popleft()
        pending_bytes -= size
        future.result()

    def drain():
        while pending:
            consume()

    def reserve():
        # Studio's pipe carries assignments and results. The final result
        # of the predecessor must be published before requesting more IDs.
        drain()
        return prefetch()

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="sdv-summary") as executor:
        try:
            with closing(responses(reserve)) as replies:
                for part, result in replies:
                    size = sum(values.nbytes for values in result.values())
                    while pending and (len(pending) >= _SUMMARY_AHEAD or pending_bytes + size > _SUMMARY_BYTES
                                       or pending[0][0].done()):
                        consume()
                    pending.append((executor.submit(complete, part, result), size))
                    pending_bytes += size
                    stats["summaryQueueMax"] = max(stats.get("summaryQueueMax", 0), len(pending))
            drain()
        finally:
            for future, _ in pending:
                future.cancel()


def _programs(resident, expr, indices, vectors, data, metrics, start, portfolio,
              *, replay=False, fixed_windows=False):
    import torch

    from sandevistan._grid_tiles import DAY_BLOCK, PARAM_BATCH, _factor_plan
    from sandevistan._remote_plan import UnsupportedRemoteStage, split_plan
    from sandevistan._remote_tiles import build_tiled_program

    plan, config, prepared = _factor_plan(expr)
    worker = resident.worker
    daily = getattr(worker, "daily", None)
    signals = metrics == ("signals",)
    single = len(indices) == 1 or (signals and not plan.param_slots)

    def build(split, *, optimize_scores=False, slots=0, controller=None, day_block=DAY_BLOCK):
        return build_tiled_program(
            resident, plan, prepared, split, config, data, start, portfolio,
            optimize_scores=optimize_scores, order_slots=slots, controller=controller, day_block=day_block,
        )

    try:
        # Only a grid can amortize the full operand panels. Preserve the
        # controller-tile path for isolated expressions, even with a lag.
        remote = split_plan(plan, prepared, config, metrics, portfolio, single=single, native_inputs=True,
                            fixed_windows=fixed_windows and not signals)
    except UnsupportedRemoteStage:
        remote = None
    if remote is not None:
        optimize_scores = not signals and worker.supports_pipeline
        slots = resident.order_slots if optimize_scores and not plan.param_slots and single else 0
        # ScoreGroups can combine the final date tile across vectors. Prefer
        # a whole trading window, but keep the original parameter group intact.
        # fits() drops pending modules on a miss, before any uploads or orders.
        days = prepared[0][0] - start
        block = min(512, days) if optimize_scores and not slots and not replay else DAY_BLOCK
        while block > DAY_BLOCK:
            built = build(remote, optimize_scores=True, day_block=block)
            if resident.fits(built[0], max(PARAM_BATCH, len(indices))):
                break
            block //= 2
        else:
            built = build(remote, optimize_scores=optimize_scores, slots=slots)
        if replay:
            if resident.replay_orders(built[0]):
                yield built, indices, vectors
            return
        if slots and not resident.fits(built[0], PARAM_BATCH):
            resident.order_slots = 0
            built = build(remote, optimize_scores=optimize_scores)
        fits = resident.fits(built[0], len(indices))
        if not fits and optimize_scores:
            # The optional rank caches must never displace the actual computation.
            built = build(remote)
            fits = resident.fits(built[0])
        if fits:
            if daily is not None:
                daily.stats["remoteFactors"] += len(indices)
            yield built, indices, vectors
            return
    if replay:
        return
    if daily is not None:
        daily.stats["localFactors"] += len(indices)
    # Prefer moving just fixed preprocessing to the controller. This keeps
    # parameter vectors together, including their original summary reductions.
    if plan.param_slots and plan.root_gids[0] in plan.batched_gids:
        try:
            split = split_plan(plan, prepared, config, metrics, portfolio, single=single,
                               storage_dtype=torch.float64)
        except UnsupportedRemoteStage:
            pass
        else:
            yield build(split), indices, vectors
            return
    # A controller-only operation still executes on the same FP64 tiles.
    # Keep just the current score tile on either side of the connection.
    params = vectors or {"combination": indices}
    yield build(([], {}), controller=params), indices, vectors
