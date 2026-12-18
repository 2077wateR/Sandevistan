"""Run a confirmed Studio job through one authenticated native CUDA worker."""

import hashlib
import shlex
from contextlib import contextmanager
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


def run_batches(worker, tasks, fwd, mask, start, portfolio, *, resident, fixed_ranks=None, signals=None,
                prefetch=None, stats=None):
    """Stream ordered replies while preparing at most one further assignment."""
    import numpy as np

    from sandevistan._remote_batch import BatchQueue, ScoreGroups, ScoreRows
    from sandevistan._remote_grid import _summaries

    queue = BatchQueue(resident, pipeline=True)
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
                programs = _programs(resident, *hits[0], data, metrics, start, portfolio, aligned,
                                     fixed_ranks, replay=True)
                built = next(programs, None)
                if built is not None:
                    (program, _, outputs), _, _ = built
                    keys = [ids[0] for _, ids, _ in hits]
                    stats["factorHits"] += len(keys)
                    for first in range(0, len(keys), program.capacity):
                        part = ScoreRows(keys[first:first + program.capacity], 1)
                        yield from queue.submit(program, part, {program.order_keys: part}, outputs)
                    assignment = misses
        scores = ScoreGroups(queue)
        for expr, indices, vectors in assignment:
            for built, group, params in _programs(
                resident, expr, indices, vectors, data, metrics, start, portfolio, aligned, fixed_ranks,
            ):
                program, bindings, outputs = built
                rules = bindings.pop("rules", None)
                values = {buf: params[slot.name] for slot, buf in bindings.items()}
                if rules is not None:
                    values[rules] = signals.rules(group)
                if program.order_keys is not None:
                    values[program.order_keys] = group
                yield from scores.add(program, group, values, outputs)
                if program.order_keys is not None:
                    # IDs are unique within a window. Only a fully committed
                    # job can hand its session to the next request.
                    resident.order_ids.update(group)
                    stats["factorStores"] += len(group)
        yield from scores.finish()

    def responses():
        assignment = tasks
        try:
            while assignment:
                yield from enqueue(assignment)
                yield from queue.dispatch(prefetch=prefetch is not None)
                if queue.flight is None:
                    break
                assignment = prefetch()
            yield from queue.flush()
        finally:
            queue.close()

    for part, result in responses():
        if signals is not None:
            import torch

            from sandevistan.signals import _summarize

            yield part, _summarize(torch.as_tensor(result["totals"], device=fwd.device), fwd.shape[1])
            continue
        if start:
            for key in ("ic", "rank_ic"):
                full = np.full((len(part), len(fwd)), np.nan, dtype=result[key].dtype)
                full[:, start:] = result[key]
                result[key] = full
        yield part, _summaries(result, fwd.device, portfolio, start, aligned,
                               reduction_rows=getattr(part, "reduction_rows", None))


def _programs(resident, expr, indices, vectors, data, metrics, start, portfolio, aligned, fixed_ranks,
              *, replay=False):
    from sandevistan._remote_plan import (
        UnsupportedRemoteStage,
        build_program,
        split_plan,
    )
    from sandevistan.runtime import _grid_plan, _grid_reuse_workspace, compute_grid

    plan, config, prepared = _grid_plan(expr, None)
    worker = resident.worker
    daily = getattr(worker, "daily", None)
    signals = metrics == ("signals",)
    single = len(indices) == 1 or (signals and not plan.param_slots)

    def build(split, *, optimize_scores=False, slots=0):
        return build_program(
            resident, plan, prepared, split, config, data, metrics, start, portfolio,
            False, aligned, daily=True, score_suffix=not signals, optimize_scores=optimize_scores,
            order_slots=slots,
        )

    # Keep the authorized raw inputs stable across changing fixed periods.
    # Unsupported or oversized fixed stages can still run on the controller.
    if daily is not None or signals or (fixed_ranks is not None and worker.supports_bulk):
        try:
            remote = split_plan(plan, prepared, config, metrics, portfolio, single=single, native_inputs=True)
        except UnsupportedRemoteStage:
            remote = None
        if remote is not None:
            optimize_scores = not signals and worker.supports_pipeline
            slots = resident.order_slots if optimize_scores and not plan.param_slots and single else 0
            built = build(remote, optimize_scores=optimize_scores, slots=slots)
            if replay:
                if resident.replay_orders(built[0]):
                    yield built, indices, vectors
                return
            if slots and not resident.fits(built[0], 16):
                resident.order_slots = 0
                built = build(remote, optimize_scores=optimize_scores)
            fits = resident.fits(built[0], len(indices) if optimize_scores else 1)
            if not fits and optimize_scores:
                # A missing optional cache must not force the factor back onto the controller.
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

    if fixed_ranks is not None and daily is None:
        workspace = _grid_reuse_workspace(plan, prepared[0], 1)
        plan, prepared = fixed_ranks.apply(plan, config, prepared, workspace)
    try:
        split = split_plan(plan, prepared, config, metrics, portfolio, single=single)
    except UnsupportedRemoteStage:
        for pos, index in enumerate(indices):
            params = {key: [values[pos]] for key, values in vectors.items()}
            factor = compute_grid(expr, params or {"combination": [index]})[0]
            yield build(([], {plan.root_gids[0]: factor})), [index], params
    else:
        yield build(split), indices, vectors
