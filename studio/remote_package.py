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


def run_batch(worker, expr, vectors, indices, fwd, mask, start, portfolio, *, resident=None, fixed_ranks=None):
    """Return daily curves as well as summaries, including single fixed formulas."""
    import numpy as np

    from sandevistan._remote_grid import _summaries
    from sandevistan._remote_plan import (
        UnsupportedRemoteStage,
        build_program,
        split_plan,
    )
    from sandevistan.runtime import _grid_plan, _grid_reuse_workspace, compute_grid

    plan, config, prepared = _grid_plan(expr, None)
    daily = getattr(worker, "daily", None)
    if fixed_ranks is not None and daily is None:
        workspace = _grid_reuse_workspace(plan, prepared[0], 1)
        plan, prepared = fixed_ranks.apply(plan, config, prepared, workspace)
    metrics = ("ic", "rank_ic", portfolio.mode)
    data = SimpleNamespace(fwd_ret=fwd.contiguous(), tradable_mask=mask.contiguous())
    aligned = {"all": (start, len(fwd))}

    def programs():
        if daily is not None:
            # The native worker can execute fixed rolling and rank stages
            # directly on its copy, including fixed-period, two-weight grids.
            try:
                remote = split_plan(plan, prepared, config, metrics, portfolio,
                                    single=len(indices) == 1, native_inputs=True)
            except UnsupportedRemoteStage:
                daily.stats["localFactors"] += len(indices)
            else:
                daily.stats["remoteFactors"] += len(indices)
                yield remote, indices, vectors
                return
        try:
            split = split_plan(plan, prepared, config, metrics, portfolio, single=len(indices) == 1)
        except UnsupportedRemoteStage:
            # Materialize unsupported factors one at a time on the controller GPU.
            # Portfolio simulation and both daily IC series still run on the worker.
            for pos, index in enumerate(indices):
                params = {key: [values[pos]] for key, values in vectors.items()}
                factor = compute_grid(expr, params)[0]
                yield ([], {plan.root_gids[0]: factor}), [index], params
        else:
            yield split, indices, vectors

    for split, group, params in programs():
        program, bindings, outputs = build_program(
            resident or worker, plan, prepared, split, config, data, metrics, start, portfolio,
            False, aligned, daily=True, score_suffix=True,
        )
        if resident is None:
            program.prepare(len(group), None)
        else:
            resident.prepare(program, len(group))
        for first in range(0, len(group), program.capacity):
            part = group[first : first + program.capacity]
            values = {buf: params[slot.name][first : first + len(part)] for slot, buf in bindings.items()}
            result = program.run(len(part), values, outputs)
            if start:
                for key in ("ic", "rank_ic"):
                    full = np.full((len(part), len(fwd)), np.nan, dtype=result[key].dtype)
                    full[:, start:] = result[key]
                    result[key] = full
            yield part, _summaries(result, fwd.device, portfolio, start, aligned)
        if resident is None:
            worker.reset()
