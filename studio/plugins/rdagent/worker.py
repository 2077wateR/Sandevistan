"""Local Studio worker for a single, cancellable RD-Agent session."""

import json
import subprocess
import sys
from contextlib import contextmanager

from ... import ai_settings, jobs
from ...worker import resolve_devices, send
from . import dispatch, research, runtime


def _profile(snapshot):
    # Environment versions are process-local. The worker inherits the server's
    # environment, while saved profiles have a persistent, per-save version.
    current = ai_settings.current()
    if (
        current.error
        or not current.model
        or current.model != snapshot["model"]
        or current.source != snapshot["source"]
        or (current.source == "saved" and current.version != snapshot["version"])
    ):
        raise ValueError("API 设置已更改，请重新打开设置并确认服务地址")
    return current


@contextmanager
def _agent(work):
    # Remain in the worker's process group for cancellation and timeout.
    with subprocess.Popen(
        runtime.command(),
        cwd=work,
        env=runtime.isolated_env(work),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    ) as proc:
        try:
            yield proc
            if proc.wait(timeout=30):
                raise ValueError("RD-Agent 运行异常，请检查插件环境")
        finally:
            if proc.poll() is None:
                proc.kill()


def _reply(proc, value):
    proc.stdin.write(jobs.encode(value) + b"\n")
    proc.stdin.flush()


def _receive(proc, action):
    line = proc.stdout.readline(2**20)
    if not line or not line.endswith(b"\n"):
        raise ValueError("RD-Agent 运行异常，请检查插件环境")
    message = json.loads(line)
    if message.get("action") != action:
        raise ValueError("RD-Agent 研究流程与任务不匹配")
    return message


def _research(request, evaluate):
    spec = request["spec"]
    objective = spec["objective"]
    seen, rows, reports = set(), [], {}
    decisions = []
    best = float("-inf")
    with _agent(request["workspace"]) as proc:
        _reply(proc, {"rounds": spec["rounds"]})
        for number in range(1, spec["rounds"] + 1):
            calls = number
            done = (number - 1) * spec["batch"]
            proposal = _receive(proc, "propose")
            if proposal["number"] != number:
                raise ValueError("RD-Agent 研究流程与任务不匹配")
            profile = _profile(request["profile"])
            send(done=done, calls=calls, message="正在请求模型生成因子")
            leaders = [{k: r[k] for k in ("id", "code", "score")} for r in research.ranked(rows)[:3]]
            step = research.propose(profile, spec, number, proposal["previous"], leaders)
            _reply(proc, step["hypothesis"] or f"Round {number}")
            _receive(proc, "formulas")
            formulas = [{"id": r["id"], "code": r["code"]} for r in step["rows"]]
            _reply(proc, formulas)
            if _receive(proc, "validate")["items"] != formulas:
                raise ValueError("RD-Agent 研究流程与任务不匹配")
            accepted = research.accept(spec, step["rows"], seen)
            _reply(proc, accepted)
            if _receive(proc, "evaluate")["accepted"] != accepted:
                raise ValueError("RD-Agent 研究流程与任务不匹配")
            candidates = {row["id"]: row for row in step["rows"] if row["id"] in accepted}
            items = [(uid, research.config(spec, row)) for uid, row in candidates.items()]
            send(done=done, calls=calls, message="正在回测两个研究时段")
            for index, (uid, report) in enumerate(evaluate(items), 1):
                row = candidates[uid]
                send(done=done + index, calls=calls, message="正在回测两个研究时段")
                if report is None:
                    row["error"] = "候选未通过本机回测"
                    continue
                try:
                    metrics = research.score_result(report, report["config"], objective)
                except research.InvalidMetrics as exc:
                    row["error"] = str(exc)
                    continue
                except (ValueError, ArithmeticError):
                    # Do not send exception text, filesystem paths or data samples to the provider.
                    row["error"] = "候选未通过本机回测"
                    continue
                if not research.within_limit(spec, metrics):
                    row.update(metrics=metrics, error="研究期最大回撤超出上限")
                    continue
                row.update(metrics=metrics, score=min(m[objective] for m in metrics))
                reports[row["id"]] = report
            current = max(
                (r["score"] for r in step["rows"] if "score" in r),
                default=float("-inf"),
            )
            decisions.append(current > best)
            best = max(current, best)
            rows.extend(step["rows"])
            leaders = research.ranked(rows)[: spec["keep"]]
            # Bound memory by the shortlist, not the number of iterations.
            reports = {r["id"]: reports[r["id"]] for r in leaders}
            send(
                step=step,
                done=done + spec["batch"],
                calls=calls,
                message="正在汇总研究反馈",
            )
            _reply(proc, research.feedback(step["rows"]))
        final = _receive(proc, "finish")
        ranking = [r["id"] for r in research.ranked(rows)]
        if final["ranking"] != ranking or final["decisions"] != decisions:
            raise ValueError("RD-Agent 研究流程与任务不匹配")
        _reply(proc, True)
    # This process boundary is deliberate. No further suggestions or model
    # calls are possible once we have accessed the held-out observations.
    if not reports:
        raise ValueError("没有有效候选，请查看各轮原因后调整目标或区间")
    send(shortlist=list(reports), decisions=decisions)
    return [(row, reports[row["id"]]) for row in leaders]


def _validate_finalists(spec, finalists, evaluate):
    objective = spec["objective"]
    items = [(row["id"], research.config(spec, row, holdout=True)) for row, _ in finalists]
    results = {}
    for index, (uid, result) in enumerate(evaluate(items, test=True), 1):
        results[uid] = result
        send(
            done=spec["rounds"] * spec["batch"] + index,
            calls=spec["rounds"],
            message="正在验证已固定的入围因子",
        )
    for row, study in finalists:
        result = results[row["id"]]
        cfg = result["config"]
        try:
            test = research.score_result(result, cfg, objective)[0]
        except research.InvalidMetrics as exc:
            send(finalist=row["id"], validationError=str(exc))
            continue
        # Put the unseen period first in Studio, preserving both research
        # periods with their original curves, fees, and calendar boundaries.
        cfg["extraRanges"] = spec["windows"][:2]
        result["extraResults"] = [
            spec["windows"][0] | {key: study[key] for key in ("dates", "baseDate", "benchmark", "rows", "riskFree")
                                    if key in study},
            *study["extraResults"],
        ]
        result["seconds"] = round(result["seconds"] + study["seconds"], 3)
        for key in ("workSeconds", "workCells"):
            result[key] += study[key]
        jobs.check_result(result, cfg, [{}])
        send(finalist=row["id"], test=test, result=result)


def run(request):
    ordinal, _ = resolve_devices(request)
    _profile(request["profile"])
    with dispatch.pool(request, ordinal) as evaluate:
        finalists = _research(request, evaluate)
        _validate_finalists(request["spec"], finalists, evaluate)
    send(complete=True)


def main():
    try:
        run(json.load(sys.stdin.buffer))
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        send(error="RD-Agent 运行异常，请检查插件环境")
    except ValueError as exc:
        send(error=str(exc)[:400])
    except Exception as exc:  # noqa: BLE001 - do not expose provider or GPU internals over the job protocol
        if "out of memory" in str(exc).lower():
            send(error="显存不足，请缩短回测时间或释放显存后重试")
        else:
            send(error="因子挖掘失败，请检查行情、显卡和插件环境")


if __name__ == "__main__":
    main()
