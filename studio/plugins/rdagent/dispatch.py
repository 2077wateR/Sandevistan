"""One local controller and a long-lived local subprocess per additional GPU."""

import json
import os
import subprocess
import sys
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager

from ... import engine, jobs, remote_package, risk_free
from ...worker import resolve_devices, send


def _read(pipe):
    line = pipe.readline()
    if not line:
        raise ValueError("挖掘显卡进程异常退出，请重新检测")
    return json.loads(line)


def _write(pipe, value):
    pipe.write(jobs.encode(value) + b"\n")
    pipe.flush()


def _serve():
    """Local only. SSH receives compiled work and numeric inputs via the package."""
    stream = sys.stdin.buffer
    try:
        target = _read(stream)
        ordinal, demo = resolve_devices(target)
        package = target.get("package")
        with ExitStack() as stack:
            session = None
            if package:
                gpu = stack.enter_context(remote_package.session(package))
                session = (target["dataset"], gpu)
            send(ready=True)
            for line in stream:
                cfg = json.loads(line)
                if cfg["dataset"] != target["dataset"]:
                    raise ValueError("请确认挖掘节点和要发送的数据集")
                result = engine.evaluate(
                    cfg,
                    ordinal,
                    package=package,
                    demo_ordinal=demo,
                    mining_session=session,
                )
                send(result=result)
    except ValueError as exc:
        send(error=str(exc)[:400])


@contextmanager
def _lane(target, dataset):
    env = {
        k: v for k, v in os.environ.items() if k not in ("SSH_ASKPASS_PROMPT", "SDV_AI_KEY", "OPENAI_API_KEY")
    }
    env.update(target["askpass"])
    with subprocess.Popen(
        [sys.executable, "-m", "studio.plugins.rdagent.dispatch"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env=env,
    ) as proc:

        def call(message):
            _write(proc.stdin, message)
            response = _read(proc.stdout)
            if "error" in response:
                raise ValueError(response["error"])
            return response

        try:
            init = {k: v for k, v in target.items() if k != "askpass"}
            if not call(dict(init, dataset=dataset)).get("ready"):
                raise ValueError("挖掘显卡进程异常退出，请重新检测")
            yield lambda cfg: call(cfg)["result"]
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


def schedule(executor, lanes, items, *, test=False):
    """Start one task per card, then give the next task to a free card."""
    todo = iter(items)
    pending = {}

    def assign(slot):
        item = next(todo, None)
        if item:
            uid, cfg = item
            pending[executor.submit(lanes[slot], cfg)] = slot, uid, cfg

    for slot in range(len(lanes)):
        assign(slot)
    while pending:
        ready, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in ready:
            slot, uid, cfg = pending.pop(future)
            try:
                report = future.result()
            except (ValueError, ArithmeticError):
                # Preserve the local worker's candidate rejection behavior. A
                # remote session failure must stop the study, never bias ranking.
                if test or slot != 0:
                    raise
                assign(slot)
                yield slot, uid, None
                continue
            jobs.check_result(report, cfg, [{}])
            risk_free.apply_report(report)
            # Restore shared config identity for the three-period report.
            report["config"] = cfg
            assign(slot)
            yield slot, uid, report


@contextmanager
def pool(request, ordinal):
    with ExitStack() as stack:
        lanes = [lambda cfg: engine.evaluate(cfg, ordinal)]
        for target in request.get("lanes", []):
            lanes.append(stack.enter_context(_lane(target, request["spec"]["settings"]["dataset"])))
        executor = stack.enter_context(ThreadPoolExecutor(max_workers=len(lanes)))

        def evaluate(items, *, test=False):
            for slot, uid, report in schedule(executor, lanes, items, test=test):
                if report is None:
                    yield uid, None
                    continue
                send(
                    assignment={
                        "slot": slot,
                        "id": uid,
                        "test": test,
                        "device": report["device"],
                        "seconds": report["seconds"],
                    }
                )
                yield uid, report

        yield evaluate


if __name__ == "__main__":
    _serve()
