"""The plugin's private interpreter runs the real Microsoft FactorRDLoop.

Only the parent Studio worker can call the configured chat service or evaluate
expressions. The agent exchanges JSON with that worker, never executable code.
"""

import asyncio
import json
import sys
from importlib.metadata import version

# Some dependency loggers write to stdout at import time. Reserve it for RPC.
channel = sys.stdout.buffer
sys.stdout = sys.stderr

from rdagent.app.qlib_rd_loop.conf import FactorBasePropSetting
from rdagent.app.qlib_rd_loop.factor import FactorRDLoop
from rdagent.core.experiment import Experiment, Task
from rdagent.core.proposal import Hypothesis, HypothesisFeedback
from rdagent.core.scenario import Scenario


def receive():
    data = sys.stdin.buffer.readline(2**20)
    if not data:
        raise EOFError
    return json.loads(data)


def rpc(action, **payload):
    channel.write(json.dumps({"action": action, **payload}, allow_nan=False).encode() + b"\n")
    channel.flush()
    return receive()


class Studio(Scenario):
    background = "Research daily stock ranking signals with lagged trades."
    rich_style_description = background

    def get_scenario_all_desc(self, *args, **kwargs):
        return self.background

    def get_runtime_environment(self):
        return "Sandevistan Studio GPU"


class Component:
    def __init__(self, scenario):
        self.scenario = scenario


class Propose(Component):
    def gen(self, trace, plan):
        previous = json.loads(trace.hist[-1][1].observations) if trace.hist else None
        idea = rpc("propose", number=len(trace.hist) + 1, previous=previous)
        return Hypothesis(idea, "Test consistency across research periods", "", "", "", "")


class Convert:
    def convert(self, hypothesis, trace):
        tasks = [Task(item["id"], description=item["code"]) for item in rpc("formulas")]
        return Experiment(tasks, hypothesis=hypothesis)


class Coder(Component):
    def develop(self, experiment):
        items = [{"id": task.name, "code": task.description} for task in experiment.sub_tasks]
        experiment.validated = rpc("validate", items=items)
        return experiment


class Runner(Component):
    def develop(self, experiment):
        experiment.result = rpc("evaluate", accepted=experiment.validated)
        return experiment


class Feedback(Component):
    def generate_feedback(self, experiment, trace):
        current = experiment.result
        previous = max(
            (row["score"] for old, _ in trace.hist for row in old.result if row.get("score") is not None),
            default=float("-inf"),
        )
        best = max((row["score"] for row in current if row.get("score") is not None), default=float("-inf"))
        return HypothesisFeedback(
            reason="Maximize the lower score across both research periods.",
            observations=json.dumps(current, allow_nan=False),
            decision=best > previous,
        )


def main():
    if version("rdagent") != "1.0.0":
        raise RuntimeError("Unexpected RD-Agent version")
    settings = FactorBasePropSetting(
        scen="__main__.Studio",
        hypothesis_gen="__main__.Propose",
        hypothesis2experiment="__main__.Convert",
        coder="__main__.Coder",
        runner="__main__.Runner",
        summarizer="__main__.Feedback",
    )
    loop = FactorRDLoop(settings)
    loop.plan = {"features": {}, "feature_codes": {}}
    if sys.argv[1:] == ["--check"]:
        return
    count = receive()["rounds"]
    asyncio.run(loop.run(loop_n=count))
    if len(loop.trace.hist) != count:
        raise RuntimeError("Incomplete research loop")
    ranked = sorted(
        (row for exp, _ in loop.trace.hist for row in exp.result if row.get("score") is not None),
        key=lambda row: row["score"],
        reverse=True,
    )
    rpc("finish", ranking=[row["id"] for row in ranked], decisions=[fb.decision for _, fb in loop.trace.hist])


if __name__ == "__main__":
    main()
