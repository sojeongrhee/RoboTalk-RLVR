"""Run the recorded calls of an episode again in the simulator, without a model. Used by the demo and by the tests."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import os
from pathlib import Path

from ..reward.fsm import cycles
from .episode import Simulator

RECORDED = ("step_index", "sim_time", "agent", "local_turn", "legal", "reason", "executed", "sim_success", "sim_error")


def software_rendering() -> None:
    """Render on the CPU, as the evaluation does. Call it before the simulator is imported."""
    from ..evaluation.policy import SOFTWARE_RENDERING
    for k, v in dict(SOFTWARE_RENDERING, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1").items():
        os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


class TapeEnd(BaseException):
    """An agent with no recorded call left was asked again: the replay went on where the record had ended."""


class RecordedCalls:
    """A policy that answers each agent with its recorded calls, in order."""

    def __init__(self, steps):
        self.calls, self.used = defaultdict(list), Counter()
        for s in steps:
            self.calls[s["agent"]].append(s["proposal"])

    def generate(self, feature):
        agent = feature["agent_id"]
        k, self.used[agent] = self.used[agent], self.used[agent] + 1
        if k == len(self.calls[agent]):  # the last cycle may have had a proposal that was never carried out, so never recorded
            return '<tool_call>{"name": "get_image", "arguments": {"views": ["map"]}}</tool_call>'
        if k > len(self.calls[agent]):
            raise TapeEnd(agent)
        call = self.calls[agent][k]
        if "error" in call:  # the recorded answer was no valid call: fail with the same text
            name, _, text = call["error"].partition(": ")
            raise type(name, (ValueError,), {})(text)
        return "<tool_call>" + json.dumps({"name": call["tool"], "arguments": call["args"]}) + "</tool_call>"


def simulator(record: dict, folder: Path, dataset_root: str, *, level: str | None, team: dict[str, str] | None, pictures: bool,
              harness_argv=()) -> Simulator:
    """The simulator of a recorded episode. pictures False: get_image makes no files (the physics is the same)."""
    folder.mkdir(parents=True, exist_ok=True)
    sim = Simulator(task_name=record["spec"]["task_name"], episode=record["spec"]["episode"], folder=folder, dataset_root=dataset_root, team=team,
                    level=level, harness_argv=["--success-criterion", "fsm", "--uniform-durations", "--map-renderer", "raster",
                                  "--gl-backend", "egl", *harness_argv])
    if not pictures:
        sim.session.render_views = lambda views, **_: ([], list(views))
    return sim


def differences(result: dict | None, recorded: dict) -> list[str]:
    """What of a replay differs from the record: the verdict of each call, the end, the goal, the rejections."""
    if result is None:
        return ["the replay went on after the recorded end"]
    out = []
    a, b = result["steps"], recorded["steps"]
    if len(a) != len(b):
        out.append(f"{len(a)} calls, recorded {len(b)}")
    for n, (x, y) in enumerate(zip(a, b)):
        wrong = [k for k in RECORDED if x.get(k) != y.get(k)]
        if x["proposal"] != y["proposal"]:
            wrong.append("proposal")
        if wrong:
            out.append(f"call {n}: {', '.join(wrong)}")
            break
    out += [f"{k}: {result[k]}, recorded {recorded[k]}" for k in ("termination", "fsm_goal_satisfied", "rejected_total") if result[k] != recorded[k]]
    if [len(c) for c in cycles(a)] != [len(c) for c in cycles(b)]:
        out.append("scheduling cycles")
    return out


def run(sim: Simulator, steps) -> dict | None:
    """The result of the replay, None when it did not end where the record ended."""
    try:
        return sim.run(RecordedCalls(steps))
    except TapeEnd:
        return None
