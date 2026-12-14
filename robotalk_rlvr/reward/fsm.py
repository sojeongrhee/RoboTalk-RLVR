"""Symbolic replay of an episode with RoboTalk's own state machine (live_sim_eval.FsmMirror), without a simulator.

x_t is the FSM state right before the calls of cycle t: the symbolic world and the opening phase (0, 1, 2 = complete). The verdict of
a call is computed again from x_t; a failure reported by the simulator is taken from the record."""
from __future__ import annotations

from copy import deepcopy
import dataclasses
from dataclasses import replace
import hashlib
import json

from ..compat.harness import episode_trajectory, harness, verified_specs

AGENTS = ("agent_0", "agent_1")
NO_COMMIT = ("get_image", "wait_for_signal")
_CACHE: dict = {}


# ---------------------------------------------------------------- records

def cycles(steps):
    """Group step records into scheduling cycles: the calls proposed from the same state (one or two)."""
    out = []
    for s in steps:
        key = (s.get("sim_time"), s.get("proposal_elapsed_s"), tuple(s.get("cycle_agents") or ()))
        if out and out[-1][0] == key and all(y["agent"] != s["agent"] for y in out[-1][1]) and len(out[-1][1]) < len(key[2] or (None, None)):
            out[-1][1].append(s)
        else:
            out.append((key, [s]))
    return [r for _, r in out]


def tool_of(s):
    tool = (s.get("proposal") or {}).get("tool")
    return tool if isinstance(tool, str) else None


def call_kind(s):
    tool = tool_of(s)
    if tool is None:
        return "other"
    return {"communicate": "communicate", "get_image": "get_image", "wait_for_signal": "wait"}.get(tool, "physical")


def is_rejected(s):
    """The harness's own rejection count: an illegal, unexecuted or failed call."""
    return (s.get("legal") is False or (s.get("executed") is False and s.get("legal") is not True)
            or s.get("sim_success") is False or "error" in (s.get("proposal") or {}))


# ---------------------------------------------------------------- canonical text of states and calls

def _plain(x):
    if dataclasses.is_dataclass(x):
        return {f.name: _plain(getattr(x, f.name)) for f in dataclasses.fields(x)}
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (set, frozenset)):
        return sorted(_plain(v) for v in x)
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    return x


def _text(x):
    return json.dumps(_plain(x), sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def _order_free(x):
    """Lists that name agents (e.g. the agents that have spoken) are sets: their order does not distinguish states."""
    if isinstance(x, dict):
        return {k: _order_free(v) for k, v in x.items()}
    if isinstance(x, list):
        y = [_order_free(v) for v in x]
        named = y and all(isinstance(v, str) for v in y) and any(a in v for v in y for a in AGENTS)
        return sorted(y) if named else y
    return x


def state_key(state, phase):
    """Equal for equal FSM states (world and opening phase)."""
    return hashlib.sha256(_text(_order_free(_plain({"phase": int(phase), "state": state}))).encode()).hexdigest()


def call_signature(s):
    """Tool and structured arguments; the message text is dropped."""
    return _text([tool_of(s), {k: v for k, v in ((s.get("proposal") or {}).get("args") or {}).items() if k != "message"}])


# ---------------------------------------------------------------- replay

class Replay:
    """The state machine of one episode, at its start state."""

    def __init__(self, ep, dataset_root=None):
        result = ep["result"]
        if result["communication_mode"] != "full":
            raise ValueError("the replay needs communication mode full")
        if (ep["spec"].get("harness_overrides") or {}).get("conflict_priority", "agent-order") != "agent-order":
            raise ValueError("only the agent-order conflict rule is replayed")
        self.lse = harness()
        if "specs" not in _CACHE:
            _CACHE["specs"] = verified_specs()
        specs = _CACHE["specs"]
        meta = self.lse.get_task_metadata(result["task_name"])
        episode = ep["spec"]["episode"]
        trajectory, _, _ = episode_trajectory({**episode, "scene": episode.get("scene") or {}}, meta.composite_task, specs,
                                              dataset_root=dataset_root, dataset_task=meta.dataset_name)
        self.mirror = self.lse.FsmMirror(composite_task=meta.composite_task, trajectory=trajectory)
        self.coordinator = trajectory["coordinator_id"]
        if self.coordinator not in AGENTS or self.coordinator != ep.get("coordinator_id", result.get("coordinator_id")):
            raise ValueError("the coordinator differs from the record")
        self.initial = self.mirror.validator.initial_state
        self.views = set(self.lse.OVERHEAD_VIEWS + self.lse.SCOUT_VIEWS + self.lse.WRIST_VIEWS)

    def goal_bits(self, state):
        """One 0 / 1 per goal condition."""
        v = self.mirror.validator
        spec = v._task_spec
        if not spec.goal_conditions:
            return [int(bool(v.is_goal_state_satisfied(state)))]
        try:
            bits = []
            for c in spec.goal_conditions:
                v._task_spec = replace(spec, goal_conditions=(c,))
                bits.append(int(bool(v.is_goal_state_satisfied(state))))
            return bits
        finally:
            v._task_spec = spec

    def _accepted(self, records, phase):
        """{agent: accepted by the FSM} for the calls of one cycle, all judged from the current state."""
        from robotalk.tasks.shared.concurrent_fsm import simultaneous_contentions
        lse, mirror = self.lse, self.mirror
        calls = {r["agent"]: dict(r["proposal"], agent=r["agent"]) for r in records}
        valid = {a: c for a, c in calls.items() if "error" not in c}
        errors = mirror.validate_cycle_preconditions(list(valid.values()))
        blocked = set(mirror.atomic_handover_conflicts(list(valid.values())))
        if len(valid) == 2 and simultaneous_contentions(*valid.values(), self.initial):
            blocked.add(lse._prioritize_incumbent_fixture_users(sorted(valid), valid, mirror.runtime_state, self.initial)[-1])
        mixed = phase < 2 and any(c.get("tool") == "get_image" for c in calls.values())
        out = {}
        for agent, c in calls.items():
            tool = c.get("tool")
            gate = lse._opening_protocol_error(agent_id=agent, proposal=c, coordinator_id=self.coordinator, phase=phase)
            if gate or (mixed and tool != "get_image") or "error" in c or c.get("exhausted"):
                out[agent] = False
            elif tool == lse.WAIT_TOOL_NAME:
                out[agent] = mirror.validate_wait_call(c) is None
            elif agent in blocked:
                out[agent] = False
            elif tool == "get_image":
                views = (c.get("args") or {}).get("views") or ()
                out[agent] = bool(views) and all(v in self.views for v in views)
            else:
                out[agent] = agent not in errors
        return out

    def step(self, state, phase, records):
        """(next state, next phase, {agent: rejected}, goal reached) for the calls of one cycle. `state` is not modified."""
        mirror = self.mirror
        mirror.runtime_state = deepcopy(state)
        mirror.goal_satisfied = mirror.validator.is_goal_state_satisfied(mirror.runtime_state)
        accepted = self._accepted(records, phase)
        spoke = set()
        for r in records:
            if not accepted[r["agent"]]:
                continue
            tool, failed = tool_of(r), r.get("sim_success") is False
            if tool == "communicate" and (not failed or r.get("executed")):
                spoke.add(r["agent"])  # the opening gate counts executed messages
            if not failed and tool not in NO_COMMIT:
                mirror.commit({"step": r.get("step_index"), "agent": r["agent"], "tool": tool,
                               "args": dict(r["proposal"].get("args") or {})})
        rejected = {r["agent"]: not accepted[r["agent"]] or r.get("sim_success") is False for r in records}
        return (deepcopy(mirror.runtime_state), phase + int(phase < 2 and spoke == set(AGENTS)), rejected, bool(mirror.goal_satisfied))
