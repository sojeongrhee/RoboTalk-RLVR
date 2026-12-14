"""The reward and advantage, computed from the episode records of one batch.

  S     strict success: goal reached and no rejected call in the episode
  q_t   1 while the team has had no rejection before cycle t, else 0
  rep   a free call (message, observation, wait) that equals one of the agent's last 4 decisions in tool and structured arguments
        (message text dropped) while the FSM state has not changed since that decision
  Xi_t  = 0.5 Psi(x_t) + 0.1 q_t                                             (Psi: potential.py)
  r_t   = Xi_{t+1} - Xi_t - 0.1 (number of repeats in cycle t) + S 1[t = T-1]
  R'    = sum_t r_t = S + 0.5 (Psi_T - Psi_0) + 0.1 (q_T - q_0) - 0.1 (number of repeats)
  A     = R' - mean R' of the other episodes with the same start condition; every decision of the episode gets this value
  w_d   = 1 / (|E| 2 n), |E| = episodes in the batch, n = decisions of this agent in this episode
  M     = sum_d w_d |A_d|,   s = min(1, M0 / M),   A_d <- s A_d
M0 was measured once on reference rollouts of the start policy (configs/rl.yaml)."""
from __future__ import annotations

from collections import defaultdict, deque
from copy import deepcopy
import json
import math
from pathlib import Path

from . import fsm
from .potential import Potential

C_PSI, C_Q, C_REPEAT = 0.5, 0.1, 0.1
REPEAT_WINDOW = 4
FREE_CALLS = ("communicate", "get_image", "wait")


def trace(ep, condition, name):
    """States 0..T and decisions of one episode. Raises when the replay disagrees with the record."""
    result = ep["result"]
    replay = fsm.Replay(ep)
    potential = Potential(replay)
    state, phase, q, goal = deepcopy(replay.mirror.runtime_state), 0, 1, False
    point = lambda: dict(psi=potential.psi(state, phase), q=q, key=fsm.state_key(state, phase))  # noqa: E731
    states, decisions = [point()], []
    for t, records in enumerate(fsm.cycles(result["steps"])):
        agents = [r["agent"] for r in records]
        if len(set(agents)) != len(agents) or any(a not in fsm.AGENTS for a in agents):
            raise ValueError(f"duplicate or unknown agent in cycle {t} of {name}")
        state, phase, rejected, goal = replay.step(state, phase, records)
        for i, r in enumerate(records):
            if rejected[r["agent"]] != fsm.is_rejected(r):
                raise ValueError(f"the replayed verdict differs from the record: cycle {t} of {name}")
            # a refused request leaves a rejected record without a decision id (no tokens, never trained)
            decisions.append(dict(id=r.get("decision_id") or f"none:{name}:{t}:{i}", agent=r["agent"], t=t, kind=fsm.call_kind(r),
                                  tool=fsm.tool_of(r), signature=fsm.call_signature(r), rejected=rejected[r["agent"]]))
        q = int(bool(q) and not any(rejected.values()))
        states.append(point())
    if goal != bool(result["fsm_goal_satisfied"]) or (q == 1) != (result["rejected_total"] == 0):
        raise ValueError(f"the replayed outcome differs from the record: {name}")
    out = dict(name=name, condition=str(condition), states=states, decisions=decisions, goal=goal, S=float(goal and q == 1),
               T=len(states) - 1, termination=result.get("termination"))
    _mark_repeats(out)
    return out


def _mark_repeats(e):
    changes = [0]
    for a, b in zip(e["states"], e["states"][1:]):
        changes.append(changes[-1] + (a["key"] != b["key"]))
    past = defaultdict(lambda: deque(maxlen=REPEAT_WINDOW))
    for d in e["decisions"]:
        mine, now = past[d["agent"]], (d["signature"], changes[d["t"]])
        d["repeat"] = d["kind"] in FREE_CALLS and now in mine
        mine.append(now)


def rewards(e):
    """r_t for t = 0..T-1."""
    repeats = defaultdict(int)
    for d in e["decisions"]:
        repeats[d["t"]] += d["repeat"]
    xi = [C_PSI * s["psi"] + C_Q * s["q"] for s in e["states"]]
    return [xi[t + 1] - xi[t] - C_REPEAT * repeats[t] + (e["S"] if t == e["T"] - 1 else 0.0) for t in range(e["T"])]


def episode_return(e):
    return math.fsum(rewards(e))


def group_advantage(episodes):
    """{episode name: R' - mean R' of the other episodes of its condition}."""
    groups = defaultdict(dict)
    for e in episodes:
        groups[e["condition"]][e["name"]] = episode_return(e)
    out = {}
    for condition, values in groups.items():
        if len(values) < 2:
            raise ValueError(f"condition {condition} has one episode: no baseline")
        for name, v in values.items():
            others = [x for k, x in values.items() if k != name]
            out[name] = v - math.fsum(others) / len(others)
    return out


def decision_weights(episodes, trained):
    """w_d of the decisions in `trained` (the ids that have tokens)."""
    n = defaultdict(int)
    for e in episodes:
        for d in e["decisions"]:
            if d["id"] in trained:
                n[e["name"], d["agent"]] += 1
    return {d["id"]: 1.0 / (len(episodes) * 2 * n[e["name"], d["agent"]])
            for e in episodes for d in e["decisions"] if d["id"] in trained}


def score(episodes, trained, M0=None):
    """({decision id: A_d}, {M, s, w, raw}). M0 None gives s = 1."""
    by_episode = group_advantage(episodes)
    raw = {d["id"]: by_episode[e["name"]] for e in episodes for d in e["decisions"]}
    if not all(map(math.isfinite, raw.values())):
        raise ValueError("nonfinite advantage")
    w = decision_weights(episodes, trained)
    M = math.fsum(w[k] * abs(raw[k]) for k in w)
    if M0 is not None and not (math.isfinite(M0) and M0 > 0):
        raise ValueError(f"M0 must be finite and positive, got {M0}")
    s = min(1.0, M0 / M) if M0 is not None and M > 0 else 1.0
    return {k: s * v for k, v in raw.items()}, dict(M=M, s=s, M0=M0, raw=raw, w=w)


def has_tokens(decision):
    """Whether the stored request can be trained on."""
    return decision.get("status") == "ok" and bool(decision.get("response_token_ids"))


def load_batch(folder, relocate=None):
    """(episode traces, {decision id: request record}) of a stored rollout batch. relocate(path) maps the stored episode paths."""
    folder = Path(folder)
    episodes, requests = [], {}
    for g, group in enumerate(json.loads((folder / "groups.json").read_text())):
        for j, x in enumerate(group["episodes"]):
            d = Path(x["dir"]) if relocate is None else relocate(Path(x["dir"]))
            episodes.append(trace(json.loads((d / "episode.json").read_text()), group["spec_id"], f"g{g}e{j}"))
            p = d / "decisions" / "decisions.jsonl"
            for line in p.read_text().splitlines() if p.exists() else ():
                r = json.loads(line)
                requests[r["decision_id"]] = r
    return episodes, requests
