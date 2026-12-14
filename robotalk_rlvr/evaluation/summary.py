"""Rates of evaluation runs: strict and goal, how the failed episodes ended, and the calls each robot's reach check refused.

  strict    goal reached and no rejected call in the episode (a refused reach check is a rejected call)
  goal      goal reached
  deadlock  both agents waited for each other until RoboTalk ended the episode
  budget    a step, proposal or rejection limit was used up
Episodes whose reach check gave no verdict twice are left out.    usage: python -m robotalk_rlvr.evaluation.summary RUN [RUN ...]"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys

from ..l1.robots import NAME, SIM_ROBOT

BODY = {SIM_ROBOT[k]: NAME[k] for k in SIM_ROBOT}


def rates(episodes, split=True):
    done = [e for e in episodes if not e["excluded"]]
    n = len(done)
    percent = lambda f: round(100 * sum(map(f, done)) / n, 1) if n else None  # noqa: E731
    out = dict(episodes=n, excluded=len(episodes) - n, strict=sum(e["strict"] for e in done), goal=sum(e["goal"] for e in done),
               strict_percent=percent(lambda e: e["strict"]), goal_percent=percent(lambda e: e["goal"]),
               deadlock_percent=percent(lambda e: "deadlock" in e["termination"]),
               budget_percent=percent(lambda e: e["termination"].endswith("budget_exhausted") or e["termination"] == "max_consecutive_rejections"),
               rejections_per_episode=round(sum(e["rejections"] for e in done) / n, 2) if n else None,
               termination=dict(Counter(e["termination"] for e in done).most_common()))
    reach = {}
    for e in done:
        for robot, c in e["reach"].items():
            row = reach.setdefault(BODY[robot], dict(checks=0, refused=0))
            row["checks"] += sum(c.values())
            row["refused"] += c["reject_geometric"] + c["reject_no_solution"]
    if reach:
        out["reach"] = {k: dict(v, refused_percent=round(100 * v["refused"] / v["checks"], 1)) for k, v in sorted(reach.items())}
    if split and len({e["coordinator"] for e in episodes}) > 1:
        out["by_coordinator"] = {b: rates([e for e in episodes if e["coordinator"] == b], split=False)
                                 for b in sorted({e["coordinator"] for e in episodes})}
    return out


def describe(s) -> str:
    title = f"{s['level']} {s['team']}" + (" with cards" if s["cards"] else "") + f"  adapter {s['adapter']}"
    line = lambda name, r: (f"  {name:<20} n={r['episodes']:<4} strict {r['strict_percent']:>5} %  goal {r['goal_percent']:>5} %  "  # noqa: E731
                            f"deadlock {r['deadlock_percent']:>5} %  budget {r['budget_percent']:>5} %  rejections/episode {r['rejections_per_episode']}"
                            + (f"  excluded {r['excluded']}" if r["excluded"] else ""))
    out = [title, line("all", s)] + [line(f"{b} coordinator", r) for b, r in (s.get("by_coordinator") or {}).items()]
    out += [f"  reach checks refused, {b}: {r['refused']} of {r['checks']} ({r['refused_percent']} %)" for b, r in (s.get("reach") or {}).items()]
    return "\n".join(out)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for run in sys.argv[1:]:
        print(describe(json.loads((Path(run) / "summary.json").read_text())))
