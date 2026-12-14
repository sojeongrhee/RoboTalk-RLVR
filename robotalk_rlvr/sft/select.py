"""Select the sft15 demonstrations: 15 trajectories for each of 41 training tasks (615 of the published RoboTalk trajectories).

Start: the 246 trajectories of data/selection/sft6_ids.json (6 for each task). 9 more for each task come from the 43 x 32 start
conditions of data/selection/start_conditions.json. A candidate
  - opens with exactly the two message rounds of RoboTalk's opening protocol,
  - has a start configuration that is in no evaluation set (data/selection/excluded_configurations.json),
  - is accepted by RoboTalk's training layout (observation insertion and validation).
Two training tasks have no candidate: every start configuration is in an evaluation set.
The picks balance 64 cells (start-condition slot 0..31 within the task x coordinator): the cell with the fewest picks first, then the
coordinator and the configuration with the fewest picks in the task, then random. The best of 2000 seeded restarts is kept.

usage: python -m robotalk_rlvr.sft.select --hf-dir FOLDER --out ids.json        (FOLDER/raw/<task>/<trajectory>.json)"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import random

from ..paths import DATA

AGENTS = ("agent_0", "agent_1")
OPENING = ({"C": "propose", "F": "await_plan"}, {"C": "await_confirmation", "F": "confirm"})


def clean_opening(raw):
    rows = raw.get("tick_rows") or []
    if len(rows) < 2:
        return False
    for row, phases in zip(rows, OPENING):
        for a in AGENTS:
            x = row.get(a)
            want = phases["C" if a == raw["coordinator_id"] else "F"]
            if not (isinstance(x, dict) and x.get("tool") == "communicate" and (x.get("args") or {}).get("coordination_phase") == want):
                return False
    return True


def usable(path):
    from robotalk.generation.image.processor import post_process_trajectory
    from robotalk.tasks.shared.render_order import concurrent_step_order
    raw = json.loads(Path(path).read_text())
    if not clean_opening(raw):
        return False
    try:
        concurrent_step_order(post_process_trajectory(raw, revalidate=True))
    except Exception:
        return False
    return True


def key(e):
    return e["task"], e["sft_trajectory_id"]


def coordinator(e):
    return e["configuration"]["coordinator_id"]


def cell(e):
    return e["episode_rank"], coordinator(e)


def fill(base, candidates, per_task, seed, restarts=2000):
    """The picks that give every task of `base` per_task trajectories."""
    tasks = sorted({e["task"] for e in base})
    cap = math.ceil(per_task * len(tasks) / 64)
    have = {key(e) for e in base}
    by = {t: [e for e in candidates if e["task"] == t and key(e) not in have] for t in tasks}
    need = {t: per_task - sum(e["task"] == t for e in base) for t in tasks}
    best = None
    for r in range(restarts):
        rng = random.Random(f"{seed}|{per_task}|{r}")
        cells = Counter(cell(e) for e in base)
        roles = Counter((e["task"], coordinator(e)) for e in base)
        configs = Counter((e["task"], e["configuration_signature"]) for e in base)
        picked = []
        for t in sorted(tasks, key=lambda t: (len(by[t]) - need[t], rng.random())):
            left = list(by[t])
            for _ in range(need[t]):
                free = [e for e in left if cells[cell(e)] < cap]
                if not free:
                    break
                e = min(free, key=lambda e: (cells[cell(e)], roles[t, coordinator(e)], configs[t, e["configuration_signature"]], rng.random()))
                left.remove(e)
                picked.append(e)
                cells[cell(e)] += 1
                roles[t, coordinator(e)] += 1
                configs[t, e["configuration_signature"]] += 1
        score = (len(picked), -sum(v * v for v in cells.values()), -sum(v * v for v in roles.values()))
        if best is None or score > best[0]:
            best = (score, picked)
    if len(best[1]) != sum(need.values()):
        raise SystemExit("not enough candidates")
    return best[1]


def select(hf_dir, seed=0, per_task=15, workers=16):
    pool = [dict(e, task=t) for t, es in json.loads((DATA / "selection/start_conditions.json").read_text())["episodes_by_task"].items() for e in es]
    excluded = {tuple(x) for x in json.loads((DATA / "selection/excluded_configurations.json").read_text())["configurations"]}
    paths = [str(hf_dir / "raw" / e["task"] / f"{e['sft_trajectory_id']}.json") for e in pool]
    with ProcessPoolExecutor(workers) as ex:
        good = list(ex.map(usable, paths, chunksize=16))
    candidates = [e for e, ok in zip(pool, good) if ok and (e["composite_task"], e["configuration_signature"]) not in excluded]
    first = {(t, j) for t, js in json.loads((DATA / "selection/sft6_ids.json").read_text()).items() for j in js}
    by_key = {key(e): e for e in pool}
    base = [by_key[k] for k in sorted(first)]
    out: dict[str, list[str]] = {}
    for t, j in sorted(map(key, base + fill(base, candidates, per_task, seed))):
        out.setdefault(t, []).append(j)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    ids = select(a.hf_dir, a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(ids, indent=1) + "\n")
    same = ids == json.loads((DATA / "sft15_ids.json").read_text())
    print(f"{sum(map(len, ids.values()))} trajectories of {len(ids)} tasks -> {a.out}; equal to data/sft15_ids.json: {same}")
    if a.seed == 0 and not same:
        raise SystemExit("the selection differs from data/sft15_ids.json")


if __name__ == "__main__":
    main()
