"""The four freeze tests of L1-v5, on recorded evaluation episodes. No model, no GPU (simulator environment).

1 far         A check that fails from the first 20 base positions and passes from the 20 around RoboTalk's own navigation place
              is such a check again: the first 20 alone refuse it, both groups together accept it.
2 first_group A check that passes from the first 20 positions passes with both groups, at the same position and arm configuration.
3 l0_path     Level L0: no tool is wrapped, and start state, verdicts and end of every episode equal the record.
4 repeat      Level L1: start state, verdict of every call, every reach check and the end equal the record, and a second replay
              gives the same checks.

usage: python tests/check_l1v5.py --l1 RUN_FOLDER --l0 RUN_FOLDER [--episodes N | --only 0,3,...] [--processes P] [--out FILE]
RUN_FOLDER: the output of scripts/31_eval_l1v5.sh and scripts/30_eval_l0.sh."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
FAR = ("agent", "tool", "object_id", "outcome")


def team_of(record):
    return record.get("team") or {s["slot_id"]: s["agent_type"] for s in record["applied_config"]["slots"]}


def check_row(r):
    stand, chosen = r.get("stand") or r.get("v5"), r.get("chosen") or {}
    return dict({k: r[k] for k in FAR}, eef_target=r["eef_target"], group=stand["group"], group1=stand["group1_outcome"],
                candidate=chosen.get("candidate"), base=(chosen.get("base_pose") or {}).get("xy"), q=chosen.get("q"))


def replay(path, level, work, split=False):
    from robotalk_rlvr import paths
    from robotalk_rlvr.l1.rules import RULES
    from robotalk_rlvr.rollout import replay as R
    record = json.loads(Path(path).read_text())
    sim = R.simulator(record, Path(work), str(paths.DATASET_ROOT), level=level, team=team_of(record), pictures=False)
    first = []
    try:
        ex, skills = sim.session.executor, sim.skills
        wrapped = sorted(k for k, v in vars(ex).items() if hasattr(v, "__wrapped__"))
        if split:
            full, n = skills.check, len(RULES["base_candidates"]["toward_target_m"]) * len(RULES["base_candidates"]["lateral_m"])

            def both(i, **kw):
                snap = skills._snapshot()
                alone = full(i, **dict(kw, base_candidates=kw["base_candidates"][:n]))
                skills._restore(snap)
                first.append({k: alone.get(k) for k in ("outcome", "candidate", "q")})
                return full(i, **kw)

            skills.check = both
        result = R.run(sim, record["result"]["steps"])
        diff = R.differences(result, record["result"])
        if sim.signature["combined"] != record["init_signature"]["combined"]:
            diff.append("start state")
        return dict(differences=diff, checks=[check_row(r) for r in skills.records], first=first, wrapped=wrapped)
    finally:
        sim.close()


def job(a):
    kind, path, n = a
    with tempfile.TemporaryDirectory(prefix="rlvr_test_") as tmp:
        if kind == "l0":
            return kind, n, [replay(path, "L0", tmp)]
        return kind, n, [replay(path, "L1", tmp, split=True), replay(path, "L1", tmp)]


def recorded_checks(path):
    folder = Path(path).parent
    file = next(f for f in (folder / "reach_checks.jsonl", folder / "l1_records.jsonl") if f.is_file())
    return [check_row(json.loads(line)) for line in file.read_text().splitlines()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--l1", type=Path, action="append", default=[])
    ap.add_argument("--l0", type=Path, action="append", default=[])
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--only")
    ap.add_argument("--processes", type=int, default=8)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    from robotalk_rlvr.evaluation.sets import check_freeze
    from robotalk_rlvr.rollout.replay import software_rendering
    print("rules", check_freeze())
    software_rendering()
    jobs = []
    for kind, folders in (("l0", a.l0), ("l1", a.l1)):
        for folder in folders:
            files = sorted(folder.glob("episodes/*/e0/episode.json"))
            pick = [files[int(i)] for i in a.only.split(",")] if a.only else files[:a.episodes]
            jobs += [(kind, str(f), f"{folder.name}/{f.parts[-3]}") for f in pick]
    with ProcessPoolExecutor(a.processes, mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1) as pool:
        done = list(pool.map(job, jobs))
    count = dict(far=0, first_group=0, refused=0, checks=0, l0=0, l1=0)
    bad = dict(far=[], first_group=[], l0_path=[], repeat=[])
    for (kind, path, name), (_, _, runs) in zip(jobs, done):
        count[kind] += 1
        if kind == "l0":
            r = runs[0]
            if r["differences"] or r["wrapped"] or r["checks"]:
                bad["l0_path"].append((name, r["differences"], r["wrapped"]))
            continue
        split, again = runs
        want = recorded_checks(path)
        if split["differences"] or again["differences"] or split["checks"] != want or again["checks"] != want:
            bad["repeat"].append((name, split["differences"], again["differences"], split["checks"] == want, again["checks"] == want))
        for c, f in zip(split["checks"], split["first"], strict=True):
            count["checks"] += 1
            if c["group"] == 1:
                count["first_group"] += 1
                if f["outcome"] != "pass" or (f["candidate"], f["q"]) != (c["candidate"], c["q"]):
                    bad["first_group"].append((name, c, f))
            elif c["group"] == 2:
                count["far"] += 1
                if f["outcome"] == "pass":
                    bad["far"].append((name, c, f))
            else:
                count["refused"] += 1
                if f["outcome"] == "pass":
                    bad["first_group"].append((name, c, f))
    ran = dict(far=count["far"], first_group=count["first_group"], l0_path=count["l0"], repeat=count["l1"])
    for k, v in bad.items():
        print(f"{k:12s} {'FAIL' if v else 'PASS' if ran[k] else 'not tested'}  {ran[k]} cases", *[str(x)[:400] for x in v[:5]], sep="\n    " if v else " ")
    print("checks", count)
    if a.out:
        a.out.write_text(json.dumps(dict(count=count, failures=bad), indent=1, default=str) + "\n")
    raise SystemExit(any(bad.values()))


if __name__ == "__main__":
    main()
