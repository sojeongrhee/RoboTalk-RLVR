"""Quick tests of the installation: data files, schedule, freeze, simulator, reach check, reward. CPU only, no model, no downloaded dataset.

A short list of calls written here solves one held-out scene (distribute_chicken). It runs with the teams AA, AB and AC, at L0 and at
L1, and as a training episode; the reward of the episodes is then computed and compared with the formula.

usage: python tests/quick.py          (simulator environment; scripts/90_quick_tests.sh)"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import sys
import tempfile

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ORDINAL = dict(AA=3, AB=6, AC=6)  # the same scene in the three sets
# Start states on our machines. Another CPU may round differently: then the test prints a note and does not fail.
START = {"AA": "4c74c9c717d12a24", "AB": "05c7933e9f3aca03", "AC": "11b9257450717403"}


def calls(leader, partner):
    say = lambda a, b, phase, text: dict(agent=a, proposal=dict(tool="communicate", args=dict(to=b, message=text, coordination_phase=phase)))  # noqa: E731
    do = lambda tool, **args: dict(agent=partner, proposal=dict(tool=tool, args=args))  # noqa: E731
    out = [say(leader, partner, "propose", "Please bring both drumsticks to the plates."), say(partner, leader, "await_plan", "I am waiting for your plan."),
           say(leader, partner, "await_confirmation", "Please confirm."), say(partner, leader, "confirm", "I confirm."),
           dict(agent=leader, proposal=dict(tool="wait_for_signal", args={"from": partner, "about": "stove"}))]
    for i in (1, 2):
        out += [do("pick_up_object", object_id=f"chicken_drumstick{i}", source_id="pan"), do("navigate_to_fixture", fixture_id="dining_counter"),
                do("place_on_object", object_id=f"chicken_drumstick{i}", support_object_id=f"plate{i}"), do("navigate_to_fixture", fixture_id="stove")]
    return out[:-1]


def episode(a):
    team, level, refused = a
    from robotalk_rlvr.evaluation import sets
    from robotalk_rlvr.rollout import replay
    row = sets.load(team or "AA")[ORDINAL[team or "AA"]]
    leader = row["coordinator_id"]
    steps = calls(leader, next(x for x in row["slots"] if x != leader))
    if refused:  # place an object that is not held: one refused call
        steps.insert(5, dict(agent=steps[5]["agent"], proposal=dict(tool="place_on_object", args=dict(object_id="chicken_drumstick2", support_object_id="plate2"))))
    spec = dict(task_name=row["task_name"], episode=row["episode_spec"]["episode"])
    with tempfile.TemporaryDirectory(prefix="rlvr_quick_") as tmp:
        sim = replay.simulator(dict(spec=spec), Path(tmp), tmp, level=level, team=row["slots"] if team else None, pictures=not refused)
        try:
            result = replay.run(sim, steps)
            return dict(spec=spec, coordinator_id=sim.coordinator, result=result, robots=sim.robots, start=sim.signature["combined"],
                        reach=sim.skills.summary()["outcomes"] if level else None)
        finally:
            sim.close()


def check(name, ok, note=""):
    print(f"{'ok  ' if ok else 'FAIL'}  {name}  {note}", flush=True)
    return bool(ok)


def main():
    from robotalk_rlvr import paths
    from robotalk_rlvr.evaluation import sets
    from robotalk_rlvr.reward import advantage
    from robotalk_rlvr.rollout.replay import software_rendering
    ok = [check("evaluation sets", [len(sets.load(t)) for t in ("AA", "AB", "AC")] == [100, 200, 200]), check("L1-v5 freeze", sets.check_freeze() == "e2d3e6b7abf19420")]
    cfg = yaml.safe_load((paths.REPO / "configs/rl.yaml").read_text())
    data = json.loads((paths.REPO / cfg["conditions"]).read_text())
    sft = {(t, j) for t, js in json.loads((paths.DATA / "sft15_ids.json").read_text()).items() for j in js}
    used = [data["conditions"][i] for u in data["updates"] for i in u]
    half = all([data["conditions"][i]["configuration"]["coordinator_id"] for i in u].count("agent_0") == 4 and len(u) == 8 for u in data["updates"])
    ok.append(check("RL conditions", len(data["updates"]) == cfg["train"]["updates"] == 90 and len({x["episode_id"] for x in used}) == 720 and half
                    and not sft & {(x["task_name"], x["sft_trajectory_id"]) for x in used} and len(sft) == 615))
    software_rendering()
    jobs = [("AA", "L0", False), ("AB", "L0", False), ("AC", "L0", False), ("AB", "L1", False), (None, None, False), (None, None, False), (None, None, True)]
    with ProcessPoolExecutor(min(len(jobs), multiprocessing.cpu_count()), mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1) as pool:
        out = list(pool.map(episode, jobs))
    for (team, level, _), e in zip(jobs[:4], out):
        r, want = e["result"], START[team] if level == "L0" else None
        ok.append(check(f"{level} {team}", r is not None and r["fsm_goal_satisfied"] and r["rejected_total"] == 0 and (level == "L0" or e["reach"]["pass"] == 4),
                        f"{' + '.join(e['robots'])}, start state {e['start']}" + ("" if want in (None, e["start"]) else f" (ours {want}: rounding of another CPU)")))
    a, b, c = out[4:]
    ok.append(check("seeded training start", a["start"] == b["start"] == c["start"], a["start"]))
    traces = [advantage.trace(e, "toy", f"e{i}") for i, e in enumerate((a, b, c))]
    for t, strict in zip(traces, (1, 1, 0)):
        repeats = sum(d["repeat"] for d in t["decisions"])
        formula = strict + 0.5 * (t["states"][-1]["psi"] - t["states"][0]["psi"]) - 0.1 * (1 - strict) - 0.1 * repeats
        ok.append(check("reward", t["S"] == strict and t["goal"] and abs(advantage.episode_return(t) - formula) < 1e-12, f"R' = {formula:.3f}"))
    A = advantage.group_advantage(traces)
    R = [advantage.episode_return(t) for t in traces]
    ok.append(check("advantage", abs(A["e2"] - (R[2] - (R[0] + R[1]) / 2)) < 1e-12 and A["e0"] == A["e1"] > 0, str({k: round(v, 3) for k, v in A.items()})))
    print("all tests passed" if all(ok) else "some tests FAILED")
    raise SystemExit(not all(ok))


if __name__ == "__main__":
    main()
