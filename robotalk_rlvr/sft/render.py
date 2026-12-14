"""Render the observation images of SFT trajectories by replaying the published symbolic trajectories in RoboTalk's simulator.

For every trajectory, as RoboTalk's own render sweep does it: insert the observation calls (post_process_trajectory), take the
certified scene drawn with seed 20260819 and the trajectory number, run all steps with 2 x PandaOmron (sweep_trajectories.run_one).
Every trajectory gets a new simulator, so the result does not depend on the order or the number of processes. robot_spawn
"trajectory" puts each robot where its trajectory starts (the default of run_one, "sim", does not).

usage: python -m robotalk_rlvr.sft.render --hf-dir FOLDER --out FOLDER [--workers N] [--only task/traj_000001,...]
Writes OUT/<task>/<trajectory>/ in RoboTalk's training layout and OUT/render_log.jsonl. Finished trajectories are skipped."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import tempfile

from ..paths import DATA, ROBOTALK_ROOT, SCENE_CACHE

SCENE_SEED = 20260819


def render(raw_path: str, out: str, instruction: str) -> dict:
    os.chdir(ROBOTALK_ROOT)  # RoboTalk finds its assets and configs relative to its folder
    from robotalk.generation import sweep_trajectories as sweep
    from robotalk.generation.image.processor import post_process_trajectory
    from robotalk.scene_sampling import load_compatibility_cache, sample_compatible_scene
    raw_path = Path(raw_path)
    task, name = raw_path.parent.name, raw_path.stem
    raw = json.loads(raw_path.read_text())
    scene = sample_compatible_scene(load_compatibility_cache(ROBOTALK_ROOT / SCENE_CACHE), task=raw.get("composite_task") or raw["task"],
                                    physical_configuration_signature=raw["physical_configuration_signature"], sampling_seed=SCENE_SEED,
                                    sample_index=int(name.split("_")[-1]))
    target = Path(out) / task / name
    shutil.rmtree(target, ignore_errors=True)  # an unfinished one
    trajectory = post_process_trajectory(raw, revalidate=True)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / f"{name}.json"
        stage.write_text(json.dumps(trajectory))
        sweep.clear_executor_cache()
        result = sweep.run_one(traj_file=stage, output_dir=target, layout=scene["layout"], style=scene["style"], seed=scene["seed"], robots=2,
                               placement="grid", cell_size=0.05, robot_spawn="trajectory", skip_videos=True, gl_backend=os.environ["MUJOCO_GL"],
                               render_width=512, render_height=512)
    want = [Path(p).stem for s in trajectory["steps"] if s["tool"] == "get_image" for p in s.get("image_paths") or []]
    have = {p.stem for p in (target / "images" / name).glob("*")}
    missing = [x for x in want if x not in have]
    ok = result["status"] == "ok" and result["steps_succeeded"] == result["steps_total"] and not missing
    meta = target / "metadata.json"
    if ok:  # the task text of the published training layout
        meta.write_text(json.dumps(dict(json.loads(meta.read_text()), task=instruction), indent=2) + "\n")
    else:
        meta.unlink(missing_ok=True)  # not a finished trajectory
    return dict(task=task, trajectory=name, ok=ok, scene={k: scene[k] for k in ("layout", "style", "seed")}, images=len(want), missing=missing[:5],
                steps=[result["steps_succeeded"], result["steps_total"]])


def selected() -> list[tuple[str, str]]:
    return [(t, j) for t, js in json.loads((DATA / "sft15_ids.json").read_text()).items() for j in js]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--only")
    a = ap.parse_args()
    os.environ.update(MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl")
    os.environ.pop("DISPLAY", None)
    ids = [tuple(x.split("/")) for x in a.only.split(",")] if a.only else selected()
    hf, out = a.hf_dir.resolve(), a.out.resolve()
    from robotalk.release.materialize_training_layout import _task_instructions
    text = _task_instructions(hf)
    todo = [hf / "raw" / t / f"{j}.json" for t, j in ids if not (out / t / j / "metadata.json").is_file()]
    print(f"{len(ids)} trajectories, {len(todo)} to render", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    bad = 0
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1) as pool, \
            (out / "render_log.jsonl").open("a") as log:
        jobs = {pool.submit(render, str(p), str(out), text[f"{p.parent.name}__{p.stem}"]): p for p in todo}
        for n, f in enumerate(as_completed(jobs), 1):
            try:
                row = f.result()
            except Exception as exc:
                row = dict(task=jobs[f].parent.name, trajectory=jobs[f].stem, ok=False, error=f"{type(exc).__name__}: {exc}")
            bad += not row["ok"]
            log.write(json.dumps(row) + "\n")
            log.flush()
            if n % 25 == 0 or not row["ok"]:
                print(f"{n}/{len(todo)}", "" if row["ok"] else row, flush=True)
    if bad:
        raise SystemExit(f"{bad} trajectories failed: see {out / 'render_log.jsonl'}; run the script again to repeat them")


if __name__ == "__main__":
    main()
