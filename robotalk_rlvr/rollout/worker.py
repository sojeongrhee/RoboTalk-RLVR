"""A simulator process (simulator environment): reads one job per line from stdin, runs the episode, writes <folder>/episode.json.

usage: python -m robotalk_rlvr.rollout.worker NAME        (started by rollout/pool.py)"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
import traceback

from ..compat.harness import InferenceInfraError
from .episode import run_evaluation_episode, run_training_episode


def run(job: dict) -> dict:
    folder = Path(job["folder"])
    folder.mkdir(parents=True, exist_ok=True)
    started = time.time()
    try:
        out = (run_training_episode if job["kind"] == "training" else run_evaluation_episode)(job, folder)
    except InferenceInfraError as exc:
        out = dict(status="infra_error", kind="inference", error=str(exc))
    except Exception as exc:  # simulator, renderer, harness
        out = dict(status="infra_error", kind="simulator", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()[-4000:])
    return dict(out, ids=job["ids"], spec=dict(task_name=job["task_name"], episode=job["episode"]), team=job.get("team"),
                elapsed_s=round(time.time() - started, 2))


def main() -> None:
    out = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)  # whatever the simulator prints goes to the log
    print("READY", file=out, flush=True)
    for line in sys.stdin:
        job = json.loads(line)
        result = run(job)
        path = Path(job["folder"]) / "episode.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, ensure_ascii=False, default=str))
        tmp.replace(path)
        print("DONE", file=out, flush=True)


if __name__ == "__main__":
    main()
