"""Training layout of the sft15 trajectories from the published images, with RoboTalk's own builder.

usage: python -m robotalk_rlvr.sft.layout --hf-dir FOLDER --out FOLDER [--workers N]
       python -m robotalk_rlvr.sft.layout --check FOLDER        only check that FOLDER holds exactly the sft15 trajectories"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .render import selected


def check(out: Path) -> None:
    want = {f"{t}/{j}" for t, j in selected()}
    have = {f"{p.parent.name}/{p.name}" for p in out.glob("*/*") if (p / "metadata.json").is_file()}
    if want != have:
        raise SystemExit(f"{out}: {len(want - have)} sft15 trajectories are missing, {len(have - want)} others are there")
    print(f"{out}: {len(have)} trajectories")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf-dir", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--check", type=Path)
    a = ap.parse_args()
    if a.check:
        return check(a.check)
    from robotalk.release.materialize_training_layout import _task_instructions, materialize_one
    hf, out = a.hf_dir.resolve(), a.out.resolve()
    text = _task_instructions(hf)
    with ProcessPoolExecutor(a.workers) as pool:
        jobs = [pool.submit(materialize_one, hf / "raw" / t / f"{j}.json", hf, out, text[f"{t}__{j}"]) for t, j in selected()]
        for j in jobs:
            j.result()
    check(out)


if __name__ == "__main__":
    main()
