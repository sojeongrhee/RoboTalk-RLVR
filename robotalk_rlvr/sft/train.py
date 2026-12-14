"""The sft15 training: RoboTalk's unmodified trainer with the arguments of configs/sft15.yaml.

usage: python -m robotalk_rlvr.sft.train --config configs/sft15.yaml --data LAYOUT --out FOLDER        [--dry-run]"""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

import yaml

from ..paths import ROBOTALK_ROOT
from .download import cached_model
from .layout import check
from .render import selected


def command(cfg, data: Path, out: Path) -> list[str]:
    base = str(cached_model(cfg["base"], cfg["base_revision"]))
    args = [str(Path(sys.executable).parent / "accelerate"), "launch", "--config_file", str(ROBOTALK_ROOT / "configs/train/accelerate_multigpu.yaml"),
            "--num_processes", cfg["processes"], "--main_process_port", cfg["port"], str(ROBOTALK_ROOT / "robotalk/training/main.py"),
            "--dataset-root", data, "--output-dir", out, "--model-name-or-path", base, "--processor-name-or-path", base,
            "--train-tasks", ",".join(sorted({t for t, _ in selected()})), "--val-tasks", ""]
    for k, v in cfg["args"].items():
        args += [f"--{k}"] if v is True else [f"--{k}", v]
    return [str(a) for a in args]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    data, out = a.data.resolve(), a.out.resolve()
    check(data)
    cmd = command(yaml.safe_load(a.config.read_text()), data, out)
    print(" ".join(cmd), flush=True)
    if a.dry_run:
        return
    if out.exists():
        raise SystemExit(f"{out} exists")
    raise SystemExit(subprocess.run(cmd).returncode)


if __name__ == "__main__":
    main()
