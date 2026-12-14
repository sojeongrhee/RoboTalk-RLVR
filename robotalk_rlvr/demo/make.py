"""Make a video of one evaluated episode (simulator environment, CPU, no model).

usage: python -m robotalk_rlvr.demo.make EPISODE --out FOLDER [--config configs/demo.yaml]
EPISODE: episode.json of an evaluation run, or its folder. Writes OUT/<name>.mp4 and adds an entry to OUT/demo_manifest.json."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import yaml

from .. import paths


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("episode", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=paths.REPO / "configs/demo.yaml")
    ap.add_argument("--name")
    a = ap.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    path = (a.episode / "episode.json" if a.episode.is_dir() else a.episode).resolve()
    if not path.is_file():
        raise SystemExit(f"no episode at {path}")
    from ..rollout.replay import software_rendering
    software_rendering()
    from .capture import capture
    from .film import Film, Pen
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="rlvr_demo_") as tmp:
        clip = capture(path, Path(tmp), str(paths.DATASET_ROOT), cfg["azimuth"], cfg["elevation"])
        m = clip["manifest"]
        name = a.name or f"{m['level']}_{'_'.join(m['team'])}_{m['task']}_{path.parts[-3].split('_')[0]}"
        video = out / f"{name}.mp4"
        seconds = Film(clip, Path(tmp), Pen(cfg["font"])).compose().save(video)
    launch = path.parents[3] / "launch.json"
    adapter = json.loads(launch.read_text()) if launch.is_file() else {}
    entry = dict(file=video.name, seconds=seconds, sha256=hashlib.sha256(video.read_bytes()).hexdigest(), episode="/".join(path.parts[-4:]),
                 adapter_sha256=adapter.get("adapter_sha256"), **m)
    book = out / "demo_manifest.json"
    entries = json.loads(book.read_text())["videos"] if book.is_file() else []
    entries = [e for e in entries if e["file"] != entry["file"]] + [entry]
    book.write_text(json.dumps(dict(videos=entries), indent=1) + "\n")
    print(f"{video}: {seconds} s; replayed verdicts equal the record: {m['replayed']}")


if __name__ == "__main__":
    main()
