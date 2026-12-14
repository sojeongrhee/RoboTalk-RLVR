"""Download the base model or the needed dataset files at a fixed revision. Interrupted or rate-limited downloads are resumed."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from ..paths import DATA


def files(part):
    if part == "raw":
        pool = json.loads((DATA / "selection/start_conditions.json").read_text())["episodes_by_task"]
        return ["data/trajectories.parquet"] + [f"raw/{t}/{e['sft_trajectory_id']}.json" for t, es in pool.items() for e in es]
    ids = json.loads((DATA / "sft15_ids.json").read_text())
    return ["data/trajectories.parquet"] + [f for t, js in ids.items() for j in js for f in (f"raw/{t}/{j}.json", f"media_archives/{t}__{j}.tar")]


def cached_model(repo, revision) -> Path:
    """The folder of the downloaded base model."""
    from huggingface_hub import snapshot_download
    try:
        return Path(snapshot_download(repo, revision=revision, local_files_only=True))
    except OSError as exc:
        raise SystemExit(f"{repo} is not in the model cache: run scripts/02_download_data.sh model") from exc


def main():
    from huggingface_hub import HfApi, snapshot_download
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("model", "raw", "media"))
    ap.add_argument("--repo", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--attempts", type=int, default=20)
    a = ap.parse_args()
    kind = "model" if a.part == "model" else "dataset"
    want = None if a.part == "model" else files(a.part)
    kw = {} if a.part == "model" else dict(local_dir=a.out, allow_patterns=want)
    for k in range(a.attempts):
        try:
            remote = {f.rfilename for f in HfApi().repo_info(a.repo, revision=a.revision, repo_type=kind).siblings}
            unknown = set(want or ()) - remote
            if unknown:
                raise SystemExit(f"{len(unknown)} files do not exist at this revision, e.g. {min(unknown)}")
            path = Path(snapshot_download(a.repo, revision=a.revision, repo_type=kind, **kw))
            # When the hub refuses a request, snapshot_download returns the unfinished folder without an error.
            missing = [f for f in want or remote if not (path / f).is_file()]
            if missing:
                raise OSError(f"{len(missing)} files are still missing")
            print(f"{a.part}: {path}")
            return
        except OSError as exc:  # rate limit or lost connection
            print(f"attempt {k + 1}: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
            time.sleep(60)
    raise SystemExit("download incomplete")


if __name__ == "__main__":
    main()
