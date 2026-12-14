"""Recompute the advantages of stored rollout batches and compare them with the ones used in training.

usage: check_advantages.py RUN_FOLDER [--batches N]        (RUN_FOLDER has rollouts/ with credited_decisions.jsonl in each batch)"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import yaml

from robotalk_rlvr.paths import REPO
from robotalk_rlvr.reward.advantage import has_tokens, load_batch, score

M0 = yaml.safe_load((REPO / "configs/rl.yaml").read_text())["reward"]["M0"]


def check(folder):
    local = lambda p: folder / Path(*p.parts[-2:])  # noqa: E731
    episodes, requests = load_batch(folder, relocate=local)
    trained = {k for k, d in requests.items() if has_tokens(d)}
    advantage, info = score(episodes, trained, M0)
    stored = [json.loads(line) for line in (folder / "credited_decisions.jsonl").read_text().splitlines()]
    used = {r["decision_id"]: r for r in stored if r["trained"]}
    if set(used) != trained:
        raise SystemExit(f"{folder.name}: another set of trained decisions")
    return (folder.name, len(used), max(abs(advantage[k] - r["A_d"]) for k, r in used.items()),
            max(abs(info["w"][k] - r["weight"]) for k, r in used.items()), info["s"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--batches", type=int)
    a = ap.parse_args()
    folders = sorted(p.parent for p in (a.run / "rollouts").glob("*/credited_decisions.jsonl"))[:a.batches]
    with ProcessPoolExecutor(min(16, os.cpu_count())) as pool:
        rows = list(pool.map(check, folders))
    for r in rows:
        print("%s  decisions %d  max |dA| %.3g  max |dw| %.3g  s %.4f" % r)
    print(f"{len(rows)} batches, {sum(r[1] for r in rows)} decisions, max |dA| {max(r[2] for r in rows)}, max |dw| {max(r[3] for r in rows)}")
