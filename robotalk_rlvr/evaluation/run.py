"""Evaluate one adapter on a held-out set (simulator environment; the model runs in the vllm_eval environment).

usage: python -m robotalk_rlvr.evaluation.run --config configs/eval_l0.yaml --team AB --adapter ADAPTER --out FOLDER
ADAPTER: a folder, a Hugging Face repository (owner/name or owner/name/subfolder), or "base".
Writes FOLDER/summary.json and FOLDER/episodes/<group>/e0/episode.json."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time

import yaml

from .. import paths
from ..l1.robots import NAME
from ..reward.fsm import cycles, tool_of
from ..rollout.pool import Pool, collect_groups
from ..rollout.server import Server, visible_device
from . import sets
from .policy import MESA, SOFTWARE_RENDERING

WEIGHTS_MIB = 22528  # GPU memory of the 8B model besides the KV cache


def find_adapter(value: str) -> Path | None:
    if value == "base":
        return None
    folder = Path(value)
    if not folder.exists():
        if not re.fullmatch(r"[\w.-]+/[\w.-]+(/[\w./-]+)?", value):
            raise SystemExit(f"no adapter at {value}")
        from huggingface_hub import snapshot_download
        owner, name, *sub = value.split("/")
        folder = Path(snapshot_download(f"{owner}/{name}", allow_patterns=["/".join(sub + ["adapter_*"])])).joinpath(*sub)
    config = json.loads((folder / "adapter_config.json").read_text())
    if config.get("peft_type") != "LORA" or "Qwen3-VL-8B-Instruct" not in str(config.get("base_model_name_or_path")):
        raise SystemExit(f"{folder} is not a LoRA adapter of Qwen3-VL-8B-Instruct")
    return folder.resolve()


def build_server(cfg, adapter, *, gpu, port, kv_gib, log_dir) -> Server:
    official = yaml.safe_load((paths.ROBOTALK_ROOT / paths.EXPERIMENTS_FILE).read_text())["evaluation"]["vllm"]
    args = [cfg["base"], "--revision", cfg["base_revision"], "--tokenizer-revision", cfg["base_revision"], "--served-model-name", "base",
            *official["serve_args"], *official["profile_serve_args"]["instruct"]]
    if adapter is not None:
        args += ["--enable-lora", *official["lora_serve_args"], "--max-loras", "1", "--lora-modules", f"adapter={adapter}"]
    total = int(subprocess.run(["nvidia-smi", "-i", visible_device(gpu), "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                               check=True, capture_output=True, text=True).stdout)
    args[args.index("--gpu-memory-utilization") + 1] = f"{(WEIGHTS_MIB + kv_gib * 1024) / total:.3f}"
    args += ["--kv-cache-memory-bytes", str(int(kv_gib * 1024 ** 3))]  # a fixed cache, so the answers do not depend on the free memory
    return Server(paths.VLLM_EVAL_PYTHON, args, port=port, device=gpu, log_dir=log_dir, cache=paths.CACHE, env=dict(HF_HUB_OFFLINE="1"))


def opening_done(steps) -> bool:
    """Both agents sent an executed message in at least two cycles."""
    both = lambda c: {s["agent"] for s in c if s["executed"] and tool_of(s) == "communicate"} == {"agent_0", "agent_1"}  # noqa: E731
    return sum(map(both, cycles(steps))) >= 2


def read_group(group, row) -> dict:
    team, coordinator = row["slots"], row["coordinator_id"]
    follower = next(a for a in team if a != coordinator)
    out = dict(ordinal=row["ordinal"], base_id=row["base_id"], task=row["task_name"], team=team, coordinator=NAME[team[coordinator]],
               follower=NAME[team[follower]])
    r = group["results"][0]
    if group["error"]:
        if r.get("kind") == "no_reach_verdict":
            return dict(out, excluded=True)
        raise RuntimeError(f"episode {row['ordinal']} failed: {group['error']}")
    if r["coordinator_id"] != coordinator or min(r["requests"]["calls"].get(a, 0) for a in team) == 0:
        raise RuntimeError(f"episode {row['ordinal']} is not the one of the set")
    result = r["result"]
    goal, rejected = bool(result["fsm_goal_satisfied"]), int(result["rejected_total"])
    return dict(out, excluded=False, strict=goal and rejected == 0, goal=goal, opening=opening_done(result["steps"]), rejections=rejected,
                termination=result["termination"], steps=len(result["steps"]), reach=r["reach"]["by_robot"],
                reach_rejections=sum(str(s.get("sim_error")).startswith("reach check failed") for s in result["steps"]),
                start=r["init_signature"]["combined"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--team", choices=sorted(sets.FILES), required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cards", action="store_true", help="L1 only: both agents read the cards of both robots")
    ap.add_argument("--episodes", type=int, help="only the first N episodes of the set")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--kv-gib", type=float)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--port", type=int)
    a = ap.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    level = cfg["level"]
    if a.cards and level != "L1":
        ap.error("cards are part of L1")
    rules = sets.check_freeze() if level == "L1" else None
    if not Path(MESA).is_file():
        raise SystemExit(f"{MESA} is missing: install Mesa's EGL library (Debian, Ubuntu: libegl-mesa0)")
    out = a.out.resolve()
    if out.exists():
        raise SystemExit(f"{out} exists")
    adapter, started = find_adapter(a.adapter), time.time()
    rows = sets.load(a.team)[:a.episodes]
    out.mkdir(parents=True)
    info = dict(team=a.team, level=level, cards=a.cards, rules_hash=rules, set_sha256=sets.sha256(paths.DATA / sets.FILES[a.team]),
                adapter=a.adapter, adapter_sha256=None if adapter is None else sets.sha256(adapter / "adapter_model.safetensors"))
    (out / "launch.json").write_text(json.dumps(info, indent=1) + "\n")
    server = build_server(cfg, adapter, gpu=a.gpu, port=a.port or cfg["port"], kv_gib=a.kv_gib or cfg["kv_cache_gib"], log_dir=out / "logs")
    pool = None
    with tempfile.TemporaryDirectory(prefix="rlvr_eval_") as tmp:
        try:
            server.start()
            pool = Pool(a.workers or cfg["workers"], out / "logs", env=dict(SOFTWARE_RENDERING, TMPDIR=tmp, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"))
            conditions = [dict(id=r["episode_spec"]["spec_id"], task_name=r["task_name"], episode=r["episode_spec"]["episode"], team=r["slots"])
                          for r in rows]
            official = yaml.safe_load((paths.ROBOTALK_ROOT / paths.EXPERIMENTS_FILE).read_text())["evaluation"]["profiles"]["instruct"]
            argv = cfg["harness_argv"] + [str(x) for kv in official.items() for x in kv]
            template = dict(kind="evaluation", level=level, cards=a.cards, model="base" if adapter is None else "adapter", base_url=server.base_url,
                            dataset_root=str(paths.DATASET_ROOT), harness_argv=argv)
            groups = collect_groups(pool, conditions, size=1, folder=out / "episodes", batch_id="eval", ids={}, template=template,
                                    timeout=cfg["episode_timeout"], attempts=cfg["attempts"])
        finally:
            if pool is not None:
                pool.close()
            server.stop()
    episodes = [read_group(g, r) for g, r in zip(groups, rows, strict=True)]
    from .summary import describe, rates
    summary = dict(info, **rates(episodes), elapsed_s=round(time.time() - started, 1), per_episode=episodes)
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(describe(summary))


if __name__ == "__main__":
    main()
