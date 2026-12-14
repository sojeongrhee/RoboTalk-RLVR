"""The RL training loop (training environment; two GPUs).

One update:
  1. 8 rollouts from each of the 8 start conditions of this update, all with the current adapter,
  2. the advantages of the batch (reward/advantage.py),
  3. one optimizer step on all decisions (train/policy.py),
  4. the new adapter replaces the old one in the vLLM server.

usage: python -m robotalk_rlvr.train.run --config configs/rl.yaml --init-adapter FOLDER --out NEW_FOLDER [--resume CHECKPOINT]
       [--updates N] [--conditions N --episodes N]      (the last two for a quick trial only)
Writes metrics.jsonl (one line per update), checkpoints/update_NNNN (adapter and optimizer state), final_adapter, rollouts/<batch>.
Create the file OUT/STOP to stop after the running update; --resume continues from a checkpoint in a new folder."""
from __future__ import annotations

import argparse
from copy import deepcopy
import gc
import hashlib
import json
import math
from pathlib import Path
import shutil
import signal
import time

import yaml

from .. import paths
from ..reward.advantage import has_tokens, load_batch, score
from ..rollout.pool import Pool, collect_groups
from ..rollout.server import training_server
from ..sft.download import cached_model

AGENTS = ("agent_0", "agent_1")


def schedule(cfg, per_update=None):
    """[[start condition, ...] for every update], half of them with each agent as coordinator."""
    data = json.loads((paths.REPO / cfg["conditions"]).read_text())
    out, seen = [], set()
    for ids in data["updates"]:
        rows = [dict(id=i, task_name=data["conditions"][i]["task_name"], episode=data["conditions"][i],
                     coordinator=data["conditions"][i]["configuration"]["coordinator_id"]) for i in ids]
        sides = [[r for r in rows if r["coordinator"] == a] for a in AGENTS]
        if len(sides[0]) != len(sides[1]) or seen & set(ids):
            raise SystemExit("conditions: an update is not balanced over the coordinators, or a condition is used twice")
        seen |= set(ids)
        if per_update is not None:
            keep = {r["id"] for side in sides for r in side[:per_update // 2]}
            rows = [r for r in rows if r["id"] in keep]
        out.append(rows)
    return out


def learning_rate(cfg, update):
    """The rate of update 1, 2, ...: a warm-up, then constant. It does not depend on the number of updates."""
    warm = int(cfg["optim"]["warmup_steps"])
    return float(cfg["optim"]["lr"]) * (min(1.0, update / warm) if warm > 0 else 1.0)


def training_rows(folder, cfg, coordinators, relocate=None):
    """(rows for the trainer, episode traces, score record) of a stored rollout batch."""
    from .policy import Row
    episodes, requests = load_batch(folder, relocate)
    trained = {k for k, d in requests.items() if has_tokens(d)}
    advantage, info = score(episodes, trained, float(cfg["reward"]["M0"]))
    rows = []
    for e in episodes:
        for d in e["decisions"]:
            if d["id"] in trained:
                q = requests[d["id"]]
                rows.append(Row(decision=q, group_id=q["group_id"], agent_id=q["agent_id"], coordinator=coordinators[e["condition"]],
                                advantage=advantage[d["id"]], weight=info["w"][d["id"]]))
    if {r.id for r in rows} != trained or not rows:
        raise RuntimeError("the trained decisions are not the decisions of the episodes")
    return rows, episodes, info


def batch_numbers(episodes, rows, info):
    n, end = len(episodes), [e["termination"] for e in episodes]
    return dict(episodes=n, goal=sum(e["goal"] for e in episodes) / n, strict=sum(e["S"] for e in episodes) / n,
                deadlocks=end.count("mutual_wait_deadlock"), budget=sum(str(x).endswith("budget_exhausted") for x in end),
                rejections=sum(d["rejected"] for e in episodes for d in e["decisions"]),
                repeats=sum(d["repeat"] for e in episodes for d in e["decisions"]), decisions=len(rows),
                response_tokens=sum(len(r.decision["response_token_ids"]) for r in rows), M=info["M"], s=info["s"], M0=info["M0"])


def update_numbers(report, loss, norm, delta, lr):
    tokens = sum(r["n_tokens"] for r in report)
    return dict(loss=loss, grad_norm=norm, parameter_delta_l2=delta, lr=lr, kl_mean=sum(r["kl"] * r["n_tokens"] for r in report) / tokens,
                logprob_gap_mean=sum(r["mean_abs"] for r in report) / len(report), logprob_gap_max=max(r["max_abs"] for r in report))


def write_rows(folder, rows):
    with (folder / "credited_decisions.jsonl").open("x") as f:
        for r in rows:
            f.write(json.dumps(dict(decision_id=r.id, A_d=r.advantage, weight=r.weight, trained=True)) + "\n")


def make_trainer(cfg):
    """(policy, gradient replica or None, its relative cost)."""
    import torch
    from .policy import Policy
    from .replica import Replica
    t = cfg["train"]
    torch.cuda.set_device(int(t["trainer_device"]))
    policy = Policy(cfg, f"cuda:{int(t['trainer_device'])}")
    if t["replica_device"] is None:
        return policy, None, 1.0
    other = deepcopy(cfg)
    other["model"].update({k: v for k, v in t["replica"].items() if k != "relative_cost"})
    return policy, Replica(other, int(t["replica_device"])), float(t["replica"]["relative_cost"])


def copy_adapter(src, dst):
    Path(dst).mkdir(parents=True, exist_ok=True)
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        shutil.copyfile(Path(src) / name, Path(dst) / name)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Training:
    def __init__(self, cfg, args):
        self.cfg, self.out, self.args = cfg, args.out, args
        self.server = self.pool = self.policy = self.replica = None
        self.conditions = schedule(cfg, args.conditions)
        self.size = args.episodes or cfg["rollout"]["episodes_per_condition"]
        self.updates = args.updates or cfg["train"]["updates"]
        self.started, self.done = time.time(), 0
        if self.updates > len(self.conditions):
            raise SystemExit(f"the condition list has {len(self.conditions)} updates")

    def log(self, *x):
        line = " ".join([time.strftime("%H:%M:%S"), *map(str, x)])
        print(line, flush=True)
        with (self.out / "train.log").open("a") as f:
            f.write(line + "\n")

    def setup(self):
        import torch
        cfg = self.cfg
        self.server = training_server(cfg, paths.VLLM_TRAIN_PYTHON, self.out / "logs", paths.CACHE).start()
        self.log("vLLM is ready")
        self.policy, self.replica, self.cost = make_trainer(cfg)
        if self.args.resume:
            state = torch.load(self.args.resume / "trainer_state.pt", map_location="cpu", weights_only=False)
            if (state["run_id"], state["conditions_sha256"]) != (cfg["run_id"], sha256(paths.REPO / cfg["conditions"])):
                raise SystemExit("the checkpoint belongs to another run")
            self.policy.restore(state, self.args.resume)
            self.done = self.policy.updates
            self.log("resumed after update", self.done)
        self.adapter = self.policy.save(self.out / ".serving" / f"v{self.done}")
        self.server.load_adapter(f"shared@v{self.done}", self.adapter)
        self.pool = Pool(cfg["rollout"]["workers"], self.out / "logs")
        self.log("simulator processes are ready")

    def update(self):
        import torch
        cfg, u = self.cfg, self.done
        batch, conditions = f"b{u:05d}", self.conditions[u]
        folder, t0 = self.out / "rollouts" / batch, time.time()
        self.log(f"update {u + 1}: {len(conditions)} x {self.size} rollouts")
        roll = cfg["rollout"]
        template = dict(kind="training", model=f"shared@v{u}", base_url=self.server.base_url, dataset_root=str(paths.DATASET_ROOT),
                        harness_argv=roll["harness_argv"], sampling=cfg["sampling"], request_timeout=roll["request_timeout"])
        groups = collect_groups(self.pool, conditions, size=self.size, folder=folder, batch_id=batch, ids=dict(run_id=cfg["run_id"]),
                                template=template, timeout=roll["episode_timeout"], attempts=roll["max_group_attempts"], log=self.log)
        bad = [(g["group_id"], g["error"]) for g in groups if g["error"]]
        if bad:
            raise RuntimeError(f"the batch is not complete: {bad}")
        rollout_s, t1 = time.time() - t0, time.time()
        coordinators = {c["id"]: c["coordinator"] for c in conditions}
        if any(r["coordinator_id"] != coordinators[g["spec_id"]] for g in groups for r in g["results"]):
            raise RuntimeError("an episode has another coordinator than its condition")
        rows, episodes, info = training_rows(folder, cfg, coordinators)
        write_rows(folder, rows)
        record = dict(update=u + 1, batch=batch, conditions=[c["id"] for c in conditions], **batch_numbers(episodes, rows, info),
                      kl_coef=self.policy.kl_coef)
        self.log(f"update {u + 1}: strict {record['strict']:.3f}, goal {record['goal']:.3f}, {len(rows)} decisions")
        lr = self.policy.optimizer.param_groups[0]["lr"]
        if not math.isclose(lr, learning_rate(cfg, u + 1), rel_tol=1e-12):
            raise RuntimeError("the learning rate is not the one of this update")
        loss, report = self.policy.gradients(rows, self.replica, self.cost)
        if not math.isfinite(loss) or len(report) != len(rows):
            raise RuntimeError("nonfinite loss or missing decisions")
        tied = all(r.advantage == 0 for r in rows)  # possible in very small trials
        if tied:
            self.log(f"update {u + 1}: the rollouts of every condition have equal rewards, so only the KL term acts")
        norm, delta = self.policy.step(zero_ok=tied)
        new = self.policy.save(self.out / ".serving" / f"v{u + 1}")
        self.done = u + 1
        record.update(update_numbers(report, loss, norm, delta, lr), rollout_s=round(rollout_s, 1), update_s=round(time.time() - t1, 1),
                      wall_s=round(time.time() - self.started, 1))
        if self.done % int(cfg["train"]["checkpoint_every"]) == 0 or self.done == self.updates:
            self.checkpoint(new)
        with (self.out / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")
        self.adapter = new
        if self.done < self.updates:
            self.server.load_adapter(f"shared@v{u + 1}", new)
            self.server.unload_adapter(f"shared@v{u}")
        shutil.rmtree(self.out / ".serving" / f"v{u}")
        gc.collect()
        torch.cuda.empty_cache()

    def checkpoint(self, adapter):
        import torch
        folder = self.out / "checkpoints" / f"update_{self.done:04d}"
        copy_adapter(adapter, folder)
        torch.save(dict(self.policy.state(), run_id=self.cfg["run_id"], conditions_sha256=sha256(paths.REPO / self.cfg["conditions"])),
                   folder / "trainer_state.pt")
        self.log("checkpoint", folder.name)

    def run(self):
        self.setup()
        while self.done < self.updates:
            self.update()
            if (self.out / "STOP").exists() and self.done < self.updates:
                self.checkpoint(self.adapter)
                self.log(f"stopped after update {self.done}")
                return
        copy_adapter(self.adapter, self.out / "final_adapter")
        self.log(f"finished: {self.done} updates, {self.out / 'final_adapter'}")

    def close(self):
        for x in (self.pool, self.replica):
            if x is not None:
                x.close()
        if self.server is not None:
            self.server.stop()
        shutil.rmtree(self.out / ".serving", ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--init-adapter", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--updates", type=int)
    ap.add_argument("--conditions", type=int)
    ap.add_argument("--episodes", type=int)
    a = ap.parse_args()
    if (a.conditions is not None and (a.conditions < 2 or a.conditions % 2)) or (a.episodes is not None and a.episodes < 2):
        ap.error("--conditions must be even, --episodes at least 2")
    cfg = yaml.safe_load(a.config.read_text())
    a.out, a.init_adapter = a.out.resolve(), a.init_adapter.resolve()
    a.resume = a.resume.resolve() if a.resume else None
    if a.out.exists():
        raise SystemExit(f"{a.out} exists")
    if not (a.init_adapter / "adapter_model.safetensors").is_file():
        raise SystemExit(f"no adapter in {a.init_adapter}")
    cached_model(cfg["model"]["base"], cfg["model"]["base_revision"])
    cfg["model"]["init_adapter"] = str(a.init_adapter)
    run = Training(cfg, a)
    a.out.mkdir(parents=True)
    used = dict(cfg, init_adapter_sha256=sha256(a.init_adapter / "adapter_model.safetensors"), conditions_per_update=len(run.conditions[0]),
                episodes_per_condition=run.size, updates=run.updates)
    (a.out / "config.yaml").write_text(yaml.safe_dump(used, sort_keys=False))

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        run.run()
    finally:
        run.close()


if __name__ == "__main__":
    main()
