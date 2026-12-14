"""Run the optimizer again on stored rollout batches and compare with the numbers written during training (two GPUs).

Start: the start adapter. Then update 1, 2, ..., N on the stored decisions, exactly as train/run.py does it. GPU kernels are not
deterministic to the last bit and the split over two GPUs changes the order of sums, so small relative differences are expected.

usage: check_updates.py RUN_FOLDER --init-adapter FOLDER [--config configs/rl.yaml] [--updates N] [--compare ADAPTER]"""
import argparse
import json
from pathlib import Path

import yaml

from robotalk_rlvr.paths import REPO
from robotalk_rlvr.train.run import learning_rate, make_trainer, training_rows, update_numbers

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--init-adapter", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=REPO / "configs/rl.yaml")
    ap.add_argument("--updates", type=int, default=1)
    ap.add_argument("--compare", type=Path, help="the adapter the training had after these updates")
    a = ap.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    cfg["model"]["init_adapter"] = str(a.init_adapter)
    policy, replica, cost = make_trainer(cfg)
    metrics = [json.loads(line) for line in (a.run / "metrics.jsonl").read_text().splitlines()]
    try:
        for u in range(a.updates):
            folder = a.run / "rollouts" / f"b{u:05d}"
            local = lambda p: folder / Path(*p.parts[-2:])  # noqa: E731,B023
            groups = json.loads((folder / "groups.json").read_text())
            coordinators = {g["spec_id"]: json.loads((local(Path(g["episodes"][0]["dir"])) / "episode.json").read_text())["coordinator_id"]
                            for g in groups}
            rows, _, _ = training_rows(folder, cfg, coordinators, relocate=local)
            lr = policy.optimizer.param_groups[0]["lr"]
            assert abs(lr / learning_rate(cfg, u + 1) - 1) < 1e-12
            loss, report = policy.gradients(rows, replica, cost)
            norm, delta = policy.step()
            now, then = update_numbers(report, loss, norm, delta, lr), metrics[u]
            print(f"update {u + 1}: {len(rows)} decisions")
            for k in ("loss", "grad_norm", "parameter_delta_l2", "lr", "kl_mean"):
                print(f"  {k:20s} now {now[k]:.9g}  training {then[k]:.9g}  relative {abs(now[k] - then[k]) / max(abs(then[k]), 1e-30):.2e}", flush=True)
        if a.compare:
            from safetensors.torch import load_file
            then = {k[k.index("layers."):]: v for k, v in load_file(str(a.compare / "adapter_model.safetensors")).items()}
            start = {k[k.index("layers."):]: v for k, v in load_file(str(a.init_adapter / "adapter_model.safetensors")).items()}
            now = {n[n.index("layers."):].replace(".shared.", "."): p.detach().cpu() for n, p in policy.params}
            assert set(now) == set(then) == set(start)
            total = lambda f: sum(float((f(k).float() ** 2).sum()) for k in now) ** .5  # noqa: E731
            moved = total(lambda k: then[k].float() - start[k].float())
            dot = sum(float(((now[k].float() - start[k].float()) * (then[k].float() - start[k].float())).sum()) for k in now)
            print(f"adapter after update {a.updates}: distance to the training's {total(lambda k: now[k].float() - then[k].float()):.4g}, "
                  f"the training moved {moved:.4g}, cosine of the two moves {dot / moved / total(lambda k: now[k].float() - start[k].float()):.6f}")
    finally:
        if replica is not None:
            replica.close()
