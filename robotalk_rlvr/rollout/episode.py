"""One simulated episode (simulator environment).

Training   2 x PandaOmron, RoboTalk's simulator as it is; the scene build and the start are seeded by the start condition
           (compat/scene.py), so the episodes of a group begin in the same state.
Evaluation a team of the robots A, B, C (compat/robots.py) with level L0 or L1 (l1/skills.py)."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

from ..compat import harness as H
from ..compat import scene

STATE = ("qpos", "qvel", "act", "mocap_pos", "mocap_quat")


def _digest(x: Any) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()[:16]


def state_signature(session, adapted: dict[str, Any] | None) -> dict[str, str]:
    """Hashes of the simulator state and of the symbolic start state, right after the start of a trajectory."""
    import numpy as np
    data, out = session.executor.env.sim.data, {}
    for key in STATE:
        value = getattr(data, key, None)
        if value is not None:
            a = np.ascontiguousarray(np.asarray(value, dtype=np.float64))
            out[key] = hashlib.sha256(np.round(a, 9).tobytes()).hexdigest()[:16]
    if adapted is not None:
        out["adapted_initial_state"] = _digest(adapted.get("initial_state"))
    out["combined"] = _digest(out)
    return out


def harness_args(folder: Path, dataset_root: str, extra: list[str]):
    return H.parse_args(["--backend", "vllm", "--manifest", os.devnull, "--dataset-root", dataset_root, "--output-dir", str(folder),
                         "--vllm-model", "unused", *extra])


class Simulator:
    """Builds one episode and runs a policy in it. team None = training."""

    def __init__(self, *, task_name: str, episode: dict[str, Any], folder: Path, dataset_root: str, harness_argv: list[str],
                 team: dict[str, str] | None = None, level: str | None = None):
        self.lse = H.harness()
        self.args = harness_args(folder, dataset_root, harness_argv)
        self.task_name, self.meta = task_name, self.lse.get_task_metadata(task_name)
        composite = self.meta.composite_task
        self.trajectory, place, coordinator = H.episode_trajectory(episode, composite, _specs(), dataset_root=Path(dataset_root),
                                                                   dataset_task=self.meta.dataset_name)
        self.scene, self.coordinator = place, coordinator or self.trajectory["coordinator_id"]
        a = self.args
        a.layout, a.style, a.seed = place["layout"], place["style"], place["seed"]
        key = [composite, a.layout, a.style, a.seed, "none"]
        seed = lambda phase: scene.condition_seed(phase, key, task_name, episode.get("episode_key"),  # noqa: E731
                                                  episode.get("physical_configuration_signature"))
        self._seeded = (lambda phase: scene.seeded(seed(phase))) if team is None else (lambda phase: contextlib.nullcontext())
        started, robots = time.time(), contextlib.nullcontext()
        if team is not None:
            from ..compat.robots import team_session
            from ..l1.robots import SIM_ROBOT
            robots = team_session([{"robot": SIM_ROBOT[team[f"agent_{i}"]]} for i in range(len(team))])
        with self._seeded("build"), robots:
            self.session = self.lse.SimSession(composite_task=composite, sample_trajectory=self.trajectory, layout=a.layout, style=a.style,
                                               seed=a.seed, gl_backend=a.gl_backend, render_size=a.render_size, map_dpi=a.map_dpi,
                                               map_renderer=a.map_renderer)
        self.build_s = round(time.time() - started, 2)
        self.skills, self.signature = None, {}
        if level is not None:
            from ..l1.skills import EmbodiedSkills
            self.skills = EmbodiedSkills(self.session.executor, level).install()
        native = self.session.start_trajectory

        def start(trajectory):
            with self._seeded("start"):
                adapter, adapted = native(trajectory)
            self.signature.update(state_signature(self.session, adapted))
            return adapter, adapted

        self.session.start_trajectory = start

    @property
    def robots(self) -> list[str]:
        return [r.name for r in self.session.executor.env.robots]

    def run(self, policy) -> dict[str, Any]:
        return self.lse.run_trajectory_partial(session=self.session, policy=policy, args=self.args, task_name=self.task_name,
                                               composite_task=self.meta.composite_task, trajectory=self.trajectory, frames_dir=None)

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self.session.close()


_SPECS: dict[str, Any] = {}


def _specs():
    if not _SPECS:
        _SPECS.update(H.verified_specs())
    return _SPECS


def run_training_episode(job: dict[str, Any], folder: Path) -> dict[str, Any]:
    from .client import RolloutPolicy
    sim = Simulator(task_name=job["task_name"], episode=job["episode"], folder=folder, dataset_root=job["dataset_root"],
                    harness_argv=job["harness_argv"])
    try:
        policy = RolloutPolicy(base_url=job["base_url"], model=job["model"], ids=job["ids"], folder=folder / "decisions",
                               sampling=job["sampling"], timeout=job["request_timeout"])
        result = sim.run(policy)
        H.attach_decision_ids(result, policy.served)
        return dict(status="ok", scene=sim.scene, coordinator_id=sim.coordinator, robots=sim.robots, session_build_s=sim.build_s,
                    result=result, init_signature=sim.signature)
    finally:
        sim.close()


def run_evaluation_episode(job: dict[str, Any], folder: Path) -> dict[str, Any]:
    from ..evaluation.policy import EvaluationPolicy, watch_camera
    from ..l1 import robots as R
    sim = Simulator(task_name=job["task_name"], episode=job["episode"], folder=folder, dataset_root=job["dataset_root"],
                    harness_argv=job["harness_argv"], team=job["team"], level=job["level"])
    try:
        for i, chain in enumerate(sim.skills.chains):
            body = job["team"][f"agent_{i}"]
            if sim.robots[i] != R.SIM_ROBOT[body] or R.chain_fingerprint(chain.static_summary()) != R.FACTS[body]["chain_fingerprint"]:
                raise RuntimeError(f"agent_{i} is not the robot {body} of robot_facts.json")
        frames = watch_camera(sim.session.executor)
        cards = R.team_cards(job["team"]) if job["cards"] else None
        client_args = harness_args(folder, job["dataset_root"], job["harness_argv"])  # sim.args carries the seed of the scene
        policy = EvaluationPolicy(sim.lse, client_args, model=job["model"], base_url=job["base_url"], cards=cards)
        result = sim.run(policy)
        out = dict(status="ok", scene=sim.scene, coordinator_id=sim.coordinator, robots=sim.robots, session_build_s=sim.build_s,
                   result=result, init_signature=sim.signature, reach=sim.skills.summary(), frames=frames, requests=policy.counts())
        if job["level"] == "L1":
            with open(folder / "reach_checks.jsonl", "w") as f:
                f.writelines(json.dumps(r, default=str) + "\n" for r in sim.skills.records)
            if sim.skills.numerical_failures:  # no verdict: not the policy's failure
                out.update(status="infra_error", kind="no_reach_verdict", error=f"{len(sim.skills.numerical_failures)} checks without a verdict")
        return out
    finally:
        sim.close()
