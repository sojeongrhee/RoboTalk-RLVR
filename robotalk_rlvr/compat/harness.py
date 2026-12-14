"""RoboTalk's evaluation harness (robotalk.evaluation.live_sim_eval) used as a library, without changing it."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys
from typing import Any


class InferenceInfraError(BaseException):
    """An inference request failed for a reason that is not the policy's (timeout, lost connection, server error).

    The harness turns every Exception of policy.generate into a rejected call of the agent. A failed request must end the
    episode instead, so this class derives from BaseException, which the harness lets through. Callers catch it by name."""


def harness():
    from robotalk.evaluation import live_sim_eval
    return live_sim_eval


def verified_specs() -> dict[str, Any]:
    from robotalk.tasks.specs import load_verified_task_specs
    return {s.composite_task: s for s in load_verified_task_specs()}


def parse_args(argv: list[str]):
    """live_sim_eval.parse_args reads sys.argv only."""
    old = sys.argv
    sys.argv = ["live_sim_eval", *map(str, argv)]
    try:
        return harness().parse_args()
    finally:
        sys.argv = old


def episode_trajectory(episode: dict[str, Any], composite_task: str, specs: dict[str, Any], dataset_root: Path | None = None,
                       dataset_task: str | None = None, scene_cache=None, scene_sampling_seed: int | None = None):
    """(trajectory, scene, coordinator) of an episode record, as live_sim_eval.main builds them.

    `episode` is a record of a RoboTalk cohort (configuration + scene) or names a recorded trajectory (trajectory_id)."""
    if episode.get("trajectory_id"):
        path = Path(dataset_root) / dataset_task / episode["trajectory_id"] / "original_trajectory.json"
        trajectory = json.loads(path.read_text(encoding="utf-8"))
    else:
        from robotalk.tasks.shared.instances import initial_state_from_configuration
        spec, conf = specs[composite_task], episode["configuration"]
        trajectory = dict(
            trajectory_id=episode.get("episode_id"), task=spec.task_goal, composite_task=composite_task,
            initial_state=initial_state_from_configuration(spec.initial_state, conf),
            grounding_map=deepcopy(spec.grounding), coordinator_id=conf.get("coordinator_id"), steps=[],
            evaluation_reference_action_count=max(1, len((spec.example_trajectory or {}).get("steps", []))),
            configuration_signature=episode.get("configuration_signature"),
            physical_configuration_signature=episode.get("physical_configuration_signature"))
    coordinator = episode.get("coordinator_id") or (episode.get("configuration") or {}).get("coordinator_id")
    if coordinator is not None:
        trajectory["coordinator_id"] = coordinator
    scene = episode.get("scene")
    if scene is None and scene_cache is not None:
        from robotalk.scene_sampling import sample_compatible_scene
        scene = sample_compatible_scene(scene_cache, task=composite_task, sampling_seed=scene_sampling_seed,
                                        physical_configuration_signature=episode["physical_configuration_signature"],
                                        sample_index=int(episode.get("episode_rank", 0)))
    return trajectory, scene, coordinator


def attach_decision_ids(result: dict[str, Any], served: dict[str, list[str | None]]) -> None:
    """Write the id of the generating request into every step record (key "decision_id").

    The harness calls policy.generate once for each proposal and writes one record for each proposal, so an agent's k-th record
    belongs to its k-th call. served[agent][k] is the id of that call, None when the request was refused (no text). The last
    proposals may have no record when the episode ended first."""
    seen: dict[str, int] = {}
    for step in result.get("steps") or []:
        agent = step["agent"]
        k = seen.get(agent, 0)
        seen[agent] = k + 1
        ids = served.get(agent) or []
        if k >= len(ids):
            raise RuntimeError(f"{agent} has more step records than policy calls")
        step["decision_id"] = ids[k]
    for agent, ids in served.items():
        if len(ids) - seen.get(agent, 0) > 1:
            raise RuntimeError(f"{agent}: {len(ids)} policy calls but {seen.get(agent, 0)} step records")
