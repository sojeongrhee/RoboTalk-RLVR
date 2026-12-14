"""Teams of two explicitly chosen robots in an unmodified RoboTalk checkout.

RoboTalk builds 2 x PandaOmron: TrajectoryRunner fixes the robot list, and Kitchen.__init__ refuses any other pair. A team is
built here by subclassing:

  team_env(task, specs)   a subclass of the RoboCasa task class. Kitchen.__init__ runs unchanged with its 2 x PandaOmron; the
                          class _TeamRobots sits between Kitchen and robosuite's ManipulationEnv in the method resolution
                          order and replaces the robots, controllers, bases and grippers there.
  TeamRunner              TrajectoryRunner that builds this environment and knows GR1's wrist camera and base body.
  TeamExecutor            SimToolExecutor that uses TeamRunner and restores the complete MuJoCo state.
  team_session(specs)     while active, robotalk.evaluation.live_sim_eval.SimSession builds a TeamExecutor.

A robot spec is {"robot": <robosuite robot name>}. Runs in the simulator environment only."""
from __future__ import annotations

import contextlib
import ctypes
from functools import partial
from pathlib import Path
from typing import Sequence

import mujoco
import numpy as np
from robosuite.controllers import load_composite_controller_config
from robosuite.environments.base import REGISTERED_ENVS
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.robots.robot_model import REGISTERED_ROBOTS

from robocasa.utils import camera_utils, sim_tool_executor
from robocasa.utils.config_utils import refactor_composite_controller_config
from robocasa.utils.sim_tool_executor import SimToolExecutor
from robocasa.utils.trajectory_runner import TrajectoryRunner

from . import robot_models  # noqa: F401  (registers UR5eOmron)

# The mobile-base support body of GR1FloatingBody (its pelvis) is 0.27 m higher than that of the Omron base (0.97 m, 0.70 m).
# Camera poses are relative to this body, so GR1's are lowered by 0.27 m: every robot then sees from the same world height.
CAMERA_OVERRIDES = {"GR1FloatingBody": dict(
    robot0_agentview_center=dict(pos=[-0.6, 0.0, 0.88]),
    robot0_agentview_left=dict(pos=[-0.5, 0.35, 0.78]),
    robot0_agentview_right=dict(pos=[-0.5, -0.35, 0.78]),
    robot0_frontview=dict(pos=[-0.50, 0, 0.68]))}
WRIST, RIGHT_WRIST = "eye_in_hand", "eye_in_right_hand"  # GR1 has one wrist camera per hand


# ---------------------------------------------------------------- environment

def controller_config(robot: str) -> dict:
    """The robot's default controller with the adjustments Kitchen.__init__ makes for its first robot."""
    cfg = refactor_composite_controller_config(load_composite_controller_config(robot=robot), robot, REGISTERED_ROBOTS[robot].arms)
    if robot == "PandaOmron":
        cfg.setdefault("composite_controller_specific_configs", {})["body_part_ordering"] = ["right", "right_gripper", "base", "torso"]
        cfg["body_parts"]["base"]["type"] = "JOINT_VELOCITY_LEGACY"
    return cfg


class _TeamCameras:
    """First base of a team environment: each robot gets the cameras of its own model (RoboCasa gives robot 0's to all)."""

    def _setup_model(self):
        super()._setup_model()
        self._cam_configs = {}
        for i, robot in enumerate(self.robots):
            cfg = camera_utils.get_robot_cam_configs(robot.name, use_cotraining_cameras=self.use_cotraining_cameras)
            if not self.use_cotraining_cameras:
                cfg = camera_utils.deep_update(cfg, CAMERA_OVERRIDES.get(robot.name, {}))
            if any(c.get("parent_body") is None for c in cfg.values()):
                raise RuntimeError("a camera without a parent body would have been placed in the arena already")
            self._cam_configs.update(camera_utils._replicate_cam_configs_for_robot(cfg, i))


class _TeamRobots(ManipulationEnv):
    """Between Kitchen and ManipulationEnv: receives what Kitchen.__init__ passes on and puts in the robots of the team."""

    team_specs: tuple = ()

    def __init__(self, robots, controller_configs=None, base_types="default", gripper_types="default", **kwargs):
        names = [str(s["robot"]) for s in self.team_specs]
        if len(names) != len(robots):
            raise ValueError(f"{len(names)} robot specs for {len(robots)} robots")
        super().__init__(robots=names, controller_configs=[controller_config(n) for n in names],
                         base_types=["default"] * len(names), gripper_types=["default"] * len(names), **kwargs)


def team_env(task: str, specs: Sequence[dict]) -> str:
    """Register the environment of `task` with these robots and return its registered name."""
    name = "Team_" + "_".join(str(s["robot"]) for s in specs) + "_" + task
    if name not in REGISTERED_ENVS:
        cls = type(name, (_TeamCameras, REGISTERED_ENVS[task], _TeamRobots), {"team_specs": tuple(dict(s) for s in specs)})
        cls.__name__ = task  # RoboCasa finds the task's success check by the class name; the registry keeps `name`
    return name


# ---------------------------------------------------------------- runner and executor

_cache_off = False


def _disable_mesh_cache() -> None:
    """Set MuJoCo's process-wide asset cache to size 0.

    A mesh taken from the cache lacks the convex hull that a fresh compilation builds, so the settled start state of GR1's hands
    depended on what the process had compiled before. The functions are exported by libmujoco but not wrapped in Python."""
    global _cache_off
    if _cache_off:
        return
    folder = Path(mujoco.__file__).parent
    found = sorted(folder.glob("libmujoco.so*")) + sorted(folder.glob("libmujoco*.dylib"))
    if not found:
        raise RuntimeError(f"libmujoco not found under {folder}")
    lib = ctypes.CDLL(str(found[0]))
    lib.mj_globalCache.restype = ctypes.c_void_p
    lib.mj_setCacheSize.restype = ctypes.c_size_t
    lib.mj_setCacheSize.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    cache = lib.mj_globalCache()
    if not cache:
        raise RuntimeError("mj_globalCache returned NULL")
    lib.mj_setCacheSize(cache, 0)
    _cache_off = True


class TeamRunner(TrajectoryRunner):
    def __init__(self, *, robot_specs, task_name, robots=2, **kwargs):
        if len(robot_specs) != robots:
            raise ValueError(f"{len(robot_specs)} robot specs for {robots} robots")
        _disable_mesh_cache()
        super().__init__(task_name=team_env(task_name, robot_specs), robots=robots, **kwargs)

    def _build_camera_list(self):
        """Adds the right wrist camera (GR1), after the standard cameras of the same robot."""
        model = self.env.sim.model
        present = {model.camera_id2name(i) for i in range(model.ncam)}
        cams = super()._build_camera_list()
        shared = [c for c in cams if not c.startswith("robot")]
        out = []
        for i in range(self._num_robots):
            out += [c for c in cams if c.startswith(f"robot{i}_")]
            out += [c for c in (f"robot{i}_{RIGHT_WRIST}",) if c in present and c not in out]
        return out + shared

    def _get_robot_position(self, robot_idx):
        """GR1's base has no mobilebase{i}_base body: use the body that carries the planar base joints."""
        model = self.env.sim.model
        try:
            model.body_name2id(f"mobilebase{robot_idx}_base")
        except ValueError:
            joint = model.joint_name2id(f"mobilebase{robot_idx}_joint_mobile_forward")
            return self.env.sim.data.body_xpos[int(model.jnt_bodyid[joint])].copy()
        return super()._get_robot_position(robot_idx)


def _raw(sim):
    return getattr(sim.model, "_model", sim.model), getattr(sim.data, "_data", sim.data)


class TeamExecutor(SimToolExecutor):
    """RoboTalk's baseline snapshot holds time, positions and velocities. Solver warm start, controls and applied forces of the
    previous trajectory stayed, so a reused executor started about 1e-7 away from a new one. Here the whole integration state is
    kept and put back."""

    def __init__(self, *, robot_specs, **kwargs):
        # Replaces the name TrajectoryRunner in robocasa.utils.sim_tool_executor while SimToolExecutor.__init__ runs: the
        # constructor creates its runner through that module-level name and has no argument for it.
        native = sim_tool_executor.TrajectoryRunner
        sim_tool_executor.TrajectoryRunner = partial(TeamRunner, robot_specs=[dict(s) for s in robot_specs])
        try:
            super().__init__(**kwargs)
        finally:
            sim_tool_executor.TrajectoryRunner = native

    def _capture_baseline_state(self):
        super()._capture_baseline_state()
        model, data = _raw(self.env.sim)
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        self._baseline_integration_state = np.empty(mujoco.mj_stateSize(model, spec), dtype=np.float64)
        mujoco.mj_getState(model, data, self._baseline_integration_state, spec)

    def restore_baseline_state(self):
        # first the complete state; the original then sets the same time, positions and velocities and runs forward
        model, data = _raw(self.env.sim)
        mujoco.mj_setState(model, data, self._baseline_integration_state, mujoco.mjtState.mjSTATE_INTEGRATION)
        super().restore_baseline_state()

    def _camera_name_for_agent_view(self, agent_id, view):
        idx, name = super()._camera_name_for_agent_view(agent_id, view)
        if name == f"robot{idx}_{WRIST}":
            model = self.env.sim.model
            present = {model.camera_id2name(i) for i in range(model.ncam)}
            if name not in present and f"robot{idx}_{RIGHT_WRIST}" in present:
                name = f"robot{idx}_{RIGHT_WRIST}"
        return idx, name


@contextlib.contextmanager
def team_session(specs: Sequence[dict]):
    """Inside the block, SimSession(...) builds its simulator with these robots.

    Replaces the name SimToolExecutor in robocasa.utils.sim_tool_executor: SimSession.__init__ imports the class from there when
    it runs and has no argument for another one."""
    native = sim_tool_executor.SimToolExecutor
    sim_tool_executor.SimToolExecutor = partial(TeamExecutor, robot_specs=[dict(s) for s in specs])
    try:
        yield
    finally:
        sim_tool_executor.SimToolExecutor = native
