"""What L0 and L1 add to a running RoboTalk simulator.

Both levels hold the robots still while the scene settles. RoboTalk's _settle_scene runs raw physics steps without a controller; the
UR5e sags under gravity and GR1's fingers drift, the PandaOmron does not. Here every robot keeps its commanded joint positions.

L1 also checks every pick and place (the six tools in rules.py):
  1. Keep the complete state (MuJoCo, held objects, support relations, fixtures).
  2. Run RoboTalk's own tool. It resolves the arguments, navigates and moves the object as always.
  3. Read the target it produced: the object's position before a pick or after a place, minus the held-object offset.
  4. Search a reachable, collision-free arm configuration for that target (kinematics.check_reach) from 20 base positions around the
     place the tool left the robot in, then from 20 around the place RoboTalk's navigation gives for this object.
  5. Found: the base moves to the passing position, the arm returns to its carry pose, the tool's result stands.
     Not found: everything from step 1 is put back and the call fails. RoboTalk then handles it as any failed call.
     No verdict (time limit, solver error): as not found, and the episode is marked and left out of the rates.
RoboTalk's own rules (preconditions, goal, messages, durations) are not touched."""
from __future__ import annotations

import copy
import math
import time
from typing import Any

import mujoco
import numpy as np

from . import kinematics
from .kinematics import build_chain, get_state, set_state, solve_carry
from .rules import RULES, RULES_HASH, feedback_message

PICK = "pick_up_object"
PLACE = ("place_on_surface", "place_in_receptacle", "place_next_to", "place_under", "place_on_object")
EXECUTOR_STATE = ("_held_objects", "_held_object_offsets", "_support_parents", "_recent_opened_sliding_fixture")
RUNNER_STATE = ("_object_locations", "_scene", "_last_placement_diagnostics")


def first_group_outcome(tried, passed, outcome):
    """The verdict of the first 20 base positions alone, from the trace of the joined check."""
    if passed or outcome == "unconfirmed_numerical":
        return "pass" if passed else outcome
    valid = [t for t in tried if t["status"] != "base_collision"]
    return "reject_geometric" if valid and all(t["status"] == "geometric_out_of_reach" for t in valid) else "reject_no_solution"


class EmbodiedSkills:
    """level "L0": robots held at their model's initial pose, no check. level "L1": carry pose and reach checks."""

    def __init__(self, executor, level: str):
        if level not in ("L0", "L1"):
            raise ValueError(level)
        self.level, self.ex, self.env = level, executor, executor.env
        self.m, self.d = self.env.sim.model._model, self.env.sim.data._data
        self.chains = [build_chain(self.env, i) for i in range(len(self.env.robots))]
        for c in self.chains:  # the carry pose is solved with the fingers where they are held
            if len(c.gripper_qadr):
                self.d.qpos[c.gripper_qadr] = c.gripper_q
                self.d.qvel[c.gripper_dadr] = 0.0
        mujoco.mj_forward(self.m, self.d)
        if level == "L1":
            self.carry = [solve_carry(self.env, c) for c in self.chains]
        else:
            self.carry = [{"q": c.rest_q.copy(), "converged": None} for c in self.chains]
        for c, pose in zip(self.chains, self.carry):
            c.rest_q = pose["q"].copy()
        self.commanded_q = [c.rest_q.copy() for c in self.chains]
        self.records: list[dict[str, Any]] = []
        self.numerical_failures: list[dict[str, Any]] = []

    def install(self) -> "EmbodiedSkills":
        ex = self.ex
        native = ex._settle_scene
        default_steps = native.__defaults__[0] if native.__defaults__ else 2

        def settle(steps: int = default_steps) -> None:
            self._settle(int(steps))

        ex._settle_scene = settle
        self._apply_commanded()
        if self.level == "L1":
            for name in (PICK,) + PLACE:
                setattr(ex, name, self._checked(name, getattr(ex, name)))
        return self

    # ---------------------------------------------------------------- hold

    def _hold_indices(self):
        qa, da = [], []
        for c in self.chains:
            qa += list(c.qadr) + list(c.base_joint_qadr) + list(c.posture_qadr) + list(c.gripper_qadr)
            da += list(c.dadr) + list(c.posture_dadr) + list(c.gripper_dadr)
            for q in c.base_joint_qadr:
                da.append(int(self.m.jnt_dofadr[int(np.where(self.m.jnt_qposadr == q)[0][0])]))
        return np.array(qa, dtype=int), np.array(da, dtype=int)

    def _apply_commanded(self) -> None:
        for c, q in zip(self.chains, self.commanded_q):
            self.d.qpos[c.qadr] = q
            self.d.qvel[c.dadr] = 0.0
            if len(c.posture_qadr):  # GR1: waist, head, left arm
                self.d.qpos[c.posture_qadr] = c.posture_q
                self.d.qvel[c.posture_dadr] = 0.0
            if len(c.gripper_qadr):
                self.d.qpos[c.gripper_qadr] = c.gripper_q
                self.d.qvel[c.gripper_dadr] = 0.0
        mujoco.mj_forward(self.m, self.d)

    def _settle(self, steps: int) -> None:
        sim = self.env.sim
        self._apply_commanded()
        qa, da = self._hold_indices()
        held = self.d.qpos[qa].copy()
        sim.forward()
        for _ in range(max(0, steps)):
            try:
                sim.step()
            except Exception:
                break
            self.d.qpos[qa] = held
            self.d.qvel[da] = 0.0
        sim.forward()

    # ---------------------------------------------------------------- state before a call

    def _snapshot(self) -> dict[str, Any]:
        ex, runner, model = self.ex, self.ex.runner, self.env.sim.model
        snap = dict(mj=get_state(self.m, self.d), ex={a: copy.deepcopy(getattr(ex, a, None)) for a in EXECUTOR_STATE},
                    runner={a: copy.deepcopy(getattr(runner, a, None)) for a in RUNNER_STATE},
                    commanded=[q.copy() for q in self.commanded_q])
        if hasattr(ex, "_snapshot_fixture_runtime_state"):
            snap["fixtures"] = ex._snapshot_fixture_runtime_state()
        snap.update(site_rgba=np.array(model.site_rgba, copy=True), site_size=np.array(model.site_size, copy=True),
                    geom_rgba=np.array(model.geom_rgba, copy=True))
        return snap

    def _restore(self, snap: dict[str, Any]) -> None:
        ex, runner, model = self.ex, self.ex.runner, self.env.sim.model
        for a, v in snap["ex"].items():
            setattr(ex, a, copy.deepcopy(v))
        for a, v in snap["runner"].items():
            setattr(runner, a, copy.deepcopy(v))
        self.commanded_q = [q.copy() for q in snap["commanded"]]
        for fixture_id, state in (snap.get("fixtures") or {}).items():
            fixture = runner._fixtures.get(fixture_id)
            if fixture is not None:
                for name, value in state.items():
                    setattr(fixture, name, copy.deepcopy(value))
        model.site_rgba[:] = snap["site_rgba"]
        model.site_size[:] = snap["site_size"]
        model.geom_rgba[:] = snap["geom_rgba"]
        set_state(self.m, self.d, snap["mj"])
        for hook in ("update_sites", "update_state"):
            fn = getattr(self.env, hook, None)
            if callable(fn):
                fn()
        self.env.sim.forward()
        # the integration state again (with the solver's warm start): later physics is then the same to the last bit
        mujoco.mj_setState(self.m, self.d, snap["mj"], mujoco.mjtState.mjSTATE_INTEGRATION)
        invalidate = getattr(ex, "_invalidate_visual_cache", None)
        if callable(invalidate):
            invalidate()

    # ---------------------------------------------------------------- base positions

    def _base_pose(self, i: int) -> dict[str, Any]:
        import robocasa.utils.env_utils as EU
        pos = self.ex.runner._get_robot_position(i)[:2]
        anchor = EU._get_robot_anchor_ori(self.env, robot_idx=i)
        return {"xy": [float(pos[0]), float(pos[1])], "yaw": float(anchor[2] + self.d.qpos[self.chains[i].base_joint_qadr[2]])}

    def _set_base(self, i: int, pose: dict[str, Any]) -> None:
        self.ex.runner._set_robot_pose(i, np.asarray(pose["xy"], dtype=float), pose["yaw"])

    def _offsets(self, i: int, target: np.ndarray) -> list[dict[str, Any]]:
        """The 20 positions around where robot i stands now, nearest first."""
        rule, here = RULES["base_candidates"], self._base_pose(i)
        xy = np.asarray(here["xy"])
        u = np.asarray(target[:2]) - xy
        n = float(np.linalg.norm(u))
        u = u / n if n > 1e-6 else np.array([1.0, 0.0])
        v = np.array([-u[1], u[0]])
        out = []
        for ai, a in enumerate(rule["toward_target_m"]):
            for bi, b in enumerate(rule["lateral_m"]):
                p = xy + a * u + b * v
                out.append((abs(a) + abs(b), ai, bi, {"xy": [round(float(p[0]), 4), round(float(p[1]), 4)], "yaw": round(here["yaw"], 5),
                                                     "toward_m": a, "lateral_m": b}))
        return [c[3] for c in sorted(out, key=lambda t: (t[0], t[1], t[2]))]

    def base_candidates(self, i: int, target: np.ndarray, call: dict[str, Any]) -> list[dict[str, Any]]:
        first = self._offsets(i, target)
        snap = self._snapshot()
        second = self._offsets(i, target) if self._stand_at_object(i, call) else []
        self._restore(snap)
        call["stand"].update(n_group1=len(first), n_group2=len(second))
        return first + second

    def _target_fixture(self, call: dict[str, Any]):
        """The fixture the tool itself resolved: support of the object (pick) or of the landing spot (place)."""
        ex, d = self.ex, call["details"]
        if call["tool"] == PICK:
            return d.get("resolved_source_fixture_id")
        if call["tool"] == "place_on_object" and isinstance(d.get("support_object_id"), str):
            return ex._resolve_object_anchor_fixture(d["support_object_id"], require_placeable=True,
                                                     preferred_fixture_types=["dining_counter", "island", "counter_non_dining"])
        return d.get("resolved_support_fixture_id") or d.get("support_fixture_id") or ex._get_scene_object_location(call["object_id"])

    def _stand_at_object(self, i: int, call: dict[str, Any]) -> bool:
        """Put robot i where RoboTalk's navigation places it for this object. False: no such place, or it stands there already."""
        ex = self.ex
        before, j = self._base_pose(i), 1 - i
        other = self._base_pose(j)
        xy = call["pick_xy"] if call["tool"] == PICK else ex._get_object_pose(call["object_id"])[0][:2].copy()
        fixture = self._target_fixture(call)
        placed = front = None
        if isinstance(fixture, str) and fixture in ex.runner._fixtures:
            front = bool((ex._fixture_requires_front_approach(fixture) or ex._surface_fixture_prefers_front_approach(fixture))
                         and not ex._fixture_is_cabinet(fixture))
            where = ex._canonical_navigation_fixture_id(fixture)
            placed = bool(ex.runner._move_robot_near_fixture(i, where, ref_pos_override=np.asarray(xy, dtype=float), require_front=front))
        if math.dist(self._base_pose(j)["xy"], other["xy"]) > 1e-3:
            raise RuntimeError("the other robot was moved")
        pose = self._base_pose(i)
        dist = lambda p: round(math.dist(p["xy"], [float(v) for v in xy]), 4)  # noqa: E731
        moved = math.dist(before["xy"], pose["xy"]) > 1e-3 or abs(math.remainder(before["yaw"] - pose["yaw"], 2 * math.pi)) > 1e-3
        call["stand"] = dict(fixture=fixture, require_front=front, placed=placed, tool_pose=before, tool_dist_m=dist(before), pose=pose,
                             dist_m=dist(pose))
        return bool(placed and moved)

    # ---------------------------------------------------------------- bodies a contact may involve

    def _object_bodies(self, object_id: str) -> set[int]:
        ids = {int(self.env.obj_body_id[object_id])}
        try:
            for other in self.ex._find_contained_objects(object_id):
                ids.add(int(self.env.obj_body_id[other]))
        except Exception:
            pass
        for b in range(self.m.nbody):
            p = b
            while p != 0 and p not in ids:
                p = int(self.m.body_parentid[p])
            if p in ids:
                ids.add(b)
        return ids

    def _support_bodies(self, support_id) -> set[int]:
        if not support_id or str(support_id).startswith("held_by_robot"):
            return set()
        if support_id in getattr(self.env, "objects", {}):
            return self._object_bodies(support_id)
        names = {b: mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, b) or "" for b in range(self.m.nbody)}
        return {b for b, n in names.items() if n == support_id or n.startswith(f"{support_id}_")}

    # ---------------------------------------------------------------- a checked tool

    def check(self, i: int, **kwargs) -> dict[str, Any]:
        return kinematics.check_reach(self.env, self.chains[i], **kwargs)

    def _checked(self, name: str, tool):
        def checked(*args, robot_idx: int = 0, **kwargs):
            started, i, ex = time.time(), robot_idx, self.ex
            object_id = kwargs.get("object_id", args[0] if args else None)
            snap = self._snapshot()
            known = object_id in getattr(self.env, "objects", {})
            before = ex._get_object_pose(object_id)[0].copy() if known else None
            offset_before = np.asarray(ex._held_object_offsets.get(i, np.zeros(3)), dtype=float).copy()
            contained = []
            try:
                contained = list(ex._find_contained_objects(object_id)) if known else []
            except Exception:
                pass
            result = tool(*args, robot_idx=i, **kwargs)
            if not getattr(result, "success", False) or before is None:
                return result

            if name == PICK:
                offset = np.asarray(ex._held_object_offsets.get(i, np.zeros(3)), dtype=float)
                goal = before
            else:
                offset, goal = offset_before, ex._get_object_pose(object_id)[0].copy()
            target = goal - offset
            others = set().union(*(c.robot_bodies for j, c in enumerate(self.chains) if j != i))
            ignore = self._object_bodies(object_id)
            ignore |= {int(self.env.obj_body_id[o]) for o in contained if o in self.env.obj_body_id}
            supports = snap["ex"]["_support_parents"] if name == PICK else getattr(ex, "_support_parents", {})
            support_id = (supports or {}).get(object_id)
            call = dict(tool=name, object_id=object_id, pick_xy=before[:2].copy(), details=getattr(result, "details", None) or {})
            tool_pose = self._base_pose(i)
            candidates = self.base_candidates(i, target, call)
            rep = self.check(i, target=target, base_candidates=candidates, set_base=lambda c: self._set_base(i, c),
                             ignore_bodies=ignore, other_robot_bodies=others,
                             rng_key=f"{name}|{object_id}|{i}|{np.round(target, 3).tolist()}",
                             gripper_ignore_bodies=self._support_bodies(support_id))
            rep.pop("_q", None)
            passed, n1 = rep["outcome"] == "pass", call["stand"]["n_group1"]
            first = [t for t in rep.get("tried") or [] if t["candidate"] < n1]
            in_first = passed and rep["candidate"] < n1
            record = dict(tool=name, agent=f"agent_{i}", robot_model=self.chains[i].robot_name, object_id=object_id,
                          args={k: v for k, v in kwargs.items() if isinstance(v, (str, int, float, type(None)))},
                          rules_hash=RULES_HASH, object_target=[round(float(x), 4) for x in goal],
                          eef_target=[round(float(x), 4) for x in target], tool_base_pose=tool_pose, support_id=support_id,
                          outcome=rep["outcome"], reason=rep.get("reason"),
                          chosen={k: rep.get(k) for k in ("candidate", "base_pose", "approach", "seed", "q", "eef_pos", "pos_err_m",
                                                          "ang_err_rad")} if passed else None,
                          first_collision=rep.get("first_collision"),
                          stand=dict(call["stand"], group=(1 if in_first else 2) if passed else None,
                                     group1_outcome=first_group_outcome(first, in_first, rep["outcome"])),
                          candidates_tried=len(rep.get("tried") or []), elapsed_s=round(time.time() - started, 3))
            self.records.append(record)
            if passed:
                self._set_base(i, rep["base_pose"])
                self.commanded_q[i] = self.chains[i].rest_q.copy()
                self._apply_commanded()
                if name == PICK:
                    ex._sync_held_object(i)
                return result
            if rep["outcome"] == "unconfirmed_numerical":
                self.numerical_failures.append(record)
            self._restore(snap)
            from robocasa.utils.sim_tool_executor import ToolResult
            return ToolResult(tool_name=name, success=False,
                              details={"error": feedback_message(rep["outcome"], pick=name == PICK), "l1_outcome": rep["outcome"],
                                       "robot_idx": i, "object_id": object_id})

        checked.__wrapped__ = tool
        return checked

    def summary(self) -> dict[str, Any]:
        outcomes = ("pass", "reject_geometric", "reject_no_solution", "unconfirmed_numerical")
        by: dict[str, dict[str, int]] = {}
        for r in self.records:
            row = by.setdefault(r["robot_model"], dict.fromkeys(outcomes, 0))
            row[r["outcome"]] += 1
        return dict(level=self.level, rules=RULES["version"] if self.level == "L1" else None,
                    rules_hash=RULES_HASH if self.level == "L1" else None, checks=len(self.records), by_robot=by,
                    outcomes={o: sum(r["outcome"] == o for r in self.records) for o in outcomes})
