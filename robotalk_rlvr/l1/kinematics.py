"""Reach check on the live MuJoCo model of the robot that the simulator built.

Everything is read from that model: the chain (torso joints and right-arm joints), joint limits, the grip site, its approach axis
and the contacts MuJoCo reports. There is no table of reach numbers per robot. The rules are in rules.py.

A passed check means: a joint configuration within the limits puts the grip site at the target, with the approach axis within
ang_tol of the requested direction (free roll), and there the moving bodies touch nothing deeper than penetration_tol except the
declared bodies (for example the grasped object). It says nothing about a collision-free path, grasp stability, payload, fingers or
two-handed use."""
from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass, field
from typing import Any

import mujoco
import numpy as np

from .rules import RULES

APPROACHES = ("top_down", "horizontal_from_base", "oblique_45_from_base")


def _names(m, kind, n):
    return [mujoco.mj_id2name(m, kind, i) or "" for i in range(n)]


@dataclass
class Chain:
    robot_idx: int
    robot_name: str
    arm: str
    joint_names: list[str]
    qadr: np.ndarray
    dadr: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    site_id: int
    site_name: str
    approach_local: np.ndarray
    rest_q: np.ndarray
    moving_bodies: set[int]
    robot_bodies: set[int]
    base_bodies: set[int]
    link_length_sum: float
    first_joint_body: int
    base_joint_qadr: list[int] = field(default_factory=list)
    gripper_bodies: set[int] = field(default_factory=set)
    # descendants of the first ARM joint's body (arm links + hand).  Contacts inside this set are not
    # counted; contacts between it and any other robot body (moving or not) are self-collisions.
    arm_bodies: set[int] = field(default_factory=set)
    # posture: every other joint of the robot model (robot{i}_* joints outside the chain, e.g. GR1's
    # waist, head and left arm), held at the model's init_qpos.  Empty for PandaOmron / UR5eOmron.
    posture_joint_names: list[str] = field(default_factory=list)
    posture_qadr: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    posture_dadr: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    posture_q: np.ndarray = field(default_factory=lambda: np.zeros(0))
    # gripper / hand joints (gripper{i}_* joints): no tool actuates them (grasps attach objects kinematically).
    # Held only when EmbodiedL1(gripper_hold=True): at the model's qpos0 clipped into the joint range, the same
    # rule for every type.  Without it GR1's Fourier finger joints drifted far outside their ranges
    # (e.g. 4.1 rad on a 0-1.22 rad joint) and differently per team, which changed L1 collision outcomes.
    gripper_joint_names: list[str] = field(default_factory=list)
    gripper_qadr: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    gripper_dadr: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    gripper_q: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def static_summary(self) -> dict[str, Any]:
        return {"robot": self.robot_name, "arm": self.arm, "joints": self.joint_names,
                "joint_limits": [[round(float(a), 4) + 0.0, round(float(b), 4) + 0.0] for a, b in zip(self.lo, self.hi)],
                "eef_site": self.site_name, "approach_axis_in_site_frame": [round(float(x), 4) + 0.0 for x in self.approach_local],  # +0.0: no -0.0
                "chain_link_length_sum_m": round(self.link_length_sum, 4),
                "rest_q": [round(float(x), 4) for x in self.rest_q],
                **({"posture": {n: round(float(q), 4) + 0.0 for n, q in zip(self.posture_joint_names, self.posture_q)}}
                   if self.posture_joint_names else {})}


def build_chain(env, robot_idx: int, arm: str = "right") -> Chain:
    """Read the kinematic chain of ``env.robots[robot_idx]`` from the live model."""
    m, d = env.sim.model._model, env.sim.data._data
    robot = env.robots[robot_idx]
    jnames = _names(m, mujoco.mjtObj.mjOBJ_JOINT, m.njnt)
    torso = f"mobilebase{robot_idx}_joint_torso_height"
    arm_joint_ids = list(robot._ref_joints_indexes_dict[arm]) if hasattr(robot, "_ref_joints_indexes_dict") \
        and arm in robot._ref_joints_indexes_dict else list(robot._ref_arm_joint_indexes)
    # torso joints: the Omron base's lift, or the robot model's own torso joints (GR1: waist yaw/pitch/roll)
    own_torso = [n for n in jnames if n.startswith(f"robot{robot_idx}_torso_")]
    names = ([torso] if torso in jnames else []) + own_torso + [jnames[j] for j in arm_joint_ids]
    jids = [jnames.index(n) for n in names]
    for j in jids:
        if m.jnt_type[j] not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
            raise ValueError(f"unsupported joint type in chain: {jnames[j]}")
    qadr = np.array([m.jnt_qposadr[j] for j in jids])
    dadr = np.array([m.jnt_dofadr[j] for j in jids])
    lo = np.array([m.jnt_range[j][0] if m.jnt_limited[j] else -math.pi * 2 for j in jids], dtype=float)
    hi = np.array([m.jnt_range[j][1] if m.jnt_limited[j] else math.pi * 2 for j in jids], dtype=float)
    site_id = int(robot.eef_site_id[arm])
    site_name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SITE, site_id)
    bnames = _names(m, mujoco.mjtObj.mjOBJ_BODY, m.nbody)
    prefixes = (f"robot{robot_idx}_", f"gripper{robot_idx}_", f"mobilebase{robot_idx}_")
    robot_bodies = {b for b, n in enumerate(bnames) if n.startswith(prefixes)}
    first_body = int(m.jnt_bodyid[jids[0]])

    def descendants(root):
        out, changed = {root}, True
        while changed:
            changed = False
            for b in range(m.nbody):
                if b not in out and m.body_parentid[b] in out:
                    out.add(b); changed = True
        return out
    moving = descendants(first_body)
    base_bodies = {b for b in robot_bodies if b not in moving}
    arm_bodies = descendants(int(m.jnt_bodyid[jnames.index(names[len(names) - len(arm_joint_ids)])]))
    # approach axis: z axis of the grip-site frame (robosuite's end-effector convention).  For the
    # parallel-jaw grippers it points out between the fingers (identical to the wrist->grip-site
    # direction); for GR1's Fourier hand it is the palm normal.
    mujoco.mj_forward(m, d)
    approach_local = np.array([0.0, 0.0, 1.0])
    # upper bound on reach: sum of distances between successive arm-joint anchors + anchor->site
    anchors = []
    for j in jids:
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
            anchors.append(d.xanchor[j].copy())
    pts = anchors + [d.site_xpos[site_id].copy()]
    link_sum = float(sum(np.linalg.norm(pts[k + 1] - pts[k]) for k in range(len(pts) - 1)))
    rest = np.array(d.qpos[qadr], dtype=float)
    init_all = np.asarray(getattr(robot, "init_qpos", []), dtype=float).reshape(-1)
    model_joints = list(getattr(robot, "robot_joints", []) or [])
    if model_joints and init_all.shape[0] == len(model_joints):
        init_by_name = dict(zip(model_joints, init_all))          # model init_qpos by joint name
        for k, n in enumerate(names):
            if n in init_by_name:
                rest[k] = init_by_name[n]
    else:
        init_by_name = {}
        init_arm = init_all if init_all.size else rest[-len(arm_joint_ids):]
        if init_arm.shape[0] == len(arm_joint_ids):
            rest[-len(arm_joint_ids):] = init_arm
    posture_names = [n for n in model_joints if n not in names and n in init_by_name]
    posture_ids = [jnames.index(n) for n in posture_names]
    if names[0] == torso:
        rest[0] = float(np.asarray(getattr(robot, "init_torso_qpos", [0.0]) if getattr(robot, "init_torso_qpos", None)
                                   is not None else [0.0]).reshape(-1)[0])
    base_q = [int(m.jnt_qposadr[jnames.index(f"mobilebase{robot_idx}_joint_mobile_{k}")])
              for k in ("forward", "side", "yaw") if f"mobilebase{robot_idx}_joint_mobile_{k}" in jnames]
    gj = [j for j, n in enumerate(jnames) if n.startswith(f"gripper{robot_idx}_") and m.jnt_type[j] in
          (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)]
    gq = []
    for j in gj:
        q0 = float(m.qpos0[m.jnt_qposadr[j]])
        if m.jnt_limited[j]:
            q0 = float(np.clip(q0, m.jnt_range[j][0], m.jnt_range[j][1]))
        gq.append(q0)
    return Chain(robot_idx=robot_idx, robot_name=robot.name, arm=arm, joint_names=names, qadr=qadr, dadr=dadr,
                 lo=lo, hi=hi, site_id=site_id, site_name=site_name, approach_local=approach_local, rest_q=rest,
                 moving_bodies=moving, robot_bodies=robot_bodies, base_bodies=base_bodies,
                 link_length_sum=link_sum, first_joint_body=first_body, base_joint_qadr=base_q,
                 gripper_bodies={b for b, n in enumerate(bnames) if n.startswith(f"gripper{robot_idx}_")},
                 arm_bodies=arm_bodies, posture_joint_names=posture_names,
                 posture_qadr=np.array([m.jnt_qposadr[j] for j in posture_ids], dtype=int),
                 posture_dadr=np.array([m.jnt_dofadr[j] for j in posture_ids], dtype=int),
                 posture_q=np.array([init_by_name[n] for n in posture_names], dtype=float),
                 gripper_joint_names=[jnames[j] for j in gj],
                 gripper_qadr=np.array([m.jnt_qposadr[j] for j in gj], dtype=int),
                 gripper_dadr=np.array([m.jnt_dofadr[j] for j in gj], dtype=int),
                 gripper_q=np.array(gq, dtype=float))


def base_frame(m, d, robot_idx: int) -> tuple[np.ndarray, np.ndarray]:
    """Floor-level planar frame of robot ``robot_idx``: the pose (x, y, yaw) of the body that carries
    the planar base joints (``mobilebase{i}_base`` for the Omron base, ``mobilebase{i}_support`` for
    GR1's floating base), at height 0, yaw only.  For the Omron base this is exactly
    ``mobilebase{i}_base``.  Callers must have run mj_forward / mj_kinematics."""
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"mobilebase{robot_idx}_base")
    if bid >= 0:  # Omron base: its body is already floor-level and yaw-only
        return d.xmat[bid].reshape(3, 3).copy(), d.xpos[bid].copy()
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"mobilebase{robot_idx}_joint_mobile_forward")
    bid = int(m.jnt_bodyid[jid])
    R = d.xmat[bid].reshape(3, 3).copy()
    yaw = math.atan2(R[1, 0], R[0, 0])
    c, s_ = math.cos(yaw), math.sin(yaw)
    Rz = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
    p = d.xpos[bid].copy()
    p[2] = 0.0
    return Rz, p


# ---------------------------------------------------------------------------
# state helpers (operate on the live data; callers snapshot/restore)
# ---------------------------------------------------------------------------

STATE_SPEC = mujoco.mjtState.mjSTATE_INTEGRATION


def get_state(m, d) -> np.ndarray:
    st = np.empty(mujoco.mj_stateSize(m, STATE_SPEC))
    mujoco.mj_getState(m, d, st, STATE_SPEC)
    return st


def set_state(m, d, st: np.ndarray) -> None:
    mujoco.mj_setState(m, d, st, STATE_SPEC)
    mujoco.mj_forward(m, d)


def approach_vector(kind: str, base_xy: np.ndarray, target: np.ndarray) -> np.ndarray:
    if kind == "top_down":
        return np.array([0.0, 0.0, -1.0])
    h = np.array([target[0] - base_xy[0], target[1] - base_xy[1], 0.0])
    n = np.linalg.norm(h)
    h = h / n if n > 1e-6 else np.array([1.0, 0.0, 0.0])
    if kind == "horizontal_from_base":
        return h
    if kind == "oblique_45_from_base":
        v = h + np.array([0.0, 0.0, -1.0])
        return v / np.linalg.norm(v)
    raise ValueError(kind)


def contacts_report(m, d, chain: Chain, *, ignore_bodies: set[int], other_robot_bodies: set[int],
                    tol: float, which: str = "moving", gripper_ignore_bodies: set[int] = frozenset()) -> list[dict[str, Any]]:
    """Penetrating contacts of the chain's moving (or base) bodies.  Returns [] if clear.

    ``gripper_ignore_bodies``: bodies (the object's support / receptacle) whose contacts with
    the *gripper* bodies are not counted -- contact-level grasping is outside L1 -- while the
    arm links must still be clear of them."""
    src = chain.moving_bodies if which == "moving" else chain.base_bodies
    out = []
    for k in range(d.ncon):
        c = d.contact[k]
        if c.dist >= -tol:
            continue
        b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
        for a, b, ga, gb in ((b1, b2, c.geom1, c.geom2), (b2, b1, c.geom2, c.geom1)):
            if a not in src:
                continue
            if which == "moving" and b in chain.moving_bodies and (a in chain.arm_bodies) == (b in chain.arm_bodies):
                break  # inside the arm+hand subtree (fingers etc.), or between two non-arm moving bodies
            if b in ignore_bodies:
                break
            if b in gripper_ignore_bodies and a in chain.gripper_bodies:
                break
            if which == "base" and (b in chain.robot_bodies or b == 0):
                break  # own body / world(floor) for the base check
            kind = "other_robot" if b in other_robot_bodies else ("self" if b in chain.robot_bodies else "scene")
            out.append({"kind": kind, "robot_body": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, a),
                        "other_body": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b),
                        "other_geom": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gb),
                        "depth_m": round(float(-c.dist), 4)})
            break
    return out


def solve_ik(m, d, chain: Chain, target: np.ndarray, approach: np.ndarray, *, seed_q: list[np.ndarray],
             spec: dict[str, Any] = RULES["ik"], deadline: float) -> dict[str, Any]:
    """Damped-least-squares IK for (position, approach axis) with free roll.  Mutates d.qpos of the chain."""
    nv = m.nv
    jacp, jacr = np.zeros((3, nv)), np.zeros((3, nv))
    lam2 = spec["damping"] ** 2
    best = {"converged": False, "pos_err": float("inf"), "ang_err": float("inf"), "q": None, "iters": 0, "seed": None}
    w_rot = 0.3
    for si, q0 in enumerate(seed_q):
        q = np.clip(np.asarray(q0, dtype=float).copy(), chain.lo, chain.hi)
        for it in range(spec["max_iters"]):
            if time.monotonic() > deadline:
                best["timeout"] = True
                return best
            d.qpos[chain.qadr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            p = d.site_xpos[chain.site_id]
            R = d.site_xmat[chain.site_id].reshape(3, 3)
            a = R @ chain.approach_local
            e_pos = target - p
            cosang = float(np.clip(a @ approach, -1.0, 1.0))
            ang = math.acos(cosang)
            pe = float(np.linalg.norm(e_pos))
            if not (np.isfinite(pe) and np.isfinite(ang)):
                raise FloatingPointError("non-finite IK residual")
            if pe + 0.1 * ang < best["pos_err"] + 0.1 * best["ang_err"]:
                best.update(pos_err=pe, ang_err=ang, q=q.copy(), iters=it, seed=si)
            if pe <= spec["pos_tol_m"] and ang <= spec["ang_tol_rad"]:
                best.update(converged=True, pos_err=pe, ang_err=ang, q=q.copy(), iters=it, seed=si)
                return best
            mujoco.mj_jacSite(m, d, jacp, jacr, chain.site_id)
            Jp = jacp[:, chain.dadr]
            P = np.eye(3) - np.outer(a, a)  # free roll about the approach axis
            Jr = P @ jacr[:, chain.dadr]
            e_rot = np.cross(a, approach)
            J = np.vstack([Jp, w_rot * Jr])
            e = np.concatenate([e_pos, w_rot * e_rot])
            dq = J.T @ np.linalg.solve(J @ J.T + lam2 * np.eye(6), e)
            dq = np.clip(dq, -spec["step_clip_rad"], spec["step_clip_rad"])
            q = np.clip(q + dq, chain.lo, chain.hi)
    return best


def check_reach(env, chain: Chain, *, target: np.ndarray, base_candidates: list[dict[str, Any]],
                set_base, ignore_bodies: set[int], other_robot_bodies: set[int], rng_key: str,
                spec: dict[str, Any] = RULES, gripper_ignore_bodies: set[int] = frozenset()) -> dict[str, Any]:
    """Try base candidates x approaches x IK seeds.  Leaves the live state as it found it
    unless a solution is found, in which case the caller commits it.  ``set_base(pose)``
    teleports this robot's base to a candidate (and must be undoable by restoring state)."""
    m, d = env.sim.model._model, env.sim.data._data
    t0 = time.monotonic()
    deadline = t0 + spec["budget_s"]
    st0 = get_state(m, d)
    rng = np.random.default_rng(int(hashlib.sha256(rng_key.encode()).hexdigest()[:8], 16))
    rand_seeds = [rng.uniform(chain.lo, chain.hi) for _ in range(spec["ik"]["n_random_seeds"])]
    tried, geometric_out = [], 0
    result: dict[str, Any] = {"outcome": None, "target": [round(float(x), 4) for x in target]}
    try:
        for ci, cand in enumerate(base_candidates):
            set_state(m, d, st0)
            set_base(cand)
            mujoco.mj_forward(m, d)
            base_xy = d.xpos[chain.first_joint_body][:2].copy()
            rec: dict[str, Any] = {"candidate": ci, "base_pose": cand}
            base_hits = contacts_report(m, d, chain, ignore_bodies=ignore_bodies, other_robot_bodies=other_robot_bodies,
                                        tol=spec["collision"]["base_penetration_tol_m"], which="base")
            if base_hits and ci > 0:  # candidate 0 = the skill's own navigation pose (accepted as is)
                rec.update(status="base_collision", contacts=base_hits[:3]); tried.append(rec); continue
            if base_hits:
                rec["skill_pose_base_contacts"] = base_hits[:3]
            # geometric bound: chain root (torso joint body, any lift) to target vs summed link length
            root = d.xpos[chain.first_joint_body].copy()
            lift = chain.hi[0] - chain.lo[0] if chain.joint_names[0].endswith("torso_height") else 0.0
            dz = target[2] - root[2]
            dz_best = dz - min(max(dz, 0.0), lift) if lift > 0 else dz
            dist_lb = math.hypot(float(np.linalg.norm(target[:2] - root[:2])), dz_best)
            if dist_lb > chain.link_length_sum + 0.30:  # +0.30 m: generous margin for torso->shoulder offset
                rec.update(status="geometric_out_of_reach", lower_bound_m=round(dist_lb, 3)); geometric_out += 1
                tried.append(rec); continue
            cur_q = np.array(d.qpos[chain.qadr], dtype=float)
            for ap in spec["approach_candidates"]:
                avec = approach_vector(ap, base_xy, target)
                arec = {"approach": ap, "converged": False, "seeds": []}
                for si, seed in enumerate([cur_q, chain.rest_q] + rand_seeds):
                    sol = solve_ik(m, d, chain, target, avec, seed_q=[seed], spec=spec["ik"], deadline=deadline)
                    srec = {"seed": si, "converged": sol["converged"], "pos_err_m": round(sol["pos_err"], 4),
                            "ang_err_rad": round(sol["ang_err"], 4), "iters": sol["iters"]}
                    if sol.get("timeout"):
                        arec["seeds"].append(srec); rec.setdefault("approaches", []).append(arec); tried.append(rec)
                        result.update(outcome="unconfirmed_numerical", reason="budget exceeded", tried=tried)
                        set_state(m, d, st0)
                        return result
                    if not sol["converged"]:
                        arec["seeds"].append(srec)
                        continue
                    arec["converged"] = True
                    d.qpos[chain.qadr] = sol["q"]
                    mujoco.mj_forward(m, d)
                    hits = contacts_report(m, d, chain, ignore_bodies=ignore_bodies,
                                           other_robot_bodies=other_robot_bodies,
                                           tol=spec["collision"]["penetration_tol_m"], which="moving",
                                           gripper_ignore_bodies=gripper_ignore_bodies)
                    srec["contacts"] = hits[:3]
                    arec["seeds"].append(srec)
                    if hits and "first_collision" not in result:  # diagnostic only (for renders)
                        result["first_collision"] = {"candidate": ci, "base_pose": cand, "approach": ap, "seed": si,
                                                     "q": [round(float(x), 5) for x in sol["q"]], "contacts": hits[:5]}
                    if not hits:
                        rec.setdefault("approaches", []).append(arec)
                        rec["status"] = "pass"
                        tried.append(rec)
                        result.update(outcome="pass", candidate=ci, base_pose=cand, approach=ap, seed=si,
                                      q=[round(float(x), 5) for x in sol["q"]],
                                      eef_pos=[round(float(x), 4) for x in d.site_xpos[chain.site_id]],
                                      pos_err_m=round(sol["pos_err"], 4), ang_err_rad=round(sol["ang_err"], 4),
                                      tried=tried, elapsed_s=round(time.monotonic() - t0, 3))
                        result["_q"] = sol["q"]
                        return result
                rec.setdefault("approaches", []).append(arec)
            rec.setdefault("status", "no_solution")
            tried.append(rec)
        if tried and geometric_out == len([r for r in tried if r["status"] != "base_collision"]) and geometric_out:
            result.update(outcome="reject_geometric", reason="target beyond summed link length from every valid base candidate")
        elif all(r["status"] == "base_collision" for r in tried):
            result.update(outcome="reject_no_solution", reason="no collision-free base candidate")
        else:
            result.update(outcome="reject_no_solution", reason="no IK + collision-free configuration within the declared "
                                                              "candidates and solver budget")
        result.update(tried=tried, elapsed_s=round(time.monotonic() - t0, 3))
        set_state(m, d, st0)
        return result
    except (FloatingPointError, np.linalg.LinAlgError, mujoco.FatalError) as exc:
        set_state(m, d, st0)
        result.update(outcome="unconfirmed_numerical", reason=f"{type(exc).__name__}: {exc}", tried=tried)
        return result


def solve_carry(env, chain: Chain, spec: dict[str, Any] = RULES) -> dict[str, Any]:
    """Carry/rest configuration by the common rule in ``spec['carry_pose']``.  Restores the live state."""
    m, d = env.sim.model._model, env.sim.data._data
    st0 = get_state(m, d)
    try:
        mujoco.mj_forward(m, d)
        if chain.posture_joint_names:
            d.qpos[chain.posture_qadr] = chain.posture_q
            mujoco.mj_forward(m, d)
        Rb, pb = base_frame(m, d, chain.robot_idx)
        ref = spec["carry_pose"]
        target = pb + Rb @ np.asarray(ref["reference_eef_in_base_m"], dtype=float)
        appr = Rb @ np.asarray(ref["reference_approach_in_base"], dtype=float)
        appr = appr / np.linalg.norm(appr)
        rng = np.random.default_rng(12345)
        seeds = [chain.rest_q] + [rng.uniform(chain.lo, chain.hi) for _ in range(spec["ik"]["n_random_seeds"])]
        # the robot's own rotational torso joints (GR1 waist) stay at rest in the carry pose: limits
        # collapsed to the rest value for this solve only.  The Omron prismatic lift stays free.
        waist = np.array(["_torso_waist_" in n for n in chain.joint_names])
        lo0, hi0 = chain.lo.copy(), chain.hi.copy()
        if waist.any():
            chain.lo = np.where(waist, chain.rest_q, chain.lo)
            chain.hi = np.where(waist, chain.rest_q, chain.hi)
        try:
            sol = solve_ik(m, d, chain, target, appr, seed_q=seeds, spec=spec["ik"], deadline=time.monotonic() + 30.0)
        finally:
            chain.lo, chain.hi = lo0, hi0
        q = sol["q"] if sol["q"] is not None else chain.rest_q
        return {"q": np.asarray(q, dtype=float), "converged": bool(sol["converged"]), "pos_err_m": round(sol["pos_err"], 4),
                "ang_err_rad": round(sol["ang_err"], 4), "seed": sol["seed"]}
    finally:
        set_state(m, d, st0)
