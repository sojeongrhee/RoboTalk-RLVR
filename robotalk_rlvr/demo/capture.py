"""Replay one recorded evaluation episode without a model and take a picture after every call that acts on the simulator.

The replay must give the verdicts of the record: start state, every call's outcome, reach checks, end and goal. Otherwise nothing is
written. One free camera outside the robots is chosen for the whole episode: both robots and the moved objects inside the picture and
not hidden (ray test), as near as possible."""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

W, H, MARGIN = 1920, 800, 40
NAMES = {"PandaOmron": "Panda", "GR1FloatingBody": "GR1", "UR5eOmron": "UR5e"}


def camera_axes(cam):
    import numpy as np
    a, e = math.radians(cam["azimuth"]), math.radians(cam["elevation"])
    forward = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    right = np.array([math.sin(a), -math.cos(a), 0.0])
    return forward, right, np.cross(right, forward)


def project(points, cam, fovy):
    """Pixel x, y and depth of world points."""
    import numpy as np
    f, r, u = camera_axes(cam)
    v = np.asarray(points) - (np.asarray(cam["lookat"]) - cam["distance"] * f)
    k, z = H / 2 / math.tan(math.radians(fovy) / 2), v @ f
    return np.stack([W / 2 + k * (v @ r) / z, H / 2 - k * (v @ u) / z, z], axis=-1)


def fit(points, azimuth, elevation, fovy):
    """The nearest camera of this direction that has all points in the picture."""
    import numpy as np
    cam = dict(azimuth=azimuth, elevation=elevation, distance=1.2, lookat=((points.min(0) + points.max(0)) / 2).tolist())
    _, r, u = camera_axes(cam)
    k = H / 2 / math.tan(math.radians(fovy) / 2)
    for _ in range(60):
        p = project(points, cam, fovy)
        if (p[:, 2] > 0.2).all():
            dx, dy = (p[:, 0].min() + p[:, 0].max()) / 2 - W / 2, (p[:, 1].min() + p[:, 1].max()) / 2 - H / 2
            cam["lookat"] = (np.array(cam["lookat"]) + (r * dx - u * dy) * cam["distance"] / k).tolist()
            p = project(points, cam, fovy)
            if p[:, 0].min() > MARGIN and p[:, 0].max() < W - MARGIN and p[:, 1].min() > MARGIN and p[:, 1].max() < H - MARGIN:
                break
        cam["distance"] *= 1.05
    return cam


def choose_camera(model, states, geomgroup, fovy, azimuths=range(0, 360, 15), elevations=(-20, -28, -36, -45, -55, -65)):
    import mujoco
    import numpy as np
    points, best = np.concatenate([s["fit"] for s in states]), None
    for az in azimuths:
        for el in elevations:
            cam = fit(points, az, el, fovy)
            eye, seen = np.array(cam["lookat"]) - cam["distance"] * camera_axes(cam)[0], {}
            for s in states:
                for name, q, body in s["look"]:
                    d, geom = float(np.linalg.norm(q - eye)), np.array([-1], dtype=np.int32)
                    hit = mujoco.mj_ray(model, s["data"], eye, (q - eye) / d, geomgroup, 1, -1, geom)
                    own = geom[0] >= 0 and body > 0 and model.body_rootid[model.geom_bodyid[geom[0]]] == model.body_rootid[body]
                    seen.setdefault(name, []).append(bool(hit < 0 or hit > d - 0.05 or own))
            share = [sum(v) / len(v) for v in seen.values()]
            score = 2 * round(min(share), 2) + 2 * round(sum(share) / len(share), 2) - 0.12 * cam["distance"] - 0.004 * abs(el + 38)
            if best is None or score > best[0]:
                best = (score, cam, round(min(share), 2))
    return dict(best[1], least_visible=best[2])


def capture(path: Path, folder: Path, dataset_root: str, azimuth=None, elevation=None) -> dict:
    """Writes folder/s000.png, s001.png, ... and returns the clip for film.py."""
    import numpy as np
    from PIL import Image

    from ..reward import fsm
    from ..rollout import replay
    raw = path.read_bytes()
    record = json.loads(raw)
    level, steps = record["reach"]["level"], record["result"]["steps"]
    sim = replay.simulator(record, folder / "work", dataset_root, level=level, team=record["team"], pictures=False)
    ex, states = sim.session.executor, []
    env = ex.env
    model = env.sim.model._model
    named = {v for s in steps for v in (s["proposal"].get("args") or {}).values() if isinstance(v, str)}

    def keep():
        data = env.sim.data._data
        objects = {o: np.array(ex._get_object_pose(o)[0], dtype=float) for o in sorted(named & set(env.objects))}
        look = [(o, p + [0, 0, 0.02], env.obj_body_id[o]) for o, p in objects.items()]
        points, tops = list(objects.values()), []
        for i, chain in enumerate(sim.skills.chains):
            hand, shoulder = data.site_xpos[chain.site_id].copy(), data.xpos[chain.first_joint_body].copy()
            bodies = np.array([data.xpos[b] for b in chain.robot_bodies if np.linalg.norm(data.xpos[b] - shoulder) < 2 and data.xpos[b][2] > -0.05])
            tops.append(bodies[bodies[:, 2].argmax()].copy())
            root = next(iter(chain.robot_bodies))
            look += [(f"robot{i}", shoulder + [0, 0, 0.25], root), (f"robot{i}", hand, root)]
            points += [bodies.max(0) + [0, 0, 0.22], bodies.min(0) - [0.1, 0.1, 0], hand]
        states.append(dict(data=copy.copy(data), objects=objects, tops=tops, look=look, fit=np.array(points)))

    start, execute = sim.session.start_trajectory, ex.execute

    def first(trajectory):
        out = start(trajectory)
        keep()
        return out

    def act(*args, **kwargs):
        out = execute(*args, **kwargs)
        keep()
        return out

    sim.session.start_trajectory, ex.execute = first, act
    try:
        result = replay.run(sim, steps)
        wrong = replay.differences(result, record["result"])
        if sim.signature["combined"] != record["init_signature"]["combined"]:
            wrong.append("start state")
        checks = path.parent / "reach_checks.jsonl"
        if checks.is_file():
            old = [json.loads(line) for line in checks.read_text().splitlines()]
            if [(r["object_id"], r["outcome"], r["eef_target"]) for r in old] != [(r["object_id"], r["outcome"], r["eef_target"]) for r in sim.skills.records]:
                wrong.append("reach checks")
        if wrong:
            raise SystemExit(f"the replay differs from the record, no video is made: {wrong}")
        context = ex.runner._ensure_offscreen_render_context()
        context.gl_ctx.make_current()
        fovy = float(model.vis.global_.fovy)
        chosen = {} if azimuth is None else dict(azimuths=[azimuth], elevations=[elevation])
        cam = choose_camera(model, states, np.array(context.vopt.geomgroup, dtype=np.uint8), fovy, **chosen)
        import mujoco
        live, c = context.data._data, context.cam
        c.type, c.distance, c.azimuth, c.elevation = mujoco.mjtCamera.mjCAMERA_FREE, cam["distance"], cam["azimuth"], cam["elevation"]
        c.lookat[:] = cam["lookat"]
        try:
            for n, s in enumerate(states):
                context.data._data = s["data"]
                context.render(2 * W, 2 * H, camera_id=-1)
                picture = Image.fromarray(context.read_pixels(2 * W, 2 * H)[::-1]).convert("RGB")
                picture.resize((W, H), Image.Resampling.LANCZOS).save(folder / f"s{n:03d}.png")
        finally:
            context.data._data = live
        symbolic = fsm.Replay(dict(record, result=result))
        state, phase, goals = copy.deepcopy(symbolic.mirror.runtime_state), 0, [symbolic.goal_bits(symbolic.mirror.runtime_state)]
        cycles, done, calls = [], 0, 0
        for group in fsm.cycles(result["steps"]):
            state, phase, _, _ = symbolic.step(state, phase, group)
            goals.append(symbolic.goal_bits(state))
            before = done
            rows = []
            for s in group:
                done += "sim_success" in s  # this call reached the simulator
                rows.append(dict(agent=s["agent"], tool=s["proposal"].get("tool"), args=s["proposal"].get("args") or {}, accepted=not fsm.is_rejected(s),
                                 why=s.get("sim_error") or s.get("reason") or ""))
            calls += len(group)
            cycles.append(dict(calls=rows, before=before, after=done))
        if done + 1 != len(states):
            raise RuntimeError(f"{len(states)} pictures for {done} executed calls")
        px = lambda p: [round(float(x), 1) for x in project([p], cam, fovy)[0][:2]]  # noqa: E731
        strict = lambda r: bool(r["fsm_goal_satisfied"] and r["rejected_total"] == 0)  # noqa: E731
        outcome = lambda r: dict(goal=bool(r["fsm_goal_satisfied"]), strict=strict(r), rejections=r["rejected_total"], termination=r["termination"],  # noqa: E731
                                 calls=len(r["steps"]))
        return dict(
            manifest=dict(task=record["spec"]["task_name"], scene=record["scene"], level=level, rules_hash=record["reach"]["rules_hash"],
                          team=[NAMES[r] for r in record["robots"]], coordinator=record["coordinator_id"],
                          record_sha256=hashlib.sha256(raw).hexdigest(), start_state=sim.signature["combined"], recorded=outcome(record["result"]),
                          replayed=outcome(result), reach_checks=sim.skills.summary()["outcomes"] if level == "L1" else None, verdicts_equal=True,
                          camera=dict({k: cam[k] for k in ("azimuth", "elevation", "distance", "lookat", "least_visible")}, fovy=fovy)),
            goal_conditions=[dict(c) for c in symbolic.mirror.validator._task_spec.goal_conditions], goals=goals, cycles=cycles,
            states=[dict(objects={o: px(p) for o, p in s["objects"].items()}, robots=[px(p) for p in s["tops"]]) for s in states])
    finally:
        sim.close()
