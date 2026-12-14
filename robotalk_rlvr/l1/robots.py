"""The three robots and their cards (standard library only).

  A  PandaOmron       Franka Panda arm, parallel gripper, Omron wheeled base with torso lift (RoboTalk's own robot)
  B  GR1FloatingBody  Fourier GR1 humanoid; right arm used, waist, head and left arm held
  C  UR5eOmron        UR5e arm, Robotiq 2F-85, the same base and lift as A (compat/robot_models.py)

robot_facts.json holds what was measured on the MuJoCo models: chain, limits, grippers and the heights the reach check accepts at
five distances. A card is the text form of these facts plus the reach rule, for the agent itself and for its partner."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

SIM_ROBOT = {"A": "PandaOmron", "B": "GR1FloatingBody", "C": "UR5eOmron"}
NAME = {"A": "Panda", "B": "GR1", "C": "UR5e"}
DESCRIPTION = {
    "A": "Franka Panda 7-joint arm with the Panda parallel-jaw gripper, mounted on the Omron wheeled "
         "mobile base with a 0.34 m vertical torso lift (robosuite PandaOmron)",
    "B": "Fourier GR1 humanoid (robosuite GR1FloatingBody): full body with fixed, non-actuated legs on a "
         "floating base that moves only in the floor plane; two 7-joint arms with Fourier dexterous "
         "hands",
    "C": "Universal Robots UR5e 6-joint arm with a Robotiq 2F-85 parallel-jaw gripper, mounted on the "
         "Omron wheeled mobile base with a 0.34 m vertical torso lift (robosuite_models UR5eOmron)"}
REACH_RULE = ("pick_up_object and place_* actions execute only if this robot's own arm can reach the object / "
              "placement point (inverse kinematics within joint limits, no arm collision) from an approach pose "
              "near the location; otherwise the action is rejected and nothing changes. Other tools are not "
              "reach-checked.")
HEADER = "Robot capability cards (static facts from the simulator robot models):"
FACTS = json.loads((Path(__file__).parent / "robot_facts.json").read_text())


def chain_fingerprint(static: dict) -> str:
    """Identifies a kinematic chain (Chain.static_summary) whatever the robot's index."""
    keys = ("robot", "arm", "joints", "joint_limits", "eef_site", "approach_axis_in_site_frame")
    text = json.dumps({k: static[k] for k in keys}, sort_keys=True)
    return hashlib.sha256(re.sub(r"\b(robot|mobilebase|gripper)\d+_", r"\1_", text).encode()).hexdigest()[:16]


def _reach(rows) -> str:
    parts = []
    for row in rows:
        ranges, top = [v for v in row["reachable_z_m"].values() if v], row["reachable_z_m"].get("top_down")
        text = f"{min(v[0] for v in ranges):.1f}-{max(v[1] for v in ranges):.1f} m high" if ranges else "not reachable"
        parts.append(f"{row['r_m']:.2f} m ahead: {text}" + (f" (top-down {top[0]:.1f}-{top[1]:.1f} m)" if top else ""))
    return "; ".join(parts)


def card(body: str, who: str) -> str:
    f = FACTS[body]
    chain, joints = f["chain"], f["chain"]["joints"]
    n_arm = sum("torso" not in j for j in joints)
    lines = [f"[{who} capabilities]", f"type: {body}", f"robot_model: {f['robot_model']}", f"robot: {DESCRIPTION[body]}",
             f"arm: one arm used ({chain['arm']}), {n_arm} revolute joints; gripper {f['grippers'].get('right')}"]
    if chain.get("posture"):
        held = sorted({"waist" if "waist" in j else "head" if "head" in j else "left arm" if "_l_" in j else j for j in chain["posture"]})
        lines.append("held fixed: " + ", ".join(held) + " stay in the initial pose; the hand is used as one grasp point "
                     "(no finger-level grasping); the base moves only by navigation (no walking)")
    used = (", torso lift used" if any(j.endswith("torso_height") for j in joints) else
            ", waist used" if any("_torso_waist" in j for j in joints) else "")
    lines.append(f"reach (model-derived, base fixed{used}): {_reach(f['reach_envelope']['rows'])}")
    lines.append(f"reach rule: {REACH_RULE}")
    return "\n".join(lines)


def team_cards(team: dict[str, str]) -> dict[str, str]:
    """{agent: text}: the agent's own card, then its partner's. team = {"agent_0": "A", "agent_1": "B"}."""
    out = {}
    for agent, body in team.items():
        peer = next(a for a in team if a != agent)
        out[agent] = card(body, f"Your robot ({agent})") + "\n" + card(team[peer], f"Partner robot ({peer})")
    return out


def add_card(feature: dict, text: str) -> dict:
    """A copy of the policy input with the cards right after the line that names the acting agent."""
    out = dict(feature, messages=json.loads(json.dumps(feature["messages"])))
    user = next(m for m in out["messages"] if m.get("role") == "user")
    part = next(p for p in reversed(user["content"]) if p.get("type") == "text")
    marker, block = f"Current acting agent: {feature['agent_id']}\n", f"{HEADER}\n{text}\n"
    part["text"] = part["text"].replace(marker, marker + block, 1) if marker in part["text"] else block + "\n" + part["text"]
    return out
