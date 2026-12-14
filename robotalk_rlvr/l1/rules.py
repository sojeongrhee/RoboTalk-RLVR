"""The L1-v5 rule set. Its hash identifies the rules: a changed entry is another benchmark.

Standard library only (read by the simulator and by the evaluation driver)."""
from __future__ import annotations

import hashlib
import json

RULES = {
    "version": "l1-reach-v5",
    "tools": ["pick_up_object", "place_on_surface", "place_in_receptacle", "place_next_to", "place_under",
              "place_on_object"],
    "abstract_tools": ["navigate_to_fixture", "open_hinged_part", "close_hinged_part", "open_sliding_part",
                       "close_sliding_part", "press_button", "press_lever", "set_rotary_control", "give_space",
                       "communicate", "wait_for_signal", "get_image"],
    "arm": "right",
    "chain": "torso joints (the Omron base's torso lift; the robot's own torso_* joints, i.e. GR1 waist "
             "yaw/pitch/roll) + all joints of the right arm, in model order",
    "posture": "every other joint of the robot model (robot{i}_* joints outside the chain: GR1 head and left "
               "arm; none for PandaOmron / UR5eOmron) stays at the model's init_qpos and is held during settling; "
               "those bodies stay in the collision check",
    "approach_axis": "z axis of the grip-site frame (robosuite end-effector convention): out between the fingers "
                     "of a parallel-jaw gripper, the palm normal of GR1's Fourier hand",
    "hand": "the end effector is treated as one grasp point (the gripper's grip site) with an approach axis; "
            "finger joints are not planned (the executor attaches the object kinematically); this applies to "
            "the parallel-jaw grippers and to GR1's Fourier hand alike",
    "target": "grip site at the object centre (pick: current pose; place: the pose the skill places it at, "
              "minus the skill's held-object offset)",
    "approach_candidates": ["top_down", "horizontal_from_base", "oblique_45_from_base"],
    "roll_about_approach": "free",
    "base_candidates": {"source": (
        "two groups, joined in this order. Group 1 = the v4 group: the offsets below around the base pose the RoboTalk skill left the robot in "
        "(candidate 0 = that pose). Group 2 = the same offsets around the object-based pose: the place RoboTalk's own "
        "runner._move_robot_near_fixture gives for fixture = the object's support fixture (pick) or the fixture of the landing spot (place), "
        "resolved by the tool's own functions, ref_pos_override = object xy (pick) or landing xy (place), require_front = "
        "_fixture_requires_front_approach or _surface_fixture_prefers_front_approach (not for cabinets, whose parent counter is used, as in "
        "_move_robot_near_fixture_with_retries). The robot is put back before the check, so group 1 is met in exactly the v4 state. Group 2 is "
        "empty if the function finds no place or gives the skill's own pose. The same rule for every robot body"),
                        "toward_target_m": [0.0, 0.1, 0.2, -0.1], "lateral_m": [0.0, -0.1, 0.1, -0.2, 0.2],
                        "yaw": "unchanged", "order": "by |toward|+|lateral| then listed order",
                        "valid_if": "candidate 0 (the skill's own pose) always; others: no base-body contact deeper "
                                    "than base_penetration_tol with scene or other robot"},
    "ik": {"method": "damped least squares on mujoco site Jacobians", "damping": 0.05, "max_iters": 150,
           "step_clip_rad": 0.2, "seeds": "current, rest, n_random_seeds uniform-in-limits (rng seeded by target); "
                                           "every converged seed is collision-checked", "n_random_seeds": 8,
           "pos_tol_m": 0.01, "ang_tol_rad": 0.0873, "joint_limits": "mujoco jnt_range for limited joints"},
    "collision": {"penetration_tol_m": 0.002, "base_penetration_tol_m": 0.005,
                  "moving": "descendants of the first chain joint's body",
                  "arm": "descendants of the first right-arm joint's body (arm links + hand)",
                  "self": "contacts between the arm set and any other body of the same robot (moving or not) count",
                  "ignored": ["contacts inside the arm set (fingers, adjacent links)",
                              "contacts between two moving bodies outside the arm set (torso / head / other arm, "
                              "rigidly posed relative to each other)", "the grasped / carried object and objects it contains",
                              "gripper bodies vs the object's support/receptacle (pick: support before; place: support "
                              "after) -- arm links are still checked against it", "floor (base check only)"]},
    "carry_pose": {"rule": "IK configuration (no scene collision check) putting the grip site at the reference "
                             "pose in the robot's floor-level planar base frame (x, y, yaw of the body carrying the "
                             "planar base joints, z = 0; = mobilebase{i}_base for the Omron base); used as the "
                             "rest/carry pose between actions and held during settling",
                   "reference_eef_in_base_m": [0.2471, -0.0043, 1.2961],
                   "reference_approach_in_base": [0.2731, 0.0513, -0.9606],
                   "source": "PandaOmron rest pose set by robocasa Kitchen._setup_model (so A keeps its original pose)",
                   "seeds": "rest (model init_qpos) first, then the IK seeds",
                   "torso": "the robot's own rotational torso joints (GR1 waist) are fixed at rest for the carry "
                            "pose; the Omron prismatic torso lift is free (as in v3)"},
    "budget_s": 120.0,
    # What the acting agent is told after a rejection. RoboTalk keeps the first 120 characters of a failure reason in the agent's history.
    "feedback": {
        "max_chars": 120,
        "reject_place": "reach check failed: from this base position the arm cannot reach the placement spot "
                        "without collision; nothing changed",
        "reject_pick": "reach check failed: from this base position the arm cannot reach the object without "
                       "collision; nothing changed",
        "reject_geometric_place": "reach check failed: the placement spot is beyond this arm's reach from here; "
                                  "nothing changed",
        "reject_geometric_pick": "reach check failed: the object is beyond this arm's reach from here; "
                                 "nothing changed",
        "unconfirmed_numerical": "reach check could not be completed (numerical); action not executed",
    },
    "outcomes": {"pass": "execute; arm returns to rest (carry) pose afterwards",
                 "reject_geometric": "target beyond the chain's summed link length from every candidate "
                                     "(a proof of unreachability within the declared base candidates)",
                 "reject_no_solution": "no IK+collision-free solution found within the declared candidates and "
                                       "solver budget (not a proof of impossibility)",
                 "unconfirmed_numerical": "NaN / exception / budget exceeded -> episode infra_error"},
}

RULES_HASH = hashlib.sha256(json.dumps(RULES, sort_keys=True).encode()).hexdigest()[:16]


def feedback_message(outcome: str, *, pick: bool) -> str:
    """The rejection text the acting agent receives (complete within the harness's 120 characters)."""
    fb = RULES["feedback"]
    if outcome == "unconfirmed_numerical":
        return fb["unconfirmed_numerical"]
    if outcome == "reject_geometric":
        return fb["reject_geometric_pick" if pick else "reject_geometric_place"]
    return fb["reject_pick" if pick else "reject_place"]
