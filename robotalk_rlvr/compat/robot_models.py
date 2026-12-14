"""UR5eOmron: the UR5e arm with its Robotiq 2F-85 gripper on the Omron mobile base.

The composition follows robosuite_models (ARISE Initiative, MIT License, Copyright (c) 2024), commit 2d63a6b4,
robosuite_models/robots/compositional.py. It only combines models that robosuite ships."""
from __future__ import annotations

from robosuite.models.robots import UR5e
from robosuite.models.robots.robot_model import REGISTERED_ROBOTS
from robosuite.robots import register_robot_class

if "UR5eOmron" not in REGISTERED_ROBOTS:

    @register_robot_class("WheeledRobot")
    class UR5eOmron(UR5e):
        @property
        def default_base(self):
            return "OmronMobileBase"

        @property
        def default_arms(self):
            return {"right": "UR5e"}
