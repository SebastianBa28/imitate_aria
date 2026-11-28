"""Kinematics the dashboard needs to draw the robot (FK runs in the browser, web/skeleton.js + web/mesh3d.js).

ROS-free so it is unit-tested (tests/test_station_core.py). Served in /api/config as `kinematics`.
"""
import numpy as np

from imitate_common import contract
from imitate_common.arm_kinematics import Panda
from imitate_common.arm_retarget import flange_to_palm
from imitate_common.orca_kinematics import FINGERS, URDF_PATH, OrcaHand
from imitate_common.urdf import chain_json, load_joints


def _wrist_joint():
    """The ORCA wrist joint (tower -> palm, revolute, hand.JOINT_NAMES "wrist")."""
    return next(j for j in load_joints(URDF_PATH) if j.child == "palm")


def dashboard_kinematics(conf):
    """{"arm": {...}, "hand": {...}} for /api/config.

    arm.chain: the Panda chain (joints carry `child` link names and `q` = index into arm.q, -1 for fixed).
    arm.T_flange_tower: the ORCA tower (forearm + tower, fixed to the flange through the adapter plate) in the
    flange frame; arm.wrist: the ORCA wrist joint (tower -> palm), turning with hand.q[q]. So the drawn palm is
    T_world_flange @ T_flange_tower @ wrist(hand.q) and equals arm_retarget.flange_to_palm(mount, wrist).
    Both None until arm.T_flange_mount is set.
    hand.fingers: the finger chains from the palm (hand.q indices).
    """
    orca = OrcaHand()
    fingers = {}
    for f in FINGERS:
        joints = chain_json(orca.chain[f])
        for j in joints:
            j["q"] = orca.joint_index.get(j["name"], -1) if j["type"] == "revolute" else -1
        fingers[f] = joints
    arm = chain_json(Panda().chain)   # revolute joints are contract.ARM_JOINT_NAMES, in order (checked by Panda)
    k = 0
    for j in arm:
        j["q"] = k if j["type"] == "revolute" else -1
        k += j["type"] == "revolute"
    mount = conf["arm"].get("T_flange_mount")
    T_flange_tower = wrist = None
    if mount is not None:
        wj = _wrist_joint()
        # flange_to_palm(mount, 0) = T_flange_tower @ wrist origin (the joint at 0 is its origin alone)
        T_flange_tower = (flange_to_palm(mount, 0.0) @ np.linalg.inv(wj.origin)).round(9).tolist()
        wrist = chain_json([wj])
        wrist[0]["q"] = orca.joint_index[wj.name]
    return {"arm": {"chain": arm, "joint_names": list(contract.ARM_JOINT_NAMES), "frame": contract.ARM_FRAME,
                    "topic": contract.ARM_JOINT_STATE, "T_flange_tower": T_flange_tower, "wrist": wrist},
            "hand": {"fingers": fingers, "frame": "palm"}}
