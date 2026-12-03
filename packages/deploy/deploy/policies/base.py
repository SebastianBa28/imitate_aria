"""What policy_node expects from a policy. Plug one in with policy.plugin = "module:Class" in station.yaml."""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class CameraFrame:
    color: np.ndarray | None = None   # (H, W, 3) uint8 RGB
    depth: np.ndarray | None = None   # (H, W) uint16 mm, aligned to color, 0 = no depth
    k: np.ndarray | None = None       # (3, 3) colour intrinsics
    t: float | None = None            # ROS clock time the colour image arrived


@dataclass
class ObjectPoints:
    xyz: np.ndarray                   # (N, 3) m in ARM_FRAME (robot base), NaN = not tracked now
    obj_id: np.ndarray                # (N,) object index (station.yaml vision.prompts order); fixed slots
    t: float | None = None            # capture time of the newest camera frame used (ROS clock)


@dataclass
class Observation:
    t: float                       # seconds, ROS clock
    hand_q: np.ndarray             # (17,) rad, imitate_common.hand.JOINT_NAMES order
    arm_pos: np.ndarray | None     # (3,) m in ARM_FRAME, None if the arm is not used
    arm_quat: np.ndarray | None    # (4,) x, y, z, w
    cameras: dict = field(default_factory=dict)  # name (contract.CAMERAS) -> CameraFrame, only if Policy.needs_images
    objects: ObjectPoints | None = None          # from tracker_node, only if Policy.needs_object_points


@dataclass
class Action:
    hand_q: np.ndarray | None = None   # (17,) rad target; None = hold
    arm_pos: np.ndarray | None = None  # (3,) m target; None = hold
    arm_quat: np.ndarray | None = None
    info: dict = field(default_factory=dict)  # extra numbers to plot in the dashboard (name -> float)
    keypoints: np.ndarray | None = None  # (K, 3) the hand keypoint targets behind this action, robot frame (shown
                                         # in the sim's viewer; policy_node publishes them on POLICY_KEYPOINTS)


class Policy:
    needs_images = False
    needs_object_points = False     # policy_node subscribes to OBJECT_POINTS and faults if they go stale

    def __init__(self, checkpoint, conf):
        """checkpoint: policy.checkpoint from station.yaml (may be None). conf: the whole station config."""
        self.checkpoint = checkpoint
        self.conf = conf

    def reset(self, obs: Observation):
        """Called on start. Clear any history (action chunks, recurrent state)."""

    def act(self, obs: Observation) -> Action:
        raise NotImplementedError
