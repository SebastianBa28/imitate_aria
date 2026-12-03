"""The safety rules every policy action goes through (ROS-free: policy_node and the simulator share it).

hand targets clamped to the ROMs and stepped by at most hand.max_step_deg per tick from the last target;
arm targets clipped to arm.workspace and stepped by arm.max_step_m / max_step_deg per tick.
Live only: an arm command is never more than arm.max_lead_m ahead of the measured pose (a stalled or lagging
arm cannot wind up commands, as in rwr_system's arm init).
"""
import numpy as np

from imitate_common import hand
from imitate_common.transforms import quat_normalize, step_pose


class ActionFilter:
    def __init__(self, conf):
        ac = conf["arm"]
        hs = conf["hand"].get("max_step_deg")
        self.hand_step = None if hs is None else np.deg2rad(hs)  # None: no per-tick limit
        self.arm_step_m, self.arm_step_rad = ac["max_step_m"], np.deg2rad(ac["max_step_deg"])
        ws = ac["workspace"]
        self.ws_lo = np.array([ws["x"][0], ws["y"][0], ws["z"][0]])
        self.ws_hi = np.array([ws["x"][1], ws["y"][1], ws["z"][1]])
        self.arm_max_lead = ac.get("max_lead_m", 0.02)
        self.last_hand = self.last_arm = None

    def reset(self, hand_q, arm=None):
        """Start from the measured state: hand_q (17,), arm = (pos, quat) or None (arm not used)."""
        self.last_hand = np.asarray(hand_q, dtype=np.float64).copy()
        self.last_arm = None if arm is None else (np.asarray(arm[0], dtype=np.float64).copy(),
                                                  np.asarray(arm[1], dtype=np.float64).copy())

    def apply(self, hand_t, arm_t, live, arm_measured=None):
        """hand_t (17,) or None (hold), arm_t = (pos, quat) or None (hold); arm_measured = (pos, quat) (live).

        Updates and returns (last_hand, last_arm, hand_clip_deg, arm_clip_mm): the targets to send."""
        hand_clip = arm_clip = 0.0
        if hand_t is not None:
            raw = np.asarray(hand_t, dtype=np.float64)
            self.last_hand = hand.step_limit(self.last_hand, hand.clamp_rad(raw), self.hand_step)
            hand_clip = float(np.rad2deg(np.nanmax(np.abs(raw - self.last_hand))))
        if arm_t is not None and self.last_arm is not None:
            raw_pos = np.asarray(arm_t[0], dtype=np.float64)
            target = np.clip(raw_pos, self.ws_lo, self.ws_hi)
            pos, quat = step_pose(*self.last_arm, target, quat_normalize(arm_t[1]), self.arm_step_m, self.arm_step_rad)
            if live:  # no wind-up: stay within max_lead of where the arm actually is
                lead = pos - arm_measured[0]
                dist = float(np.linalg.norm(lead))
                if dist > self.arm_max_lead:
                    pos = arm_measured[0] + lead * (self.arm_max_lead / dist)
            self.last_arm = (pos, quat)
            arm_clip = float(np.linalg.norm(raw_pos - pos) * 1e3)
        return self.last_hand, self.last_arm, hand_clip, arm_clip
