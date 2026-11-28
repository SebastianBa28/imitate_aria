"""Teleop: the ORCA hand follows the operator's right hand, seen by the Aria glasses' hand tracking.

Landmarks (obs.aria_hand) -> fingertip targets in the ORCA palm frame (imitate_common.retarget) -> joint
angles by fingertip IK (imitate_common.hand_ik, warm-started from the last solution). The same fingertip
representation is the dataset's observation.state, so what works here is what a trained policy will see.

Runs inside policy_node like any policy (`-p teleop:=true`, components.TELEOP_PLUGIN), so every safety rule
applies: ROM clamping, Preview before Live, stale hand state -> fault, E-stop. Hand only for now.
When tracking is lost or older than aria.hold_s the hand holds its pose (action None): losing the hand from
view is normal, not a fault.

With aria.thumb_ip_direct, the thumb's IP joint copies the operator's IP angle (retarget.thumb_ip, times
aria.thumb_ip_gain) and the IK places the thumb tip with the remaining thumb joints around it.

With aria.arm = position | pose, the arm follows the operator's wrist too (imitate_common.arm_retarget.Clutch):
clutched at Start, which is refused unless the hand is tracked in the glasses' odometry frame (head pose from
VIO). Without a head pose later (VIO lost) the arm holds while the fingers go on.

Dashboard metrics (policy.*): tracked (1/0), ik_err_mm / ik_err_max_mm (fingertip error left after IK),
aria_age_ms, scale_<finger> (operator -> ORCA finger length ratio), thumb_ip_deg (operator's thumb IP);
with aria.wrist = orca the operator's wrist bend drives the ORCA wrist joint (orca_wrist_deg) and the arm takes the
rest of the rotation (arm_retarget.OrcaWrist): easier on the Franka's limited wrist joints.
with the arm: head_tracked (1/0), arm_dist_mm and arm_dx/dy/dz_mm (flange target minus the Start pose, in robot
axes, before policy_node clips it to the workspace).
"""
import numpy as np

from deploy.policies.base import Action, Policy
from imitate_common import contract, hand
from imitate_common.arm_retarget import Clutch, OrcaWrist, flange_to_palm, palm_pose
from imitate_common.hand_ik import HandIK
from imitate_common.orca_kinematics import FINGERS
from imitate_common.retarget import Retargeter


class AriaTeleopPolicy(Policy):
    needs_aria = True

    def __init__(self, checkpoint, conf):
        super().__init__(checkpoint, conf)
        ac = conf["aria"]
        self.hold_s = ac["hold_s"]
        self.retarget = Retargeter(smoothing=ac.get("smoothing", 0.0))
        # abduction stiffer than flexion: see aria.ik_posture_* in station.yaml
        abd = np.array([n.endswith("_abd") and n != "thumb_abd" for n in hand.JOINT_NAMES])
        # (defaults = station.yaml's, for config files written before these keys existed)
        self.ik = HandIK(posture_weight=np.where(abd, ac.get("ik_posture_abd", 1e-4), ac.get("ik_posture_flex", 1e-6)),
                         restart_tol=ac.get("ik_restart_tol", 0.01))
        self.thumb_ip_direct = ac.get("thumb_ip_direct", True)
        self.thumb_ip_gain = ac.get("thumb_ip_gain", 1.0)
        self.i_thumb_dip = hand.JOINT_NAMES.index("thumb_dip")
        self.arm_mode = str(ac.get("arm", "off")).lower()
        self.clutch = None
        if self.arm_mode != "off":
            T_flange_palm = orca_wrist = None
            mount = conf["arm"].get("T_flange_mount")
            if self.arm_mode == "pose" and mount is None:
                raise ValueError("aria.arm: pose needs arm.T_flange_mount (the hand mount, from the adapter CAD)")
            wrist_mode = str(ac.get("wrist", "arm")).lower()
            if wrist_mode not in ("arm", "orca"):
                raise ValueError(f"aria.wrist must be arm or orca, got {wrist_mode!r}")
            if wrist_mode == "orca":   # the operator's wrist bend -> ORCA wrist joint, the rest -> the arm
                if mount is None:
                    raise ValueError("aria.wrist: orca needs arm.T_flange_mount (the hand mount, from the adapter CAD)")
                iw = hand.JOINT_NAMES.index("wrist")
                orca_wrist = OrcaWrist(mount, hand.LOWER_RAD[iw], hand.UPPER_RAD[iw])
            elif self.arm_mode == "pose":
                T_flange_palm = flange_to_palm(mount)
            self.clutch = Clutch(self.arm_mode, scale=ac.get("arm_scale", 0.5),
                                 heading_deg=ac.get("arm_heading_deg", 0.0), T_flange_palm=T_flange_palm,
                                 orca_wrist=orca_wrist)
        self.q = None

    def reset(self, obs):
        self.retarget.reset()
        self.q = obs.hand_q.copy()   # first IK warm start: where the hand is now
        if self.clutch is not None:   # clutch: the operator's palm and the flange, now
            if obs.aria_hand is None or obs.aria_age is None or obs.aria_age > self.hold_s:
                raise ValueError("arm teleop: hold your right hand in view of the glasses when pressing Start")
            if obs.aria_frame != contract.ARIA_ODOM_FRAME:
                raise ValueError("arm teleop: no head pose (VIO) from the glasses, the arm cannot follow")
            if obs.arm_pos is None:
                raise ValueError("arm teleop: no arm pose")
            self.clutch.start(palm_pose(obs.aria_hand, self.retarget.R_palm_wf), obs.arm_pos, obs.arm_quat,
                              wrist0=obs.hand_q[hand.JOINT_NAMES.index("wrist")])   # ORCA wrist as measured now

    def act(self, obs):
        age = obs.aria_age
        info = {"tracked": 0.0, "aria_age_ms": np.nan if age is None else age * 1e3}
        if obs.aria_hand is None or age is None or age > self.hold_s:
            return Action(info=info)   # hold
        try:
            targets = self.retarget(obs.aria_hand)
        except ValueError:
            return Action(info=info)   # degenerate frame: hold
        lock = None
        if self.thumb_ip_direct:
            ip = self.retarget.thumb_ip(self.q)
            lock = {self.i_thumb_dip: self.thumb_ip_gain * ip}
            info["thumb_ip_deg"] = float(np.degrees(ip))
        # arm first: with aria.wrist = orca the clutch also decides the ORCA wrist angle the hand IK then uses
        arm_pos = arm_quat = wrist_q = None
        if self.clutch is not None:
            head = obs.aria_frame == contract.ARIA_ODOM_FRAME
            info["head_tracked"] = float(head)
            if head:   # without a head pose the arm holds (action.arm_pos None) and so does the ORCA wrist
                arm_pos, arm_quat = self.clutch.target(palm_pose(obs.aria_hand, self.retarget.R_palm_wf))
                d = (arm_pos - self.clutch.T_world_flange0[:3, 3]) * 1e3   # raw, before workspace clipping
                info.update(arm_dist_mm=float(np.linalg.norm(d)), arm_dx_mm=float(d[0]), arm_dy_mm=float(d[1]),
                            arm_dz_mm=float(d[2]))
            if self.clutch.wrist is not None:
                wrist_q = self.clutch.wrist
                info["orca_wrist_deg"] = float(np.degrees(wrist_q))
        res = self.ik.solve(targets, q_start=self.q, lock=lock, wrist_q=wrist_q)
        self.q = res.q
        err = res.error * 1e3
        info.update(tracked=1.0, ik_err_mm=float(np.nanmean(err)), ik_err_max_mm=float(np.nanmax(err)))
        info.update({f"scale_{f}": float(v) for f, v in self.retarget.scales().items() if f in FINGERS})
        action = Action(hand_q=res.q.copy(), arm_pos=arm_pos, arm_quat=arm_quat, info=info)
        return action
