"""Test policies that command the robot the way the trained policy does: they output 8 hand keypoints in the robot
base frame (5 tips, wrist, index/pinky knuckle) and turn them into commands with RobotHand.solve, PointTrackPolicy's
command step (palm pose from wrist + knuckles -> flange pose through the mount; fingertips -> HandIK).

ScriptedKeypoints: waypoints of (flange pose, hand posture) turned into keypoints with the ORCA's own FK and
    interpolated in keypoint space, e.g. a pick-and-place relative to the object positions seen at reset.
KeypointReplay: the keypoints of a recorded demo (dataset observation.state, robot frame), one per policy tick.
"""
import numpy as np

from deploy.policies.base import Action, Policy
from imitate_common import hand
from imitate_common.hand_ik import HandIK
from imitate_common.hand_points import HandScaler, RobotHand


def posture(**deg):
    """Hand joint vector (rad) from the neutral pose with some joints overridden (degrees), e.g. index_mcp=60."""
    q = hand.NEUTRAL_RAD.copy()
    for name, v in deg.items():
        q[hand.JOINT_NAMES.index(name)] = np.deg2rad(v)
    return q


FINGERS4 = ("index", "middle", "ring", "pinky")
OPEN = posture(thumb_cmc=0, thumb_abd=45, thumb_mcp=0, thumb_dip=0,
               **{f"{f}_mcp": 0 for f in FINGERS4}, **{f"{f}_pip": 0 for f in FINGERS4})
GRASP = posture(thumb_cmc=-20, thumb_abd=55, thumb_mcp=45, thumb_dip=40,
                **{f"{f}_mcp": 55 for f in FINGERS4}, **{f"{f}_pip": 55 for f in FINGERS4})
DOWN = np.array([1.0, 0.0, 0.0, 0.0])   # flange quat (x, y, z, w): tool z pointing down (rwr_system's start pose)


class _KeypointPolicy(Policy):
    """Shared command step. Subclasses implement targets(obs) -> (8, 3) keypoints in the base frame."""

    def __init__(self, checkpoint, conf):
        super().__init__(checkpoint, conf)
        pc = conf["policy"]
        hs, rc = pc.get("hand_scale") or {}, pc.get("retarget") or {}
        self.robot = RobotHand(conf["arm"]["T_flange_mount"],
                               scaler=HandScaler(hs.get("s_palm", 1.0), hs.get("s_finger", [1.0] * 5)),
                               ik=HandIK(posture_weight=rc.get("ik_posture_weight", 0.0)),
                               wrist_q=np.deg2rad(rc.get("wrist_deg", 0.0)))
        self.last_target = None

    def reset(self, obs):
        self.q_cmd = np.asarray(obs.hand_q, dtype=np.float64).copy()

    def act(self, obs):
        target = self.targets(obs)
        self.last_target = target
        pos, quat, q, err = self.robot.solve(target, self.q_cmd)
        self.q_cmd = q
        return Action(hand_q=q, arm_pos=pos, arm_quat=quat, info={"ik_err_mm": float(np.nanmax(err) * 1e3)})


class ScriptedKeypoints(_KeypointPolicy):
    """Waypoints [(duration s, grasp point (3,) in the base frame, hand posture (17,))], palm down.

    The grasp point is the mean of the thumb, index and middle fingertips; the flange is placed so they land there.
    Default script (built at reset from the object points): pick obj 0, drop it into obj 1."""
    needs_object_points = True

    def __init__(self, checkpoint, conf, waypoints=None, lift=0.12):
        super().__init__(checkpoint, conf)
        self.waypoints_conf, self.lift = waypoints, lift

    def _flange_for(self, grasp, q):
        """Flange position that puts the grasp point of posture q at `grasp` (palm down)."""
        kp = self.robot.keypoints(np.zeros(3), DOWN, q, human=False)
        return np.asarray(grasp) - kp[:3].mean(0)

    def _keypoints(self, grasp, q):
        return self.robot.keypoints(self._flange_for(grasp, q), DOWN, q, human=False)

    def reset(self, obs):
        super().reset(obs)
        if self.waypoints_conf is not None:
            wps = self.waypoints_conf
        else:
            xyz, ids = obs.objects.xyz, obs.objects.obj_id
            cube, tray = xyz[ids == 0], xyz[ids == 1]
            c = np.array([*cube[:, :2].mean(0), cube[:, 2].min() + 0.5 * np.ptp(cube[:, 2])])
            t = np.array([*tray[:, :2].mean(0), tray[:, 2].max()])
            up = np.array([0, 0, self.lift])
            wps = [(2.0, c + up, OPEN), (1.5, c + [0, 0, 0.01], OPEN), (1.0, c + [0, 0, 0.01], GRASP),
                   (1.5, c + up, GRASP), (2.5, t + up, GRASP), (1.0, t + [0, 0, 0.06], GRASP),
                   (1.0, t + [0, 0, 0.06], OPEN), (1.5, t + up, OPEN)]
        start = self.robot.keypoints(obs.arm_pos, obs.arm_quat, obs.hand_q, human=False)
        self.t0, self.segments, t = obs.t, [], 0.0
        prev = start
        for dur, grasp, q in wps:
            kp = self._keypoints(grasp, q)
            self.segments.append((t, t + dur, prev, kp))
            prev, t = kp, t + dur
        self.duration = t

    def targets(self, obs):
        s = obs.t - self.t0
        for t0, t1, a, b in self.segments:
            if s <= t1:
                u = np.clip((s - t0) / (t1 - t0), 0.0, 1.0)
                u = u * u * (3 - 2 * u)   # ease in/out
                return (1 - u) * a + u * b
        return self.segments[-1][3]


class KeypointReplay(_KeypointPolicy):
    """Plays recorded keypoints (T, 8, 3) (robot frame, one per policy tick), as if the model had predicted them."""

    def __init__(self, checkpoint, conf, keypoints=None):
        super().__init__(checkpoint, conf)
        self.kp = np.asarray(keypoints, dtype=np.float64)
        ok = np.isfinite(self.kp).all((1, 2))
        if not ok.any():
            raise ValueError("no complete keypoint frame in this episode")
        last = self.kp[np.argmax(ok)]
        for i in range(len(self.kp)):   # hold the last complete frame over gaps
            if ok[i]:
                last = self.kp[i]
            else:
                self.kp[i] = last
        self.duration = len(self.kp) * (1.0 / conf["policy"]["hz"])

    def reset(self, obs):
        super().reset(obs)
        self.i = 0

    def targets(self, obs):
        kp = self.kp[min(self.i, len(self.kp) - 1)]
        self.i += 1
        return kp
