"""Scripted motions without a policy or IK: palm poses + hand joint angles, sent as flange pose + 17 joint targets.

The flange pose comes from the palm pose through the hand mount (hand_points.flange_to_palm at the commanded ORCA
wrist angle), so these test the arm controller, the hand servos and the safety filter on exactly the commands the
robot gets, nothing else.

Palm frame (orca_kinematics): +z along the fingers, +x from index to pinky, +y out of the palm.
"""
import numpy as np

from deploy.policies.base import Action, Policy
from imitate_common import hand
from imitate_common.hand_points import flange_to_palm
from imitate_common.transforms import matrix_to_quat, slerp

# palm parallel to the table, facing down, fingers forward (+x): index on the robot's left (+y) for a right hand
R_PALM_HORIZONTAL = np.array([[0.0, 0.0, 1.0],
                              [-1.0, 0.0, 0.0],
                              [0.0, -1.0, 0.0]])   # columns: palm x, y, z in the base frame


def posture(wrist=0.0, **deg):
    """Hand joints (rad): neutral with the ORCA wrist at `wrist` deg and some joints overridden (deg)."""
    q = hand.NEUTRAL_RAD.copy()
    q[hand.JOINT_NAMES.index("wrist")] = np.deg2rad(wrist)
    for name, v in deg.items():
        q[hand.JOINT_NAMES.index(name)] = np.deg2rad(v)
    return q


FINGERS4 = ("index", "middle", "ring", "pinky")
OPEN = posture(thumb_cmc=0, thumb_abd=30, thumb_mcp=0, thumb_dip=0, **{f"{f}_abd": 0 for f in FINGERS4},
               **{f"{f}_mcp": 0 for f in FINGERS4}, **{f"{f}_pip": 0 for f in FINGERS4})
FIST = posture(thumb_cmc=0, thumb_abd=30, thumb_mcp=70, thumb_dip=70, **{f"{f}_abd": 0 for f in FINGERS4},
               **{f"{f}_mcp": 90 for f in FINGERS4},
               **{f"{f}_pip": 90 for f in FINGERS4})


class PalmSequence(Policy):
    """Waypoints [(duration s, palm position (3,), palm rotation (3, 3), hand joints (17,))], interpolated from the
    measured start: positions linearly, rotations by slerp, joints linearly (smoothstep in time)."""

    def __init__(self, checkpoint, conf, waypoints):
        super().__init__(checkpoint, conf)
        self.mount = conf["arm"]["T_flange_mount"]
        self.waypoints = waypoints
        self.duration = sum(w[0] for w in waypoints)

    def flange_pose(self, palm_pos, R_palm, q):
        """Flange (pos, quat (x, y, z, w)) that puts the palm at (palm_pos, R_palm) with the hand at q."""
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R_palm, palm_pos
        T = T @ np.linalg.inv(flange_to_palm(self.mount, q[hand.JOINT_NAMES.index("wrist")]))
        return T[:3, 3].copy(), matrix_to_quat(T[:3, :3])

    def reset(self, obs):
        self.t0 = obs.t
        prev = (np.asarray(obs.arm_pos, float), np.asarray(obs.arm_quat, float), np.asarray(obs.hand_q, float))
        self.segments, t = [], 0.0
        for dur, pos, R, q in self.waypoints:
            nxt = (*self.flange_pose(pos, R, q), np.asarray(q, float))
            self.segments.append((t, t + dur, prev, nxt))
            prev, t = nxt, t + dur

    def act(self, obs):
        s = obs.t - self.t0
        k = next((i for i, seg in enumerate(self.segments) if s <= seg[1]), len(self.segments) - 1)
        t0, t1, a, b = self.segments[k]
        u = np.clip((s - t0) / max(t1 - t0, 1e-9), 0.0, 1.0)
        u = u * u * (3 - 2 * u)   # smoothstep: start and stop at rest
        return Action(hand_q=(1 - u) * a[2] + u * b[2], arm_pos=(1 - u) * a[0] + u * b[0],
                      arm_quat=slerp(a[1], b[1], u), info={"segment": float(k)})


def plan_hover_grip(station, conf, xy=(0.55, 0.0), clearance=0.02, lift=0.15, R_palm=R_PALM_HORIZONTAL,
                    open_q=OPEN, closed_q=FIST):
    """Start above the spot with the hand already in place, go straight down to hover, close the hand, go back up.

    The Cartesian controller (here and on the Franka) does not plan joint motions: it holds the posture it starts
    in. So the start is the IK solution furthest from the joint limits at the top pose, and the straight path down
    is followed with warm-started IK to check that it stays away from the limits.
    Hover height: the lowest robot point over the table (open AND closed hand) `clearance` above it.
    Returns (start arm joints (7,), waypoints, report dict)."""
    from imitate_common.arm_kinematics import Panda

    from .robot import arm_ik_comfortable, joint_margin

    seq = PalmSequence(None, conf, [])
    z_table = station.info["z_table"]
    z0 = 0.30
    lows = {}
    for name, q in (("open", open_q), ("closed", closed_q)):
        lows[name] = station.lowest_point(*seq.flange_pose(np.array([*xy, z0]), R_palm, q), q)
    low_z, low_body = min(lows.values())
    hover = np.array([*xy, z0 + (z_table + clearance - low_z)])
    above = hover + [0, 0, lift]

    q_start, err, margin = arm_ik_comfortable(*seq.flange_pose(above, R_palm, open_q))
    if q_start is None:
        raise ValueError(f"no arm posture reaches the palm pose above {np.round(above, 3).tolist()}")
    panda, q, path_margin = Panda(), q_start, margin
    for z in np.linspace(above[2], hover[2], 30):   # the straight path down, as the controller would follow it
        q, e = panda.ik(*seq.flange_pose(np.array([*xy, z]), R_palm, open_q), q_start=q, iters=200)
        path_margin = min(path_margin, joint_margin(q))
    waypoints = [
        (1.0, above, R_palm, open_q),      # hold
        (3.0, hover, R_palm, open_q),      # straight down to hover height
        (1.0, hover, R_palm, open_q),      # hold
        (1.5, hover, R_palm, closed_q),    # close the fingers
        (1.0, hover, R_palm, closed_q),    # hold
        (3.0, above, R_palm, closed_q),    # straight up, palm still horizontal
        (1.0, above, R_palm, closed_q),    # hold
    ]
    f_hover = seq.flange_pose(hover, R_palm, open_q)
    report = {"z_table": z_table, "palm_hover": hover, "flange_hover": f_hover[0], "flange_quat": f_hover[1],
              "lowest_open": lows["open"], "lowest_closed": lows["closed"], "lowest_body": low_body,
              "q_start": q_start, "start_margin": margin, "path_margin": path_margin}
    return q_start, waypoints, report
