"""Capsule collision model of the Panda + ORCA (numpy only): self-collision and table clearance.

The real arm does not avoid its own links (libfranka only stops on contact, a "reflex"), so the station checks
commands before sending them (deploy/safety.py). Each link is a capsule fitted to the sim's mesh
(packages/sim/fit_capsules.py -> assets/collision_capsules.json), in its URDF link frame.

Each link may have several capsules (long, bent Panda links: one capsule was far too fat); a link pair's distance is
the smallest over their capsules.

Checked: arm link vs arm link (not neighbours), hand / adapter vs the arm below the wrist, and every link from the
upper arm down vs the table top (a plane, over the table only: x > table_x_min). Pairs closer than `margin` already
in the reference rest poses (capsules are fatter than the meshes) are left out, as are pairs inside the hand.
"""
import json
from pathlib import Path

import numpy as np

from . import hand
from .arm_kinematics import READY_Q, Panda
from .hand_points import flange_to_palm
from .orca_kinematics import URDF_PATH as ORCA_URDF
from .orca_kinematics import OrcaHand
from .urdf import axis_angle_matrix, load_joints, rpy_matrix

CAPSULES_PATH = Path(__file__).parent / "assets" / "collision_capsules.json"
ARM_LINKS = tuple(f"right_link{i}" for i in range(8))
TABLE_LINKS_FROM = 3          # right_link3 and below it in the chain (forearm, wrist, hand) can reach the table


def segment_distance(p1, q1, p2, q2):
    """Closest distance between segments p1-q1 and p2-q2 (Ericson, Real-Time Collision Detection 5.1.9)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    if a < 1e-12 and e < 1e-12:
        return float(np.linalg.norm(r))
    if a < 1e-12:
        s, t = 0.0, np.clip(f / e, 0.0, 1.0)
    else:
        c = d1 @ r
        if e < 1e-12:
            t, s = 0.0, np.clip(-c / a, 0.0, 1.0)
        else:
            b = d1 @ d2
            den = a * e - b * b
            s = np.clip((b * f - c * e) / den, 0.0, 1.0) if den > 1e-12 else 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t, s = 0.0, np.clip(-c / a, 0.0, 1.0)
            elif t > 1.0:
                t, s = 1.0, np.clip((b - c) / a, 0.0, 1.0)
    return float(np.linalg.norm((p1 + d1 * s) - (p2 + d2 * t)))


def table_height(calib, board_z_m=0.005):
    """Table top z in the robot base frame from the station calibration (calib.json): the board's plane,
    board_z_m below its surface."""
    T = np.asarray(calib["T_base_world"], dtype=np.float64)
    return float((T @ [0.3, 0.1, -board_z_m, 1.0])[2])


class CollisionModel:
    def __init__(self, T_flange_mount, table_z=None, table_x_min=0.15, margin=0.02, table_margin=0.01,
                 capsules_path=CAPSULES_PATH):
        """margin: required gap (m) between robot parts; table_margin: between the robot and the table top (small:
        grasping an object on the table puts the fingertips ~1 cm above it)."""
        raw = json.loads(Path(capsules_path).read_text())
        self.caps = {k: [(np.array(c["a"]), np.array(c["b"]), float(c["r"])) for c in (v if isinstance(v, list) else [v])]
                     for k, v in raw.items()}
        self.panda, self.orca = Panda(), OrcaHand()
        self.table_z, self.table_x_min, self.margin, self.table_margin = table_z, table_x_min, margin, table_margin
        v = np.asarray(T_flange_mount, dtype=np.float64)
        T_plate = np.eye(4)
        T_plate[:3, :3], T_plate[:3, 3] = rpy_matrix(*np.deg2rad(v[3:])), v[:3]
        self.T_flange_plate = T_plate
        T_root_mount = next(j.origin for j in load_joints(ORCA_URDF) if j.child == "mount")
        self.T_plate_root = np.linalg.inv(T_root_mount)
        self.hand_links = [k for k in self.caps if k not in ARM_LINKS]
        arm = [k for k in ARM_LINKS if k in self.caps]
        pairs = [(arm[i], arm[j]) for i in range(len(arm)) for j in range(i + 2, len(arm))]
        pairs += [(h, a) for h in self.hand_links for a in arm if ARM_LINKS.index(a) <= 5]
        # leave out pairs that are already within the margin at rest (fat capsules around joints)
        rest = []
        q_start = self.panda.ik([0.45, 0.0, 0.40], [1.0, 0.0, 0.0, 0.0], iters=300)[0]
        for qa in (READY_Q, q_start):
            for qh in (hand.NEUTRAL_RAD, np.zeros(hand.NUM_JOINTS)):
                rest.append(self.capsules(qa, qh))
        self.pairs = [p for p in pairs if min(self._dist(c, *p) for c in rest) > margin]
        self.table_links = [k for k in self.caps if k not in ARM_LINKS[:TABLE_LINKS_FROM]]

    # --- kinematics ------------------------------------------------------------------------------
    def link_frames(self, arm_q, hand_q):
        """{link: T_base_link} for every link with a capsule."""
        T, out, k = np.eye(4), {"right_link0": np.eye(4)}, 0
        for j in self.panda.chain:
            T = T @ j.origin
            if j.type == "revolute":
                R = np.eye(4)
                R[:3, :3] = axis_angle_matrix(j.axis, arm_q[k])
                T = T @ R
                k += 1
            out[j.child] = T
        T_plate = out["right_link8"] @ self.T_flange_plate
        out["adapter_plate"] = T_plate
        T_root = T_plate @ self.T_plate_root
        for link in self.hand_links:
            if link != "adapter_plate":
                out[link] = T_root @ self.orca.transform("hand_root", link, hand_q)
        return out

    def capsules(self, arm_q, hand_q):
        """{link: [(a, b, r), ...]} in the base frame."""
        F = self.link_frames(np.asarray(arm_q, dtype=np.float64), np.asarray(hand_q, dtype=np.float64))
        return {k: [(F[k][:3, :3] @ a + F[k][:3, 3], F[k][:3, :3] @ b + F[k][:3, 3], r) for a, b, r in cs]
                for k, cs in self.caps.items() if k in F}

    @staticmethod
    def _dist(caps, l1, l2):
        return min(segment_distance(a1, b1, a2, b2) - r1 - r2 for a1, b1, r1 in caps[l1] for a2, b2, r2 in caps[l2])

    # --- clearance -------------------------------------------------------------------------------
    def clearance(self, arm_q, hand_q):
        """(smallest distance (m) between checked surfaces, what it is between). Negative = overlapping."""
        return self._worst(arm_q, hand_q, slack=False)

    def slack(self, arm_q, hand_q):
        """(smallest distance minus the margin that applies to it (m), what): >= 0 is safe."""
        return self._worst(arm_q, hand_q, slack=True)

    def _worst(self, arm_q, hand_q, slack):
        names, d = self.slacks(arm_q, hand_q, with_margins=slack)
        i = int(np.argmin(d))
        return float(d[i]), names[i]

    def slacks(self, arm_q, hand_q, with_margins=True):
        """(names, gaps (m)) for every checked pair, always in the same order: arm/hand pairs, then each link vs the
        table (inf where the link is not over the table). with_margins: minus the margin that applies."""
        caps = self.capsules(arm_q, hand_q)
        m_self = self.margin if with_margins else 0.0
        m_table = self.table_margin if with_margins else 0.0
        names = [f"{l1} / {l2}" for l1, l2 in self.pairs]
        d = [self._dist(caps, l1, l2) - m_self for l1, l2 in self.pairs]
        if self.table_z is not None:
            for link in self.table_links:
                # a capsule's lowest point is at one of its ends
                low = [p[2] - r for a, b, r in caps[link] for p in (a, b) if p[0] > self.table_x_min]
                names.append(f"{link} / table")
                d.append(min(low) - self.table_z - m_table if low else np.inf)
        return names, np.array(d)

    def predict_arm_q(self, arm_q, flange_pos, flange_quat, damping=1e-4, iters=1):
        """Arm joints near arm_q (the measured ones) that put the flange at the commanded pose: `iters` damped
        least-squares steps (one is enough for the small per-tick moves the safety filter allows), clamped to the
        joint limits (so a pose that needs more shows up as a residual)."""
        from .transforms import quat_to_matrix

        q = np.asarray(arm_q, dtype=np.float64)
        R_goal = quat_to_matrix(flange_quat)
        for _ in range(iters):
            J, T = self.panda.jacobian(q)
            Re = R_goal @ T[:3, :3].T
            dw = 0.5 * np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
            e = np.concatenate([np.asarray(flange_pos) - T[:3, 3], dw])
            dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), e)
            q = np.clip(q + dq, self.panda.lower, self.panda.upper)
        return q
