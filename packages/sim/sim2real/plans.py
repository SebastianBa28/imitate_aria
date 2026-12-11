"""Build the sim-to-real test plans, run each one in the sim, and write it for the robot only if the sim run is safe.

    cd packages/deploy
    S2R="IMITATE_DEPLOY_CONFIG=config/s2r/station.yaml IMITATE_DEPLOY_OVERRIDES=config/sim_s2r.yaml"
    env $S2R uv run --no-project --with mujoco --with numpy --with pyyaml --with scipy \\
        python ../sim/sim2real/plans.py hand grid kin touch          # -> ../sim/sim2real/plans/<test>.npz + .json

Tests (README.md has the procedure, metrics and thresholds of each):
  hand   arm holds at home; every hand joint to both ends of its range (snapshots there), steps, sine sweeps, the
         whole hand closing and opening at three speeds, rest postures for the current baseline
  grid   the palm over a grid of positions x orientations (sim-checked reachable ones only), 2.5 s hold at each
  kin    12 static poses (4 arm poses x 3 hand postures) in view of both cameras, a snapshot at each
  touch  the index fingertip lowered slowly onto the table at 6 spots, to 4 mm below the calibrated table plane

Safety checks on the sim run (a plan that fails one is not written): arm joints >= MIN_MARGIN_DEG from their limits,
no self-collision, no contact with the table or objects except the touch test's index fingertip, the hand's lowest
point >= MIN_CLEAR_M above the table outside touch descents, flange inside arm.workspace.
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGES = HERE.parents[1]
sys.path[:0] = [str(PACKAGES / "common"), str(PACKAGES / "deploy"), str(PACKAGES / "sim"), str(HERE / "station")]

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from deploy import config as cfg  # noqa: E402
from imitate_common import hand  # noqa: E402
from imitate_common.arm_kinematics import Panda  # noqa: E402
from s2r_common import mat_to_quat, quat_to_mat, sha256, slerp  # noqa: E402

OUT = HERE / "plans"
HZ = 10.0
V_ARM, W_ARM = 0.05, np.radians(20.0)     # m/s, rad/s: every planned arm move
V_HAND = np.radians(60.0)                 # rad/s: planned hand moves (ROM sweeps slower, see build_hand)
MIN_MARGIN_DEG = 8.0
MIN_CLEAR_M = 0.03
J = {n: i for i, n in enumerate(hand.JOINT_NAMES)}
FINGERS4 = ("index", "middle", "ring", "pinky")


def posture(**deg):
    """hand.NEUTRAL with these joints (deg) changed."""
    q = hand.NEUTRAL_RAD.copy()
    for k, v in deg.items():
        q[J[k]] = np.radians(v)
    return q


# hand postures used by the plans (deg; the wrist stays at the station's fixed -37)
OPEN = posture(thumb_cmc=0, thumb_abd=30, thumb_mcp=0, thumb_dip=0,
               **{f"{f}_{j}": 0 for f in FINGERS4 for j in ("abd", "mcp", "pip")})
SPREAD = posture(thumb_cmc=-20, thumb_abd=10, thumb_mcp=0, thumb_dip=0, index_abd=-20, middle_abd=-5, ring_abd=12,
                 pinky_abd=25, **{f"{f}_{j}": 0 for f in FINGERS4 for j in ("mcp", "pip")})
FIST = posture(thumb_cmc=0, thumb_abd=30, thumb_mcp=70, thumb_dip=70,
               **{f"{f}_abd": 0 for f in FINGERS4}, **{f"{f}_{j}": 90 for f in FINGERS4 for j in ("mcp", "pip")})
PINCH = posture(thumb_cmc=60, thumb_abd=70, thumb_mcp=30, thumb_dip=30,
                **{f"{f}_mcp": 50 for f in FINGERS4}, **{f"{f}_pip": 60 for f in FINGERS4})
POINT = posture(thumb_cmc=0, thumb_abd=30, thumb_mcp=70, thumb_dip=70, index_abd=0, index_mcp=15, index_pip=15,
                **{f"{f}_abd": 0 for f in FINGERS4[1:]}, **{f"{f}_{j}": 90 for f in FINGERS4[1:] for j in ("mcp", "pip")})


def minjerk(s):
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


class Plan:
    """Rows at HZ: arm target, hand target, seg, trial, capture."""

    def __init__(self, test, home, conf):
        self.test, self.home, self.conf = test, np.asarray(home, float), conf
        self.pos, self.quat, self.q = self.home[:3].copy(), self.home[3:].copy(), hand.NEUTRAL_RAD.copy()
        self.rows, self.seg_names, self.seg, self.trial, self.n_capture = [], [], 0, -1, 0
        self.touch = []                   # (first row, last row) of the touch descents (table contact allowed)
        self.set_seg("start")

    def set_seg(self, name):
        if name not in self.seg_names:
            self.seg_names.append(name)
        self.seg = self.seg_names.index(name)

    def _row(self, pos, quat, q, capture=0):
        self.rows.append((pos.copy(), quat.copy(), q.copy(), self.seg, self.trial, capture))

    def hold(self, seconds, capture_at=None):
        """capture_at: seconds into the hold at which capture.py takes a snapshot (the arm has settled)."""
        n = max(1, int(round(seconds * HZ)))
        k = None if capture_at is None else min(n - 1, int(round(capture_at * HZ)))
        if k is not None:
            self.n_capture += 1
        for i in range(n):
            self._row(self.pos, self.quat, self.q, self.n_capture if i == k else 0)

    def move(self, pos=None, quat=None, q=None, seconds=None, v=V_ARM, w=W_ARM, vq=V_HAND):
        """Min-jerk from the current targets to these (None = keep), at most v / w / vq, or over `seconds`."""
        p1 = self.pos if pos is None else np.asarray(pos, float)
        r1 = self.quat if quat is None else np.asarray(quat, float)
        q1 = self.q if q is None else np.asarray(q, float)
        ang = 2 * np.arccos(np.clip(abs(np.dot(self.quat, r1)), -1, 1))
        T = seconds or max(0.3, np.linalg.norm(p1 - self.pos) / v * 1.875, ang / w * 1.875,
                           float(np.max(np.abs(q1 - self.q))) / vq * 1.875)        # 1.875 = min-jerk peak speed
        n = max(1, int(round(T * HZ)))
        p0, r0, q0 = self.pos, self.quat, self.q
        for i in range(1, n + 1):
            s = minjerk(i / n)
            self._row(p0 + s * (p1 - p0), slerp(r0, r1, s), q0 + s * (q1 - q0))
        self.pos, self.quat, self.q = p1.copy(), r1 / np.linalg.norm(r1), q1.copy()

    def home_return(self):
        self.move(self.home[:3], self.home[3:], hand.NEUTRAL_RAD)

    def arrays(self):
        pos, quat, q, seg, trial, cap = zip(*self.rows)
        return dict(arm_pos=np.array(pos), arm_quat=np.array(quat), hand_q=np.array(q), seg=np.array(seg),
                    trial=np.array(trial), capture=np.array(cap), cube_rel=np.zeros(len(seg), bool))


# --- kinematics on the sim's model ------------------------------------------------------------------------------
class Kin:
    def __init__(self, st):
        self.st, self.m = st, st.m
        self.d = mujoco.MjData(st.m)
        self.arm_qadr = [st.m.joint(f"right_joint{i}").qposadr[0] for i in range(1, 8)]
        self.panda = Panda()

    def site_in_flange(self, site, q_hand):
        """4x4 of a site in the flange frame with the hand at q_hand."""
        d = self.d
        d.qpos[:] = self.st.d.qpos
        d.qpos[self.st.hand_qadr] = q_hand
        mujoco.mj_kinematics(self.m, d)
        def T(i):
            M = np.eye(4)
            M[:3, :3], M[:3, 3] = d.site_xmat[i].reshape(3, 3), d.site_xpos[i]
            return M
        return np.linalg.inv(T(self.m.site("flange").id)) @ T(self.m.site(site).id)

    def flange_for(self, T_base_site, T_flange_site):
        T = T_base_site @ np.linalg.inv(T_flange_site)
        return T[:3, 3], mat_to_quat(T[:3, :3])

    def ik(self, pos, quat, q_start):
        q, err = self.panda.ik(pos, quat, q_start=q_start, iters=300)
        margin = np.degrees(np.min(np.minimum(q - self.panda.lower, self.panda.upper - q)))
        return q, err, margin

    def lowest(self, q_arm, q_hand):
        """Lowest robot vertex over the table minus the table plane there (m), and its body."""
        st, d = self.st, self.d
        d.qpos[:] = st.d.qpos
        d.qpos[self.arm_qadr] = q_arm
        d.qpos[st.hand_qadr] = q_hand
        mujoco.mj_kinematics(self.m, d)
        return table_clearance(st, d)


def table_clearance(st, d):
    m = st.m
    g = m.geom("table").id
    R, c = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
    n, top = R[:, 2], d.geom_xpos[g] + 0.02 * R[:, 2]
    half = m.geom_size[g][:2]
    best = (np.inf, None)
    if not hasattr(st, "_s2r_mesh_geoms"):
        from sim import model as sim_model
        st._s2r_mesh_geoms = [k for k in range(m.ngeom) if m.geom_dataid[k] >= 0
                              and m.geom_group[k] == sim_model.VISUAL_GROUP and m.geom_bodyid[k] != 0]
    for k in st._s2r_mesh_geoms:
        mid = m.geom_dataid[k]
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        w = v @ d.geom_xmat[k].reshape(3, 3).T + d.geom_xpos[k]
        loc = (w - c) @ R
        w = w[np.all(np.abs(loc[:, :2]) <= half, axis=1)]
        if len(w):
            h = float(((w - top) @ n).min())
            if h < best[0]:
                best = (h, m.body(m.geom_bodyid[k]).name)
    return best


def table_z(st, x, y):
    """The table plane's height at (x, y)."""
    g = st.m.geom("table").id
    R = st.d.geom_xmat[g].reshape(3, 3)
    n, top = R[:, 2], st.d.geom_xpos[g] + 0.02 * R[:, 2]
    return float(top[2] - (n[0] * (x - top[0]) + n[1] * (y - top[1])) / n[2])


def rot_about(axis, deg):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    th = np.radians(deg)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


# --- the tests -------------------------------------------------------------------------------------------------
def build_hand(plan, kin):
    """Arm at home throughout. ROM sweeps at 30 deg/s, snapshots at both ends of each joint."""
    lo, hi = hand.LOWER_RAD, hand.UPPER_RAD
    plan.set_seg("rest")
    for name, qh in (("neutral", hand.NEUTRAL_RAD), ("open", OPEN), ("fist", FIST), ("neutral", hand.NEUTRAL_RAD)):
        plan.move(q=qh)
        plan.hold(2.5, capture_at=2.0)
    order = [n for n in hand.JOINT_NAMES if n != "wrist"] + ["wrist"]
    for n in order:
        plan.set_seg(f"rom_{n}")
        j = J[n]
        margin = np.radians(1.0)                    # the clamp would cut the last degree anyway
        for end in (hi[j] - margin, lo[j] + margin):
            q = plan.q.copy()
            q[j] = end
            plan.move(q=q, vq=np.radians(30.0))
            plan.hold(1.5, capture_at=1.0)
        plan.move(q=hand.NEUTRAL_RAD, vq=np.radians(30.0))
        plan.hold(0.5)
    plan.set_seg("steps")
    for n in order[:-1]:                            # the wrist carries the hand: no steps
        j = J[n]
        room_up, room_dn = hi[j] - hand.NEUTRAL_RAD[j], hand.NEUTRAL_RAD[j] - lo[j]
        a = np.radians(15.0) * (1 if room_up >= room_dn else -1)
        for target in (a, 0.0, a / 2, 0.0):
            q = hand.NEUTRAL_RAD.copy()
            q[j] += target
            plan.move(q=q, seconds=0.1)             # a step: one tick
            plan.hold(1.0)
    plan.set_seg("sweeps")
    for n, amp in (("index_mcp", 20), ("index_pip", 20), ("thumb_mcp", 15), ("index_abd", 8), ("middle_mcp", 20)):
        j, T = J[n], 8.0
        for k in range(int(T * HZ)):
            t = k / HZ
            phase = 2 * np.pi * (0.2 * t + (3.0 - 0.2) * t * t / (2 * T))
            q = hand.NEUTRAL_RAD.copy()
            q[j] += np.radians(amp) * np.sin(phase) * min(1.0, t / 0.5, (T - t) / 0.5)
            plan._row(plan.pos, plan.quat, q)
        plan.q = hand.NEUTRAL_RAD.copy()
        plan.hold(1.0)
    plan.set_seg("close_open")
    for secs in (1.0, 0.5, 0.2):
        plan.move(q=OPEN, seconds=0.8)
        plan.hold(0.8)
        plan.move(q=FIST, seconds=secs)
        plan.hold(1.5)
        plan.move(q=OPEN, seconds=secs)
        plan.hold(1.5)
    plan.set_seg("end")
    plan.move(q=hand.NEUTRAL_RAD)
    plan.hold(2.0)


def build_grid(plan, kin, report):
    """Palm centre (the palm site) over a grid of positions x orientations; only poses the sim's IK reaches with
    margin, clear of the table, go in the plan. The others are listed in the report."""
    T_fp = kin.site_in_flange("palm", hand.NEUTRAL_RAD)
    R_home = quat_to_mat(plan.home[3:])
    R_palm_home = R_home @ T_fp[:3, :3]
    xs, ys, zs = (0.28, 0.38, 0.48, 0.58), (-0.25, -0.10, 0.05, 0.20), (0.10, 0.20)
    orients = {"home": np.eye(3), "yaw+30": rot_about([0, 0, 1], 30), "yaw-30": rot_about([0, 0, 1], -30),
               "fingers_down25": rot_about(R_palm_home[:, 0], -25), "fingers_up15": rot_about(R_palm_home[:, 0], 15)}
    # sign check of the pitch axis: fingers_down must lower the fingertip direction (palm z)
    if (orients["fingers_down25"] @ R_palm_home[:, 2])[2] > R_palm_home[2, 2]:
        orients["fingers_down25"], orients["fingers_up15"] = (rot_about(R_palm_home[:, 0], 25),
                                                              rot_about(R_palm_home[:, 0], -15))
    q_prev = kin.st.arm_q()
    poses, rows = [], []
    for oname, Ro in orients.items():
        for iz, z in enumerate(zs):
            for ix, x in enumerate(xs):
                ys_ = ys if (ix + iz) % 2 == 0 else ys[::-1]          # serpentine
                for y in ys_:
                    T = np.eye(4)
                    T[:3, :3] = Ro @ R_palm_home
                    T[:3, 3] = [x, y, z]
                    pos, quat = kin.flange_for(T, T_fp)
                    q, err, margin = kin.ik(pos, quat, q_prev)
                    clear = kin.lowest(q, hand.NEUTRAL_RAD)[0] if err < 2e-3 else np.nan
                    ws = plan.conf["arm"]["workspace"]
                    inside = all(ws[a][0] <= pos[i] <= ws[a][1] for i, a in enumerate("xyz"))
                    ok = err < 2e-3 and margin >= MIN_MARGIN_DEG + 2 and clear >= MIN_CLEAR_M + 0.01 and inside
                    rows.append({"orient": oname, "palm": [x, y, z], "flange": pos.round(4).tolist(),
                                 "ik_err_mm": round(err * 1e3, 2), "margin_deg": round(margin, 1),
                                 "clear_cm": None if np.isnan(clear) else round(clear * 100, 1),
                                 "in_workspace": inside, "planned": bool(ok)})
                    if ok:
                        poses.append((oname, pos, quat))
                        q_prev = q
    report["grid"] = rows
    plan.set_seg("grid")
    last = None
    for k, (oname, pos, quat) in enumerate(poses):
        if last is not None and oname != last:
            plan.set_seg("via_home")
            plan.home_return()
            plan.set_seg("grid")
        last = oname
        plan.trial = k                       # trial = grid pose index (report["grid"] planned rows, in order)
        plan.move(pos, quat)
        plan.hold(2.5)
    plan.trial = -1
    plan.set_seg("end")
    plan.home_return()
    plan.hold(1.0)


def build_kin(plan, kin, report):
    T_fp = kin.site_in_flange("palm", hand.NEUTRAL_RAD)
    R_palm_home = quat_to_mat(plan.home[3:]) @ T_fp[:3, :3]
    arm_poses = [((0.42, -0.05, 0.16), np.eye(3)), ((0.48, 0.08, 0.20), rot_about([0, 0, 1], 25)),
                 ((0.40, -0.15, 0.20), rot_about([0, 0, 1], -25)),
                 ((0.45, 0.0, 0.22), rot_about(R_palm_home[:, 0], 20))]
    plan.set_seg("kin")
    q_prev, k = kin.st.arm_q(), 0
    for (p, Ro) in arm_poses:
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = Ro @ R_palm_home, p
        pos, quat = kin.flange_for(T, T_fp)
        q, err, margin = kin.ik(pos, quat, q_prev)
        if err > 2e-3 or margin < MIN_MARGIN_DEG + 2:
            report.setdefault("kin_skipped", []).append({"palm": p, "err_mm": err * 1e3, "margin": margin})
            continue
        q_prev = q
        plan.move(pos, quat, hand.NEUTRAL_RAD)
        for qh in (hand.NEUTRAL_RAD, SPREAD, PINCH):
            plan.trial = k
            k += 1
            plan.move(q=qh)
            plan.hold(3.0, capture_at=2.0)
        plan.trial = -1
    plan.set_seg("end")
    plan.home_return()
    plan.hold(1.0)


def build_touch(plan, kin, report):
    """Index fingertip straight down onto the table: above the spot (tip 5 cm up), down at 2 cm/s to 1 cm, then at
    3 mm/s to 4 mm below the calibrated plane, 2 s hold (snapshot), back up to 5 cm at 1 cm/s."""
    st = kin.st
    T_ft = kin.site_in_flange("index_tip", POINT)
    T_fp = kin.site_in_flange("palm", POINT)
    R_home = quat_to_mat(plan.home[3:])
    R_palm_home = R_home @ T_fp[:3, :3]
    # orientation: the home palm pitched fingers-down until the index tip is >= 2.5 cm below every other part
    best = None
    for pitch in range(0, 75, 5):
        for sgn in (1, -1):
            Ro = rot_about(R_palm_home[:, 0], sgn * pitch)
            R = Ro @ R_home
            tip_dir = R @ T_ft[:3, 3] - R @ T_fp[:3, 3]
            if tip_dir[2] > 0:
                continue
            T = np.eye(4)
            T[:3, :3] = R
            T[:3, 3] = [0.45, 0.0, 0.25]
            pos, quat = T[:3, 3], mat_to_quat(R)
            q, err, margin = kin.ik(pos, quat, st.arm_q())
            if err > 2e-3:
                continue
            tip = (T @ T_ft)[2, 3]
            low, body = kin.lowest(q, POINT)
            # lowest point other than the index fingertip: lift the tip clear and look again
            gap = _second_lowest_gap(kin, q, POINT)
            if gap >= 0.025 and (best is None or pitch < best[0]):
                best = (pitch * sgn, R, gap)
        if best is not None:
            break
    if best is None:
        raise RuntimeError("no orientation found with the index fingertip lowest")
    report["touch_pitch_deg"], R = best[0], best[1]
    report["touch_tip_gap_cm"] = round(best[2] * 100, 1)
    # heights are for the lowest point of the index fingertip's pad in this orientation, not the tip site (the
    # keypoint sits ~1.3 cm inside the pad)
    T_ft = np.eye(4)
    T_ft[:3, 3] = _lowest_vertex_in_flange(kin, R, POINT, "index_fingertip")
    report["touch_pad_below_site_mm"] = round(float((R @ (kin.site_in_flange("index_tip", POINT)[:3, 3]
                                                          - T_ft[:3, 3]))[2] * 1e3), 1)
    depth = 0.004
    spots = [(0.38, -0.12), (0.38, 0.10), (0.46, -0.02), (0.54, -0.14), (0.54, 0.10), (0.46, 0.20)]
    q_prev, plan_spots = st.arm_q(), []
    plan.set_seg("to_pose")
    plan.move(q=POINT)
    for k, (x, y) in enumerate(spots):
        zt = table_z(st, x, y)
        def flange_at(h):
            T = np.eye(4)
            T[:3, :3] = R
            T[:3, 3] = np.array([x, y, zt + h]) - R @ T_ft[:3, 3]
            return T[:3, 3], mat_to_quat(R)
        pos, quat = flange_at(0.05)
        q, err, margin = kin.ik(pos, quat, q_prev)
        pos_low, _ = flange_at(-depth)
        q2, err2, margin2 = kin.ik(pos_low, quat, q)
        if err > 2e-3 or err2 > 2e-3 or min(margin, margin2) < MIN_MARGIN_DEG + 2:
            report.setdefault("touch_skipped", []).append({"spot": [x, y], "margin": float(min(margin, margin2))})
            continue
        q_prev = q
        plan_spots.append({"trial": k, "spot": [x, y], "table_z": zt,
                           "margin_deg": round(float(min(margin, margin2)), 1)})
        plan.trial = k
        plan.set_seg("above")
        plan.move(*flange_at(0.05))
        plan.hold(1.0)
        plan.set_seg("approach")
        first = len(plan.rows)                          # from here to the rise: table contact allowed (index only)
        plan.move(*flange_at(0.01), v=0.02)
        plan.set_seg("descent")
        n = int(round((0.01 + depth) / 0.003 * HZ))
        p0, _ = flange_at(0.01)
        p1, _ = flange_at(-depth)
        for i in range(1, n + 1):                       # constant 3 mm/s
            plan._row(p0 + (p1 - p0) * i / n, plan.quat, plan.q)
        plan.pos = p1.copy()
        plan.set_seg("press")
        plan.hold(2.0, capture_at=1.5)
        plan.set_seg("rise")
        plan.move(*flange_at(0.05), v=0.01)
        plan.hold(1.0)
        plan.touch.append((first, len(plan.rows) - 1))
        plan.trial = -1
    report["touch_spots"] = plan_spots
    plan.set_seg("end")
    plan.home_return()
    plan.hold(1.0)


def _lowest_vertex_in_flange(kin, R, q_hand, prefix):
    """Flange-frame position of the lowest (base z, flange rotated by R) vertex of the bodies named prefix*."""
    st, d, m = kin.st, kin.d, kin.m
    d.qpos[:] = st.d.qpos
    d.qpos[st.hand_qadr] = q_hand
    mujoco.mj_kinematics(m, d)
    f = m.site("flange").id
    Rf, pf = d.site_xmat[f].reshape(3, 3), d.site_xpos[f]
    best = (np.inf, None)
    for k in range(m.ngeom):
        if m.geom_dataid[k] < 0 or m.geom_type[k] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        if not m.body(m.geom_bodyid[k]).name.startswith(prefix):
            continue
        mid = m.geom_dataid[k]
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        w = v @ d.geom_xmat[k].reshape(3, 3).T + d.geom_xpos[k]
        vf = (w - pf) @ Rf                   # flange frame
        z = (vf @ R.T)[:, 2]                 # base z with the flange at rotation R
        i = int(np.argmin(z))
        if z[i] < best[0]:
            best = (z[i], vf[i])
    return best[1]


def _second_lowest_gap(kin, q_arm, q_hand):
    """Height of the lowest robot vertex that is not on the index fingertip above the index tip (m)."""
    st, d, m = kin.st, kin.d, kin.m
    d.qpos[:] = st.d.qpos
    d.qpos[kin.arm_qadr] = q_arm
    d.qpos[st.hand_qadr] = q_hand
    mujoco.mj_kinematics(m, d)
    tip_z = d.site_xpos[m.site("index_tip").id][2]
    low = np.inf
    for k in range(m.ngeom):
        if m.geom_dataid[k] < 0 or m.geom_bodyid[k] == 0:
            continue
        name = m.body(m.geom_bodyid[k]).name
        if (name.startswith("index_") or m.geom_type[k] != mujoco.mjtGeom.mjGEOM_MESH or name.startswith("obj_")
                or name in ("right_link0", "right_link1")):           # the base stands beside the table
            continue
        mid = m.geom_dataid[k]
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        w = v @ d.geom_xmat[k].reshape(3, 3).T + d.geom_xpos[k]
        w = w[w[:, 0] > 0.15]                                         # over the table only
        if len(w):
            low = min(low, float(w[:, 2].min()))
    return low - tip_z


BUILDERS = {"hand": build_hand, "grid": build_grid, "kin": build_kin, "touch": build_touch}


def main(tests):
    from sim.robot import SimStation
    from sim_run import check_run, run_plan

    conf = cfg.load()
    home = np.asarray(conf["arm"]["home"], float)
    station = cfg.resolve("config/s2r/station.yaml")
    OUT.mkdir(exist_ok=True)
    q_home = np.radians(conf["arm"].get("home_joints_deg") or [2.8, -8.8, -6.9, -144.8, -3.7, 74.5, -1.4])
    for test in tests:
        t0 = time.time()
        st = SimStation(conf, conf.get("sim"), start_flange=home[:3], start_quat=home[3:])
        st.reset(q_arm=q_home)
        kin = Kin(st)
        plan, report = Plan(test, home, conf), {"test": test}
        fn = BUILDERS[test]
        fn(plan, kin) if test == "hand" else fn(plan, kin, report)
        A = plan.arrays()
        meta = dict(test=test, hz=HZ, seg_names=np.array(plan.seg_names), home=home,
                    T_flange_mount=np.asarray(conf["arm"]["T_flange_mount"], float),
                    station_sha=sha256(station), cube_nominal=np.zeros(3), cube_tol=np.zeros(2), cube_height=0.0575,
                    touch_rows=np.array(plan.touch, int).reshape(-1, 2), notes=json.dumps(report))
        P = {**A, **meta}
        log = run_plan(st, P, q_arm0=q_home)
        problems, summary = check_run(st, P, log, conf, allow_touch=plan.touch, min_margin_deg=MIN_MARGIN_DEG,
                                      min_clear_m=MIN_CLEAR_M)
        report["sim_check"] = summary
        report["duration_s"] = len(A["seg"]) / HZ
        report["captures"] = plan.n_capture
        np.savez(OUT / f"{test}_simlog.npz", **log)
        (OUT / f"{test}.json").write_text(json.dumps(report, indent=1, default=float))
        if problems:
            print(f"{test}: NOT written, the sim run is unsafe:\n  " + "\n  ".join(problems))
            continue
        np.savez(OUT / f"{test}.npz", **P)
        print(f"{test}: {report['duration_s'] / 60:.1f} min, {plan.n_capture} snapshots, sim check ok "
              f"({summary}) -> {OUT / test}.npz  [{time.time() - t0:.0f} s]")


if __name__ == "__main__":
    main(sys.argv[1:] or list(BUILDERS))
