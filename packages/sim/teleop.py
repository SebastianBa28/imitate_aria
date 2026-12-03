"""Drive the simulated robot by hand: MuJoCo viewer + a small window with sliders.

Default (Cartesian, like the real controller): flange (Franka end effector) x, y, z in the robot base frame,
inside station.yaml arm.workspace, flange pointing down. Commands go the way policy_node sends them on the robot:
10 Hz, through deploy.safety.ActionFilter (workspace, <= 1 cm / 3 deg per tick, <= 2 cm ahead of the measured pose),
to the Cartesian impedance controller. Orange ball = slider target, yellow = what was sent this tick.

--joints: one slider per Franka joint (rad, its limits), driven by a joint impedance controller (sim only: the real
arm takes Cartesian poses). Slider changes are rate-limited to JOINT_SPEED so the arm doesn't jump.

Both: the ORCA wrist joint (deg) and a button that toggles the hand between open and closed.

--ik: the robot as one body whose end effector is the 5 fingertips (imitate_common.arm_hand_ik, AINA's full
arm-hand IK). Sliders move the fingertip group (centre x, y, z) and rotate it about its centre (roll, pitch, yaw
about the base axes, relative to the start); open/close morphs the fingertip targets between an open and a closed
hand. Each 10 Hz tick the targets (moved at most 1 cm / 3 deg per tick) go through the IK for all 24 joints (ORCA
wrist included), and the solution is sent as joint targets (as AINA applies joint angles). The flange pose the real
Cartesian controller would get is shown. Green balls = fingertip targets.

--ik8: whole-body IK on the policy's 8 keypoints (imitate_common.arm_hand_ik.KeypointIK). The palm points (wrist +
index/pinky knuckle) act as the arm's end effector: sliders set the palm position (= the wrist keypoint) and its
roll, pitch, yaw about the base axes (relative to the start). Open/close moves the 5 fingertip targets; "fingertip
extra reach" pushes them further along the fingers. The keypoint weights follow the grasp blend (thumb to nearest
fingertip, AINA's 5 cm rule): moving = palm points lead, the arm holds while the fingers move; grasping = fingertips
lead and arm + palm give way to reach them. The arm gets the solution's flange pose through ActionFilter and the
Cartesian controller (as on the real robot), the hand its 17 joints. Green balls = fingertip targets, blue = palm
targets.

--palm: arm + ORCA forearm + palm as one rigid body, the fingers apart, no weights (imitate_common.hand_points.
PalmTriangleHand). The control point is the palm triangle (centroid of the wrist and index/pinky knuckle keypoints,
palm axes); the ORCA wrist starts at -65 deg so the palm hangs level when the forearm is angled. Sliders: triangle
centre x, y, z; roll and yaw about the base axes and pitch about the palm's index-pinky axis (+ = fingertips down),
relative to a level palm (facing the table, fingers forward +x). Pitch goes to the ORCA wrist first and to the arm
only past the wrist's range (at -65 the wrist is at its limit: fingertips-up pitch is all arm). The flange pose that
holds the triangle there goes through ActionFilter to the Cartesian controller; open/close
sets the fingertip targets, each finger solved on its own (HandIK). Green = fingertip targets, blue = triangle.

The slider window runs in its own process (Tk and the MuJoCo viewer in one process crash X11) and shares the
slider values and the measured state through shared memory.

    python3 packages/sim/teleop.py            (from the repo root, .venv active)
    python3 packages/sim/teleop.py --joints
    python3 packages/sim/teleop.py --ik
    python3 packages/sim/teleop.py --ik8
    python3 packages/sim/teleop.py --palm
"""
import argparse
import multiprocessing as mp
import time

import numpy as np

import sim  # noqa: F401  (sys.path)
from sim.trajectories import FIST as FIST_Q  # noqa: E402  (numpy only: fine in the UI process too)
from sim.trajectories import OPEN as OPEN_Q  # noqa: E402

START = np.array([0.45, 0.0, 0.40])
DOWN = np.array([1.0, 0.0, 0.0, 0.0])   # flange quat (x, y, z, w): pointing down
JOINT_SPEED = np.deg2rad(30)            # rad/s, joint mode
N_STATUS = 3 + 4 + 7 + 1 + 3            # flange pos, flange quat, arm joints, ORCA wrist (deg),
                                        # IK tip error (mm), --ik8: palm error (mm), grasp blend
N_ARM_IK = 7
PALM_WRIST_DEG = -65.0                  # --palm: ORCA wrist held here (palm level with the forearm angled down)
PALM_START = np.array([0.55, 0.0, 0.20])  # --palm: start position of the palm triangle centre
R_LEVEL = np.array([[0.0, 0.0, 1.0],      # --palm: palm triangle axes (columns) for a level palm: x = index ->
                    [-1.0, 0.0, 0.0],     # pinky = -y, y = out of the palm = down, z = towards the knuckles = +x
                    [0.0, -1.0, 0.0]])
CLOSE_S = 1.0                           # --ik: open <-> closed fingertip targets blend over this time


def ui_process(rows, values, flags, status, contacts, mode):
    """The slider window. values[i] <- slider i; flags[0] = hand closed, flags[1] = quit. Reads status to show."""
    import tkinter as tk

    root = tk.Tk()
    root.title(f"Robot sim teleop ({mode})")
    sliders = []
    for row, (name, lo, hi, init, res) in enumerate(rows):
        tk.Label(root, text=name).grid(row=row, column=0, sticky="w", padx=8)
        s = tk.Scale(root, from_=lo, to=hi, resolution=res, orient="horizontal", length=360)
        s.set(init)
        s.grid(row=row, column=1, padx=8)
        sliders.append(s)
    btn = tk.Button(root, text="Hand: OPEN  (click to close)", width=30)

    def toggle():
        flags[0] = 0 if flags[0] else 1
        btn.config(text="Hand: CLOSED  (click to open)" if flags[0] else "Hand: OPEN  (click to close)")

    btn.config(command=toggle)
    btn.grid(row=len(rows), column=0, columnspan=2, pady=6)
    label = tk.Label(root, font=("monospace", 9), justify="left")
    label.grid(row=len(rows) + 1, column=0, columnspan=2, sticky="w", padx=8, pady=(0, 8))

    def poll():
        if flags[1]:
            root.destroy()
            return
        for i, s in enumerate(sliders):
            values[i] = float(s.get())
        st = np.array(status[:])
        text = f"flange measured  x {st[0]:+.3f}  y {st[1]:+.3f}  z {st[2]:+.3f} m\n"
        text += "flange quat (x y z w)  " + " ".join(f"{v:+.2f}" for v in st[3:7]) + "\n"
        if mode in ("joints", "ik", "ik8", "palm"):
            text += "joints measured  " + " ".join(f"{v:+.2f}" for v in st[7:14]) + " rad\n"
        if mode == "ik":
            text += f"IK: worst fingertip off its target {st[15]:6.1f} mm\n"
        elif mode == "palm":
            text += (f"pitch: ORCA wrist commanded {st[16]:+.0f} deg, arm takes {st[17]:+.0f} deg; "
                     f"worst fingertip (HandIK) off {st[15]:5.1f} mm\n")
        elif mode == "ik8":
            text += (f"grasp blend {st[17]:.2f} (0 = moving: palm leads, 1 = grasping: fingertips lead)\n"
                     f"IK: worst fingertip off {st[15]:6.1f} mm, worst palm point off {st[16]:6.1f} mm\n")
        elif mode == "cartesian":
            target = np.array([values[0], values[1], values[2]])
            text += f"distance to slider target {np.linalg.norm(st[:3] - target) * 1e3:6.1f} mm\n"
        text += f"ORCA wrist measured {st[14]:+.1f} deg"
        touched = contacts.value.decode()
        if touched:
            text += f"\ntouched the table: {touched}"
        label.config(text=text)
        root.after(30, poll)

    def close():
        flags[1] = 1
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", close)
    root.after(30, poll)
    root.mainloop()
    flags[1] = 1


def rpy_matrix_deg(rpy):
    r, p, y = np.deg2rad(rpy)
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _ik_weights():
    w = np.full(7 + 17, 1e-5)
    w[7] = 1e-3          # ORCA wrist
    return w


def ik_tick(ik, st, q, v, closed, offsets, dt):
    """--ik, one 10 Hz tick: move the fingertip-group target towards the sliders (<= 1 cm, 3 deg per tick, like the
    station's arm step limits), blend open/closed, solve the whole-body IK from the last solution."""
    d = v[:3] - st["centre"]
    n = np.linalg.norm(d)
    st["centre"] = st["centre"] + (d if n <= 0.01 else d * 0.01 / n)
    st["rpy"] = st["rpy"] + np.clip(v[3:6] - st["rpy"], -3.0, 3.0)
    st["blend"] = float(np.clip(st["blend"] + (dt / CLOSE_S) * (1 if closed else -1), 0.0, 1.0))
    off = (1 - st["blend"]) * offsets[0] + st["blend"] * offsets[1]
    st["targets"] = st["centre"] + off @ rpy_matrix_deg(st["rpy"]).T
    # posture preference: the hand towards the open/closed blend the targets come from, the rest stays put; the ORCA
    # wrist costs more to move (ArmHandIK weights), so closing curls the fingers instead of swinging the wrist
    q_rest = q.copy()
    q_rest[N_ARM_IK:] = (1 - st["blend"]) * OPEN_Q + st["blend"] * FIST_Q
    q_rest[N_ARM_IK] = 0.0
    res = ik.solve(st["targets"], q, q_rest=q_rest)
    st["err"] = float(res.error.max() * 1e3)
    return res.q


def ik8_tick(ik, st, q, v, closed, dt, measured_arm_q):
    """--ik8, one 10 Hz tick: move the palm target towards the sliders (<= 1 cm, 3 deg per tick), blend the hand
    joints open/closed and take their keypoints (every target reachable: a curling fingertip does not move on a
    straight line, so blending keypoints would ask for impossible hands), weight them by the grasp blend, solve
    from the measured arm joints (as /paco/joint_states gives on the robot) and the last hand solution."""
    from imitate_common.arm_hand_ik import grasp_blend, keypoint_weights
    from imitate_common.hand_points import orca_keypoints

    d = v[:3] - st["palm"]
    n = np.linalg.norm(d)
    st["palm"] = st["palm"] + (d if n <= 0.01 else d * 0.01 / n)
    st["rpy"] = st["rpy"] + np.clip(v[3:6] - st["rpy"], -3.0, 3.0)
    st["close"] = float(np.clip(st["close"] + (dt / CLOSE_S) * (1 if closed else -1), 0.0, 1.0))
    kp = orca_keypoints((1 - st["close"]) * OPEN_Q + st["close"] * FIST_Q, ik.orca)   # (8, 3), palm frame
    kp[:5] += v[6] / 100.0 * np.array([0.0, 0.0, 1.0])                  # extra reach along the fingers (palm +z)
    R = rpy_matrix_deg(st["rpy"]) @ st["R0"]
    st["targets"] = st["palm"] + kp @ R.T
    st["blend"] = grasp_blend(st["targets"])
    q = q.copy()
    q[:N_ARM_IK] = measured_arm_q
    res = ik.solve_keypoints(st["targets"], keypoint_weights(st["blend"], palm_grasp=v[7]), q)
    st["err_tips"], st["err_palm"] = float(res.error[:5].max() * 1e3), float(res.error[5:].max() * 1e3)
    return res.q


def palm_tick(ph, st, q_hand, v, closed, dt):
    """--palm, one 10 Hz tick: move the triangle target towards the sliders (<= 1 cm, 3 deg per tick), flange from
    the rigid body, fingertip targets from the open/closed hand posture, each finger solved on its own."""
    from imitate_common.hand_points import orca_keypoints, transform_points

    d = v[:3] - st["centre"]
    n = np.linalg.norm(d)
    st["centre"] = st["centre"] + (d if n <= 0.01 else d * 0.01 / n)
    st["rpy"] = st["rpy"] + np.clip(v[3:6] - st["rpy"], -3.0, 3.0)
    st["close"] = float(np.clip(st["close"] + (dt / CLOSE_S) * (1 if closed else -1), 0.0, 1.0))
    roll, pitch, yaw = st["rpy"]
    # pitch about the palm's own wrist axis (in the triangle frame): the wrist takes it first, the arm the rest
    import mujoco
    R_pitch = np.zeros(9)
    qp = np.zeros(4)
    mujoco.mju_axisAngle2Quat(qp, ph.pitch_axis, np.deg2rad(pitch))
    mujoco.mju_quat2Mat(R_pitch, qp)
    T_tri = np.eye(4)
    T_tri[:3, :3] = rpy_matrix_deg([roll, 0.0, yaw]) @ R_LEVEL @ R_pitch.reshape(3, 3)
    T_tri[:3, 3] = st["centre"]
    wrist_q, arm_pitch = ph.split_pitch(np.deg2rad(pitch))
    st["wrist_deg"], st["arm_pitch_deg"] = float(np.rad2deg(wrist_q)), float(np.rad2deg(arm_pitch))
    T_palm = T_tri @ np.linalg.inv(ph.T_palm_tri)
    kp = transform_points(T_palm, orca_keypoints((1 - st["close"]) * OPEN_Q + st["close"] * FIST_Q, ph.model))
    st["targets"] = kp
    q_hand, err = ph.solve_fingers(kp[:5], T_tri, q_hand, wrist_q=wrist_q)
    st["err"] = float(np.nanmax(err) * 1e3)
    return ph.flange_for(T_tri, wrist_q), q_hand


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--joints", action="store_true", help="one slider per Franka joint instead of x, y, z")
    ap.add_argument("--ik", action="store_true", help="fingertips as the end effector: whole arm+hand IK")
    ap.add_argument("--ik8", action="store_true", help="8 keypoints (palm points + fingertips), weighted IK")
    ap.add_argument("--palm", action="store_true", help="rigid arm+forearm+palm moved by the palm triangle, "
                                                        "ORCA wrist at -65 deg, fingers apart")
    args = ap.parse_args()
    mode = "palm" if args.palm else "ik8" if args.ik8 else "ik" if args.ik else "joints" if args.joints else "cartesian"

    import mujoco.viewer

    from deploy import config as cfg
    from deploy.safety import ActionFilter
    from imitate_common import hand
    from imitate_common.arm_hand_ik import N_ARM, ArmHandIK, KeypointIK
    from imitate_common.hand_points import PalmTriangleHand
    from imitate_common.arm_kinematics import Panda
    from sim.robot import SimStation
    from sim.runner import add_markers
    from sim.trajectories import FIST, OPEN

    wrist = hand.JOINT_NAMES.index("wrist")
    conf = cfg.load()
    station = SimStation(conf, sim_conf={"objects": []}, start_flange=START, start_quat=DOWN)
    station.reset(START, DOWN, hand_q=OPEN)
    filt = ActionFilter(conf)
    obs = station.observation(objects=False)
    filt.reset(obs.hand_q, (obs.arm_pos, obs.arm_quat))
    dt = 1.0 / conf["policy"]["hz"]
    ws = conf["arm"]["workspace"]
    panda = Panda()

    if args.palm:
        from sim.robot import arm_ik_comfortable

        ph = PalmTriangleHand(conf["arm"]["T_flange_mount"], wrist_deg=PALM_WRIST_DEG)
        T_tri0 = np.eye(4)
        T_tri0[:3, :3], T_tri0[:3, 3] = R_LEVEL, PALM_START
        q_arm0, _, margin = arm_ik_comfortable(*ph.flange_for(T_tri0))
        q_hand = OPEN.copy()
        q_hand[wrist] = ph.wrist_q
        station.reset(hand_q=q_hand, q_arm=q_arm0)
        obs = station.observation(objects=False)
        filt.reset(obs.hand_q, (obs.arm_pos, obs.arm_quat))
        print(f"--palm: start with the palm level at {PALM_START.tolist()}, arm joints {np.round(q_arm0, 2).tolist()} "
              f"({margin:.2f} rad from the nearest joint limit)")
        rows = [("palm x (m)", *ws["x"], PALM_START[0], 0.005), ("palm y (m)", *ws["y"], PALM_START[1], 0.005),
                ("palm z (m)", -0.05, 0.6, PALM_START[2], 0.005),
                ("roll (deg)", -90, 90, 0.0, 1.0), ("pitch (deg, + = fingertips down)", -60, 130, 0.0, 1.0),
                ("yaw (deg)", -90, 90, 0.0, 1.0)]
        palm_state = {"centre": PALM_START.copy(), "rpy": np.zeros(3), "close": 0.0, "targets": None, "err": 0.0}
    elif args.ik8:
        ik = KeypointIK(conf["arm"]["T_flange_mount"])
        q_ik = np.concatenate([station.arm_q(), OPEN])
        T_palm0 = ik.palm_pose(q_ik)
        p0 = T_palm0[:3, 3]
        rows = [("palm x (m)", *ws["x"], round(float(p0[0]), 3), 0.005),
                ("palm y (m)", *ws["y"], round(float(p0[1]), 3), 0.005),
                ("palm z (m)", -0.05, 0.7, round(float(p0[2]), 3), 0.005),
                ("roll (deg)", -90, 90, 0.0, 1.0), ("pitch (deg)", -90, 90, 0.0, 1.0), ("yaw (deg)", -90, 90, 0.0, 1.0),
                ("fingertip extra reach (cm)", -3, 3, 0.0, 0.1),
                ("palm weight when grasping", 0.0, 1.0, 0.3, 0.05)]
        ik8_state = {"palm": p0.copy(), "rpy": np.zeros(3), "close": 0.0, "R0": T_palm0[:3, :3].copy(),
                     "targets": ik.keypoints(q_ik), "blend": 0.0, "err_tips": 0.0, "err_palm": 0.0}
    elif args.ik:
        ik = ArmHandIK(conf["arm"]["T_flange_mount"], posture_weight=_ik_weights())
        q_ik = np.concatenate([station.arm_q(), OPEN])
        tips_open = ik.fingertips(q_ik)
        centre0 = tips_open.mean(0)
        q_closed = q_ik.copy()
        q_closed[N_ARM:] = FIST
        offsets = {0: tips_open - centre0, 1: ik.fingertips(q_closed) - centre0}   # same palm, open vs closed
        rows = [("x (m)", *ws["x"], round(float(centre0[0]), 3), 0.005),
                ("y (m)", *ws["y"], round(float(centre0[1]), 3), 0.005),
                ("z (m)", -0.05, 0.6, round(float(centre0[2]), 3), 0.005),
                ("roll (deg)", -90, 90, 0.0, 1.0), ("pitch (deg)", -90, 90, 0.0, 1.0), ("yaw (deg)", -90, 90, 0.0, 1.0)]
        ik_state = {"centre": centre0.copy(), "rpy": np.zeros(3), "blend": 0.0, "targets": tips_open, "err": 0.0}
    elif args.joints:
        q0 = station.arm_q()
        rows = [(f"joint {i + 1} (rad)", float(panda.lower[i]), float(panda.upper[i]), round(float(q0[i]), 2), 0.01)
                for i in range(7)]
    else:
        rows = [("x (m)", *ws["x"], START[0], 0.005), ("y (m)", *ws["y"], START[1], 0.005),
                ("z (m)", *ws["z"], START[2], 0.005)]
    if not (args.ik or args.ik8 or args.palm):   # in these modes the IK / the mode sets the ORCA wrist
        rows.append(("ORCA wrist (deg)", *hand.ROM_DEG["wrist"], 0.0, 1.0))
    rows = [(n, float(lo), float(hi), float(init), res) for n, lo, hi, init, res in rows]

    ctx = mp.get_context("spawn")   # a fresh interpreter: no X11 or GL state shared with the viewer
    values = ctx.Array("d", [r[3] for r in rows])
    flags = ctx.Array("i", [0, 0])
    status = ctx.Array("d", N_STATUS)
    contacts = ctx.Array("c", 512)
    ui = ctx.Process(target=ui_process, args=(rows, values, flags, status, contacts, mode), daemon=True)
    ui.start()

    q_sent = station.arm_q()
    obs_arm_q = station.arm_q   # the measured arm joints (on the robot: /paco/joint_states)

    def guard_q(obs):
        """The measured joints the safety filter's collision guard needs (policy_node: /paco/joint_states)."""
        return {"arm_q": station.arm_q(), "hand_q": obs.hand_q}
    q_palm_hand = station.hand_q()
    sent = None
    next_tick = station.t
    with mujoco.viewer.launch_passive(station.m, station.d) as viewer:
        wall0, sim0 = time.perf_counter(), station.t
        while viewer.is_running() and not flags[1] and ui.is_alive():
            v = np.array(values[:])
            q_hand = (FIST if flags[0] else OPEN).copy()
            if not (args.ik or args.ik8 or args.palm):
                q_hand[wrist] = np.deg2rad(v[-1])
            # catch the simulation up with the wall clock, a 10 Hz command tick on the way (as policy_node)
            sim_goal = sim0 + (time.perf_counter() - wall0)
            while station.t < sim_goal:
                if station.t >= next_tick - 1e-9:
                    obs = station.observation(objects=False)
                    if args.palm:
                        (f_pos, f_quat), q_palm_hand = palm_tick(ph, palm_state, q_palm_hand, v, bool(flags[0]), dt)
                        last_hand, last_arm, _, _ = filt.apply(q_palm_hand, (f_pos, f_quat), True,
                                                               (obs.arm_pos, obs.arm_quat), **guard_q(obs))
                        station.command_hand(last_hand)
                        station.command_arm(*last_arm)
                    elif args.ik8:
                        q_ik = ik8_tick(ik, ik8_state, q_ik, v, bool(flags[0]), dt, obs_arm_q())
                        f_pos, f_quat = ik.flange_pose(q_ik)
                        last_hand, last_arm, _, _ = filt.apply(q_ik[N_ARM:], (f_pos, f_quat), True,
                                                               (obs.arm_pos, obs.arm_quat), **guard_q(obs))
                        station.command_hand(last_hand)
                        station.command_arm(*last_arm)
                    elif args.ik:
                        q_ik = ik_tick(ik, ik_state, q_ik, v, bool(flags[0]), offsets, dt)
                        station.command_arm_joints(q_ik[:N_ARM])
                        station.command_hand(q_ik[N_ARM:])
                    elif args.joints:
                        q_sent = q_sent + np.clip(v[:7] - q_sent, -JOINT_SPEED * dt, JOINT_SPEED * dt)
                        station.command_hand(q_hand)
                        station.command_arm_joints(q_sent)
                    else:
                        last_hand, last_arm, _, _ = filt.apply(q_hand, (v[:3], DOWN), True, (obs.arm_pos, obs.arm_quat),
                                                               **guard_q(obs))
                        station.command_hand(last_hand)
                        station.command_arm(*last_arm)
                        sent = last_arm[0]
                    next_tick += dt
                station.step(min(dt, next_tick - station.t, 0.01))
            markers = []
            if args.palm and palm_state["targets"] is not None:
                tg = palm_state["targets"]
                markers += [(p, 0.007, (0.1, 0.9, 0.2, 0.9)) for p in tg[:5]]
                markers += [(p, 0.008, (0.2, 0.4, 1.0, 0.9)) for p in tg[5:]]
                markers.append((palm_state["centre"], 0.010, (1.0, 0.5, 0.1, 0.9)))
            elif args.ik8:
                tg = ik8_state["targets"]
                markers += [(p, 0.007, (0.1, 0.9, 0.2, 0.9)) for p in tg[:5]]
                markers += [(p, 0.008, (0.2, 0.4, 1.0, 0.9)) for p in tg[5:]]
            elif args.ik:
                markers += [(p, 0.007, (0.1, 0.9, 0.2, 0.9)) for p in ik_state["targets"]]
            elif not args.joints:
                markers.append((v[:3], 0.012, (1.0, 0.5, 0.1, 0.8)))
                if sent is not None:
                    markers.append((sent, 0.008, (1.0, 0.9, 0.1, 0.9)))
            with viewer.lock():
                viewer.user_scn.ngeom = 0
                add_markers(viewer.user_scn, markers)
            viewer.sync()

            pos, quat = station.flange_pose()
            if args.palm:
                extra = [palm_state["err"], palm_state.get("wrist_deg", PALM_WRIST_DEG),
                         palm_state.get("arm_pitch_deg", 0.0)]
            elif args.ik8:
                extra = [ik8_state["err_tips"], ik8_state["err_palm"], ik8_state["blend"]]
            else:
                extra = [ik_state["err"] if args.ik else 0.0, 0.0, 0.0]
            status[:] = [*pos, *quat, *station.arm_q(), float(np.rad2deg(station.hand_q()[wrist])), *extra]
            touched = ", ".join(sorted({b for b, _ in station.contacts}))
            contacts.value = touched.encode()[:511]
            time.sleep(0.01)
    flags[1] = 1
    ui.join(timeout=2)


if __name__ == "__main__":
    main()
