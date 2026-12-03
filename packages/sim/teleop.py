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

The slider window runs in its own process (Tk and the MuJoCo viewer in one process crash X11) and shares the
slider values and the measured state through shared memory.

    python3 packages/sim/teleop.py            (from the repo root, .venv active)
    python3 packages/sim/teleop.py --joints
    python3 packages/sim/teleop.py --ik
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
N_STATUS = 3 + 4 + 7 + 1 + 1            # flange pos, flange quat, arm joints, ORCA wrist (deg), IK tip error (mm)
N_ARM_IK = 7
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
        if mode in ("joints", "ik"):
            text += "joints measured  " + " ".join(f"{v:+.2f}" for v in st[7:14]) + " rad\n"
        if mode == "ik":
            text += f"IK: worst fingertip off its target {st[15]:6.1f} mm\n"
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--joints", action="store_true", help="one slider per Franka joint instead of x, y, z")
    ap.add_argument("--ik", action="store_true", help="fingertips as the end effector: whole arm+hand IK")
    args = ap.parse_args()
    mode = "ik" if args.ik else "joints" if args.joints else "cartesian"

    import mujoco.viewer

    from deploy import config as cfg
    from deploy.safety import ActionFilter
    from imitate_common import hand
    from imitate_common.arm_hand_ik import N_ARM, ArmHandIK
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

    if args.ik:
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
    if not args.ik:   # in --ik the IK sets the ORCA wrist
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
    sent = None
    next_tick = station.t
    with mujoco.viewer.launch_passive(station.m, station.d) as viewer:
        wall0, sim0 = time.perf_counter(), station.t
        while viewer.is_running() and not flags[1] and ui.is_alive():
            v = np.array(values[:])
            q_hand = (FIST if flags[0] else OPEN).copy()
            if not args.ik:
                q_hand[wrist] = np.deg2rad(v[-1])
            # catch the simulation up with the wall clock, a 10 Hz command tick on the way (as policy_node)
            sim_goal = sim0 + (time.perf_counter() - wall0)
            while station.t < sim_goal:
                if station.t >= next_tick - 1e-9:
                    obs = station.observation(objects=False)
                    if args.ik:
                        q_ik = ik_tick(ik, ik_state, q_ik, v, bool(flags[0]), offsets, dt)
                        station.command_arm_joints(q_ik[:N_ARM])
                        station.command_hand(q_ik[N_ARM:])
                    elif args.joints:
                        q_sent = q_sent + np.clip(v[:7] - q_sent, -JOINT_SPEED * dt, JOINT_SPEED * dt)
                        station.command_hand(q_hand)
                        station.command_arm_joints(q_sent)
                    else:
                        last_hand, last_arm, _, _ = filt.apply(q_hand, (v[:3], DOWN), True, (obs.arm_pos, obs.arm_quat))
                        station.command_hand(last_hand)
                        station.command_arm(*last_arm)
                        sent = last_arm[0]
                    next_tick += dt
                station.step(min(dt, next_tick - station.t, 0.01))
            markers = []
            if args.ik:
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
            status[:] = [*pos, *quat, *station.arm_q(), float(np.rad2deg(station.hand_q()[wrist])),
                          ik_state["err"] if args.ik else 0.0]
            touched = ", ".join(sorted({b for b, _ in station.contacts}))
            contacts.value = touched.encode()[:511]
            time.sleep(0.01)
    flags[1] = 1
    ui.join(timeout=2)


if __name__ == "__main__":
    main()
