"""Sliders standing in for the trained policy, to test the controller on the robot or in the sim.

The sliders say where the hand should be: the palm triangle's centre (x, y, z), roll and yaw about the base axes and
pitch about the palm's index-pinky axis (+ = fingertips down), all relative to the pose at Start, plus open/close.
From that the policy builds the 8 keypoints a trained model would output (5 fingertips, wrist, index/pinky knuckle:
the ORCA's own keypoints for an open/closed hand at that palm pose) and hands them to the same controller the trained
policy will use (hand_points.PalmTriangleHand: the wrist + knuckles move the arm + forearm + palm as one body, the
palm's pitch goes to the ORCA wrist first and the arm the rest, each finger is solved on its own). policy_node then
applies its usual safety filter (collision guard included) and Preview/Live rule, exactly as for a trained policy.

The window (its own process: Tk) also has the policy_node buttons (Preview, Live, Start, Stop) and, in the sim,
Recover arm (/sim/recover after a reflex). Select it with policy.plugin: deploy.policies.sliders:SliderPolicy.
"""
import multiprocessing as mp

import numpy as np

from deploy.policies.base import Action, Policy
from imitate_common import hand
from imitate_common.hand_points import PalmTriangleHand, RobotHand, orca_keypoints, transform_points
from imitate_common.urdf import axis_angle_matrix, rpy_matrix

FINGERS4 = ("index", "middle", "ring", "pinky")
CLOSE_S = 1.0          # open <-> closed over this time
N_VALUES = 6           # x, y, z, roll, pitch, yaw


def _posture(**deg):
    q = hand.NEUTRAL_RAD.copy()
    for name, v in deg.items():
        q[hand.JOINT_NAMES.index(name)] = np.deg2rad(v)
    return q


OPEN = _posture(thumb_cmc=0, thumb_abd=30, thumb_mcp=0, thumb_dip=0, **{f"{f}_abd": 0 for f in FINGERS4},
                **{f"{f}_mcp": 0 for f in FINGERS4}, **{f"{f}_pip": 0 for f in FINGERS4})
CLOSED = _posture(thumb_cmc=0, thumb_abd=30, thumb_mcp=70, thumb_dip=70, **{f"{f}_abd": 0 for f in FINGERS4},
                  **{f"{f}_mcp": 90 for f in FINGERS4}, **{f"{f}_pip": 90 for f in FINGERS4})


class SliderPolicy(Policy):
    def __init__(self, checkpoint, conf, window=True):
        super().__init__(checkpoint, conf)
        sc = (conf["policy"].get("sliders") or {})
        self.ctrl = PalmTriangleHand(conf["arm"]["T_flange_mount"], wrist_deg=sc.get("wrist_deg", -65.0))
        self.robot = RobotHand(conf["arm"]["T_flange_mount"])
        self.dt = 1.0 / float(conf["policy"]["hz"])
        ctx = mp.get_context("spawn")          # a fresh interpreter: no Tk/ROS state shared with policy_node
        self.values = ctx.Array("d", N_VALUES)
        self.flags = ctx.Array("i", [0, 0, 0])   # closed, sync (sliders <- values), started
        self.centre0 = np.zeros(3)
        self.ui = None
        if window:
            self.ui = ctx.Process(target=_window, args=(self.values, self.flags), daemon=True)
            self.ui.start()

    def reset(self, obs):
        """Start: the sliders' zero is the robot's current palm pose, the hand opens."""
        kp = self.robot.keypoints(obs.arm_pos, obs.arm_quat, obs.hand_q, human=False)
        T0 = self.ctrl.triangle_pose(kp)
        self.R0, self.centre0 = T0[:3, :3].copy(), T0[:3, 3].copy()
        self.values[:] = [*self.centre0, 0.0, 0.0, 0.0]
        self.flags[1] = 1                       # the window moves its sliders to these values
        self.flags[2] = 1
        self.close = 0.0
        self.q_cmd = np.asarray(obs.hand_q, dtype=np.float64).copy()

    def targets(self):
        """The 8 keypoints a trained policy would output for the slider pose (robot base frame)."""
        v = np.array(self.values[:])
        roll, pitch, yaw = np.deg2rad(v[3:6])
        R = rpy_matrix(roll, 0.0, yaw) @ self.R0 @ axis_angle_matrix(self.ctrl.pitch_axis, pitch)
        self.close = float(np.clip(self.close + (self.dt / CLOSE_S) * (1 if self.flags[0] else -1), 0.0, 1.0))
        q_hand = (1 - self.close) * OPEN + self.close * CLOSED
        T_tri = np.eye(4)
        T_tri[:3, :3], T_tri[:3, 3] = R, v[:3]
        T_palm = T_tri @ np.linalg.inv(self.ctrl.T_palm_tri)
        return transform_points(T_palm, orca_keypoints(q_hand, self.ctrl.model))

    def act(self, obs):
        kp = self.targets()
        pos, quat, q, err = self.ctrl.solve(kp, self.q_cmd)      # the controller, as for the trained policy
        self.q_cmd = q
        return Action(hand_q=q, arm_pos=pos, arm_quat=quat, keypoints=kp,
                      info={"ik_err_mm": float(np.nanmax(err) * 1e3), "wrist_deg": float(np.rad2deg(q[0])),
                            "close": self.close})


def _window(values, flags):
    """Tk window: the sliders, open/close, and the policy_node / sim buttons over ROS."""
    import json
    import tkinter as tk

    import rclpy
    from std_msgs.msg import String
    from std_srvs.srv import Trigger

    from deploy.ros_util import LATCHED_QOS
    from imitate_common import contract

    rclpy.init()
    node = rclpy.create_node("slider_window")
    cmd = node.create_publisher(String, contract.POLICY_COMMAND, 10)
    recover = node.create_client(Trigger, "/sim/recover")
    state = {"policy": {}, "metrics": {}, "sim": {}}
    node.create_subscription(String, contract.POLICY_STATE,
                             lambda m: state.__setitem__("policy", json.loads(m.data)), LATCHED_QOS)
    node.create_subscription(String, contract.POLICY_METRICS,
                             lambda m: state.__setitem__("metrics", json.loads(m.data)), 10)
    node.create_subscription(String, "/sim/state", lambda m: state.__setitem__("sim", json.loads(m.data)), LATCHED_QOS)

    root = tk.Tk()
    root.title("Policy sliders (8 keypoints -> palm controller)")
    bar = tk.Frame(root)
    bar.grid(row=0, column=0, columnspan=2, pady=6)
    for label in ("preview", "live", "start", "stop"):
        tk.Button(bar, text=label.capitalize(), width=8,
                  command=lambda c=label: cmd.publish(String(data=c))).pack(side="left", padx=2)

    def do_recover():
        if recover.service_is_ready():
            recover.call_async(Trigger.Request())

    tk.Button(bar, text="Recover arm (sim)", command=do_recover).pack(side="left", padx=8)
    rows = [("palm x (m)", 0.2, 0.8, 0.005), ("palm y (m)", -0.45, 0.45, 0.005), ("palm z (m)", -0.05, 0.7, 0.005),
            ("roll (deg)", -90, 90, 1.0), ("pitch (deg, + = fingertips down)", -60, 130, 1.0),
            ("yaw (deg)", -90, 90, 1.0)]
    sliders = []
    for i, (name, lo, hi, res) in enumerate(rows):
        tk.Label(root, text=name).grid(row=i + 1, column=0, sticky="w", padx=8)
        s = tk.Scale(root, from_=lo, to=hi, resolution=res, orient="horizontal", length=360, state="disabled")
        s.grid(row=i + 1, column=1, padx=8)
        sliders.append(s)
    hand_btn = tk.Button(root, text="Hand: OPEN  (click to close)", width=30)

    def toggle():
        flags[0] = 0 if flags[0] else 1
        hand_btn.config(text="Hand: CLOSED  (click to open)" if flags[0] else "Hand: OPEN  (click to close)")

    hand_btn.config(command=toggle)
    hand_btn.grid(row=len(rows) + 1, column=0, columnspan=2, pady=6)
    label = tk.Label(root, font=("monospace", 9), justify="left")
    label.grid(row=len(rows) + 2, column=0, columnspan=2, sticky="w", padx=8, pady=(0, 8))

    def poll():
        rclpy.spin_once(node, timeout_sec=0.0)
        if flags[1]:                          # Start: the sliders jump to the robot's pose
            for s, v in zip(sliders, values[:]):
                s.config(state="normal")
                s.set(v)
            flags[1] = 0
        elif flags[2]:
            for i, s in enumerate(sliders):
                values[i] = float(s.get())
        p, m, sim = state["policy"], state["metrics"], state["sim"]
        text = (f"policy: {p.get('status', '?')} ({p.get('mode', '?')})  {p.get('message', '')}\n"
                f"wrist {m.get('policy.wrist_deg', float('nan')):+.0f} deg, "
                f"finger IK {m.get('policy.ik_err_mm', float('nan')):.1f} mm, "
                f"arm clipped {m.get('arm_clip_mm', 0):.0f} mm\n"
                f"warnings: {'; '.join(m.get('warnings') or []) or '-'}\n")
        if sim:
            touched = ", ".join(sim.get("contacts", [])) or "nothing"
            text += f"sim: reflex {sim.get('reflex') or 'none'}; touched {touched}"
        if not flags[2]:
            text += "\nPress Live (the robot moves) or stay in Preview, then Start: the sliders unlock at its pose."
        label.config(text=text)
        root.after(30, poll)

    root.after(30, poll)
    root.mainloop()
    node.destroy_node()
    rclpy.try_shutdown()
