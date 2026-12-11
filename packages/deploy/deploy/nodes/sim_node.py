"""The MuJoCo simulation (packages/sim) standing in for the robot's hardware, on the real robot's topics.

Replaces, with the same topics, rates and message types:
- the Franka controller on the NUC: subscribes ARM_POSE_CMD (PoseStamped, frame "world"), publishes ARM_POSE
  (~30 Hz, frame "world") and ARM_JOINT_STATE (/paco/joint_states, right_joint1..7, 30 Hz). Cartesian impedance in
  the sim. Contacts (with itself, the table, the objects) and commands the arm cannot reach are logged in the terminal.
  Franka-style reflexes (self-collision, contact force, joint position/velocity limits: the arm stops until
  /sim/recover) only with station.yaml sim.reflexes: true.
- hand_node: subscribes HAND_COMMAND, publishes HAND_STATE (hand.state_hz), services HAND_ESTOP / HAND_TORQUE
  (torque off = the servos go limp and commands are dropped; torque on = hold the current pose, as rwr_system does).
- tracker_node (sim:objects): OBJECT_POINTS with the ground-truth points of the sim's objects: on every surface,
  always seen, or (sim.camera.enabled, or the setup window's camera) the points a virtual camera sees, sampled like
  the tracker samples them and NaN while hidden (packages/sim/sim/camera.py). /sim/camera (JSON {"on", "pos",
  "target", "hfov_deg"}, the setup window) moves it and samples again, as the tracker's init does.

Extra: /sim/state (latched JSON: reflex, contacts), services /sim/recover and /sim/reset (std_srvs/Trigger). The
viewer draws the policy's keypoint targets (POLICY_KEYPOINTS: green fingertips, blue wrist/knuckles).
Start pose: station.yaml `sim.start` = "palm_level" (the palm controller's level palm at `sim.palm_start`, ORCA wrist at
-65 deg; `sim.palm_start_quat` and `sim.objects` give another palm orientation and object placement, e.g. a demo's
first frame from packages/sim/episode_start.py) or the start_flange / start_quat parameters (flange pointing down).
Run on a ROS domain other than 7 (the pixi `sim` task uses 42): these are the real robot's topic names.

    python -m deploy.nodes.sim_node --ros-args -p viewer:=true [-p controls:=true]   # controls: the setup window
"""
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState, PointCloud2
from std_msgs.msg import String
from std_srvs.srv import SetBool, Trigger

from deploy import config as cfg
from deploy.ros_util import LATCHED_QOS, joint_state_msg, points_from_msg, points_msg, pose_from_msg, pose_msg
from imitate_common import contract, hand

SIM_ROOT = Path(__file__).resolve().parents[3] / "sim"
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))
from sim.robot import SimStation  # noqa: E402

from deploy.sim_controls import CAMERA_TOPIC, OBJECTS_TOPIC, SETUP_TOPIC, palm_rotation, palm_rpy  # noqa: E402


class SimNode(Node):
    def __init__(self):
        super().__init__("sim_node")
        self.conf = cfg.load()
        self.declare_parameter("viewer", False)
        self.declare_parameter("controls", False)
        self.declare_parameter("objects", True)
        self.declare_parameter("start_flange", [0.45, 0.0, 0.40])
        self.declare_parameter("start_quat", [1.0, 0.0, 0.0, 0.0])
        self.viewer_on = bool(self.get_parameter("viewer").value)
        objects = bool(self.get_parameter("objects").value)
        self.start = (np.array(self.get_parameter("start_flange").value, dtype=np.float64),
                      np.array(self.get_parameter("start_quat").value, dtype=np.float64))
        self.lock = threading.Lock()
        self.station = SimStation(self.conf, sim_conf=self._objects_conf() if objects else {"objects": []},
                                  start_flange=self.start[0], start_quat=self.start[1])
        self.objects = objects and len(self.station.obj_bodies) > 0
        self.station.reflexes = bool((self.conf.get("sim") or {}).get("reflexes", False))
        self.obj_names = list((self.conf.get("vision") or {}).get("prompts") or [])
        from sim.camera import SimCamera
        self.camera = SimCamera.from_conf(self.conf, self.station.info["z_table"])
        self.camera_msg = "off: points on every surface"
        self.camera_done = None          # id of the last /sim/camera request handled (/sim/state "camera_done")
        self.touching = set()
        self.off_since = None
        self.start_q = self._start_posture()
        if self.start_q is not None:
            self.station.reset(hand_q=self.start_q[1], q_arm=self.start_q[0])
        self.obj_start = None      # [(x, y, yaw deg), ...] from /sim/setup; None = where the model put them
        self.setup_msg = "start pose from the config"
        self.keypoints = None
        m = self.station.m
        self.hand_gains = (m.actuator_gainprm[self.station.hand_acts].copy(),
                           m.actuator_biasprm[self.station.hand_acts].copy())
        self.hand_on = True
        self.last_state = None
        self.reanchor = False      # reset moved the sim clock: re-sync it with the wall clock
        self._cam_pts = (0.0, None)   # (time, points) the viewer draws

        self.hand_pub = self.create_publisher(JointState, contract.HAND_STATE, 10)
        self.arm_pub = self.create_publisher(PoseStamped, contract.ARM_POSE, 10)
        self.arm_q_pub = self.create_publisher(JointState, contract.ARM_JOINT_STATE, 10)
        self.obj_pub = self.create_publisher(PointCloud2, contract.OBJECT_POINTS, 5) if self.objects else None
        self.state_pub = self.create_publisher(String, "/sim/state", LATCHED_QOS)
        self.create_subscription(JointState, contract.HAND_COMMAND, self.on_hand_cmd, 10)
        self.create_subscription(PoseStamped, contract.ARM_POSE_CMD, self.on_arm_cmd, 10)
        self.create_subscription(PointCloud2, contract.POLICY_KEYPOINTS,
                                 lambda m: setattr(self, "keypoints", points_from_msg(m)[0]), 5)
        self.create_service(SetBool, contract.HAND_ESTOP, self.on_estop)
        self.create_service(SetBool, contract.HAND_TORQUE, self.on_torque)
        self.create_service(Trigger, "/sim/recover", self.on_recover)
        self.create_service(Trigger, "/sim/reset", self.on_reset)
        self.create_subscription(String, SETUP_TOPIC, self.on_setup, 10)
        self.create_subscription(String, OBJECTS_TOPIC, self.on_objects, 10)
        self.create_subscription(String, CAMERA_TOPIC, self.on_camera, 10)
        if self.objects and ((self.conf.get("sim") or {}).get("camera") or {}).get("enabled"):
            self.station.set_camera(self.camera)
            self.sample_camera()
        # (period s, publisher): driven from the physics loop on the wall clock, not ROS timers, which the busy
        # physics thread delays (policy_node faults on observations older than 0.2 s, as it should)
        self.schedule = [(1.0 / self.conf["hand"]["state_hz"], self.publish_hand),
                         (1.0 / 30.0, self.publish_arm),                    # the NUC's measured rate
                         (0.5, self.publish_state),
                         (0.1, self.report)]
        if self.objects:
            self.schedule.append((0.1, self.publish_objects))
        self.get_logger().info(f"sim: arm at {self.start[0].tolist()}, objects {'on' if self.objects else 'off'}, "
                               f"viewer {'on' if self.viewer_on else 'off'}")

    def _objects_conf(self):
        """sim.objects (a list of {xy, yaw} in vision.prompts order, e.g. from packages/sim/episode_start.py) moves the
        default objects; None = the defaults in packages/sim/sim/model.py."""
        over = (self.conf.get("sim") or {}).get("objects")
        if not over:
            return None
        from sim.model import DEFAULTS

        return {"objects": [dict(d, **o) for d, o in zip(DEFAULTS["objects"], over)]}

    def _start_posture(self):
        """(arm q, hand q) for sim.start = palm_level, else None (start_flange / start_quat)."""
        sc = self.conf.get("sim") or {}
        if sc.get("start") != "palm_level":
            return None
        from imitate_common.collision import CollisionModel
        from imitate_common.hand_points import PalmTriangleHand
        from imitate_common.transforms import quat_to_matrix
        from sim.robot import arm_ik_natural

        wrist = float(sc.get("wrist_deg", -65.0))
        ph = PalmTriangleHand(self.conf["arm"]["T_flange_mount"], wrist_deg=wrist)
        T = np.eye(4)
        T[:3, :3] = [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]   # palm down, fingers forward (+x)
        if sc.get("palm_start_quat") is not None:                          # e.g. a demo's start (episode_start.py)
            T[:3, :3] = quat_to_matrix(sc["palm_start_quat"])
        elif sc.get("palm_start_rpy") is not None:
            T[:3, :3] = palm_rotation(*sc["palm_start_rpy"])
        T[:3, 3] = sc.get("palm_start", [0.55, 0.0, 0.30])
        wrist_q = ph.split_pitch(ph.pitch_from_triangle(T))[0]             # as the palm controller will command it
        q_hand = hand.NEUTRAL_RAD.copy()
        q_hand[hand.JOINT_NAMES.index("wrist")] = wrist_q
        guard = CollisionModel(self.conf["arm"]["T_flange_mount"], table_z=self.station.info["z_table"])
        q_arm, _, margin, clear = arm_ik_natural(*ph.flange_for(T, wrist_q), guard, q_hand)
        if q_arm is None:
            self.get_logger().error("sim.start palm_level: no arm posture reaches it; starting at start_flange")
            return None
        self.get_logger().info(f"sim: palm level at {[round(float(v), 3) for v in T[:3, 3]]}, {margin:.2f} rad from the "
                               f"arm's joint limits, {clear * 100:.1f} cm collision clearance")
        return q_arm, q_hand

    # --- inputs (what the real arm controller / hand_node receive) ----------------------------------------
    def on_arm_cmd(self, msg):
        if msg.header.frame_id != contract.ARM_FRAME:
            self.get_logger().warning(f"arm command in frame {msg.header.frame_id!r} ignored", throttle_duration_sec=2)
            return
        pos, quat = pose_from_msg(msg)
        with self.lock:
            self.station.command_arm(pos, quat)

    def on_hand_cmd(self, msg):
        if not self.hand_on:
            return
        q = hand.reorder(msg.name, msg.position)
        with self.lock:
            q = np.where(np.isfinite(q), q, self.station.d.ctrl[self.station.hand_acts])
            self.station.command_hand(q)

    def _set_hand_torque(self, on):
        st, m = self.station, self.station.m
        with self.lock:
            if on:
                m.actuator_gainprm[st.hand_acts], m.actuator_biasprm[st.hand_acts] = (g.copy() for g in self.hand_gains)
                st.d.ctrl[st.hand_acts] = st.hand_q()         # hold the current pose, no snap
            else:
                m.actuator_gainprm[st.hand_acts] = 0.0
                m.actuator_biasprm[st.hand_acts] = 0.0
            self.hand_on = on

    def on_estop(self, request, response):
        if request.data:
            self._set_hand_torque(False)
        response.success, response.message = True, "sim hand: torque off" if request.data else "no-op"
        return response

    def on_torque(self, request, response):
        self._set_hand_torque(bool(request.data))
        response.success, response.message = True, f"sim hand torque {'on' if request.data else 'off'}"
        return response

    def on_recover(self, request, response):
        with self.lock:
            was = self.station.reflex
            self.station.recover()
        response.success, response.message = True, f"recovered ({was or 'no reflex'})"
        return response

    def on_reset(self, request, response):
        with self.lock:
            self.station.reset(*self.start)
            if self.start_q is not None:
                self.station.reset(hand_q=self.start_q[1], q_arm=self.start_q[0])
            self._place_objects()
            self.reanchor = True
        self._set_hand_torque(True)
        self.sample_camera()
        response.success, response.message = True, "reset to the start pose"
        return response

    def on_setup(self, msg):
        """/sim/setup (the controls window): {"palm": [x, y, z], "rpy": [deg], "objects" (optional): [[x, y, yaw deg], ...]}:
        objects there, the arm in a posture holding the palm triangle at that pose (ORCA wrist as the palm controller
        would command it), at rest."""
        from imitate_common.collision import CollisionModel
        from imitate_common.hand_points import PalmTriangleHand
        from sim.robot import arm_ik_natural

        try:
            g = json.loads(msg.data)
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = palm_rotation(*g["rpy"]), g["palm"]
            ph = PalmTriangleHand(self.conf["arm"]["T_flange_mount"],
                                  wrist_deg=float((self.conf.get("sim") or {}).get("wrist_deg", -65.0)))
            wrist_q = ph.split_pitch(ph.pitch_from_triangle(T))[0]
            q_hand = hand.NEUTRAL_RAD.copy()
            q_hand[hand.JOINT_NAMES.index("wrist")] = wrist_q
            guard = CollisionModel(self.conf["arm"]["T_flange_mount"], table_z=self.station.info["z_table"])
            q_arm, _, margin, clear = arm_ik_natural(*ph.flange_for(T, wrist_q), guard, q_hand)
        except Exception as e:   # a bad message must not kill the sim
            self.setup_msg = f"setup failed: {e!r}"
            self.get_logger().error(self.setup_msg)
            return
        if g.get("objects") is not None:
            self.obj_start = [tuple(o) for o in g["objects"]]
        with self.lock:
            if q_arm is not None:
                self.start_q = (q_arm, q_hand)
                self.station.reset(hand_q=q_hand, q_arm=q_arm)
            self._place_objects()
            self.reanchor = True
        if q_arm is None:
            self.setup_msg = "objects placed; the arm cannot reach that palm pose (it stays where it was)"
            self.get_logger().warning(self.setup_msg)
        else:
            self.setup_msg = (f"placed; arm posture {margin:.2f} rad from its joint limits, "
                              f"{clear * 100:.1f} cm collision clearance" + ("  (tight)" if margin < 0.1 or clear < 0 else ""))
            self.get_logger().info(f"setup: {self.setup_msg}")

    def on_objects(self, msg):
        """/sim/objects (the setup window's map): [[x, y, yaw deg], ...], applied at once, the arm untouched."""
        try:
            objs = [tuple(float(v) for v in o) for o in json.loads(msg.data)]
        except Exception as e:
            self.get_logger().error(f"/sim/objects: {e!r}")
            return
        with self.lock:
            self.obj_start = objs
            self._place_objects()

    def on_camera(self, msg):
        """/sim/camera (the setup window): {"on": bool, "pos": [x, y, z], "target": [x, y], "hfov_deg": f, "id": any};
        on = the object points from that camera, sampled now from what it sees (the tracker's init). The previous
        points stay published until the new sample is in; /sim/state "camera_done" = the id of the last request
        handled (requests run in order)."""
        import copy

        try:
            g = json.loads(msg.data)
            cam = None
            if g.get("on"):
                cam = copy.copy(self.camera)             # a new camera: the current one keeps serving meanwhile
                cam.set(g["pos"], g["target"], float(g["hfov_deg"]))
        except Exception as e:
            self.get_logger().error(f"/sim/camera: {e!r}")
            return
        if cam is None:
            with self.lock:
                self.station.set_camera(None)
            self.camera_msg = "off: points on every surface"
        else:
            self.sample_camera(cam)
        self.camera_done = g.get("id")

    def sample_camera(self, cam=None):
        """Sample the slots of cam (default: the camera in use; none when it is off) from a copy of the scene, outside
        the physics lock (~0.7 s of ray casting at 960 x 540), then install camera and slots together: the points
        published meanwhile are the previous camera's, so they never go empty (the policy would refuse to start)."""
        import copy

        with self.lock:
            cam = cam or self.station.camera
            if cam is None:
                return
            d = copy.copy(self.station.d)
        slots = self.station.sample_slots(cam, d)
        with self.lock:
            self.station.camera, self.station.cam_slots = cam, slots
        self.camera = cam
        rep = slots.report
        self.camera_msg = (f"at {np.round(self.camera.pos, 2).tolist()}, aim {np.round(self.camera.target[:2], 2).tolist()}, "
                           f"FOV {self.camera.hfov:.0f} deg: " +
                           ", ".join(f"{(self.obj_names + ['?'] * 2)[k]} {o['sampled']}/{o['slots']} slots"
                                     for k, o in enumerate(rep["objects"])))
        self.get_logger().info(f"camera: {self.camera_msg}")

    def _place_objects(self):
        """Objects at self.obj_start (x, y, yaw deg), at rest on the table; nothing when unset. Under self.lock."""
        import mujoco

        if not self.obj_start:
            return
        st = self.station
        for b, (x, y, yaw) in zip(st.obj_bodies, self.obj_start):
            j = st.m.body_jntadr[b]
            qa, va = st.m.jnt_qposadr[j], st.m.jnt_dofadr[j]
            h = np.deg2rad(yaw) / 2
            st.d.qpos[qa:qa + 2] = x, y
            st.d.qpos[qa + 3:qa + 7] = np.cos(h), 0.0, 0.0, np.sin(h)
            st.d.qvel[va:va + 6] = 0.0
        mujoco.mj_forward(st.m, st.d)

    def controls_initial(self):
        """Slider values for the controls window: the current objects and start palm pose."""
        from imitate_common.hand_points import PalmTriangleHand

        st = self.station
        objs = []
        for pos, q in st.object_poses():
            objs.append([float(pos[0]), float(pos[1]), float(np.rad2deg(2 * np.arctan2(q[3], q[0])))])
        T = PalmTriangleHand.triangle_pose(st.keypoints())
        sc, mc = self.conf.get("sim") or {}, st.info["sim_conf"]
        from sim.camera import calib_presets
        camera = {"on": st.camera is not None, "params": self.camera.params(), "table_z": float(st.info["z_table"]),
                  "presets": calib_presets(self.conf, st.info["z_table"])}
        return {"objects": objs, "palm": [float(v) for v in T[:3, 3]], "rpy": palm_rpy(T[:3, :3]), "camera": camera,
                "default_palm": list(sc.get("palm_start", [0.50, 0.0, 0.30])),
                "default_rpy": list(sc.get("palm_start_rpy", [0.0, 0.0, 0.0])),
                "table": {"size": list(mc["table"]["size"]), "center": list(mc["table"]["center"])},
                "halves": [list(o["half"][:2]) for o in mc["objects"]], "chunk": self._chunk_presets(),
                "demos": self._demo_layouts()}

    def _demo_layouts(self):
        """For the window's map: the training demos' starts (sim.demo_layouts, a JSON of config/demo_layouts/), each
        with the palm orientation as the window's roll/pitch/yaw. [] when unset."""
        from imitate_common.transforms import quat_to_matrix

        path = (self.conf.get("sim") or {}).get("demo_layouts")
        if not path:
            return []
        demos = json.loads(cfg.resolve(path).read_text())["episodes"]
        for e in demos:
            e["palm_rpy"] = palm_rpy(quat_to_matrix(e["palm_start_quat"]))
        return demos

    def _chunk_presets(self):
        """For the window's chunk controls: the policy's current settings and the presets (config/sim_chunk_*.yaml)."""
        import yaml

        from deploy import config as cfg

        keys = ("execute_steps", "anchor_steps", "crossfade_steps", "slowdown")
        blank = dict(zip(keys, (0, 0, 0, 1.0)))
        presets = {"blend": blank}
        for path in sorted(cfg.resolve("config").glob("sim_chunk_*.yaml")):
            c = (yaml.safe_load(path.read_text()).get("policy") or {}).get("chunk") or {}
            presets[path.stem[len("sim_chunk_"):]] = {**blank, **{k: c[k] for k in keys if k in c}}
        now = (self.conf.get("policy") or {}).get("chunk") or {}
        return {"now": {**blank, **{k: now[k] for k in keys if k in now}}, "presets": presets}

    # --- outputs ------------------------------------------------------------------------------------------
    def stamp(self):
        return self.get_clock().now().to_msg()

    def publish_hand(self):
        with self.lock:
            q = self.station.hand_q()
        self.hand_pub.publish(joint_state_msg(self.stamp(), hand.JOINT_NAMES, q))

    def publish_arm(self):
        with self.lock:
            pos, quat = self.station.flange_pose()
            q, dq = self.station.arm_q(), self.station.d.qvel[self.station.arm.dofs].copy()
        stamp = self.stamp()
        self.arm_pub.publish(pose_msg(stamp, contract.ARM_FRAME, pos, quat))
        self.arm_q_pub.publish(joint_state_msg(stamp, contract.ARM_JOINT_NAMES, q, dq))

    def publish_objects(self):
        with self.lock:
            pts = self.station.object_points()
        self.obj_pub.publish(points_msg(self.stamp(), contract.ARM_FRAME, pts.xyz, pts.obj_id))

    def report(self):
        """Terminal messages: new contacts (with itself, the table, the objects) and an arm that cannot reach its
        command (more than 2 cm / 10 deg off for 0.5 s, or a joint at its limit)."""
        from imitate_common.transforms import quat_angle

        with self.lock:
            st = self.station
            now = st.active_contacts(self.obj_names)
            pos, quat = st.flange_pose()
            arm_mode = st.arm_mode
            target = st.arm.target
            q = st.arm_q()
            lo, hi = st._arm_lo, st._arm_hi
        for a, b in sorted(now - self.touching):
            if b == "table" or b in self.obj_names or b.startswith("obj_"):
                self.get_logger().info(f"contact: {a} / {b}")
            else:   # rclpy: one call site, one severity
                self.get_logger().error(f"self-collision: {a} / {b}")
        self.touching = now
        at_limit = [int(i) + 1 for i in np.nonzero(np.minimum(q - lo, hi - q) < 0.005)[0]]
        if at_limit:
            self.get_logger().warning(f"arm joint(s) {at_limit} at the limit", throttle_duration_sec=1.0)
        if arm_mode == "cartesian" and target is not None:
            from imitate_common.transforms import matrix_to_quat
            err = float(np.linalg.norm(target[0] - pos))
            rot = float(np.rad2deg(quat_angle(matrix_to_quat(target[1]), quat)))
            if err > 0.02 or rot > 10:
                self.off_since = self.off_since or time.monotonic()
                if time.monotonic() - self.off_since > 0.5:
                    self.get_logger().warning(f"arm cannot reach its command: {err * 1e3:.0f} mm / {rot:.0f} deg off",
                                              throttle_duration_sec=1.0)
            else:
                self.off_since = None

    def publish_state(self):
        with self.lock:
            st = self.station
            pts = st.object_points() if st.camera is not None else None
            seen = (", seen now: " + ", ".join(f"{int(np.isfinite(pts.xyz[pts.obj_id == k]).all(1).sum())}"
                                               for k in range(len(st.obj_bodies)))) if pts is not None else ""
            state = {"t": round(st.t, 2), "reflex": st.reflex, "hand_torque": self.hand_on, "setup": self.setup_msg,
                     "camera": self.camera_msg + seen, "camera_done": self.camera_done,
                     "objects": [[round(float(v), 4) for v in p] for p, _ in st.object_poses()],   # true centres
                     "contacts": sorted({f"{a} / {b}" for a, b in st.contacts}),
                     "self_contacts": sorted({f"{a} / {b}" for a, b in st.self_contacts})}
        if state["reflex"] and (self.last_state or {}).get("reflex") != state["reflex"]:
            self.get_logger().error(f"arm reflex: {state['reflex']} (arm stopped; call /sim/recover)")
        self.last_state = state
        self.state_pub.publish(String(data=json.dumps(state)))

    def _draw_keypoints(self, viewer):
        import mujoco

        from sim import camera as simcam

        scn, kp = viewer.user_scn, self.keypoints
        scn.ngeom = 0
        st = self.station
        if st.camera is not None:            # the camera, its view, the points it sees (published at 10 Hz)
            if time.perf_counter() - self._cam_pts[0] > 0.1:
                self._cam_pts = (time.perf_counter(), st.object_points().xyz)
            simcam.draw(scn, st.camera, self._cam_pts[1], mujoco, st.obj_id)
        if kp is None:
            return
        for i, p in enumerate(kp):
            if scn.ngeom >= scn.maxgeom or not np.all(np.isfinite(p)):
                continue
            rgba = (0.1, 0.9, 0.2, 0.9) if i < 5 else (0.2, 0.4, 1.0, 0.9)
            mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, [0.007, 0, 0], p.astype(float),
                                np.eye(3).reshape(9), np.asarray(rgba, np.float32))
            scn.ngeom += 1

    # --- physics, in step with the wall clock -------------------------------------------------------------
    def run(self):
        viewer = None
        if self.viewer_on:
            import mujoco.viewer
            viewer = mujoco.viewer.launch_passive(self.station.m, self.station.d)
        wall0, sim0 = time.perf_counter(), self.station.t
        due = [time.perf_counter()] * len(self.schedule)
        next_view = time.perf_counter()
        try:
            while rclpy.ok() and (viewer is None or viewer.is_running()):
                with self.lock:
                    if self.reanchor:
                        wall0, sim0, self.reanchor = time.perf_counter(), self.station.t, False
                    goal = sim0 + (time.perf_counter() - wall0)
                    if self.station.t < goal:
                        self.station.step(min(goal - self.station.t, 0.005))
                now = time.perf_counter()
                for i, (period, publish) in enumerate(self.schedule):
                    if now >= due[i]:
                        publish()
                        due[i] = max(due[i] + period, now - period)   # no burst after a stall
                if viewer is not None and now >= next_view:          # ~60 fps is plenty
                    with self.lock:
                        self._draw_keypoints(viewer)
                        viewer.sync()
                    next_view = now + 1 / 60
                time.sleep(0.0005)
        finally:
            if viewer is not None:
                viewer.close()


def main():
    rclpy.init()
    node = SimNode()
    # one ROS thread: rclpy's MultiThreadedExecutor starved the physics loop (publish gaps up to 320 ms under 10 Hz
    # commands, policy_node faulted on stale states); single-threaded: worst gap 11 ms
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spin = threading.Thread(target=executor.spin, daemon=True)
    spin.start()
    if node.get_parameter("controls").value:
        import multiprocessing as mp

        from deploy.sim_controls import window

        with node.lock:
            initial = node.controls_initial()
        mp.get_context("spawn").Process(target=window, args=(initial,), daemon=True).start()
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
