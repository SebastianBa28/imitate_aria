"""Pick and place from one Aria demonstration: put the cube in the tray (policy.scripted in station.yaml, see
config/station_scripted.yaml).

method: aria   The motion comes from config/skill_aria.yaml (tools/extract_skill.py): how the palm is turned at the
               grasp, the direction it comes from, how high the cube is carried and where in the tray it is put, all
               relative to the cube or the tray. Each run places them on the cube and tray where they stand now.
method: fixed  The comparison: the flange waypoints of one successful run (config/fixed_waypoints.yaml, tools/
               trials.py nominal) replayed whatever the cube and tray do. Same phases, grasp, speeds and start pose;
               no look at the scene, so no lift check and no retry.
Not from the demonstration (the robot's own): the finger postures and where the cube sits between the fingers
(config/scripted_grasp.yaml), the speeds, the clearances.

The cube and tray poses come from the FoundationPose tracker's fixed slots (config/meshes/<object>_points.npy moved by
the pose, so a rigid fit gives the pose back). They are read in `locate`, before the arm moves, and not used again
except to check the grasp and, at the end, whether the cube is in the tray.

Phases (Action.info["phase"] = index in PHASES; `note` = what policy_node shows as "phase: <note>"):
  detect     arm held, hand open; asks the tracker to find the objects anew (`tracker_command`), waits for fresh poses
  locate     cube and tray poses averaged over locate_s, refused if they move or make no sense; then the plan
  rise       straight up to the travel height (only if the hand starts below it)
  above      the start of the approach, at the travel height
  descend    along the demonstrated approach direction, the cube to its place in the hand (object_in_palm_m)
  close      fingers `open` -> `grasp` + squeeze_deg
  lift       straight up to the travel height, then the check: has the tracked cube risen too?
               no  -> lower, reopen, back (to where the run started) and detect again: at most max_retries times, and
                      only while there is time left for another try (time_limit_s)
  transport  over the demonstrated place in the tray, at the travel height
  place      down to the demonstrated height, or as low as the hand stays clear of the tray
  release    fingers open
  retreat    straight up
  verify     wait verify_s, is the cube in the tray? Then `finished` (policy_node goes idle)

Adapting the demonstration to this robot (each run logs what was done, "plan" in the log):
  - the finger direction is taken from whichever cube face keeps it closest to finger_yaw_deg
  - the palm's tilt is used in full if the fingers clear table and tray, else reduced in steps down to palm-down
  - the approach is made at least min_approach_deg steep, so the fingers come down around the cube
  - every waypoint must lie in arm.workspace, else the next finger direction / tilt is tried
  - the cube's and the tray's rotation are used as tracked (the cube looks the same every 90 deg, the tray every 180)
Every arm move is a straight line with a smooth speed profile. A move ends when the measured flange is there
(reach_tol_m, reach_tol_deg); if it isn't within step_timeout_s after the profile's end the run stops with an error
(policy_node: status fault, the arm keeps its last target), it never carries on from the wrong place.
The real arm settles short of its command (friction: ~12 mm and ~7 deg median, up to 19 mm / 12 deg, measured
2026-12-11 on the sim2real branch). The moves that must be exact (PRECISE: down to the cube, into the tray) therefore
correct themselves once the profile has ended: every correct_every_s the command is pushed past the target by
correct_gain x the remaining error, up to max_correction_m / max_correction_deg, until the flange is within
precise_tol_m / precise_tol_deg. The other moves only need to get roughly there (reach_tol_*).
In preview nothing moves, so each move counts as done when its profile ends and the grasp check passes.
Each run adds a line to runs_file (JSON: method, outcome, duration, phase, retries, poses, plan); tools/trials.py.
"""
import json
import time
from pathlib import Path

import numpy as np
import yaml

from deploy import config as cfg
from deploy.policies.base import Action, Policy
from kinematics import hand
from kinematics.hand_points import RobotHand, _kabsch, orca_keypoints, transform_points
from kinematics.orca_kinematics import FINGERS
from kinematics.transforms import matrix_to_quat, quat_normalize, quat_to_matrix

PHASES = ("detect", "locate", "rise", "above", "descend", "close", "lift", "lower", "reopen", "back", "transport",
          "place", "release", "retreat", "verify", "done")
WAYPOINTS = ("above", "grasp", "lift", "over", "place")
PRECISE = ("descend", "place", "lower")                   # moves that correct for the arm settling short
FLEX = ("mcp", "pip", "dip")                              # joints that close a finger (positive = closing)


class RunFailed(RuntimeError):
    """Stops the run; policy_node shows the message."""


def load_hand(path, squeeze_deg, wrist_rad):
    """config/scripted_grasp.yaml -> ({"open", "grasp", "squeeze"}: 17 joints rad, object_in_palm_m)."""
    d = yaml.safe_load(Path(path).read_text())
    post = {}
    for name in ("open", "grasp"):
        jd = d[name]["joints_deg"]
        post[name] = np.deg2rad([float(jd.get(j, 0.0)) for j in hand.JOINT_NAMES])
    flex = np.array([j.endswith(FLEX) for j in hand.JOINT_NAMES])
    post["squeeze"] = post["grasp"] + flex * np.deg2rad(squeeze_deg)
    for q in post.values():
        q[hand.JOINT_NAMES.index("wrist")] = wrist_rad
    return {k: hand.clamp_rad(q) for k, q in post.items()}, np.asarray(d["object_in_palm_m"], dtype=np.float64)


def slerp(q0, q1, a):
    q0, q1 = quat_normalize(q0), quat_normalize(q1)
    d = float(q0 @ q1)
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        return quat_normalize(q0 + a * (q1 - q0))
    th = np.arccos(d)
    return (np.sin((1 - a) * th) * q0 + np.sin(a * th) * q1) / np.sin(th)


def rot_deg(q0, q1):
    return float(np.degrees(2 * np.arccos(np.clip(abs(quat_normalize(q0) @ quat_normalize(q1)), 0, 1))))


def rot_z(a):
    return np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])


def pose_yaw(T):
    return float(np.arctan2(T[1, 0], T[0, 0]))


def palm_rotation(yaw, pitch, roll=0.0):
    """Palm facing down, fingers pointing along `yaw` (base frame, rad) and `pitch` below the horizontal, then
    turned by `roll` about the fingers."""
    z = np.array([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)])
    x = np.array([np.sin(yaw), -np.cos(yaw), 0.0])
    return np.column_stack([x, np.cross(z, x), z]) @ rot_z(roll)


def rot_scale(R, s, max_rad=None):
    """The rotation R scaled to s times its angle (same axis), at most max_rad."""
    ang = float(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    if ang < 1e-9:
        return np.eye(3)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(ang))
    a = s * ang if max_rad is None else min(s * ang, max_rad)
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


class Move:
    """Straight flange move with a minimum-jerk profile (peak speed 1.875 x the mean; `speed` is the peak), plus a
    correction (off_p, off_R) added once the profile has ended, for an arm that settles short."""

    def __init__(self, t, start, goal, speed, speed_deg):
        self.t0, self.start, self.goal = t, start, goal
        self.T = 1.875 * max(np.linalg.norm(goal[0] - start[0]) / speed, rot_deg(start[1], goal[1]) / speed_deg, 0.1)
        self.off_p, self.off_R, self.t_corr = np.zeros(3), np.eye(3), t + self.T

    def at(self, t):
        u = np.clip((t - self.t0) / self.T, 0.0, 1.0)
        a = u ** 3 * (10 - 15 * u + 6 * u * u)
        p, q = self.start[0] + a * (self.goal[0] - self.start[0]), slerp(self.start[1], self.goal[1], a)
        return p + self.off_p, matrix_to_quat(self.off_R @ quat_to_matrix(q))

    def correct(self, t, pos, quat, gain, max_m, max_rad):
        """Push the command past the goal by gain x the measured error (capped)."""
        self.off_p = self.off_p + gain * (self.goal[0] - pos)
        n = np.linalg.norm(self.off_p)
        if n > max_m:
            self.off_p *= max_m / n
        R_err = quat_to_matrix(self.goal[1]) @ quat_to_matrix(quat).T
        self.off_R = rot_scale(rot_scale(R_err, gain) @ self.off_R, 1.0, max_rad)
        self.t_corr = t


class ScriptedPickPolicy(Policy):
    needs_object_points = True
    checks_objects_itself = True         # policy_node: object points may be missing or old, this policy copes

    def __init__(self, checkpoint, conf):
        super().__init__(checkpoint, conf)
        pc, vc = conf["policy"], conf["vision"]
        if vc.get("backend") != "foundationpose":
            raise ValueError("ScriptedPickPolicy needs vision.backend: foundationpose (it reads object poses)")
        s = self.s = pc["scripted"]
        wrist = np.deg2rad(pc["retarget"]["wrist_deg"])
        self.robot = RobotHand(conf["arm"]["T_flange_mount"], wrist_q=wrist)
        self.post, self.obj_in_palm = load_hand(cfg.resolve(s["hand_file"]), s["squeeze_deg"], wrist)
        mesh = cfg.resolve(vc["fp"]["mesh_dir"])
        names, counts = vc["fp"]["objects"], vc["n_points"]
        self.mesh = [np.load(mesh / f"{n}_points.npy").astype(np.float64) for n in names]
        if [len(m) for m in self.mesh] != list(counts):
            raise ValueError(f"mesh points {[len(m) for m in self.mesh]} != vision.n_points {counts}")
        self.cube_i, self.box_i = s["cube_index"], s["box_index"]
        # both meshes stand on z = 0, centred in x, y
        self.cube_half = self.mesh[self.cube_i].max(0)[2] / 2
        b = self.mesh[self.box_i]
        self.box_half, self.box_h = np.abs(b[:, :2]).max(0), float(b[:, 2].max())
        ws = conf["arm"]["workspace"]
        self.ws = np.array([ws["x"], ws["y"], ws["z"]], dtype=np.float64)
        self.method = s["method"]
        if self.method == "aria":
            k = self.skill = yaml.safe_load(cfg.resolve(s["skill_file"]).read_text())
            self.tilt = np.deg2rad([k["grasp"]["pitch_deg"], k["grasp"]["roll_deg"]])
            self.yaw_to_face = np.deg2rad(k["grasp"]["yaw_to_face_deg"])
            self.approach = np.asarray(k["grasp"]["approach_dir"], dtype=np.float64)
            lo = np.deg2rad(s["min_approach_deg"])            # at least this steep
            side = np.linalg.norm(self.approach[:2])
            if np.arctan2(self.approach[2], side) < lo:
                self.approach[:2] *= np.cos(lo) / max(side, 1e-9)
                self.approach[2] = np.sin(lo)
            self.approach /= np.linalg.norm(self.approach)
            self.lift_h, self.in_tray = k["lift"]["height_m"], np.asarray(k["place"]["cube_in_tray_m"], dtype=np.float64)
        elif self.method == "fixed":
            w = yaml.safe_load(cfg.resolve(s["waypoints_file"]).read_text())
            self.fixed = {n: (np.array(w[n][:3]), quat_normalize(w[n][3:])) for n in WAYPOINTS}
        else:
            raise ValueError(f"policy.scripted.method must be aria or fixed, not {self.method!r}")
        home = conf["arm"].get("home")
        self.home = None if home is None or not s["start_at_home"] else (np.array(home[:3]), quat_normalize(home[3:]))
        self.stale_s = float(vc.get("stale_s", 2.0))
        self.tracker_command = None      # policy_node sends this to the tracker and clears it
        # hand outline in the palm frame: every finger joint and tip, for the open hand and the closed one
        self.outline = np.concatenate([
            np.concatenate([self.robot.model.finger_points(f, q) for f in FINGERS]
                           + [orca_keypoints(q, self.robot.model)]) for q in self.post.values()])
        self.runs_file = cfg.resolve(s["runs_file"]) if s.get("runs_file") else None
        self.previewing = False          # set by policy_node before reset
        self.debug, self.note, self.finished, self.phase = {}, None, False, None

    # --- object poses -----------------------------------------------------------------------
    def _pose(self, obs, k):
        """4x4 pose of object k from its slots, or None if it isn't tracked now."""
        if obs.objects is None or obs.t - obs.objects.t > self.stale_s:
            return None
        P = obs.objects.xyz[obs.objects.obj_id == k].astype(np.float64)
        if len(P) != len(self.mesh[k]) or not np.isfinite(P).all():
            return None
        R, t = _kabsch(self.mesh[k], P)
        if np.linalg.norm(self.mesh[k] @ R.T + t - P, axis=1).max() > 0.003:
            return None                                   # not the rigid mesh: some other tracker's points
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, t
        return T

    def _centre(self, T):
        return T[:3, :3] @ np.array([0, 0, self.cube_half]) + T[:3, 3]

    # --- run --------------------------------------------------------------------------------
    def reset(self, obs):
        if obs.arm_pos is None:
            raise RuntimeError("needs the arm")
        if self.home is not None and not self.previewing:
            d, a = np.linalg.norm(obs.arm_pos - self.home[0]), rot_deg(obs.arm_quat, self.home[1])
            if d > 0.03 or a > 10:
                raise RuntimeError(f"the arm is {1e3 * d:.0f} mm / {a:.0f} deg from its start pose: press Home first")
        self.finished, self.retries = False, 0
        self.t_run = self.t_now = obs.t
        self.cube = self.box = self.plan = None
        self.start_pose = self.cmd = (obs.arm_pos.copy(), quat_normalize(obs.arm_quat))
        self.hand_from = self.hand_cmd = self.hand_to = self.post["open"]
        if self.method == "fixed":
            self.way = dict(self.fixed)
            self._go(obs)
        else:
            self._enter("detect", obs)

    def ended(self, why):
        """policy_node: the run was stopped from outside (Stop, or a fault that isn't ours)."""
        if self.phase not in (None, "done"):
            self._log("stopped", why)
            self.phase = None

    def _enter(self, phase, obs, goal=None, speed=None, note=None):
        """Start a phase; with a goal (flange pos, quat) it is an arm move."""
        self.phase, self.t_phase = phase, obs.t
        self.note = note or (f"{phase} (try {self.retries + 1})" if self.retries else phase)
        self.move = None
        if goal is not None:
            out = np.clip(goal[0], self.ws[:, 0], self.ws[:, 1]) - goal[0]
            if np.linalg.norm(out) > 1e-6:
                self._fail(f"{phase}: the arm would leave arm.workspace by {1e3 * np.linalg.norm(out):.0f} mm")
            self.move = Move(obs.t, self.cmd, goal, speed or self.s["speed_m_s"], self.s["speed_deg_s"])
        if phase == "detect":
            self.seen, self.tracker_command, self.t_detect = [], "init", obs.t

    def _fail(self, why):
        self._log("failed", why)
        phase, self.phase = self.phase, None
        raise RunFailed(f"{phase}: {why}" if not why.startswith(phase) else why)

    def _log(self, outcome, why=None):
        if self.runs_file is None or self.previewing:
            return
        rnd = lambda T: None if T is None else np.round(T, 4).tolist()   # noqa: E731
        skill = self.skill["source"] if self.method == "aria" else None
        line = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "method": self.method, "outcome": outcome,
                "duration_s": round(self.t_now - self.t_run, 1), "phase": self.phase, "why": why,
                "retries": self.retries, "cube": rnd(self.cube), "box": rnd(self.box), "plan": self.plan, "skill": skill}
        self.runs_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.runs_file, "a") as f:
            f.write(json.dumps(line) + "\n")

    # --- planning ---------------------------------------------------------------------------
    def _flange(self, R, point, obs):
        """Flange (pos, quat) that puts the hand's grasp point (object_in_palm_m) at `point`, palm rotation R, at
        the wrist's measured angle."""
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, point - R @ self.obj_in_palm
        F = T @ np.linalg.inv(self.robot.flange_to_palm(obs.hand_q[self.robot.wrist_index]))
        return F[:3, 3].copy(), matrix_to_quat(F[:3, :3])

    def _locate(self, obs):
        """Collect poses; when they are steady, plan. Fails after locate_timeout_s."""
        c, b = self._pose(obs, self.cube_i), self._pose(obs, self.box_i)
        fresh = obs.objects is not None and obs.objects.t > self.t_detect + self.s["detect_min_s"]
        if c is not None and b is not None and fresh and (not self.seen or obs.objects.t != self.seen[-1][0]):
            if not self.seen:
                self._enter("locate", obs)
            self.seen.append((obs.objects.t, c, b))
        recent = [x for x in self.seen if x[0] >= self.seen[-1][0] - self.s["locate_s"]]
        why = "the cube or the tray is not tracked"
        if len(recent) >= 5 and recent[-1][0] - self.seen[0][0] >= 0.9 * self.s["locate_s"]:
            C, B = np.array([x[1] for x in recent]), np.array([x[2] for x in recent])
            spread = 1e3 * max(np.ptp(X[:, :3, 3], axis=0).max() for X in (C, B))
            cube, box = C[-1].copy(), B[-1].copy()
            cube[:3, 3], box[:3, 3] = np.median(C[:, :3, 3], 0), np.median(B[:, :3, 3], 0)
            tilt = np.degrees(np.arccos(np.clip([cube[2, 2], box[2, 2]], -1, 1)))
            if spread > self.s["steady_mm"]:
                why = f"the cube or the tray is moving ({spread:.0f} mm)"
            elif tilt.max() > self.s["max_tilt_deg"]:
                why = f"cube or tray not standing flat (tilted {tilt.max():.0f} deg)"
            elif abs(cube[2, 3] - box[2, 3]) > self.s["max_height_diff_m"]:
                why = (f"cube and tray are not on the same table ({1e3 * (cube[2, 3] - box[2, 3]):.0f} mm): "
                       "Track objects again")
            elif self.s["table_z_m"] is not None and abs(cube[2, 3] - self.s["table_z_m"]) > self.s["max_height_diff_m"]:
                why = (f"the cube is tracked {1e3 * (cube[2, 3] - self.s['table_z_m']):+.0f} mm from the table: "
                       "Track objects again")
            elif self._in_box(self._centre(cube), box):
                why = "the cube is already in the tray"
            else:
                self.cube_z_tracked = self._centre(cube)[2]          # what the lift check compares with
                self.cube, self.box = self._on_table(cube, box)
                return self._plan(obs)
        if obs.t - self.t_phase > self.s["detect_timeout_s" if self.phase == "detect" else "locate_timeout_s"]:
            self._fail(why)

    def _on_table(self, cube, box):
        """Both poses standing upright on the table. The tracked cube sometimes sinks into the table (in the lab demos
        it reads ~11 mm below the box), which would send the fingers into it. Table height: table_z_m if measured,
        else the higher of the two undersides (erring upwards). x, y and yaw stay as tracked."""
        z = self.s["table_z_m"]
        z = max(cube[2, 3], box[2, 3]) if z is None else float(z)
        c = self._centre(cube)
        yaw = np.arctan2(cube[1, 0], cube[0, 0])
        cube = np.eye(4)
        cube[:2, :2] = [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
        cube[:3, 3] = [c[0], c[1], z]
        box = box.copy()
        box[2, 3] = max(box[2, 3], z)                         # its rim: never lower than tracked
        return cube, box

    def _in_box(self, p, box):
        return bool(np.all(np.abs((np.linalg.inv(box) @ np.append(p, 1.0))[:2]) < self.box_half))

    def _plan(self, obs):
        """Put the skill on the cube and tray: choose the finger direction and tilt, then the waypoints."""
        c = self._centre(self.cube)
        self.rim = self.box[2, 3] + self.box_h
        pref = np.deg2rad(self.s["finger_yaw_deg"])
        yaws = [pref + (pose_yaw(self.cube) + self.yaw_to_face - pref + k * np.pi / 2 + np.pi) % (2 * np.pi) - np.pi
                for k in range(4)]
        near = sorted((y for y in yaws if abs(y - pref) <= np.deg2rad(self.s["max_yaw_deg"])), key=lambda y: abs(y - pref))
        problems, why = [], None
        for yaw in near:
            for gain in (1.0, 0.75, 0.5, 0.25, 0.0):
                R = palm_rotation(yaw, *(gain * self.tilt))
                P = (self.outline - self.obj_in_palm) @ R.T           # about the grasp point
                why = self._blocked(P, c, R, obs) or self._waypoints(P, c, R, yaw, gain, obs)
                if why is None:
                    return self._go(obs)
            problems.append(f"{np.degrees(yaw):.0f} deg: {why}")
        self._fail("no way to pick the cube here (" + "; ".join(problems) + ")")

    def _waypoints(self, P, c, R, yaw, gain, obs):
        """The waypoints for this finger direction and tilt (self.way, self.plan), or why there are none."""
        low = min(P[:, 2].min(), -self.cube_half * 1.1)           # lowest of hand and carried cube, about the cube centre
        z = max(self.rim + self.s["carry_clear_m"] - low, c[2] + self.lift_h)
        away = rot_z(yaw) @ self.approach
        start = c + away * (z - c[2]) / away[2]                   # back along the approach, up to the travel height
        drop = (self.box @ np.append(self.in_tray, 1.0))[:3]
        tray = np.linalg.inv(self.box)
        z_drop = max(drop[2], self.box[2, 3] + self.cube_half + self.s["place_floor_m"])
        while z_drop < z:                                         # the demonstrated height, raised until clear
            Q = P + [drop[0], drop[1], z_drop]
            Q = Q[Q[:, 2] < self.rim + self.s["place_clear_m"]]
            walls = np.abs(transform_points(tray, Q)[:, :2]) < self.box_half - self.s["place_wall_m"]
            if np.all(walls) and np.all(Q[:, 2] > self.box[2, 3] + self.s["place_clear_m"]):
                break
            z_drop += 0.005
        points = {"above": start, "grasp": c, "lift": [c[0], c[1], z], "over": [drop[0], drop[1], z],
                  "place": [drop[0], drop[1], min(z_drop, z)]}
        way = {n: self._flange(R, np.asarray(p), obs) for n, p in points.items()}
        out = [n for n, (pos, _) in way.items() if np.any(pos < self.ws[:, 0]) or np.any(pos > self.ws[:, 1])]
        if out:
            return f"{', '.join(out)} outside arm.workspace"
        self.way = way
        self.plan = {"finger_yaw_deg": round(float(np.degrees(yaw)), 1), "tilt_used": gain,
                     "place_raised_mm": round(float(1e3 * (points["place"][2] - drop[2]))),
                     "cube_drop_mm": round(float(1e3 * (points["place"][2] - self.cube_half - self.box[2, 3]))),
                     "waypoints": {n: np.round(np.concatenate(w), 5).tolist() for n, w in self.way.items()}}
        return None

    def _go(self, obs):
        """Start moving along the waypoints."""
        above = self.way["above"]
        if self.cmd[0][2] < above[0][2] - 0.01:
            return self._enter("rise", obs, (np.array([*self.cmd[0][:2], above[0][2]]), self.cmd[1]))
        self._enter("above", obs, above)

    def _blocked(self, P, c, R, obs):
        """Why the hand (points P about the cube centre c) cannot grasp there, or None."""
        pts = P + c
        gap = pts[:, 2].min() - self.cube[2, 3]
        if gap < self.s["table_clear_m"]:
            return f"a finger would be {1e3 * gap:.0f} mm above the table"
        low = pts[pts[:, 2] < self.rim + 0.01]
        q = np.abs(transform_points(np.linalg.inv(self.box), low)[:, :2])
        if len(q) and np.any(np.all(q < self.box_half + self.s["box_clear_m"], axis=1)):
            return "the hand would hit the tray"
        pos = self._flange(R, c, obs)[0]
        if np.any(pos < self.ws[:, 0]) or np.any(pos > self.ws[:, 1]):
            return "outside arm.workspace"
        return None

    # --- tick -------------------------------------------------------------------------------
    def act(self, obs):
        t, s = obs.t - self.t_phase, self.s
        self.t_now = obs.t
        if self.move is not None:
            self.cmd = self.move.at(obs.t)
        ph = self.phase
        if ph in ("detect", "locate"):
            self._locate(obs)
        elif ph == "verify":
            if t > s["verify_s"]:
                self._finish(obs)
        elif ph in ("close", "reopen", "release"):
            T = s["close_s"] if ph == "close" else s["open_s"]
            a = min(1.0, t / T)
            self.hand_cmd = (1 - a) * self.hand_from + a * self.hand_to
            if t > T + s["settle_s"]:
                if ph == "close":
                    self._enter("lift", obs, self.way["lift"])
                elif ph == "reopen":
                    self._enter("back", obs, self._raised(self.cmd))
                else:
                    self._enter("retreat", obs, self._raised(self.cmd))
        elif ph != "done" and self._arrived(obs, t):
            self._next(obs)
        grip = float(np.degrees(np.abs(self.hand_cmd - obs.hand_q)[1:]).mean())   # fingers held off by the cube
        self.debug = {"arm_pos": self.cmd[0], "arm_quat": self.cmd[1], "phase": float(PHASES.index(self.phase))}
        corr = 0.0 if self.move is None else float(1e3 * np.linalg.norm(self.move.off_p))
        info = {"phase": float(PHASES.index(self.phase)), "retries": float(self.retries), "hand_err_deg": grip,
                "arm_correction_mm": corr,
                "arm_err_mm": float(1e3 * np.linalg.norm(obs.arm_pos - self.cmd[0]))}
        return Action(hand_q=self.hand_cmd.copy(), arm_pos=self.cmd[0].copy(), arm_quat=self.cmd[1].copy(), info=info)

    def _raised(self, pose):
        """Straight up by retreat_m (no higher than the workspace)."""
        pos = pose[0].copy()
        pos[2] = min(pos[2] + self.s["retreat_m"], self.ws[2, 1])
        return pos, pose[1]

    def _arrived(self, obs, t):
        m = self.move
        if t < m.T:
            return False
        if self.previewing:
            return True
        s, precise = self.s, self.phase in PRECISE
        dist, ang = np.linalg.norm(obs.arm_pos - m.goal[0]), rot_deg(obs.arm_quat, m.goal[1])
        if dist < s["precise_tol_m" if precise else "reach_tol_m"] and ang < s["precise_tol_deg" if precise else "reach_tol_deg"]:
            return True
        if precise and obs.t - m.t_corr >= s["correct_every_s"]:
            m.correct(obs.t, obs.arm_pos, obs.arm_quat, s["correct_gain"], s["max_correction_m"],
                      np.deg2rad(s["max_correction_deg"]))
        if t > m.T + self.s["step_timeout_s"]:
            self._fail(f"{self.phase}: the arm stopped {1e3 * dist:.0f} mm / {ang:.0f} deg from its target")
        return False

    def _grip(self, phase, obs, posture):
        self.hand_from, self.hand_to = self.hand_cmd, self.post[posture]
        self._enter(phase, obs)

    def _next(self, obs):
        ph, s = self.phase, self.s
        if ph == "rise":
            self._enter("above", obs, self.way["above"])
        elif ph == "above":
            self._enter("descend", obs, self.way["grasp"], s["slow_m_s"])
        elif ph == "descend":
            self._grip("close", obs, "squeeze")
        elif ph == "lift":
            if self._holding(obs):
                self._enter("transport", obs, self.way["over"])
            elif self.retries >= s["max_retries"]:
                self._fail(f"lift: the cube did not come up with the hand ({self.retries + 1} tries)")
            elif obs.t - self.t_run + s["retry_needs_s"] > s["time_limit_s"]:
                self._fail("lift: the cube did not come up with the hand, no time for another try")
            else:
                # lowered again first: if the check was wrong the cube is put down, not dropped
                self._enter("lower", obs, self.way["grasp"], s["slow_m_s"], "lower (the cube did not come up)")
        elif ph == "lower":
            self._grip("reopen", obs, "open")
        elif ph == "back":
            if self.move.goal is not self.start_pose:
                self._enter("back", obs, self.start_pose)
            else:
                self.retries += 1
                self._enter("detect", obs)
        elif ph == "transport":
            self._enter("place", obs, self.way["place"], s["slow_m_s"])
        elif ph == "place":
            self._grip("release", obs, "open")
        elif ph == "retreat":
            self._enter("verify", obs)

    def _holding(self, obs):
        if self.previewing or self.method == "fixed" or not self.s["check_lift"]:
            return True
        T = self._pose(obs, self.cube_i)
        rise = self.way["lift"][0][2] - self.way["grasp"][0][2]
        return T is not None and self._centre(T)[2] - self.cube_z_tracked > 0.5 * rise

    def _finish(self, obs):
        T = self._pose(obs, self.cube_i)
        inside = T is not None and self.box is not None and self._in_box(self._centre(T), self.box)
        outcome = ("preview" if self.previewing else "waypoints replayed" if self.method == "fixed" else
                   "cube in the tray" if inside else "cube not seen in the tray")
        self._log(outcome)
        self._enter("done", obs, note=f"done: {outcome}")
        self.finished = True
