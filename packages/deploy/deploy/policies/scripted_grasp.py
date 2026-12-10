"""PointTrackPolicy with a hard-coded grasp and release (policy.grasp in station.yaml).

Phases (the current one is in Action.info["phase"], debug["phase"] and `note`, which policy_node shows as the
message "grasp: <note>"):
  approach   the trained policy runs, but only its wrist + knuckle predictions are used: the palm pose comes from the
             palm triangle (RobotHand.solve), the fingers are held at the recorded `open` posture; the flange command is
             shifted by grasp.approach_offset_m (base frame). When the grasp point (where the cube sat in the palm when
             the grasp was recorded, grasp_poses.yaml object_in_palm_m) is within grasp.trigger_m of the cube centroid
             (+ grasp.cube_offset_m), the policy pauses:
  pregrasp   scripted ("go to cube" for the palm): the palm turns to the grasp orientation (grasp.orientation: down =
             facing the table, fingers pointing as at the trigger; trigger = as it was) and moves so the cube is grasp.pregrasp_m further
             out of the palm (+y palm) than its grasp position, fingers open
  descend    the palm to the grasp position (cube at object_in_palm_m)
  close      fingers open -> `grasp` posture over grasp.close_s, then grasp.settle_s
  lift       the palm grasp.lift_m straight up
  transport  the policy runs again (fresh chunks; history kept), palm from wrist + knuckles, fingers held at `grasp`;
             the carried cube is never commanded lower than the box top + grasp.carry_clear_m
  release    as soon as the carried cube is over the box (inside its outline seen from above = the convex hull of the box
             points at Start, grown by grasp.release_margin_m; anywhere over it, an edge counts) and at least
             grasp.release_clear_m above the box top: the arm holds, fingers -> `open` over grasp.release_s
  retreat    the palm grasp.retreat_m up, then `finished` = True: policy_node stops (status idle, "grasp: done")
Scripted moves advance when the measured flange is within grasp.reach_tol_m of its command, or after
grasp.step_timeout_s (the arm controller can settle ~1 cm off). While scripted the wrist is held at the angle
RobotHand.free_wrist picks for the grasp orientation (retarget.wrist: free), else at its trigger angle.
Cube and box: the object slots picked at Start, by obj_id (grasp.cube_index / box_index); the cube centroid is frozen at
the trigger (the hand occludes it), the box centroid and top are taken at Start.
"""
from pathlib import Path

import numpy as np
import yaml

from deploy import config as cfg
from deploy.policies.base import Action
from deploy.policies.point_track import PointTrackPolicy
from kinematics import hand
from kinematics.hand_points import transform_points
from kinematics.transforms import matrix_to_quat, pose_to_matrix

PHASES = ["approach", "pregrasp", "descend", "close", "lift", "transport", "release", "retreat", "done"]


def load_postures(path):
    d = yaml.safe_load(Path(path).read_text())
    out = {}
    for name in ("open", "grasp"):
        if name not in d:
            raise ValueError(f"{path}: no {name!r} posture (record it with tools/read_hand_pose.py --name {name})")
        jd = d[name]["joints_deg"]
        out[name] = np.deg2rad(np.array([float(jd[j]) for j in hand.JOINT_NAMES]))
    obj = d["grasp"].get("object_in_palm_m")
    if obj is None:
        raise ValueError(f"{path}: 'grasp' has no object_in_palm_m (record it with the cube tracked)")
    return out, np.asarray(obj, dtype=np.float64)


def hull_2d(P):
    """Convex hull (counter-clockwise vertices) of 2D points, monotone chain."""
    P = sorted(set(map(tuple, np.round(np.asarray(P, dtype=np.float64), 5))))
    if len(P) < 3:
        return np.asarray(P)
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])   # noqa: E731
    lo, hi = [], []
    for p in P:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(P):
        while len(hi) >= 2 and cross(hi[-2], hi[-1], p) <= 0:
            hi.pop()
        hi.append(p)
    return np.asarray(lo[:-1] + hi[:-1])


def outline_distance(hull, p):
    """Signed distance (m) of p to a CCW convex polygon's edges: > 0 inside (to the nearest edge), < 0 outside
    (to the farthest edge line it is outside of)."""
    a, b = hull, np.roll(hull, -1, axis=0)
    e = b - a
    n = np.column_stack([-e[:, 1], e[:, 0]]) / np.linalg.norm(e, axis=1, keepdims=True)   # inward normals
    return float(((p - a) * n).sum(1).min())


class ScriptedGraspPolicy(PointTrackPolicy):
    def __init__(self, checkpoint, conf, core=None):
        super().__init__(checkpoint, conf, core=core)
        if self.k < 8:
            raise ValueError("ScriptedGraspPolicy needs an 8-keypoint model (the palm comes from wrist + knuckles)")
        g = conf["policy"].get("grasp") or {}
        self.post, self.obj_in_palm = load_postures(cfg.resolve(g.get("poses", "config/grasp_poses.yaml")))
        v = lambda key, d: np.asarray(g.get(key, d), dtype=np.float64)   # noqa: E731
        self.approach_offset, self.cube_offset = v("approach_offset_m", [0, 0, 0]), v("cube_offset_m", [0, 0, 0])
        f = lambda key, d: float(g.get(key, d))   # noqa: E731
        self.trigger_m, self.pregrasp_m, self.lift_m = f("trigger_m", 0.10), f("pregrasp_m", 0.04), f("lift_m", 0.08)
        self.close_s, self.settle_s, self.release_s = f("close_s", 1.0), f("settle_s", 0.5), f("release_s", 1.0)
        self.carry_clear, self.release_margin = f("carry_clear_m", 0.05), f("release_margin_m", 0.0)
        self.release_clear, self.retreat_m = f("release_clear_m", 0.02), f("retreat_m", 0.08)
        self.reach_tol, self.step_timeout = f("reach_tol_m", 0.012), f("step_timeout_s", 5.0)
        self.orientation = str(g.get("orientation", "down"))
        if self.orientation not in ("down", "trigger"):
            raise ValueError(f"policy.grasp.orientation must be down or trigger, not {self.orientation!r}")
        self.cube_index, self.box_index = int(g.get("cube_index", 0)), int(g.get("box_index", 1))
        self.phase, self.finished, self.note = "approach", False, None

    # --- state ----------------------------------------------------------------------------
    def reset(self, obs):
        super().reset(obs)
        ids = obs.objects.obj_id[self.slots]
        self.cube_mask, self.box_mask = ids == self.cube_index, ids == self.box_index
        if not self.cube_mask.any() or not self.box_mask.any():
            raise RuntimeError("the picked object slots miss the cube or the box")
        box = self.last_obj[self.box_mask]
        self.box_c = box.mean(0)
        self.box_hull = hull_2d(box[:, :2])
        self.box_top = float(np.percentile(box[:, 2], 90))
        self.phase, self.finished, self.note = "approach", False, "approach"
        self.cube_c = None
        self._set_phase("approach", obs)

    def _set_phase(self, phase, obs, note=None):
        self.phase, self.t_phase = phase, obs.t
        self.note = note or phase
        if phase == "done":
            self.finished = True

    def _observe(self, obs):
        """History for the model (also while scripted, so the policy resumes with the real recent motion)."""
        kp = self._keypoints(obs)
        obj, n = self._objects(obs)
        self.hand_hist.append(kp)
        self.obj_hist.append(obj)
        return n

    # --- geometry -------------------------------------------------------------------------
    def _palm_meas(self, obs):
        return self.robot.palm_pose(obs.arm_pos, obs.arm_quat, obs.hand_q)

    def _grasp_point(self, T_bp):
        return T_bp[:3, :3] @ self.obj_in_palm + T_bp[:3, 3]

    def _cube_now(self):
        return self.last_obj[self.cube_mask].mean(0) + self.cube_offset

    def _flange_for_palm(self, T_bp, wrist):
        T = T_bp @ np.linalg.inv(self.robot.flange_to_palm(wrist))
        return T[:3, 3].copy(), matrix_to_quat(T[:3, :3])

    def _grasp_orientation(self, R_now):
        """grasp.orientation: trigger = the palm's orientation at the trigger; down = palm facing straight down
        (palm +y = -z base), the fingers (palm +z) pointing where they point now, projected on the table."""
        if self.orientation == "trigger":
            return R_now.copy()
        y = np.array([0.0, 0.0, -1.0])
        z = R_now[:, 2] - R_now[:, 2] @ y * y
        if np.linalg.norm(z) < 1e-3:                     # fingers vertical: use the palm's x instead
            z = np.cross(R_now[:, 0], y)
        z /= np.linalg.norm(z)
        return np.column_stack([np.cross(y, z), y, z])

    def _palm_at(self, cube, out_m):
        """Palm pose (frozen orientation) that puts `cube` at object_in_palm_m + out_m along the palm normal."""
        T = np.eye(4)
        T[:3, :3] = self.R_grasp
        T[:3, 3] = cube - self.R_grasp @ (self.obj_in_palm + np.array([0.0, out_m, 0.0]))
        return T

    def _hand(self, posture, wrist):
        q = posture.copy()
        q[self.robot.wrist_index] = wrist
        return q

    def _reached(self, obs, pos):
        return (np.linalg.norm(obs.arm_pos - pos) < self.reach_tol or
                obs.t - self.t_phase > self.step_timeout)

    # --- policy ticks ---------------------------------------------------------------------
    def _policy_step(self, obs, fingers):
        """PointTrackPolicy.act, palm only: fingers replaced by `fingers` (wrist from the retargeting)."""
        act = super().act(obs)
        q = self._hand(fingers, act.hand_q[self.robot.wrist_index])
        self.q_cmd = q
        return act.arm_pos.copy(), act.arm_quat, q, act.info

    def act(self, obs):
        if obs.objects is None:
            raise RuntimeError("object points missing")
        T_bp = self._palm_meas(obs)
        g_meas = self._grasp_point(T_bp)
        info = {}
        if self.phase == "approach":
            pos, quat, q, info = self._policy_step(obs, self.post["open"])
            pos = pos + self.approach_offset
            dist = float(np.linalg.norm(g_meas - self._cube_now()))
            info = {**info, "cube_dist_mm": dist * 1e3}
            if dist < self.trigger_m:
                self.cube_c = self._cube_now()
                self.R_grasp = self._grasp_orientation(T_bp[:3, :3])
                self.wrist_s = (self.robot.free_wrist(self.R_grasp) if self.robot.R_flange_ref is not None
                                else float(obs.hand_q[self.robot.wrist_index]))
                self._set_phase("pregrasp", obs, f"pregrasp (cube {dist * 1e3:.0f} mm from the grasp point)")
        elif self.phase in ("transport",):
            pos, quat, q, info = self._policy_step(obs, self.post["grasp"])
            # keep the carried cube above the box top + carry_clear_m
            T_cmd = pose_to_matrix(pos, quat) @ self.robot.flange_to_palm(q[self.robot.wrist_index])
            floor = self.box_top + self.carry_clear
            gz = self._grasp_point(T_cmd)[2]
            if gz < floor:
                pos[2] += floor - gz
            inside = outline_distance(self.box_hull, g_meas[:2])     # > 0 inside the box outline
            info = {**info, "box_inside_mm": inside * 1e3,
                    "box_dz_mm": float((g_meas[2] - self.box_top) * 1e3)}
            if inside > -self.release_margin and g_meas[2] > self.box_top + self.release_clear:
                self.hold = (obs.arm_pos.copy(), obs.arm_quat.copy())
                self.wrist_s = float(obs.hand_q[self.robot.wrist_index])
                self._set_phase("release", obs)
        else:
            self._observe(obs)
            pos, quat, q = self._scripted(obs)
        self.debug["phase"] = float(PHASES.index(self.phase))
        info["phase"] = float(PHASES.index(self.phase))
        return Action(hand_q=q, arm_pos=pos, arm_quat=quat, info=info)

    def _scripted(self, obs):
        t = obs.t - self.t_phase
        ph = self.phase
        if ph in ("pregrasp", "descend"):
            T = self._palm_at(self.cube_c, self.pregrasp_m if ph == "pregrasp" else 0.0)
            pos, quat = self._flange_for_palm(T, self.wrist_s)
            q = self._hand(self.post["open"], self.wrist_s)
            if self._reached(obs, pos):
                self._set_phase("descend" if ph == "pregrasp" else "close", obs)
        elif ph == "close":
            pos, quat = self._flange_for_palm(self._palm_at(self.cube_c, 0.0), self.wrist_s)
            a = min(1.0, t / max(self.close_s, 1e-6))
            q = self._hand((1 - a) * self.post["open"] + a * self.post["grasp"], self.wrist_s)
            if t > self.close_s + self.settle_s:
                self._set_phase("lift", obs)
        elif ph == "lift":
            T = self._palm_at(self.cube_c, 0.0)
            T[2, 3] += self.lift_m
            pos, quat = self._flange_for_palm(T, self.wrist_s)
            q = self._hand(self.post["grasp"], self.wrist_s)
            if self._reached(obs, pos):
                self.ensembler.reset()               # the policy restarts from fresh chunks (history kept)
                self.ticks, self.last_chunk = 0, None
                self._set_phase("transport", obs)
        elif ph == "release":
            pos, quat = self.hold
            a = min(1.0, t / max(self.release_s, 1e-6))
            q = self._hand((1 - a) * self.post["grasp"] + a * self.post["open"], self.wrist_s)
            if t > self.release_s + self.settle_s:
                self._set_phase("retreat", obs)
        else:   # retreat / done
            pos = self.hold[0] + np.array([0.0, 0.0, self.retreat_m])
            quat = self.hold[1]
            q = self._hand(self.post["open"], self.wrist_s)
            if ph == "retreat" and self._reached(obs, pos):
                self._set_phase("done", obs)
        self.q_cmd = q
        self.debug = {"keypoints_now": transform_points(self.T_base_model, self.hand_hist[-1]),
                      "arm_pos": pos, "arm_quat": quat, "wrist_deg": float(np.degrees(self.wrist_s))}
        if self.cube_c is not None:
            self.debug["cube_c"] = self.cube_c
        return pos, quat, q
