"""The trained point-track policy driving the palm controller (hand_points.PalmTriangleHand) instead of RobotHand.solve.

Everything is PointTrackPolicy (deploy/policies/point_track.py): same model, keypoints, object slots, history and
chunk blending. Only the last step differs: the 8 predicted keypoints go to the controller tested with the sliders
(deploy/policies/sliders.py): the wrist + knuckles triangle moves arm + forearm + palm as one body, the ORCA wrist
holds policy.retarget.wrist_deg (-65 = palm level) and takes the palm's pitch first, the arm the rest, and each finger
is solved on its own from its fingertip. Needs an 8-keypoint model.

How the chunks are used (policy.chunk.execute_steps):
- 0 (as PointTrackPolicy): a new chunk every tick, the last chunk.window_s of chunks blended (chunking.py).
- n > 0: predict once, play the first n steps of that chunk one per tick with no model call, then hold the last one
  until the robot has reached it (mean keypoint error < chunk.reach_tol_m, or chunk.reach_timeout_s passed), and only
  then predict the next chunk from where the robot is. Replanning every tick fed the model a history made of its own
  one-step outputs and it drifted (rolled out from 14 demo starts with perfect execution, the fingertips got no closer
  to the cube than 19 cm (ours) / 31 cm (AINA) median, the human 3 cm; playing whole 3 s chunks: 6 / 7 cm).
  chunk.anchor_steps = m > 0: each new plan is shifted so its first step is the measured hand (per keypoint), the
  shift fading out linearly over m steps: the plan's first step is the model's guess (cm off the hand), and
  starting there made the hand jump at every replan. Metrics: plan_jump_mm = the model's first step vs the measured
  hand, plan_seam_mm = vs the previous target (both before anchoring, mean over keypoints).
  chunk.crossfade_steps = c > 0: each plan is execute_steps + c steps long; when its last c steps are left, the next
  plan is predicted at once and those c steps are blended into its first c (old weight falling linearly), so plans
  follow each other without a seam or a pause (no waiting until reached). A new plan every execute_steps ticks
  (x slowdown). plan_seam_mm = the new plan's first step vs the old plan's step for that tick.
  chunk.slowdown = s > 1: each new plan is resampled from the hand's position to play s times slower (linear between the model's steps), so longer plans stay within the arm's step limit (human-speed
  plans asked for more than arm.max_step_m per tick). The model then sees a slower hand in its history than in its
  demos.
Anchoring and slowdown shape every new plan (_shape), cross-faded ones too (before the blend), so the three options
combine freely.

policy.scripted_grasp.enabled (a test of the policy's arm motion alone): the arm follows the palm pose (wrist +
knuckles) of the predicted keypoints, the predicted fingertips are ignored. The fingers are scripted: open, then closing
over close_s once the cube's centre is within radius_m of where the fingertips of a half-closed hand meet, opening
again once the cube is over the tray. The model's input history gets the fingertips where it last asked them to be
(moved with the measured palm), so it sees its fingers obey. In the sim, sim.sticky_grasp makes a closed hand hold the
cube (the sim's physical grasp does not lift it yet).
"""
import numpy as np

from deploy.policies.base import Action
from deploy.policies.point_track import PointTrackPolicy
from imitate_common.hand_ik import HandIK
from imitate_common.hand_points import PalmTriangleHand, orca_keypoints, transform_points


class PalmTrackPolicy(PointTrackPolicy):
    def __init__(self, checkpoint, conf, core=None):
        super().__init__(checkpoint, conf, core=core)
        if self.k < 8:
            raise ValueError("PalmTrackPolicy needs an 8-keypoint model (wrist + knuckles give the palm)")
        rc = conf["policy"].get("retarget") or {}
        self.ctrl = PalmTriangleHand(conf["arm"]["T_flange_mount"], wrist_deg=rc.get("wrist_deg", -65.0),
                                     scaler=self.robot.scaler,
                                     ik=HandIK(posture_weight=rc.get("ik_posture_weight", 0.0)))
        cc = conf["policy"].get("chunk") or {}
        self.execute = int(cc.get("execute_steps", 0))
        self.reach_tol = float(cc.get("reach_tol_m", 0.015))
        self.reach_timeout = float(cc.get("reach_timeout_s", 1.0))
        self.anchor = int(cc.get("anchor_steps", 0))
        self.crossfade = int(cc.get("crossfade_steps", 0))
        self.slowdown = float(cc.get("slowdown", 1.0))
        gc = conf["policy"].get("scripted_grasp") or {}
        self.scripted = bool(gc.get("enabled", False))
        if self.scripted:
            from deploy.policies.sliders import CLOSED, OPEN

            self.open_q, self.closed_q = OPEN, CLOSED
            self.grasp_radius = float(gc.get("radius_m", 0.05))
            self.close_s = float(gc.get("close_s", 1.0))
            half = orca_keypoints(0.5 * OPEN + 0.5 * CLOSED, self.ctrl.model)[:5].mean(0)    # palm frame
            self.grasp_point = transform_points(np.linalg.inv(self.ctrl.T_palm_tri), half[None])[0]
        # the first GPU call takes > policy.stale_s (CUDA warm-up): do it now, not in the first tick after Start,
        # where it blocked policy_node long enough for the hand state to go stale (fault)
        for _ in range(2):
            self.core.predict(np.zeros((self.t_in, self.k, 3)), np.zeros((self.t_in, self.n_obj, 3)))

    CHUNK_KEYS = ("execute_steps", "anchor_steps", "crossfade_steps", "slowdown")

    def chunk_settings(self):
        return dict(zip(self.CHUNK_KEYS, (self.execute, self.anchor, self.crossfade, self.slowdown)))

    def set_chunk(self, c):
        """Change how plans are played (policy.chunk keys; missing ones keep their value). Call while not running."""
        unknown = set(c) - set(self.CHUNK_KEYS)
        if unknown:
            raise ValueError(f"unknown chunk settings {sorted(unknown)}: {', '.join(self.CHUNK_KEYS)}")
        c = {**self.chunk_settings(), **c}
        self.execute, self.anchor = max(0, int(c["execute_steps"])), max(0, int(c["anchor_steps"]))
        self.crossfade = min(max(0, int(c["crossfade_steps"])), 30 - self.execute)   # a plan is t_out = 30 steps
        self.slowdown = max(1.0, float(c["slowdown"]))
        return self.chunk_settings()

    def reset(self, obs):
        self.last_target, self.grip, self.phase = None, 0.0, "reach"     # before super(): it calls _keypoints
        super().reset(obs)
        self.plan, self.target, self.wait_since = [], None, None

    def _keypoints(self, obs):
        """Measured keypoints; with the scripted grasp the fingertips are the last target's, moved with the palm."""
        kp = super()._keypoints(obs)
        if not self.scripted or self.last_target is None:
            return kp
        here = transform_points(self.T_base_model, kp)
        T = self.ctrl.triangle_pose(here) @ np.linalg.inv(self.ctrl.triangle_pose(self.last_target))
        here[:5] = transform_points(T, self.last_target[:5])
        return transform_points(self.T_model_base, here)

    def _scripted_hand(self, obs, target):
        """Scripted grasp: (flange pos, quat, hand q) for the target's palm pose and the grasp phase."""
        xyz, ids = obs.objects.xyz, obs.objects.obj_id
        cube = np.nanmean(xyz[ids == 0], axis=0)
        here = transform_points(self.T_base_model, self.hand_hist[-1])
        grasp_point = transform_points(self.ctrl.triangle_pose(here), self.grasp_point[None])[0]
        if self.phase == "reach" and np.linalg.norm(grasp_point - cube) < self.grasp_radius:
            self.phase = "grasp"
        elif self.phase == "grasp" and self.grip >= 1.0:
            tray = xyz[ids == 1][:, :2]
            tray = tray[np.isfinite(tray).all(1)]
            lo, hi = np.percentile(tray, 10, axis=0), np.percentile(tray, 90, axis=0)
            if np.all((cube[:2] > lo) & (cube[:2] < hi)):
                self.phase = "release"
        self.grip = float(np.clip(self.grip + (self.dt / self.close_s) * (1 if self.phase == "grasp" else -1), 0, 1))
        T = self.ctrl.triangle_pose(target)
        wrist = self.ctrl.split_pitch(self.ctrl.pitch_from_triangle(T))[0]
        pos, quat = self.ctrl.flange_for(T, wrist)
        q = (1 - self.grip) * self.open_q + self.grip * self.closed_q
        q[0] = wrist
        return pos, quat, q, float(np.linalg.norm(grasp_point - cube))

    def _predict(self):
        chunk = self.core.predict(np.stack(self.hand_hist), np.stack(self.obj_hist))
        return transform_points(self.T_base_model, chunk.reshape(-1, 3)).reshape(chunk.shape)

    def _new_plan(self):
        """The first execute_steps steps of a new chunk, anchored to the measured hand (chunk.anchor_steps)."""
        plan = self._predict()[:self.execute + self.crossfade].copy()
        here = transform_points(self.T_base_model, self.hand_hist[-1])
        self.plan_info = {"plan_jump_mm": float(np.linalg.norm(plan[0] - here, axis=1).mean() * 1e3)}
        if self.target is not None:
            self.plan_info["plan_seam_mm"] = float(np.linalg.norm(plan[0] - self.target, axis=1).mean() * 1e3)
        return list(self._shape(plan, here))

    def _shape(self, plan, here):
        """A predicted plan anchored to the measured hand (chunk.anchor_steps), then slowed down (chunk.slowdown)."""
        if self.anchor > 0:
            w = np.clip(1.0 - np.arange(len(plan)) / self.anchor, 0.0, 1.0)     # 1 at the first step, 0 from step m
            plan = plan + w[:, None, None] * (here - plan[0])[None]
        if self.slowdown > 1.0:                 # from the hand (index 0) through the plan (1..n), s times slower
            pts = np.concatenate([here[None], plan])
            u = np.arange(1, int(np.ceil(len(plan) * self.slowdown)) + 1) / self.slowdown
            i = np.minimum(np.floor(u).astype(int), len(plan) - 1)
            f = (u - i)[:, None, None]
            plan = (1 - f) * pts[i] + f * pts[i + 1]
        return plan

    def _crossfade_plan(self):
        """The next plan, its first steps blended from the current plan's remaining ones (chunk.crossfade_steps)."""
        old = np.array(self.plan)
        new = self._predict()[:self.execute + self.crossfade].copy()
        here = transform_points(self.T_base_model, self.hand_hist[-1])
        self.plan_info = {"plan_jump_mm": float(np.linalg.norm(new[0] - here, axis=1).mean() * 1e3),
                          "plan_seam_mm": float(np.linalg.norm(new[0] - old[0], axis=1).mean() * 1e3)}
        new = self._shape(new, here)
        a = (np.arange(len(old)) + 1.0) / (len(old) + 1.0)                   # new plan's weight, rising
        new[:len(old)] = (1 - a)[:, None, None] * old + a[:, None, None] * new[:len(old)]
        return list(new)

    def _next_target(self, t):
        """execute_steps > 0: (target, predicted this tick?, reach error m)."""
        reach = float("nan")
        if self.crossfade > 0 and 0 < len(self.plan) <= self.crossfade:   # the overlap: predict the next plan now
            self.plan = self._crossfade_plan()
            self.target = self.plan.pop(0)
            return self.target, True, reach
        if not self.plan and self.target is not None:      # the chunk is played: wait until the robot is there
            here = transform_points(self.T_base_model, self.hand_hist[-1])
            reach = float(np.linalg.norm(here - self.target, axis=1).mean())
            if self.wait_since is None:
                self.wait_since = t
            if reach > self.reach_tol and t - self.wait_since < self.reach_timeout:
                return self.target, False, reach
        predicted = not self.plan
        if predicted:
            self.plan, self.wait_since = self._new_plan(), None
        self.target = self.plan.pop(0)
        return self.target, predicted, reach

    def act(self, obs):
        if obs.objects is None:
            raise RuntimeError("object points missing")
        self.hand_hist.append(self._keypoints(obs))
        self.obj_hist.append(self._objects(obs)[0])
        n_tracked = int(np.isfinite(obs.objects.xyz[self.slots]).all(1).sum())
        info = {}
        if self.execute > 0:
            target, predicted, reach = self._next_target(obs.t)
            info.update({"replanned": float(predicted), "plan_left": float(len(self.plan))})
            if np.isfinite(reach):
                info["reach_err_mm"] = reach * 1e3
            if predicted:
                info.update(self.plan_info)
        else:
            self.ensembler.add(obs.t, self._predict(), self.dt)
            tau = obs.t + self.lookahead
            target = self.ensembler.query(tau)
            info["chunk_spread_mm"] = self.ensembler.spread(tau) * 1e3
        self.last_target = np.asarray(target, dtype=np.float64).copy()
        if self.scripted:
            pos, quat, q, gap = self._scripted_hand(obs, target)
            err = np.zeros(5)
            info.update({"grasp_gap_mm": gap * 1e3, "grip": self.grip,
                         "phase": float(("reach", "grasp", "release").index(self.phase))})
        else:
            pos, quat, q, err = self.ctrl.solve(target, self.q_cmd)      # the palm controller
        self.q_cmd = q
        info.update({"ik_err_mm": float(np.nanmax(err) * 1e3), "obj_tracked": n_tracked, "wrist_deg": float(np.rad2deg(q[0])),
                "target_move_mm": float(np.linalg.norm(target[:5] - transform_points(self.T_base_model, self.hand_hist[-1][:5]),
                                                       axis=1).max() * 1e3)})
        return Action(hand_q=q, arm_pos=pos, arm_quat=quat, keypoints=target, info=info)
