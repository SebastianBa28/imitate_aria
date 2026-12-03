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
"""
import numpy as np

from deploy.policies.base import Action
from deploy.policies.point_track import PointTrackPolicy
from imitate_common.hand_ik import HandIK
from imitate_common.hand_points import PalmTriangleHand, transform_points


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
        # the first GPU call takes > policy.stale_s (CUDA warm-up): do it now, not in the first tick after Start,
        # where it blocked policy_node long enough for the hand state to go stale (fault)
        for _ in range(2):
            self.core.predict(np.zeros((self.t_in, self.k, 3)), np.zeros((self.t_in, self.n_obj, 3)))

    def reset(self, obs):
        super().reset(obs)
        self.plan, self.target, self.wait_since = [], None, None

    def _predict(self):
        chunk = self.core.predict(np.stack(self.hand_hist), np.stack(self.obj_hist))
        return transform_points(self.T_base_model, chunk.reshape(-1, 3)).reshape(chunk.shape)

    def _next_target(self, t):
        """execute_steps > 0: (target, predicted this tick?, reach error m)."""
        reach = float("nan")
        if not self.plan and self.target is not None:      # the chunk is played: wait until the robot is there
            here = transform_points(self.T_base_model, self.hand_hist[-1])
            reach = float(np.linalg.norm(here - self.target, axis=1).mean())
            if self.wait_since is None:
                self.wait_since = t
            if reach > self.reach_tol and t - self.wait_since < self.reach_timeout:
                return self.target, False, reach
        predicted = not self.plan
        if predicted:
            self.plan, self.wait_since = list(self._predict()[:self.execute]), None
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
        else:
            self.ensembler.add(obs.t, self._predict(), self.dt)
            tau = obs.t + self.lookahead
            target = self.ensembler.query(tau)
            info["chunk_spread_mm"] = self.ensembler.spread(tau) * 1e3
        pos, quat, q, err = self.ctrl.solve(target, self.q_cmd)          # the palm controller
        self.q_cmd = q
        info.update({"ik_err_mm": float(np.nanmax(err) * 1e3), "obj_tracked": n_tracked, "wrist_deg": float(np.rad2deg(q[0])),
                "target_move_mm": float(np.linalg.norm(target[:5] - transform_points(self.T_base_model, self.hand_hist[-1][:5]),
                                                       axis=1).max() * 1e3)})
        return Action(hand_q=q, arm_pos=pos, arm_quat=quat, keypoints=target, info=info)
