"""The trained point-track policy as a policy_node plugin.

Each tick (policy.hz, 10 = the rate the training data was tracked at):
  robot keypoints   = arm pose + measured joints -> FK (imitate_common.hand_points.RobotHand.keypoints), in the
                      robot base frame, optionally sized like a human hand (policy.hand_scale)
  object points     = tracker_node's fused points (Observation.objects), the slots picked at Start, missing
                      ones forward-filled with their last position (as in training's clean())
  model             = the last t_in ticks of both -> t_out future keypoints (deploy/policies/core.py)
  target            = the chunks of the last chunk.window_s blended at t + chunk.lookahead_s (chunking.py)
  command           = keypoints -> palm pose (wrist + knuckles) -> flange pose through the hand mount, and
                      fingertips -> HandIK in that palm frame (RobotHand.solve). 5-keypoint models keep the
                      current palm pose (the arm holds, only the fingers move).
policy_node then applies its usual clamps, step limits and Preview/Live rule.

The model's frame must be the robot base frame (a model trained on log.py --robot-frame data). The Nov 30
models were trained in an Aria world frame aligned to one reference episode: policy.model.frame must say
"robot", and a fixed T_model_base can be given for experiments, but the per-episode alignment is not ported.
"""
from collections import deque

import numpy as np

from deploy.policies.base import Action, Policy
from deploy.policies.chunking import TemporalEnsembler
from imitate_common.hand_ik import HandIK
from imitate_common.hand_points import HandScaler, RobotHand, transform_points


class PointTrackPolicy(Policy):
    needs_object_points = True

    def __init__(self, checkpoint, conf, core=None):
        super().__init__(checkpoint, conf)
        pc = conf["policy"]
        mc = pc.get("model") or {}
        if not pc.get("uses_arm", True):
            raise ValueError("PointTrackPolicy needs the arm pose (policy.uses_arm: true): keypoints are in the robot frame")
        self.k = int(mc.get("keypoints", 8))
        self.t_in = int(mc.get("t_in", 10))
        self.n_obj = int(mc.get("n_obj_points", 500))
        self.seed = int(mc.get("seed", 0))
        frame = mc.get("frame", "robot")
        if frame != "robot":
            raise ValueError(f"policy.model.frame {frame!r}: only 'robot' is supported (retrain on --robot-frame data)")
        T = mc.get("T_model_base")
        self.T_model_base = np.eye(4) if T is None else np.asarray(T, dtype=np.float64)
        self.T_base_model = np.linalg.inv(self.T_model_base)
        self.min_valid = [int(v) for v in pc.get("min_valid", [1])]
        if core is None:
            if not checkpoint and not mc.get("allow_random_weights"):
                raise ValueError("policy.checkpoint is not set: PointTrackPolicy would run random weights "
                                 "(set policy.model.allow_random_weights: true for plumbing tests only, never Live)")
            from deploy.policies.core import PolicyCore   # torch only when the real model is used
            core = PolicyCore(mc, checkpoint, mc.get("device"))
        self.core = core
        hs = pc.get("hand_scale") or {}
        rc = pc.get("retarget") or {}
        scaler = HandScaler(hs.get("s_palm", 1.0), hs.get("s_finger", [1.0] * 5))
        self.human_scale = not scaler.identity
        self.robot = RobotHand(conf["arm"]["T_flange_mount"], scaler=scaler,
                               ik=HandIK(posture_weight=rc.get("ik_posture_weight", 0.0)),
                               wrist_q=np.deg2rad(rc.get("wrist_deg", 0.0)))
        cc = pc.get("chunk") or {}
        self.dt = 1.0 / float(pc["hz"])
        self.lookahead = float(cc.get("lookahead_s", self.dt))
        self.ensembler = TemporalEnsembler(cc.get("window_s", 1.0), cc.get("k", 0.5))
        self.slots = None

    # --- helpers --------------------------------------------------------------------------
    def _keypoints(self, obs):
        pts = self.robot.keypoints(obs.arm_pos, obs.arm_quat, obs.hand_q, human=self.human_scale)[:self.k]
        return transform_points(self.T_model_base, pts)

    def _objects(self, obs):
        xyz = obs.objects.xyz[self.slots]
        ok = np.isfinite(xyz).all(1)
        self.last_obj[ok] = xyz[ok]
        return transform_points(self.T_model_base, self.last_obj), int(ok.sum())

    # --- Policy interface -----------------------------------------------------------------
    def reset(self, obs):
        if obs.objects is None:
            raise RuntimeError("no object points: start tracking first (Track objects on the dashboard)")
        xyz, obj_id = obs.objects.xyz, obs.objects.obj_id
        valid = np.isfinite(xyz).all(1)
        for k, need in enumerate(self.min_valid):
            have = int(valid[obj_id == k].sum())
            if have < need:
                raise RuntimeError(f"object {k}: {have} tracked points, policy.min_valid needs {need}")
        good = np.nonzero(valid)[0]
        rng = np.random.default_rng(self.seed)
        self.slots = rng.choice(good, self.n_obj, replace=len(good) < self.n_obj)
        self.last_obj = xyz[self.slots].copy()
        kp = self._keypoints(obs)
        obj, _ = self._objects(obs)
        # training clamps the window to frame 0 at an episode's start: the first frame, repeated
        self.hand_hist = deque([kp] * self.t_in, maxlen=self.t_in)
        self.obj_hist = deque([obj] * self.t_in, maxlen=self.t_in)
        self.ensembler.reset()
        self.q_cmd = np.asarray(obs.hand_q, dtype=np.float64).copy()

    def act(self, obs):
        if obs.objects is None:
            raise RuntimeError("object points missing")
        self.hand_hist.append(self._keypoints(obs))
        self.obj_hist.append(self._objects(obs)[0])
        n_tracked = int(np.isfinite(obs.objects.xyz[self.slots]).all(1).sum())
        chunk = self.core.predict(np.stack(self.hand_hist), np.stack(self.obj_hist))
        chunk = transform_points(self.T_base_model, chunk.reshape(-1, 3)).reshape(chunk.shape)
        self.ensembler.add(obs.t, chunk, self.dt)
        tau = obs.t + self.lookahead
        target = self.ensembler.query(tau)
        T_palm = None if self.k >= 8 else self.robot.palm_pose(obs.arm_pos, obs.arm_quat, obs.hand_q)
        pos, quat, q, err = self.robot.solve(target, self.q_cmd, T_base_palm=T_palm)
        self.q_cmd = q
        info = {"ik_err_mm": float(np.nanmax(err) * 1e3), "obj_tracked": n_tracked,
                "chunk_spread_mm": self.ensembler.spread(tau) * 1e3,
                "target_move_mm": float(np.linalg.norm(target[:5] - transform_points(self.T_base_model, self.hand_hist[-1][:5]),
                                                       axis=1).max() * 1e3)}
        return Action(hand_q=q, arm_pos=pos if self.k >= 8 else None, arm_quat=quat if self.k >= 8 else None, info=info)
