"""The trained point-track policy as a policy_node plugin.

Each tick (policy.hz, 10 = the rate the training data was tracked at):
  robot keypoints   = arm pose + measured joints -> FK (kinematics.hand_points.RobotHand.keypoints), in the
                      robot base frame, optionally sized like a human hand (policy.hand_scale)
  object points     = tracker_node's fused points (Observation.objects), the slots picked at Start, missing
                      ones forward-filled with their last position (as in training's clean())
  model             = the last t_in ticks of both -> t_out future keypoints (deploy/policies/core.py)
  target            = the chunks of the last chunk.window_s blended at t + chunk.lookahead_s (chunking.py)
  command           = keypoints -> palm pose from the palm triangle (wrist + knuckles) -> flange pose through
                      arm.T_flange_mount (bracket + adapter) at the measured wrist angle: the arm takes the palm's whole
                      orientation; the ORCA wrist stays fixed at retarget.wrist_deg; fingertips -> HandIK in that palm
                      frame (RobotHand.solve). 5-keypoint models keep the
                      current palm pose (the arm holds, only the fingers move).
                      retarget.ik_points: tips (8-keypoint models) = the flange and fingers from the 5 fingertip
                      targets only (RobotHand.solve_tips, retarget.tips_iters rounds), started every tick from the
                      palm the wrist/knuckle targets give (they only pick the solution, nothing carries over between
                      ticks); all = the palm triangle as above.
                      retarget.wrist: free = the ORCA wrist is not held at wrist_deg: each tick it takes the angle
                      (within its ROM) that keeps the flange orientation closest to arm.home's, i.e. wrist_deg at
                      home and the wrist takes palm rotation before the arm (RobotHand.free_wrist); fixed = always
                      wrist_deg.
policy_node then applies its usual clamps (hand ROMs, arm workspace).

The model's frame must be the robot base frame (a model trained on log.py --robot-frame data). The Nov 30
models were trained in an Aria world frame aligned to one reference episode: policy.model.frame must say
"robot", and a fixed T_model_base can be given for experiments, but the per-episode alignment is not ported.
"""
import time
from collections import deque

import numpy as np

from deploy.policies.base import Action, Policy
from deploy.policies.chunking import TemporalEnsembler
from kinematics import hand
from kinematics.hand_ik import HandIK
from kinematics.hand_points import HandScaler, RobotHand, orca_keypoints, transform_points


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
        self.t_out = int(mc.get("t_out", 30))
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
                                 "(set policy.model.allow_random_weights: true for plumbing tests only, never on the real robot)")
            from deploy.policies.core import PolicyCore   # torch only when the real model is used
            core = PolicyCore(mc, checkpoint, mc.get("device"))
        self.core = core
        hs = pc.get("hand_scale") or {}
        rc = pc.get("retarget") or {}
        scaler = HandScaler(hs.get("s_palm", 1.0), hs.get("s_finger", [1.0] * 5))
        self.human_scale = not scaler.identity
        wrist_mode = str(rc.get("wrist", "fixed"))
        if wrist_mode not in ("fixed", "free"):
            raise ValueError(f"policy.retarget.wrist must be fixed or free, not {wrist_mode!r}")
        home = conf["arm"].get("home")
        if wrist_mode == "free" and home is None:
            raise ValueError("policy.retarget.wrist: free needs arm.home (its flange orientation is the reference)")
        self.robot = RobotHand(conf["arm"]["T_flange_mount"], scaler=scaler,
                               ik=HandIK(posture_weight=rc.get("ik_posture_weight", 0.0)),
                               wrist_q=np.deg2rad(rc.get("wrist_deg", hand.NEUTRAL_DEG["wrist"])),
                               free_wrist_ref=None if wrist_mode == "fixed" else np.asarray(home, float)[3:7])
        self.ik_points = str(rc.get("ik_points", "all"))
        if self.ik_points not in ("all", "tips"):
            raise ValueError(f"policy.retarget.ik_points must be all or tips, not {self.ik_points!r}")
        self.tips_iters = int(rc.get("tips_iters", 2))
        cc = pc.get("chunk") or {}
        self.dt = 1.0 / float(pc["hz"])
        self.lookahead = float(cc.get("lookahead_s", self.dt))
        self.ensembler = TemporalEnsembler(cc.get("window_s", 1.0), cc.get("k", 0.5), cc.get("ramp_s", 0.0))
        # predict a new chunk every replan_every ticks (1 = every tick); in between the target keeps coming from the
        # chunks already predicted (same blending, same lookahead), while the history still records every tick
        self.replan_every = max(1, int(cc.get("replan_every", 1)))
        self.ticks = 0
        self.last_chunk = None
        self.slots = None
        self.debug = {}           # what the last act() computed (policy_node publishes it on POLICY_DEBUG)

    # --- helpers --------------------------------------------------------------------------
    def _retarget(self, target, obs):
        """Blended keypoint targets (K, 3), base frame -> (flange_pos, flange_quat, hand_q, tip errors)."""
        wrist = obs.hand_q[self.robot.wrist_index]
        if self.k < 8:
            T_palm = self.robot.palm_pose(obs.arm_pos, obs.arm_quat, obs.hand_q)
            return self.robot.solve(target, self.q_cmd, T_base_palm=T_palm, wrist_meas=wrist)
        if self.ik_points == "tips":
            q_ref = self.q_cmd if self.q_cmd is not None and np.isfinite(self.q_cmd).all() else hand.NEUTRAL_RAD
            T_init = (self.robot.triangle_pose(target) @
                      np.linalg.inv(self.robot.triangle_pose(orca_keypoints(q_ref, self.robot.model))) @
                      self.robot.palm_offset)
            pos, quat, q, err, _ = self.robot.solve_tips(target, self.q_cmd, T_init, wrist_meas=wrist,
                                                         iters=self.tips_iters)
            return pos, quat, q, err
        return self.robot.solve(target, self.q_cmd, wrist_meas=wrist)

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
        self.ticks, self.last_chunk = 0, None
        self.q_cmd = np.asarray(obs.hand_q, dtype=np.float64).copy()

    def act(self, obs):
        if obs.objects is None:
            raise RuntimeError("object points missing")
        kp = self._keypoints(obs)
        obj, n_valid = self._objects(obs)
        self.hand_hist.append(kp)
        self.obj_hist.append(obj)
        replan = self.ticks % self.replan_every == 0 or self.last_chunk is None
        self.ticks += 1
        infer_ms = 0.0
        if replan:
            t_pred = time.perf_counter()
            chunk = self.core.predict(np.stack(self.hand_hist), np.stack(self.obj_hist))
            infer_ms = 1e3 * (time.perf_counter() - t_pred)
            chunk = transform_points(self.T_base_model, chunk.reshape(-1, 3)).reshape(chunk.shape)
            self.ensembler.add(obs.t, chunk, self.dt)
            self.last_chunk = chunk
        chunk = self.last_chunk
        tau = obs.t + self.lookahead
        target = self.ensembler.query(tau, now=obs.t)
        if target is None:                      # past the end of every chunk (replan_every too long): hold its end
            target = chunk[-1]
        pos, quat, q, tip_err = self._retarget(target, obs)
        self.q_cmd = q
        self.debug = {"keypoints_now": transform_points(self.T_base_model, kp), "chunk": chunk, "target": target,
                      "arm_pos": pos, "arm_quat": quat, "wrist_deg": float(np.degrees(q[self.robot.wrist_index])),
                      "tip_err_mm": 1e3 * tip_err, "infer_ms": infer_ms, "n_obj_valid": n_valid}
        self.debug["replanned"] = float(replan)
        info = {"ik_err_mm": float(np.nanmax(tip_err) * 1e3), "obj_tracked": n_valid, "infer_ms": infer_ms,
                "replanned": float(replan),
                "chunk_spread_mm": self.ensembler.spread(tau) * 1e3,
                "target_move_mm": float(np.linalg.norm(target[:5] - self.debug["keypoints_now"][:5], axis=1).max() * 1e3)}
        return Action(hand_q=q, arm_pos=pos if self.k >= 8 else None, arm_quat=quat if self.k >= 8 else None, info=info)

    def home_action(self, obs, home_pos, home_quat, hand_q):
        """policy_node's `home`, through the same path as act(): a chunk of t_out identical home keypoints (the
        robot's keypoints at the home flange pose and hand_q) into the ensembler, then the blended target -> IK.
        Chunks from a policy run less than chunk.window_s ago blend out; otherwise the target is home at once.
        5-keypoint models can't move the arm: the palm is kept, like in act()."""
        if getattr(self, "q_cmd", None) is None:
            self.q_cmd = np.asarray(obs.hand_q, dtype=np.float64).copy()
        kp_home = self.robot.keypoints(home_pos, home_quat, hand_q, human=self.human_scale)[:self.k]   # base frame
        chunk = np.repeat(kp_home[None], self.t_out, axis=0)
        self.ensembler.add(obs.t, chunk, self.dt)
        target = self.ensembler.query(obs.t + self.lookahead)
        pos, quat, q, tip_err = self._retarget(target, obs)
        self.q_cmd = q
        info = {"ik_err_mm": float(np.nanmax(tip_err) * 1e3)}
        return Action(hand_q=q, arm_pos=pos if self.k >= 8 else None, arm_quat=quat if self.k >= 8 else None, info=info)
