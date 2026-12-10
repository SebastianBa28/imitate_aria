"""The trained point-track policy as a policy_node plugin.

Each tick (policy.hz, 10 = the rate the training data was tracked at):
  robot keypoints   = arm pose + measured joints -> FK (kinematics.hand_points.RobotHand.keypoints), in the
                      robot base frame, optionally sized like a human hand (policy.hand_scale). Always the measured
                      hand, never the commanded targets, so the model sees where the hand really is.
  object points     = the tracker's points (Observation.objects). policy.model.object_slots: ordered = all of them,
                      in the tracker's order (the FoundationPose tracker's fixed mesh slots, 200 cube + 300 tray: the
                      layout the Dec 10 fingertip policies were trained on); random = n_obj_points picked at Start
                      among the valid ones (the CoTracker models). Missing ones forward-filled with their last
                      position (the model never saw NaN).
  model             = the last t_in ticks of both -> t_out future keypoints (deploy/policies/core.py)
  target            = policy.chunk.mode: player = play `execute` steps of each plan, anchored to the current
                      keypoints over `anchor` steps, the next plan cross-faded over `cross` steps (chunking.ChunkPlayer;
                      the fingertip policies' closed-loop setting 5/5/3); ensemble = every chunk of the last
                      window_s blended at t + lookahead_s (chunking.TemporalEnsembler)
  safety            = fingertip targets kept at least policy.safety.tip_floor_z (base frame z, m) high
  command (8 keypoints) = palm pose from the palm triangle (wrist + knuckles) -> flange pose through
                      arm.T_flange_mount at the measured wrist angle; ORCA wrist fixed at retarget.wrist_deg;
                      fingertips -> HandIK in that palm frame (RobotHand.solve).
  command (5 fingertips) = RobotHand.solve_tips: the palm follows the fingertip targets (Kabsch fit of the hand's
                      fingertips onto them, rotation limited to retarget.tips_max_rot_deg per tick), the fingers
                      solved in that palm frame; the arm moves (deploy_fingertip_policies.md section 5, option A).
                      retarget.fingers: human = the fingers by kinematics.retarget.HumanToOrca (from the
                      retarget/human-to-orca branch: human ranges, rest/smoothness pulls, thumb prior + curl);
                      plain = HandIK on the tips alone. hand_scale.file = the fitted human hand (knuckle-anchored
                      HandScaler): the model sees human-sized fingertips, targets are scaled back to the ORCA.
  grasp phases      = policy.carry: a pre-grasp detector on the cube points (fingertip centre within
                      pregrasp_centre_m of the cube centre and >= 3 tips within pregrasp_surface_m of its surface,
                      for pregrasp_ticks ticks; as in the closed-loop tests). attach: true = from then on the cube
                      points move rigidly with the palm (the data pipeline attaches the cube to the hand while
                      carried) until released (cube over the tray and the fingertips opened). Off by default.
policy_node then applies its usual clamps (hand ROMs, arm workspace).

The model's frame must be the robot base frame (policy.model.frame: robot); a fixed T_model_base can be given
for experiments.
"""
import time
from collections import deque

import numpy as np

from deploy.policies.base import Action, Policy
from deploy.policies.chunking import ChunkPlayer, TemporalEnsembler
from kinematics import hand
from kinematics.hand_ik import HandIK
from kinematics.hand_points import HandScaler, RobotHand, transform_points


class PointTrackPolicy(Policy):
    needs_object_points = True

    def __init__(self, checkpoint, conf, core=None):
        super().__init__(checkpoint, conf)
        pc = conf["policy"]
        mc = pc.get("model") or {}
        if not pc.get("uses_arm", True):
            raise ValueError("PointTrackPolicy needs the arm pose (policy.uses_arm: true): keypoints are in the robot frame")
        self.k = int(mc.get("keypoints", 8))
        if self.k not in (5, 8):
            raise ValueError(f"policy.model.keypoints {self.k}: 5 (fingertips) or 8 (+ wrist, knuckles)")
        self.t_in = int(mc.get("t_in", 10))
        self.t_out = int(mc.get("t_out", 30))
        self.n_obj = int(mc.get("n_obj_points", 500))
        self.seed = int(mc.get("seed", 0))
        self.object_slots = mc.get("object_slots", "random")
        if self.object_slots not in ("ordered", "random"):
            raise ValueError(f"policy.model.object_slots {self.object_slots!r}: ordered or random")
        frame = mc.get("frame", "robot")
        if frame != "robot":
            raise ValueError(f"policy.model.frame {frame!r}: only 'robot' is supported (retrain on --robot-frame data)")
        T = mc.get("T_model_base")
        self.T_model_base = np.eye(4) if T is None else np.asarray(T, dtype=np.float64)
        self.T_base_model = np.linalg.inv(self.T_model_base)
        self.min_valid = [int(v) for v in pc.get("min_valid", [1])]
        self.n_points = [int(n) for n in (conf.get("vision") or {}).get("n_points", [])]
        if core is None:
            if not checkpoint and not mc.get("allow_random_weights"):
                raise ValueError("policy.checkpoint is not set: PointTrackPolicy would run random weights "
                                 "(set policy.model.allow_random_weights: true for plumbing tests only, never on the real robot)")
            from deploy.policies.core import PolicyCore   # torch only when the real model is used
            core = PolicyCore(mc, checkpoint, mc.get("device"))
        self.core = core
        hs = pc.get("hand_scale") or {}
        rc = pc.get("retarget") or {}
        if hs.get("file"):        # fitted human hand (retarget branch): s_palm, s_finger, knuckles_human
            from deploy import config as cfg
            scaler = HandScaler.load(cfg.resolve(hs["file"]))
        else:
            scaler = HandScaler(hs.get("s_palm", 1.0), hs.get("s_finger", [1.0] * 5), knuckles_human=hs.get("knuckles_human"))
        self.human_scale = not scaler.identity
        self.robot = RobotHand(conf["arm"]["T_flange_mount"], scaler=scaler,
                               ik=HandIK(posture_weight=rc.get("ik_posture_weight", 0.0)),
                               wrist_q=np.deg2rad(rc.get("wrist_deg", hand.NEUTRAL_DEG["wrist"])))
        # fingers: human = kinematics.retarget.HumanToOrca (human ranges, rest/smoothness pulls, thumb prior + curl;
        # 5-fingertip models only); plain = HandIK on the fingertips alone
        self.fingers = rc.get("fingers", "plain")
        if self.fingers not in ("human", "plain"):
            raise ValueError(f"policy.retarget.fingers {self.fingers!r}: human or plain")
        self.h2o = None
        if self.fingers == "human" and self.k < 8:
            from deploy import config as cfg
            from kinematics.retarget import HumanToOrca, ThumbCurl, ThumbPrior, Weights
            wc = dict(rc.get("weights") or {})
            prior = ThumbPrior.load(cfg.resolve(rc["thumb_prior"])) if rc.get("thumb_prior") else None
            curl = ThumbCurl(**rc["thumb_curl"]) if isinstance(rc.get("thumb_curl"), dict) else \
                (ThumbCurl() if rc.get("thumb_curl", True) else None)
            self.h2o = HumanToOrca(scaler, Weights(**wc), human_rom=bool(rc.get("human_rom", True)),
                                   thumb_prior=prior, thumb_curl=curl)
        rot = rc.get("tips_max_rot_deg", 5.0)
        self.tips_max_rot = None if rot is None else np.deg2rad(float(rot))
        self.tips_iters = int(rc.get("tips_iters", 2))
        sc = pc.get("safety") or {}
        self.tip_floor_z = None if sc.get("tip_floor_z") is None else float(sc["tip_floor_z"])
        cc = pc.get("chunk") or {}
        self.dt = 1.0 / float(pc["hz"])
        self.mode = cc.get("mode", "ensemble")
        if self.mode not in ("ensemble", "player"):
            raise ValueError(f"policy.chunk.mode {self.mode!r}: ensemble or player")
        self.lookahead = float(cc.get("lookahead_s", self.dt))
        self.ensembler = TemporalEnsembler(cc.get("window_s", 1.0), cc.get("k", 0.5))
        self.player = ChunkPlayer(cc.get("execute", 5), cc.get("anchor", 5), cc.get("cross", 3))
        gc = pc.get("carry") or {}
        self.carry_attach = bool(gc.get("attach", False))
        self.pg_centre = float(gc.get("pregrasp_centre_m", 0.04))
        self.pg_surface = float(gc.get("pregrasp_surface_m", 0.015))
        self.pg_ticks = int(gc.get("pregrasp_ticks", 2))
        self.release_open = float(gc.get("release_open_ratio", 1.3))
        self.cube_id, self.tray_id = int(gc.get("cube_index", 0)), int(gc.get("tray_index", 1))
        self.slots = None
        self.q_cmd = None
        self.note = None          # carry phase, shown by policy_node
        self.debug = {}           # what the last act() computed (policy_node publishes it on POLICY_DEBUG)

    # --- helpers --------------------------------------------------------------------------
    def _keypoints(self, obs):
        pts = self.robot.keypoints(obs.arm_pos, obs.arm_quat, obs.hand_q, human=self.human_scale)[:self.k]
        return transform_points(self.T_model_base, pts)

    def _objects(self, obs):
        xyz = obs.objects.xyz[self.slots]
        ok = np.isfinite(xyz).all(1)
        self.last_obj[ok] = xyz[ok]
        return int(ok.sum())

    def _pick_slots(self, xyz, obj_id, valid):
        if self.object_slots == "ordered":
            if len(xyz) != self.n_obj:
                raise RuntimeError(f"object_slots ordered: the tracker publishes {len(xyz)} points, the model wants "
                                   f"{self.n_obj} (vision.n_points / policy.model.n_obj_points)")
            if self.n_points and sum(self.n_points) == self.n_obj:
                want = np.concatenate([np.full(n, k) for k, n in enumerate(self.n_points)])
                if not np.array_equal(np.asarray(obj_id), want):
                    raise RuntimeError(f"object_slots ordered: the tracker's object ids are not the slot layout "
                                       f"{self.n_points} (is the FoundationPose tracker running?)")
            if not valid.all():
                raise RuntimeError(f"object_slots ordered: {int((~valid).sum())} of {len(xyz)} object points missing "
                                   "at Start (an object not registered? send Track objects again)")
            return np.arange(self.n_obj)
        good = np.nonzero(valid)[0]
        rng = np.random.default_rng(self.seed)
        return rng.choice(good, self.n_obj, replace=len(good) < self.n_obj)

    def _floor(self, target):
        if self.tip_floor_z is not None and target is not None:
            target = np.array(target, dtype=np.float64)
            target[:5, 2] = np.maximum(target[:5, 2], self.tip_floor_z)
        return target

    def _carry(self, obs, tips_now, T_palm):
        """Pre-grasp detection, and (carry.attach) the cube points held rigidly in the palm while carried.
        -> pregrasp flag, carry phase."""
        cube = self.obj_id_slots == self.cube_id
        if not cube.any():
            return False, "none"
        if self.attached is not None:
            T_palm_cube, open0 = self.attached
            self.last_obj[cube] = transform_points(T_palm @ T_palm_cube, self.cube_in_palm)
            centre = self.last_obj[cube].mean(0)
            spread = float(np.linalg.norm(tips_now - tips_now.mean(0), axis=1).mean())
            tray = self.obj_id_slots == self.tray_id
            over_tray = False
            if tray.any():
                lo, hi = self.last_obj[tray, :2].min(0), self.last_obj[tray, :2].max(0)
                over_tray = bool(np.all(centre[:2] > lo) and np.all(centre[:2] < hi))
            if over_tray and spread > self.release_open * open0:
                self.attached = None
                return False, "released"
            return False, "carry"
        pts = self.last_obj[cube]
        centre = pts.mean(0)
        d_surf = np.min(np.linalg.norm(tips_now[:, None] - pts[None], axis=-1), axis=1)
        pre = np.linalg.norm(tips_now.mean(0) - centre) <= self.pg_centre and int((d_surf <= self.pg_surface).sum()) >= 3
        self.pg_count = self.pg_count + 1 if pre else 0
        if self.pg_count >= self.pg_ticks:
            if self.carry_attach:
                self.cube_in_palm = transform_points(np.linalg.inv(T_palm), pts)
                spread = float(np.linalg.norm(tips_now - tips_now.mean(0), axis=1).mean())
                self.attached = (np.eye(4), spread)
                return True, "attach"
            return True, "pregrasp"
        return False, "approach"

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
        self.slots = self._pick_slots(xyz, obj_id, valid)
        self.obj_id_slots = np.asarray(obj_id)[self.slots]
        self.last_obj = xyz[self.slots].copy()
        self._objects(obs)
        kp = self._keypoints(obs)
        obj = transform_points(self.T_model_base, self.last_obj)
        # training clamps the window to frame 0 at an episode's start: the first frame, repeated
        self.hand_hist = deque([kp] * self.t_in, maxlen=self.t_in)
        self.obj_hist = deque([obj] * self.t_in, maxlen=self.t_in)
        self.ensembler.reset()
        self.player.reset()
        self.q_cmd = np.asarray(obs.hand_q, dtype=np.float64).copy()
        self.attached, self.pg_count, self.cube_in_palm = None, 0, None
        if self.h2o is not None:          # smoothness starts from the measured fingers, not the last run
            self.h2o.q_prev = np.clip(self.q_cmd, self.h2o.ik.lower, self.h2o.ik.upper)
        self.note = None

    def act(self, obs):
        if obs.objects is None:
            raise RuntimeError("object points missing")
        T_palm = self.robot.palm_pose(obs.arm_pos, obs.arm_quat, obs.hand_q)
        kp_base = self.robot.keypoints(obs.arm_pos, obs.arm_quat, obs.hand_q, human=self.human_scale)
        n_valid = self._objects(obs)
        pregrasp, phase = self._carry(obs, kp_base[:5], T_palm)
        kp = transform_points(self.T_model_base, kp_base[:self.k])
        self.hand_hist.append(kp)
        self.obj_hist.append(transform_points(self.T_model_base, self.last_obj))
        infer_ms, chunk = 0.0, None
        if self.mode == "ensemble" or self.player.need_plan():
            t_pred = time.perf_counter()
            chunk = self.core.predict(np.stack(self.hand_hist), np.stack(self.obj_hist))
            infer_ms = 1e3 * (time.perf_counter() - t_pred)
            chunk = transform_points(self.T_base_model, chunk.reshape(-1, 3)).reshape(chunk.shape)
        if self.mode == "ensemble":
            self.ensembler.add(obs.t, chunk, self.dt)
            tau = obs.t + self.lookahead
            target = self.ensembler.query(tau)
            spread = self.ensembler.spread(tau)
            plan = chunk
        else:
            if chunk is not None:
                self.player.add(chunk, kp_base[:self.k])
            plan = self.player.remaining()
            target = self.player.step()
            spread = 0.0
        target = self._floor(target)
        wrist_meas = obs.hand_q[self.robot.wrist_index]
        rot_deg = 0.0
        if self.k >= 8:
            pos, quat, q, tip_err = self.robot.solve(target, self.q_cmd, wrist_meas=wrist_meas)
        else:
            pos, quat, q, tip_err, _, rot = self.robot.solve_tips(target, self.q_cmd, T_palm, wrist_meas=wrist_meas,
                                                                  iters=self.tips_iters, max_rot_rad=self.tips_max_rot,
                                                                  retarget=self.h2o)
            rot_deg = float(np.degrees(rot))
        self.q_cmd = q
        self.debug = {"keypoints_now": kp_base[:self.k], "chunk": plan, "target": target,
                      "arm_pos": pos, "arm_quat": quat, "wrist_deg": float(np.degrees(q[self.robot.wrist_index])),
                      "tip_err_mm": 1e3 * tip_err, "infer_ms": infer_ms, "n_obj_valid": n_valid,
                      "pregrasp": float(pregrasp), "attached": float(self.attached is not None)}
        self.note = phase
        info = {"ik_err_mm": float(np.nanmax(tip_err) * 1e3), "obj_tracked": n_valid, "infer_ms": infer_ms,
                "chunk_spread_mm": spread * 1e3, "palm_rot_deg": rot_deg, "pregrasp": float(pregrasp),
                "attached": float(self.attached is not None),
                "target_move_mm": float(np.linalg.norm(target[:5] - kp_base[:5], axis=1).max() * 1e3)}
        return Action(hand_q=q, arm_pos=pos, arm_quat=quat, info=info)

    def home_action(self, obs, home_pos, home_quat, hand_q):
        """policy_node's `home`. 8 keypoints: through the same path as act() (a chunk of t_out identical home
        keypoints into the ensembler, so a policy run's chunks blend out). 5 fingertips: the home flange pose and
        hand_q directly (a fingertip-only fit can't reproduce a palm pose exactly)."""
        if self.q_cmd is None:
            self.q_cmd = np.asarray(obs.hand_q, dtype=np.float64).copy()
        if self.k < 8 or self.mode == "player":
            self.q_cmd = np.asarray(hand_q, dtype=np.float64).copy()
            return Action(hand_q=self.q_cmd, arm_pos=np.asarray(home_pos, np.float64),
                          arm_quat=np.asarray(home_quat, np.float64), info={"ik_err_mm": 0.0})
        kp_home = self.robot.keypoints(home_pos, home_quat, hand_q, human=self.human_scale)[:self.k]   # base frame
        chunk = np.repeat(kp_home[None], self.t_out, axis=0)
        self.ensembler.add(obs.t, chunk, self.dt)
        target = self.ensembler.query(obs.t + self.lookahead)
        pos, quat, q, tip_err = self.robot.solve(target, self.q_cmd, wrist_meas=obs.hand_q[self.robot.wrist_index])
        self.q_cmd = q
        return Action(hand_q=q, arm_pos=pos, arm_quat=quat, info={"ik_err_mm": float(np.nanmax(tip_err) * 1e3)})
