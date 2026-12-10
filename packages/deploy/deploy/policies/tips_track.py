"""Fingertip-only trained policy (the FoundationPose "*_tips" models, 2026-12-10): 5 fingertips + 500 object points in,
30 future fingertip steps out; the palm and the arm follow from the fingertips.

Each tick (policy.hz):
  measured flange + hand joints -> palm pose -> the 5 fingertips at human size (TipsToOrca.tips_human)
  -> history of t_in ticks, with the object points (forward-filled when a slot is lost)
  -> every chunk.replan_every ticks: PolicyCore.predict -> TemporalEnsembler (window_s, k, ramp_s)
  -> target at t + lookahead_s -> TipsToOrca (A+B fingers, palm fitted to the 5 tips, free/fixed wrist)
  -> Action(hand_q, flange pose, keypoints = the 5 targets).
Config (station.yaml policy): model {module, keypoints: 5, ...}, checkpoint, hand_scale_file (default
packages/retarget/hand_scale.json), retarget {wrist: free|fixed, wrist_deg, iters, palm_follow, palm_max_step_deg, palm_max_tilt_deg}, chunk {replan_every, window_s,
k, ramp_s, lookahead_s}, table_z (for the below-table metric). A free wrist needs arm.home.
Info (per tick): tip_err_mm (IK), below_table_mm (lowest target tip under table_z, 0 = none), step_mm (largest target
tip move since the last tick), jerk_mm (largest second difference: jitter), plan_min_z_mm (lowest tip of the newest
chunk above table_z), replanned (1 on a prediction tick), wrist_deg.
"""
from collections import deque

import numpy as np

from deploy import config as cfg
from deploy.policies.base import Action, Policy
from deploy.policies.chunking import TemporalEnsembler
from imitate_common.tips_retarget import TipsToOrca, load_scaler


class TipsTrackPolicy(Policy):
    needs_object_points = True

    def __init__(self, checkpoint, conf):
        super().__init__(checkpoint, conf)
        from deploy.policies.core import PolicyCore      # torch only here

        pc = conf["policy"]
        mc = dict(pc.get("model") or {})
        mc.setdefault("keypoints", 5)
        if int(mc["keypoints"]) != 5:
            raise ValueError("TipsTrackPolicy runs fingertip models (policy.model.keypoints: 5)")
        self.core = PolicyCore(mc, checkpoint)
        rc = pc.get("retarget") or {}
        home = conf["arm"].get("home")
        scale_file = pc.get("hand_scale_file")
        self.retarget = TipsToOrca(conf["arm"]["T_flange_mount"],
                                   scaler=load_scaler(cfg.resolve(scale_file) if scale_file else None),
                                   wrist=str(rc.get("wrist", "free")), wrist_deg=float(rc.get("wrist_deg", -53.0)),
                                   wrist_ref_quat=None if home is None else np.asarray(home, float)[3:7],
                                   iters=int(rc.get("iters", 3)), palm_follow=float(rc.get("palm_follow", 0.3)),
                                   palm_max_step_deg=float(rc.get("palm_max_step_deg", 10.0)),
                                   palm_max_tilt_deg=float(rc.get("palm_max_tilt_deg", 40.0)))
        cc = pc.get("chunk") or {}
        self.dt = 1.0 / float(pc["hz"])
        self.replan_every = max(1, int(cc.get("replan_every", 1)))
        self.lookahead = float(cc.get("lookahead_s", self.dt))
        self.ensembler = TemporalEnsembler(cc.get("window_s", 1.0), cc.get("k", 0.5), cc.get("ramp_s", 0.0))
        self.table_z = float(pc.get("table_z", 0.0))
        self.reset(None)

    def set_chunk(self, replan_every=None, lookahead_s=None, window_s=None, k=None, ramp_s=None):
        """Change the chunk settings between runs (the sim window)."""
        if replan_every is not None:
            self.replan_every = max(1, int(replan_every))
        if lookahead_s is not None:
            self.lookahead = float(lookahead_s)
        e = self.ensembler
        e.window_s = e.window_s if window_s is None else float(window_s)
        e.k = e.k if k is None else float(k)
        e.ramp_s = e.ramp_s if ramp_s is None else float(ramp_s)

    def reset(self, obs):
        self.hist_tips, self.hist_obj = deque(maxlen=self.core.t_in), deque(maxlen=self.core.t_in)
        self.ensembler.reset()
        self.retarget.reset()
        self.last_obj = None
        self.q_cmd = None
        self.prev_targets = deque(maxlen=2)
        self.ticks = 0
        self.chunk = None            # the newest predicted chunk (t_out, 5, 3), for drawing

    def _objects(self, obs):
        xyz = np.asarray(obs.objects.xyz, dtype=np.float64)
        if self.last_obj is None:
            if not np.isfinite(xyz).all():
                raise RuntimeError("the first object points have NaN slots (nothing to forward-fill from)")
            self.last_obj = xyz.copy()
        ok = np.isfinite(xyz).all(1)
        self.last_obj[ok] = xyz[ok]
        return self.last_obj.copy()

    def act(self, obs):
        T_palm = self.retarget.palm_pose(obs.arm_pos, obs.arm_quat, obs.hand_q[0])
        if self.retarget.T_prev is None:                          # the palm-rotation constraint starts at the hand
            self.retarget.T_prev = T_palm.copy()
        tips = self.retarget.tips_human(T_palm, obs.hand_q)
        self.hist_tips.append(tips)
        self.hist_obj.append(self._objects(obs))
        while len(self.hist_tips) < self.core.t_in:              # first tick: the present repeated as the past
            self.hist_tips.appendleft(tips)
            self.hist_obj.appendleft(self.hist_obj[0])
        replanned = self.ticks % self.replan_every == 0
        if replanned:
            self.chunk = self.core.predict(np.stack(self.hist_tips), np.stack(self.hist_obj))
            self.ensembler.add(obs.t, self.chunk, self.dt)
        self.ticks += 1
        target = self.ensembler.query(obs.t + self.lookahead, now=obs.t)
        if target is None:                                       # past every chunk's end: hold the last one's end
            target = self.chunk[-1]
        out = self.retarget(target)
        self.q_cmd = out["q"]
        p = list(self.prev_targets)
        step = float(np.linalg.norm(target - p[-1], axis=1).max()) if p else 0.0
        jerk = float(np.linalg.norm(target - 2 * p[-1] + p[-2], axis=1).max()) if len(p) == 2 else 0.0
        self.prev_targets.append(target)
        info = {"tip_err_mm": float(out["tip_err"].max() * 1e3),
                "below_table_mm": float(max(0.0, self.table_z - target[:, 2].min()) * 1e3),
                "step_mm": step * 1e3, "jerk_mm": jerk * 1e3,
                "plan_min_z_mm": float((self.chunk[..., 2].min() - self.table_z) * 1e3),
                "replanned": float(replanned), "wrist_deg": float(np.degrees(out["wrist"]))}
        return Action(hand_q=out["q"], arm_pos=out["flange_pos"], arm_quat=out["flange_quat"], info=info,
                      keypoints=target)
