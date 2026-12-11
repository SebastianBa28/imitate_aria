"""Fingertip-only trained policy (the FoundationPose "*_tips" models, 2026-12-10): 5 fingertips + 500 object points in,
30 future fingertip steps out; the palm and the arm follow from the fingertips.

Each tick (policy.hz):
  measured flange + hand joints -> palm pose -> the 5 fingertips at human size (TipsToOrca.tips_human)
  -> history of t_in ticks, with the object points (forward-filled when a slot is lost)
  -> every chunk.replan_every ticks: PolicyCore.predict -> TemporalEnsembler (window_s, k, ramp_s)
  -> target at t + lookahead_s -> TipsToOrca (A+B fingers, palm fitted to the 5 tips, free/fixed wrist)
  -> Action(hand_q, flange pose, keypoints = the 5 targets).
8-keypoint models (policy.model.keypoints: 8, "all8": tips + wrist + index / pinky knuckle) see and predict all 8 human
keypoints; the palm then comes from the predicted wrist + knuckles (TipsToOrca.solve8) instead of a fit to the tips.
Palm + grasp models (3: wrist + knuckles, with aina_fit.py's grasp head) give the palm the same way; the fingers go
from sliders.OPEN to CLOSED by the predicted grasp probability at the target time (info grasp_p). Which kind a
checkpoint is comes from its own metadata (aina_fit.py hands / hand_idx / grasp / obj_id).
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
from imitate_common.tips_retarget import TipsToOrca, keypoints_human, load_scaler


def _checkpoint_hands(checkpoint):
    """{"hands", "hand_idx", "grasp"} from an aina_fit.py checkpoint, or None (older checkpoints / no checkpoint)."""
    if not checkpoint:
        return None
    import torch
    try:
        sd = torch.load(cfg.resolve(checkpoint), map_location="cpu", weights_only=False)
    except Exception:  # noqa: BLE001  let PolicyCore report the real problem
        return None
    if isinstance(sd, dict) and "hand_idx" in sd:
        return {"hands": sd.get("hands"), "hand_idx": sd["hand_idx"], "grasp": bool(sd.get("grasp")),
                "obj_id": bool(sd.get("obj_id"))}
    return None


class TipsTrackPolicy(Policy):
    needs_object_points = True

    def __init__(self, checkpoint, conf):
        super().__init__(checkpoint, conf)
        from deploy.policies.core import PolicyCore      # torch only here

        pc = conf["policy"]
        mc = dict(pc.get("model") or {})
        mc.setdefault("keypoints", 5)
        meta = _checkpoint_hands(checkpoint)                     # aina_fit.py stores which hand points it trained on
        if meta is not None:
            idx = list(meta["hand_idx"])
            if idx not in (list(range(5)), list(range(8)), [5, 6, 7]):
                raise ValueError(f"{checkpoint}: hand points {meta.get('hands')} {idx}: TipsTrackPolicy runs the "
                                 "fingertips (0-4), all 8 keypoints or the palm (5-7)")
            if idx == [5, 6, 7] and not meta["grasp"]:
                raise ValueError(f"{checkpoint}: a palm model without a grasp head has nothing to drive the fingers")
            mc["keypoints"] = len(idx)
            mc["kwargs"] = {**(mc.get("kwargs") or {}), "grasp": meta["grasp"], "obj_id": meta["obj_id"]}
        self.k = int(mc["keypoints"])
        if self.k not in (3, 5, 8):
            raise ValueError("TipsTrackPolicy runs fingertip (5), all-8-keypoint (8) or palm + grasp (3) models, not "
                             f"policy.model.keypoints: {self.k}")
        # the keypoints the model sees and predicts, as rows of the 8 (KEYPOINT_NAMES order)
        self.rows = {3: slice(5, 8), 5: slice(0, 5), 8: slice(0, 8)}[self.k]
        if self.k == 3:                                          # palm + grasp: fingers between two postures
            from deploy.policies.sliders import CLOSED, OPEN
            self.open_q, self.closed_q = OPEN.copy(), CLOSED.copy()
        self.grasp_p = 0.0
        self.core = self._make_core(mc, checkpoint, PolicyCore)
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

    def _make_core(self, mc, checkpoint, PolicyCore):
        return PolicyCore(mc, checkpoint)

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
        tips = keypoints_human(T_palm, obs.hand_q, self.retarget.scaler, self.retarget.model)[self.rows]
        self.hist_tips.append(tips)
        self.hist_obj.append(self._objects(obs))
        while len(self.hist_tips) < self.core.t_in:              # first tick: the present repeated as the past
            self.hist_tips.appendleft(tips)
            self.hist_obj.appendleft(self.hist_obj[0])
        replanned = self.ticks % self.replan_every == 0
        if replanned:
            self.chunk = self.core.predict(np.stack(self.hist_tips), np.stack(self.hist_obj))
            if self.k == 3:                                      # grasp probability at the target time
                g = self.core.last_grasp
                self.grasp_p = float(g[min(len(g) - 1, max(0, int(round(self.lookahead / self.dt)) - 1))])
            self.ensembler.add(obs.t, self.chunk, self.dt)
        self.ticks += 1
        target = self.ensembler.query(obs.t + self.lookahead, now=obs.t)
        if target is None:                                       # past every chunk's end: hold the last one's end
            target = self.chunk[-1]
        if self.k == 3:
            out = self.retarget.solve_palm(target, self.open_q + self.grasp_p * (self.closed_q - self.open_q))
        else:
            out = self.retarget(target) if self.k == 5 else self.retarget.solve8(target)
        self.q_cmd = out["q"]
        p = list(self.prev_targets)
        step = float(np.linalg.norm(target - p[-1], axis=1).max()) if p else 0.0
        jerk = float(np.linalg.norm(target - 2 * p[-1] + p[-2], axis=1).max()) if len(p) == 2 else 0.0
        self.prev_targets.append(target)
        info = {"tip_err_mm": float(out["tip_err"].max() * 1e3),
                "below_table_mm": float(max(0.0, self.table_z - target[:min(self.k, 5), 2].min()) * 1e3),
                "grasp_p": self.grasp_p,
                "step_mm": step * 1e3, "jerk_mm": jerk * 1e3,
                "plan_min_z_mm": float((self.chunk[..., 2].min() - self.table_z) * 1e3),
                "replanned": float(replanned), "wrist_deg": float(np.degrees(out["wrist"])),
                "palm_fit_step_deg": float(self.retarget.last_clamp.get("fit_step_deg", 0.0)),
                "palm_step_clamped": float(self.retarget.last_clamp.get("step_clamped", False)),
                "palm_tilt_clamped": float(self.retarget.last_clamp.get("tilt_clamped", False))}
        return Action(hand_q=out["q"], arm_pos=out["flange_pos"], arm_quat=out["flange_quat"], info=info,
                      keypoints=target)


class _DemoCore:
    """Stands in for PolicyCore in ReplayPolicy: the "prediction" at tick k is the demo's next t_out frames."""

    def __init__(self, policy, frames, grasp, rows, t_in=10, t_out=30):
        self.policy, self.rows, self.t_in, self.t_out = policy, rows, t_in, t_out
        self.frames = np.asarray(frames, dtype=np.float64).reshape(len(frames), 8, 3)
        self.grasp = None if grasp is None else np.asarray(grasp, dtype=np.float64)
        self.last_grasp = None

    def predict(self, hand_hist, obj_hist):
        k = self.policy.ticks                                   # the tick this prediction is made at
        idx = np.clip(np.arange(k + 1, k + 1 + self.t_out), 0, len(self.frames) - 1)   # past the end: hold the last
        if self.grasp is not None:
            self.last_grasp = self.grasp[idx]
        return self.frames[idx][:, self.rows]


class ReplayPolicy(TipsTrackPolicy):
    """A recorded demo played back as if it were the policy's output (no model): each tick the "chunk" is the demo's
    next 30 frames from the current tick, so after the same ensembler, retargeting, arm and safety as a trained
    policy, the robot follows the human's hand at the recorded 10 Hz. policy.replay: {"frames": [24 numbers per
    frame: the 8 keypoints], "grasp": [0/1 per frame] or null, "hands": "all8" | "tips" | "palm"} (palm: the palm
    from the wrist + knuckles and the fingers closing on the recorded grasp flag, as the palm + grasp models).
    Frames without a tracked hand must have been filled by the caller."""

    def __init__(self, checkpoint, conf):
        import copy

        rp = conf["policy"]["replay"]
        hands = rp.get("hands", "all8")
        k = {"all8": 8, "tips": 5, "palm": 3}[hands]
        if k == 3 and rp.get("grasp") is None:
            raise ValueError("replay hands=palm needs the demo's grasp flags")
        conf = copy.deepcopy(conf)
        conf["policy"].setdefault("model", {})["keypoints"] = k
        self._replay = rp
        super().__init__(None, conf)

    def _make_core(self, mc, checkpoint, PolicyCore):
        return _DemoCore(self, self._replay["frames"], self._replay.get("grasp"), self.rows,
                         int(mc.get("t_in", 10)), int(mc.get("t_out", 30)))
