"""5 human fingertips <-> the mounted ORCA (numpy only): retargeting for policies that see and predict fingertips only
(the FoundationPose "*_tips" models, 2026-12-10).

    tips_human(T_base_palm, q)        robot state -> the 5 fingertips at human size, base frame (the policy's input)
    TipsToOrca()(targets)             5 predicted fingertips -> palm pose + 17 joints (the policy's output)

TipsToOrca: the palm pose is not predicted, so it is fitted to the tips. First the palm that puts the previous
solution's fingertips onto the targets (Kabsch), then alternate (a) the fingers for the targets in that palm frame with HumanToOrca's A+B (retarget.py: human-like
ranges, rest/smoothness pulls, ThumbPrior + ThumbCurl; it gets the 8 keypoints = the 5 targets + the human wrist and
knuckles of that palm, so its palm frame is this one) and (b) the rigid palm pose that puts the hand's human-sized
fingertips at those joints onto the targets (Kabsch on 5 points), until the palm moves < tol or `iters` rounds (the
idea of origin/control's RobotHand.solve_tips, with A+B for the fingers). The input side uses the same human-sized
fingertips (orca_to_human), so a hand already at the targets stays put.

The palm's rotation is constrained (palm_follow, palm_max_step_deg, palm_max_tilt_deg): 5 fingertips pin it down
badly, curling or spreading the fingers changes their shape and a rigid fit reads that as the palm turning (on the
104 FoundationPose demos, the human tips alone imply up to 175 deg between frames while the palm from wrist +
knuckles turned at most 31 deg, p95 8.5; in the sim the unconstrained fit flipped the ORCA palm-up). So each tick the
rotation moves from the previous palm only a share (palm_follow) of the way to the fitted one, at most
palm_max_step_deg, and the palm normal stays within palm_max_tilt_deg of facing the table (the demos: within ~31);
the position always follows the tips, and the fingers take what the rotation does not.

Wrist (as origin/control's retarget.wrist): "free" = the ORCA wrist takes the angle (within its ROM) that keeps the
flange orientation closest to a reference (arm.home's), so the wrist takes palm rotation before the arm; "fixed" =
always wrist_deg. The flange then sits at T_base_palm @ inv(flange_to_palm(T_flange_mount, wrist)).
"""
import json
from pathlib import Path

import numpy as np

from . import hand
from .hand_points import HandScaler, flange_to_palm, palm_from_keypoints, transform_points
from .orca_kinematics import OrcaHand
from .retarget import HumanToOrca, ThumbCurl, ThumbPrior, Weights, orca_to_human
from .transforms import matrix_to_quat, pose_to_matrix, quat_to_matrix

RETARGET_DIR = Path(__file__).resolve().parents[2] / "retarget"     # packages/retarget: hand_scale.json, thumb_prior.json
_WRIST_I = hand.JOINT_NAMES.index("wrist")


def kabsch(A, B):
    """4x4 T minimising sum |T a - b|^2 over corresponding rows of A, B (N, 3)."""
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    T = np.eye(4)
    T[:3, :3] = Vt.T @ D @ U.T
    T[:3, 3] = cb - T[:3, :3] @ ca
    return T


def _exp(w):
    """Rotation matrix of the rotation vector w (Rodrigues)."""
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def _log(R):
    """Rotation vector of the rotation matrix R."""
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    th = np.arccos(c)
    if th < 1e-9:
        return np.zeros(3)
    if th > np.pi - 1e-6:                                   # 180 deg: the axis from R + I
        k = np.sqrt(np.clip((np.diag(R) + 1) / 2, 0, None))
        i = int(np.argmax(k))
        k = (R[:, i] + np.eye(3)[i]) / np.linalg.norm(R[:, i] + np.eye(3)[i])
        return k * th
    return th / (2 * np.sin(th)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def load_scaler(path=None, model=None):
    """HandScaler from a hand_scale.json (retarget/report.py --save-scale); default packages/retarget/hand_scale.json."""
    d = json.loads(Path(path or RETARGET_DIR / "hand_scale.json").read_text())
    return HandScaler(d["s_palm"], d["s_finger"], model=model, knuckles_human=d.get("knuckles_human"))


def a_plus_b(scaler, model=None, prior_path=None):
    """HumanToOrca with the thumb's A+B (retarget_viz.py's default "prior+curl")."""
    return HumanToOrca(scaler, Weights(thumb_prior=1e-3), model=model,
                       thumb_prior=ThumbPrior.load(prior_path or RETARGET_DIR / "thumb_prior.json"),
                       thumb_curl=ThumbCurl())


class TipsToOrca:
    def __init__(self, T_flange_mount, scaler=None, model=None, wrist="free", wrist_deg=-53.0, wrist_ref_quat=None,
                 iters=3, tol=1e-4, palm_follow=0.3, palm_max_step_deg=10.0, palm_max_tilt_deg=40.0):
        """T_flange_mount: station.yaml arm.T_flange_mount. scaler: HandScaler (default load_scaler()). wrist: free
        (needs wrist_ref_quat, a flange quaternion x, y, z, w, e.g. arm.home's) or fixed (wrist_deg). palm_*: the
        rotation constraint (module docstring); palm_follow 1, step 180, tilt 180 = the unconstrained fit."""
        if wrist not in ("free", "fixed"):
            raise ValueError(f"wrist must be free or fixed, not {wrist!r}")
        if wrist == "free" and wrist_ref_quat is None:
            raise ValueError("a free wrist needs wrist_ref_quat (the flange orientation it keeps closest to)")
        self.model = model or OrcaHand()
        self.scaler = scaler or load_scaler(model=self.model)
        self.h2o = a_plus_b(self.scaler, self.model)
        self.T_flange_mount = list(T_flange_mount)
        self.wrist_mode, self.wrist_q = wrist, float(np.deg2rad(wrist_deg))
        self.R_ref = None if wrist_ref_quat is None else quat_to_matrix(np.asarray(wrist_ref_quat, np.float64))
        self.iters, self.tol = int(iters), float(tol)
        self.palm_follow = float(palm_follow)
        self.palm_max_step, self.palm_max_tilt = np.deg2rad(palm_max_step_deg), np.deg2rad(palm_max_tilt_deg)
        self.T_prev = None                      # the last solution's palm: the rotation constraint's reference
        self.last_clamp = {}                    # the last palm fit: how far the fit wanted to turn, which limit bit
        # the human wrist + knuckles in the palm frame (fixed: knuckles at zero abduction, like orca_to_human)
        self.palm_human = orca_to_human(np.zeros(hand.NUM_JOINTS), self.scaler, self.model)[5:]
        lo, hi = np.deg2rad(hand.ROM_DEG["wrist"])
        self._ws = np.arange(lo, hi + 1e-9, np.deg2rad(0.25))
        self._R_fp = np.stack([flange_to_palm(self.T_flange_mount, w, self.model)[:3, :3] for w in self._ws])
        self._T_fp = {}

    def reset(self, T_base_palm=None):
        """Forget the previous solution; T_base_palm: the palm now (the rotation constraint starts from it)."""
        self.h2o.reset()
        self.T_prev = None if T_base_palm is None else np.asarray(T_base_palm, dtype=np.float64).copy()

    def flange_to_palm(self, wrist):
        key = round(float(wrist), 6)
        if key not in self._T_fp:
            self._T_fp[key] = flange_to_palm(self.T_flange_mount, key, self.model)
        return self._T_fp[key]

    def palm_pose(self, flange_pos, flange_quat, wrist):
        """T_base_palm from a flange pose and the wrist angle."""
        return pose_to_matrix(flange_pos, flange_quat) @ self.flange_to_palm(wrist)

    def tips_human(self, T_base_palm, q):
        """(5, 3) the hand's fingertips at human size in the base frame (what the policy was trained on)."""
        return transform_points(T_base_palm, orca_to_human(q, self.scaler, self.model)[:5])

    def wrist_for(self, R_base_palm):
        """The wrist angle for this palm orientation (free: flange closest to the reference; fixed: wrist_q)."""
        if self.wrist_mode == "fixed":
            return self.wrist_q
        M = self.R_ref.T @ R_base_palm
        return float(self._ws[np.argmax(np.einsum("ij,nij->n", M, self._R_fp))])

    def _fingers(self, tgt, T):
        """A+B fingers for the targets in palm frame T (HumanToOrca's palm frame from these 8 keypoints is T)."""
        return self.h2o(np.vstack([tgt, transform_points(T, self.palm_human)]))

    def _fit_palm(self, tgt, q):
        """The palm pose putting the hand's human-sized fingertips at joints q onto the targets, its rotation
        constrained against the previous palm (module docstring)."""
        A = orca_to_human(q, self.scaler, self.model)[:5]
        T = self._constrain(kabsch(A, tgt), self.palm_follow)
        T[:3, 3] = tgt.mean(0) - T[:3, :3] @ A.mean(0)                  # the position always follows the tips
        return T

    def _constrain(self, T, follow):
        """T's rotation limited against the previous palm: `follow` share of the way, at most palm_max_step,
        normal within palm_max_tilt of facing down (module docstring). Position unchanged."""
        T = np.asarray(T, dtype=np.float64).copy()
        if self.T_prev is None:
            return T
        R0 = self.T_prev[:3, :3]
        w = _log(T[:3, :3] @ R0.T) * follow                              # a share of the way to the fit ...
        n = np.linalg.norm(w)
        if n > self.palm_max_step:                                      # ... at most max_step per call
            w *= self.palm_max_step / n
        R = _exp(w) @ R0
        self.last_clamp = {"fit_step_deg": float(np.degrees(np.linalg.norm(_log(T[:3, :3] @ R0.T)))),
                           "step_clamped": bool(n > self.palm_max_step), "tilt_clamped": False}
        normal = R[:, 1]                                                # +y: out of the palm
        tilt = np.arccos(np.clip(-normal[2], -1.0, 1.0))                # from facing straight down
        if tilt > self.palm_max_tilt:
            self.last_clamp["tilt_clamped"] = True
            axis = np.cross(normal, [0.0, 0.0, -1.0])
            axis = axis / np.linalg.norm(axis) if np.linalg.norm(axis) > 1e-9 else np.array([1.0, 0.0, 0.0])
            R = _exp(axis * (tilt - self.palm_max_tilt)) @ R
        T[:3, :3] = R
        return T

    def __call__(self, targets):
        """targets (5, 3) human fingertips, base frame. The palm is fitted first with the previous solution's
        posture (so moving all tips together moves the palm, not the fingers), then fingers and palm alternate.
        -> dict(T_palm, q (17,), flange_pos, flange_quat, wrist, tip_err (5,) m at human size, at_limit (17,))."""
        tgt = np.asarray(targets, dtype=np.float64)[:5]
        if not np.isfinite(tgt).all():
            raise ValueError("fingertip targets contain NaN")
        T = self._fit_palm(tgt, self.h2o.q_prev)
        for _ in range(max(1, self.iters)):
            res = self._fingers(tgt, T)
            T_new = self._fit_palm(tgt, res.q)
            moved = np.abs(transform_points(T_new, self.palm_human) - transform_points(T, self.palm_human)).max()
            if moved < self.tol:
                break
            T = T_new
        else:
            res = self._fingers(tgt, T)                          # the fingers for the last palm
        self.T_prev = T.copy()
        q = res.q.copy()
        wrist = self.wrist_for(T[:3, :3])
        q[_WRIST_I] = wrist
        T_flange = T @ np.linalg.inv(self.flange_to_palm(wrist))
        err = np.linalg.norm(self.tips_human(T, q) - tgt, axis=1)
        return {"T_palm": T, "q": q, "flange_pos": T_flange[:3, 3].copy(), "flange_quat": matrix_to_quat(T_flange[:3, :3]),
                "wrist": wrist, "tip_err": err, "at_limit": res.at_limit}


    def solve8(self, keypoints):
        """8 human keypoints (KEYPOINT_NAMES order: 5 tips, wrist, index / pinky knuckle), base frame -> the same dict
        as __call__. The palm comes from the wrist + knuckles (HumanToOrca's palm frame, hand_points.
        palm_from_keypoints), only rate- and tilt-limited (no damping: the triangle pins the palm down well); the
        fingers by A+B for the tips in that palm frame."""
        kp = np.asarray(keypoints, dtype=np.float64)[:8]
        if not np.isfinite(kp).all():
            raise ValueError("keypoint targets contain NaN")
        T = palm_from_keypoints(kp, self.h2o.R_palm_wf) @ self.h2o.palm_offset
        T = self._constrain(T, 1.0)
        self.T_prev = T.copy()
        res = self._fingers(kp[:5], T)
        q = res.q.copy()
        wrist = self.wrist_for(T[:3, :3])
        q[_WRIST_I] = wrist
        T_flange = T @ np.linalg.inv(self.flange_to_palm(wrist))
        err = np.linalg.norm(self.tips_human(T, q) - kp[:5], axis=1)
        return {"T_palm": T, "q": q, "flange_pos": T_flange[:3, 3].copy(), "flange_quat": matrix_to_quat(T_flange[:3, :3]),
                "wrist": wrist, "tip_err": err, "at_limit": res.at_limit}


    def solve_palm(self, palm3, q_fingers):
        """3 human palm keypoints (wrist, index / pinky knuckle), base frame, + the finger joints to hold (17,; its
        wrist entry is replaced) -> the same dict as __call__ (tip_err = 0: no fingertip targets). For the
        palm + grasp models: the palm from the triangle as in solve8, the fingers from elsewhere (a grasp posture)."""
        kp = np.zeros((8, 3))
        kp[5:8] = np.asarray(palm3, dtype=np.float64)[:3]
        if not np.isfinite(kp).all():
            raise ValueError("palm targets contain NaN")
        T = self._constrain(palm_from_keypoints(kp, self.h2o.R_palm_wf) @ self.h2o.palm_offset, 1.0)
        self.T_prev = T.copy()
        q = np.asarray(q_fingers, dtype=np.float64).copy()
        wrist = self.wrist_for(T[:3, :3])
        q[_WRIST_I] = wrist
        T_flange = T @ np.linalg.inv(self.flange_to_palm(wrist))
        return {"T_palm": T, "q": q, "flange_pos": T_flange[:3, 3].copy(), "flange_quat": matrix_to_quat(T_flange[:3, :3]),
                "wrist": wrist, "tip_err": np.zeros(5), "at_limit": np.zeros(len(q), bool)}


def keypoints_human(T_base_palm, q, scaler, model=None):
    """(8, 3) all 8 human-sized keypoints in the base frame (for drawing)."""
    return transform_points(T_base_palm, orca_to_human(q, scaler, model))

