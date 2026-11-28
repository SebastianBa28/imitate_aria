"""Human hand (Aria hand tracking) -> ORCA fingertip targets in the palm frame (numpy only).

Input: the 21 Aria hand landmarks of one hand, in any frame (normally the glasses' device frame):
0-4 fingertips (thumb..pinky), 5 wrist, 6-7 thumb (intermediate, distal), 8-10 index, 11-13 middle,
14-16 ring, 17-19 pinky (proximal -> distal), 20 palm centre (same layout as packages/data/post_process.py).

Mapping (the fingertip targets that hand_ik.HandIK turns into joint angles):
1. Wrist frame from landmarks 5/8/17 (transforms.wrist_frame). Its axes match the ORCA palm frame up to a
   small constant rotation, which is measured once on the ORCA model (the same construction applied to the
   ORCA's own wrist and knuckles) and applied, so a hand shaped like the ORCA maps onto it exactly.
2. Index..pinky: each fingertip is placed relative to that finger's knuckle (MCP): target = ORCA knuckle +
   s_f * (human tip - human knuckle), with s_f = ORCA finger length / human finger length. Lengths are summed
   along the finger's bones, which bending does not change, so s_f is measured live (and smoothed): no
   calibration pose is needed and any operator's hand fits.
3. Thumb: the human thumb has no CMC landmark, so its MCP (landmark 6) is placed by the whole-hand scale
   (ORCA wrist->middle knuckle / human wrist->middle knuckle), then the tip relative to it with the thumb's
   own length scale.
4. Thumb IP angle (thumb_ip): the bend of the thumb's last joint (between bones 6->7 and 7->0), signed as a
   by its turning direction about the ORCA thumb's own IP axis at the previous pose (hyperextension stays
   negative). With
   fingertip targets alone, bending only the IP moves the tip ~1-2 cm and the IK reached it with the base
   joints instead: the ORCA's IP never bent. Teleop copies this angle onto thumb_dip and lets the IK place
   the tip with the other thumb joints (HandIK.solve(lock=...)).
"""
import numpy as np

from . import hand
from .orca_kinematics import FINGERS, OrcaHand
from .transforms import wrist_frame

TIP = (0, 1, 2, 3, 4)                    # FINGERS order
WRIST, PALM = 5, 20
# per finger: the landmarks from knuckle to tip (index..pinky: MCP, PIP, DIP, tip; thumb: MCP, IP, tip)
CHAINS = {"thumb": (6, 7, 0), "index": (8, 9, 10, 1), "middle": (11, 12, 13, 2), "ring": (14, 15, 16, 3),
          "pinky": (17, 18, 19, 4)}
INDEX_MCP, MIDDLE_MCP, PINKY_MCP = 8, 11, 17
# ORCA joints matching those landmarks: positions along OrcaHand.finger_points (thumb: cmc, abd, mcp, dip,
# tip; others: abd, mcp, pip, tip)
_ORCA_KNUCKLE = {"thumb": 2, "index": 1, "middle": 1, "ring": 1, "pinky": 1}


def _path_length(points):
    return float(np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1)))


class Retargeter:
    def __init__(self, model=None, length_alpha=0.05, smoothing=0.0):
        """length_alpha: EMA weight of each new finger-length measurement (small: lengths are constant, the
        measurement is noisy). smoothing: EMA on the targets, 0 = none, closer to 1 = smoother but laggier."""
        self.model = model or OrcaHand()
        self.length_alpha, self.smoothing = length_alpha, smoothing
        q0 = np.zeros(hand.NUM_JOINTS)
        pts = {f: self.model.finger_points(f, q0) for f in FINGERS}
        self.orca_knuckle = {f: pts[f][_ORCA_KNUCKLE[f]] for f in FINGERS}
        self.orca_length = {f: _path_length(pts[f][_ORCA_KNUCKLE[f]:]) for f in FINGERS}
        # human middle knuckle sits where the ORCA's middle MCP does: whole-hand scale reference
        self.orca_palm_length = float(np.linalg.norm(self.orca_knuckle["middle"]))
        # the wrist-frame construction on the ORCA itself, in the palm frame: R_palm_wf
        T = wrist_frame(np.zeros(3), self.orca_knuckle["index"], self.orca_knuckle["pinky"])
        self.R_palm_wf = T[:3, :3]
        self.reset()

    def reset(self):
        self.lengths = None      # smoothed human lengths: {finger: m, "palm": m}
        self.targets = None      # last (smoothed) targets
        self._thumb_bones = None # last thumb (MCP->IP, IP->tip) bones, palm-frame directions
        self._thumb_ip = None    # last (smoothed) thumb IP angle
        self._mapped = None      # last landmarks in the ORCA palm frame at the whole-hand scale (for display)

    def scales(self):
        """Current per-finger scales (ORCA / human), or None before the first frame."""
        if self.lengths is None:
            return None
        return {f: self.orca_length[f] / self.lengths[f] for f in FINGERS} | \
            {"palm": self.orca_palm_length / self.lengths["palm"]}

    def __call__(self, landmarks):
        """(21, 3) landmarks -> (5, 3) fingertip targets in the ORCA palm frame, FINGERS order.

        Raises ValueError for missing (NaN) or degenerate landmarks; the caller holds the last pose then.
        """
        lm = np.asarray(landmarks, dtype=np.float64)
        if lm.shape != (21, 3):
            raise ValueError(f"expected (21, 3) landmarks, got {lm.shape}")
        T_ref_wf = wrist_frame(lm[WRIST], lm[INDEX_MCP], lm[PINKY_MCP])   # raises on NaN / degenerate
        needed = [WRIST, *(i for c in CHAINS.values() for i in c)]
        if not np.all(np.isfinite(lm[needed])):
            raise ValueError("NaN landmark")
        # rotation from the landmarks' frame into the ORCA palm frame (via the wrist frame)
        R = self.R_palm_wf @ T_ref_wf[:3, :3].T
        wrist = lm[WRIST]

        measured = {f: _path_length(lm[list(c)]) for f, c in CHAINS.items()}
        measured["palm"] = float(np.linalg.norm(lm[MIDDLE_MCP] - wrist))
        if min(measured.values()) < 1e-3:
            raise ValueError("degenerate hand: zero-length finger")
        if self.lengths is None:
            self.lengths = measured
        else:
            a = self.length_alpha
            self.lengths = {k: (1 - a) * self.lengths[k] + a * v for k, v in measured.items()}
        s = self.scales()

        targets = np.empty((len(FINGERS), 3))
        for i, f in enumerate(FINGERS):
            knuckle_h, tip_h = lm[CHAINS[f][0]], lm[CHAINS[f][-1]]
            if f == "thumb":
                base = s["palm"] * (R @ (knuckle_h - wrist))   # palm-frame origin = ORCA wrist joint
            else:
                base = self.orca_knuckle[f]
            targets[i] = base + s[f] * (R @ (tip_h - knuckle_h))
        self._thumb_bones = (R @ (lm[7] - lm[6]), R @ (lm[0] - lm[7]))
        self._mapped = s["palm"] * (lm - wrist) @ R.T
        if self.targets is not None and self.smoothing > 0:
            targets = self.smoothing * self.targets + (1 - self.smoothing) * targets
        self.targets = targets
        return targets.copy()

    def mapped_landmarks(self):
        """(21, 3) last landmarks in the ORCA palm frame, scaled by the whole-hand scale (ORCA-sized, human
        proportions): what the operator's hand looks like next to the ORCA. None before the first frame."""
        return None if self._mapped is None else self._mapped.copy()

    def thumb_ip(self, q_prev):
        """Operator's thumb IP angle (rad, + = bend, - = hyperextension) from the last landmarks, about the ORCA
        thumb_dip axis at joint angles q_prev (17,), smoothed like the targets. None before the first frame."""
        if self._thumb_bones is None:
            return None
        a, b = self._thumb_bones
        k = self.model.joint_axis("thumb", "thumb_dip", q_prev)
        k = k / np.linalg.norm(k)
        # size: the plain angle between the bones (exact); sign: which way it turns about the ORCA's IP axis
        # (a misaligned previous pose would shrink a projected angle, but rarely flips its sign)
        size = float(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1.0, 1.0)))
        angle = size if np.cross(a, b) @ k >= 0 else -size
        if self._thumb_ip is not None and self.smoothing > 0:
            angle = self.smoothing * self._thumb_ip + (1 - self.smoothing) * angle
        self._thumb_ip = angle
        return angle


def landmarks_from_orca(q, scale=1.0, T_ref_palm=None, model=None):
    """21 Aria-layout landmarks of an ORCA-shaped hand at joint angles q, scaled by `scale`, placed in frame
    `ref` by T_ref_palm (4x4, default identity). For the mock Aria node and for tests: Retargeter maps them
    back onto the ORCA's own fingertips (exactly while the abduction joints are at 0)."""
    model = model or OrcaHand()
    lm = np.zeros((21, 3))
    pts = {f: model.finger_points(f, q) for f in FINGERS}
    thumb = pts["thumb"]                                   # cmc, abd, mcp, dip, tip
    lm[6], lm[7], lm[0] = thumb[2], thumb[3], thumb[4]
    for f, (mcp, pip, dip, tip) in zip(FINGERS[1:], [CHAINS[f] for f in FINGERS[1:]]):
        p = pts[f]                                         # abd, mcp, pip, tip
        lm[mcp], lm[pip], lm[tip] = p[1], p[2], p[3]
        lm[dip] = (p[2] + p[3]) / 2                        # the ORCA has no DIP: midway keeps bone lengths
    lm[WRIST] = 0.0
    lm[PALM] = (lm[INDEX_MCP] + lm[PINKY_MCP]) / 3          # roughly the palm centre (unused by the mapping)
    lm *= scale
    if T_ref_palm is not None:
        lm = lm @ T_ref_palm[:3, :3].T + T_ref_palm[:3, 3]
    return lm
