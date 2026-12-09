"""Build the thumb prior (retarget.ThumbPrior) from recordings with Aria's 21 landmarks, and check it.

HumanToOrca with the 21 landmarks aims the ORCA thumb's phalanges along the human's (e); this records the thumb
posture it gives for each tip target and stores them (averaged on a 2 mm grid) in thumb_prior.json, which the
8-keypoint path (the policy's output) pulls the thumb towards (f). Any recording with hand tracking works: Aria
fits one fixed hand skeleton (palm 83.5 mm, the same finger lengths for every recording we have), so the hand
scale is the same for everyone; only postures differ. More grasps = better coverage.

    uv run python packages/retarget/thumb_prior.py SOURCES... [--out packages/retarget/thumb_prior.json] [--eval]

SOURCES: .vrs (handtracking stream), aria_hands.py --save .npz, or post_process _aina.npz (right hand). --eval
also runs leave-one-recording-out: the 8-keypoint thumb with and without the prior vs the 21-landmark one.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "packages" / "common"))
from imitate_common import hand  # noqa: E402
from imitate_common.hand_points import HandScaler  # noqa: E402
from imitate_common.human_hand import keypoints8  # noqa: E402
from imitate_common.retarget import HumanToOrca, ThumbPrior, Weights  # noqa: E402

HERE = Path(__file__).resolve().parent
THUMB = [hand.JOINT_NAMES.index(j) for j in ("thumb_cmc", "thumb_abd", "thumb_mcp", "thumb_dip")]
GRID = 0.002


def load_landmarks(path):
    """(T, 21, 3) right-hand landmarks (device frame, NaN where lost)."""
    p = Path(path)
    if p.suffix == ".vrs":
        sys.path.insert(0, str(HERE))
        from aria_hands import read_vrs
        return read_vrs(p)[1]
    d = np.load(p, allow_pickle=True)
    return d["landmarks"] if "landmarks" in d.files else d["hand_landmarks_device"][:, 1]


def load_scaler(path):
    d = json.loads(Path(path).read_text())
    return HandScaler(d["s_palm"], d["s_finger"], knuckles_human=d.get("knuckles_human"))


def run(rt, L, use21):
    """Retarget one recording: (tip targets (n, 3), thumb q (n, 4), frames with a hand (n,) indices, at_limit)."""
    rt.reset()
    tips, qs, idx, lim = [], [], [], []
    for i, lm in enumerate(L):
        if not np.all(np.isfinite(lm)):
            rt.reset()
            continue
        try:
            res = rt(keypoints8(lm), lm if use21 else None)
        except ValueError:
            rt.reset()
            continue
        tips.append(res.targets_palm[0])
        qs.append(res.q[THUMB])
        idx.append(i)
        lim.append(res.at_limit[THUMB])
    return np.array(tips), np.array(qs), np.array(idx), np.array(lim)


def grid_average(tips, qs):
    keys = np.floor(np.concatenate(tips) / GRID).astype(np.int64)
    q = np.concatenate(qs)
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.ravel()
    n = np.bincount(inv)
    t = np.stack([np.bincount(inv, np.concatenate(tips)[:, k]) for k in range(3)], 1) / n[:, None]
    qa = np.stack([np.bincount(inv, q[:, k]) for k in range(q.shape[1])], 1) / n[:, None]
    return t, qa


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sources", nargs="+")
    ap.add_argument("--scale", default=str(HERE / "hand_scale.json"))
    ap.add_argument("--out", default=str(HERE / "thumb_prior.json"))
    ap.add_argument("--eval", action="store_true")
    a = ap.parse_args()
    scaler = load_scaler(a.scale)
    teacher = HumanToOrca(scaler, Weights(angles=0.0))
    recs = []
    for s in a.sources:
        L = load_landmarks(s)
        tips, qs, idx, lim = run(teacher, L, True)
        print(f"{Path(s).name}: {len(tips)} frames with a right hand", file=sys.stderr)
        if len(tips):
            recs.append((Path(s).name, L, tips, qs, idx, lim))
    t, q = grid_average([r[2] for r in recs], [r[3] for r in recs])
    ThumbPrior(t, q).save(a.out, sources=[r[0] for r in recs], frames=int(sum(len(r[2]) for r in recs)))
    print(f"wrote {a.out}: {len(t)} cells from {sum(len(r[2]) for r in recs)} frames", file=sys.stderr)
    if not a.eval:
        return

    names = ["cmc", "abd", "mcp", "dip"]
    rows = {"8 kp, no prior": [], "8 kp + prior": [], "21 lm (target)": []}
    lims = {k: [] for k in rows}
    for k, (name, L, tips, qs, idx, lim) in enumerate(recs):
        others = [r for j, r in enumerate(recs) if j != k]
        prior = ThumbPrior(*grid_average([r[2] for r in others], [r[3] for r in others]))
        for label, rt in (("8 kp, no prior", HumanToOrca(scaler)), ("8 kp + prior", HumanToOrca(scaler, thumb_prior=prior))):
            _, q8, idx8, lim8 = run(rt, L, False)
            common, i8, i21 = np.intersect1d(idx8, idx, return_indices=True)
            rows[label].append(np.rad2deg(np.abs(q8[i8] - qs[i21])))
            lims[label].append(lim8)
        rows["21 lm (target)"].append(np.zeros_like(qs))
        lims["21 lm (target)"].append(lim)
    print("leave-one-recording-out, |thumb joint - the 21-landmark solution| median / p90 (deg), % at a limit:")
    for label in rows:
        d = np.concatenate(rows[label])
        lm = 100 * np.concatenate(lims[label]).mean(0)
        print(f"  {label:16s} " + "  ".join(f"{n} {np.median(d[:, i]):4.1f}/{np.percentile(d[:, i], 90):4.1f}"
                                            for i, n in enumerate(names))
              + "  | at limit " + " ".join(f"{n} {v:.1f}" for n, v in zip(names, lm)))


if __name__ == "__main__":
    main()
