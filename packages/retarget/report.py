"""Retargeting report: human Aria hands -> ORCA, fingertip error, joint limits and how human the postures are.

    uv run python packages/retarget/report.py raw_data/*.vrs [--out report.json] [--scale scale.json]
    uv run python packages/retarget/report.py hands/*.npz          # from aria_hands.py --save

Three retargeters on the same frames:
  baseline   plain fingertip IK in the full ORCA ROMs (what hand_points.RobotHand did before)
  human      retarget.HumanToOrca on the policy's 8 keypoints (what deploy can use)
  human+21   the same plus the pull towards the human joint angles from all 21 landmarks (live/replay only)
Naturalness: the ORCA finger joints vs the angles the human hand actually shows (human_hand.AngleMap; thumb
excluded), and how often a knuckle or PIP is bent backwards (hyperextension the human isn't doing).
The hand scale (retarget.fit_scaler) is fitted on all given recordings unless --scale is given; --save-scale
writes it for retarget_viz.py.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from imitate_common import hand  # noqa: E402
from imitate_common.hand_points import HandScaler, transform_points  # noqa: E402
from imitate_common.human_hand import ANGLE_JOINTS, keypoints8  # noqa: E402
from imitate_common.orca_kinematics import FINGERS  # noqa: E402
from imitate_common.retarget import HumanToOrca, RetargetStats, Weights, fit_scaler  # noqa: E402

FINGER_JOINTS = [hand.JOINT_NAMES.index(j) for f in FINGERS[1:] for j in ANGLE_JOINTS[f]]
FLEX = [hand.JOINT_NAMES.index(f"{f}_{j}") for f in FINGERS[1:] for j in ("mcp", "pip")]


def load(path):
    if path.endswith(".npz"):
        d = np.load(path)
        return d["t"], d["landmarks"]
    from aria_hands import read_vrs
    t, lms, _ = read_vrs(path)
    return t, lms


def load_scaler(path):
    d = json.loads(Path(path).read_text())
    return HandScaler(d["s_palm"], d["s_finger"], knuckles_human=d.get("knuckles_human"))


def run(name, retargeter, recordings, use21):
    stats = RetargetStats()
    dev, hyper, hyper_h = [], [], []
    amap = retargeter.angle_map
    for t, lms in recordings:
        retargeter.reset()
        for lm in lms:
            if not np.all(np.isfinite(lm)):
                retargeter.reset()      # tracking lost: start over from rest, as the live tool does
                continue
            try:
                res = retargeter(keypoints8(lm), lm if use21 else None)
            except ValueError:          # degenerate palm
                continue
            stats.add(res, scale=retargeter.scaler.s_finger)
            qh, wh = amap.human_q(transform_points(np.linalg.inv(res.T_ref_palm), lm))
            d = np.abs(np.rad2deg(res.q - qh))[FINGER_JOINTS]
            dev.append(np.where(wh[FINGER_JOINTS] > 0.5, d, np.nan))
            hyper.append(np.rad2deg(res.q[FLEX]) < -3)
            hyper_h.append(np.rad2deg(qh[FLEX]) < -3)
    s = stats.summary()
    dev = np.array(dev)
    names = [hand.JOINT_NAMES[i] for i in FINGER_JOINTS]
    s["vs_human_deg_median"] = {n: round(float(v), 1) for n, v in zip(names, np.nanmedian(dev, 0))}
    s["vs_human_deg_overall"] = {k: round(float(np.nanmedian(dev[:, [i for i, n in enumerate(names) if n.endswith(k)]])), 1)
                                 for k in ("abd", "mcp", "pip")}
    s["hyperextended_frames_pct"] = round(100 * float(np.array(hyper).any(1).mean()), 1)
    s["human_hyperextended_frames_pct"] = round(100 * float(np.array(hyper_h).any(1).mean()), 1)
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help=".vrs recordings or aria_hands.py --save .npz files")
    ap.add_argument("--scale", help="a scale json (from --save-scale) instead of fitting one")
    ap.add_argument("--save-scale", help="write the fitted scale json here")
    ap.add_argument("--out", help="write the report json here")
    a = ap.parse_args()

    recordings = [load(p) for p in a.inputs]
    if a.scale:
        scaler = load_scaler(a.scale)
    else:
        scaler = fit_scaler(np.concatenate([lms for _, lms in recordings]))
    scale = {"s_palm": round(scaler.s_palm, 4), "s_finger": scaler.s_finger.round(4).tolist(),
             "knuckles_human": scaler.H.round(5).tolist()}
    print("hand scale (human / ORCA):", scale)
    if a.save_scale:
        Path(a.save_scale).write_text(json.dumps(scale, indent=1) + "\n")

    configs = {
        "baseline": (HumanToOrca(scaler, Weights(0, 0, 0, 0, 0, 0, 0), human_rom=False), False),
        "human": (HumanToOrca(scaler), False),
        "human+21": (HumanToOrca(scaler), True),
    }
    report = {"inputs": a.inputs, "scale": scale}
    for name, (rt, use21) in configs.items():
        report[name] = run(name, rt, recordings, use21)

    keys = ["frames", "tip_error_mm_median", "tip_error_mm_p90", "frames_any_limit_pct", "at_limit_pct",
            "hyperextended_frames_pct", "human_hyperextended_frames_pct", "vs_human_deg_overall", "mean_abs_step_deg"]
    for k in keys:
        print(f"\n{k}")
        for name in configs:
            print(f"  {name:9s} {report[name][k]}")
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=1) + "\n")
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
