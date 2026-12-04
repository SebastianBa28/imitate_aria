#!/usr/bin/env python3
"""
Align in-the-wild Aria demos to an in-scene demo (AINA, arXiv 2511.16661, Sec. III-B3 "Domain Alignment"; code:
facebookresearch/AINA aina/preprocessing/domain_aligner.py).

Each Aria recording lives in its own VIO world frame (gravity-aligned, z up, arbitrary origin and heading). One
rigid transform per recording, a rotation about z plus a translation, moves it into the frame of the in-scene
reference demo (the calibrated table frame; later the robot base via T_base_world):
  1. rotation about z (both frames are gravity-aligned) from the right hand at the start of the Aria demo and of the
     reference demo (the same Aria landmark order in both pipelines). Applied about the origin, as in AINA.
     --rotation pointing (default): the hand's pointing direction in xy (wrist -> middle knuckle), aligned
     kabsch2d:  yaw-only Kabsch on the xy projection of the keypoints
     aina:      full 3D Kabsch, then the z angle of that rotation (AINA's code). Breaks when the palm is rolled
                differently in the two demos: on our data (reference hand held sideways, Aria hands palm-down) it
                wanted 60-140 deg of tilt and gave ~30 cm hand residuals, so it is not the default.
  2. translation: centroid of all object points at the start of the reference demo minus the centroid of the
     ROTATED Aria object points at its start.
     x_ref = R_z(yaw) x_aria + t,   t = c_ref - R_z(yaw) c_aria
AINA uses frame 0 only and all 21 hand keypoints (the paper says 5 fingertips). Here: the first --frames frames
where the right hand is tracked (median per keypoint; objects: median of the per-frame centroids over the first
--frames frames); --rotation aina --frames 1 --hand-points all reproduces AINA.
The object layout (where the cube sits relative to the box) differs between demos, so the object-based heading is
only reported as a check, not used.

    uv run python packages/data/align.py output/wild/* output/rubiks_nov30*          # reference: see --ref
    uv run python packages/data/align.py output/wild/rubiks_nov27_3 --ref output/scene/rubiks_insc_nov29_2 --frames 1

Writes <aria folder>/<stem>_align.json per recording (the npz is never changed; dataset_io.py applies it with
log.py --align) and a check figure (--plot): top and side views of every aligned demo's index fingertip path and
object centroids over the reference demo, and the per-recording checks.

<stem>_align.json:
    ref, ref_npz, ref_calib     reference demo, its npz and the camera-world calibration file it was processed with
    T_ref_world (4x4)           Aria VIO world -> reference (table) frame
    yaw_deg, t_m                the rotation about z and the translation
    frames                      {aria: [...], ref: [...]} hand frames used; object_frames: n first frames
    checks                      hand_shape_rms_mm (hand keypoints after the yaw, both centred: shape difference),
                                hand_offset_cm (aligned hand centroid - reference hand centroid: where the hand starts
                                relative to the objects), kabsch_tilt_deg (rotation a full 3D Kabsch wants besides the
                                yaw: large = the palm is posed differently), yaw_methods_deg {pointing, kabsch2d,
                                aina}: all three estimates for comparison, object_err_cm {object: aligned centroid - reference centroid},
                                heading_diff_deg (direction object 0 -> object 1 in xy, aligned vs reference: an
                                object-based cross-check of the hand-based yaw), object_dist_cm {aria, ref}
"""
import argparse
import glob
import json
import os
import sys

import warnings

import numpy as np

from aina.geometry import transform

RIGHT = 1
TIPS = [0, 1, 2, 3, 4]                 # Aria landmark order: fingertips thumb..pinky
INDEX_TIP = 1
DEFAULT_REF = os.path.join("output", "scene", "rubiks_insc_nov29_2")


def find_npz(path):
    if path.endswith("_aina.npz"):
        return path
    hits = sorted(glob.glob(os.path.join(path, "*_aina.npz")))
    if len(hits) != 1:
        raise FileNotFoundError(f"{path}: expected one *_aina.npz, found {len(hits)}")
    return hits[0]


def kabsch(A, B):
    """Rotation R minimizing |R (A - mean A) - (B - mean B)| for corresponding rows of A, B (N,3)."""
    a, b = A - A.mean(0), B - B.mean(0)
    U, _, Vt = np.linalg.svd(a.T @ b)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    return Vt.T @ D @ U.T


def rot_z(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def start_hand(d, n, idx):
    """Median right-hand keypoints (len(idx),3) over the first n frames where all of them are tracked."""
    H = d["hand_landmarks_world"][:, RIGHT][:, idx]
    ok = np.nonzero(np.isfinite(H).all((1, 2)))[0][:n]
    if len(ok) == 0:
        return None, ok
    return np.median(H[ok], 0), ok


def start_objects(d, n, names):
    """Pooled centroid of all object points and per-object centroids (median over the first n frames)."""
    P = d["points_world"][:n].astype(np.float64)
    obj = d["obj_id"]
    names_ep = [str(x) for x in d["object_names"]]
    pooled = np.nanmedian(np.nanmean(P, 1), 0)
    per = {}
    for k, name in enumerate(names_ep):
        if name in names:
            per[name] = np.nanmedian(np.nanmean(P[:, obj == k], 1), 0)
    return pooled, per


def yaw_kabsch2d(A, B):
    """Rotation about z best mapping the xy projection of A onto B (both centred), radians."""
    a, b = A[:, :2] - A[:, :2].mean(0), B[:, :2] - B[:, :2].mean(0)
    return np.arctan2(np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]), np.sum(a * b))


def yaw_pointing(A21, B21):
    """Rotation about z aligning the hands' pointing directions (wrist 5 -> middle knuckle 11, xy), radians."""
    va, vb = A21[11] - A21[5], B21[11] - B21[5]
    return np.arctan2(vb[1], vb[0]) - np.arctan2(va[1], va[0])


def heading(c0, c1):
    v = c1 - c0
    return np.degrees(np.arctan2(v[1], v[0]))


def align_one(d, ref, args, idx):
    names = [str(x) for x in ref["object_names"]]
    A21, fa = start_hand(d, args.frames, list(range(21)))
    B21, fb = start_hand(ref, args.frames, list(range(21)))
    if A21 is None:
        raise ValueError("right hand never tracked")
    if B21 is None:
        raise ValueError("reference demo: right hand never tracked")
    A, B = A21[idx], B21[idx]
    R_full = kabsch(A, B)
    yaws = {"pointing": yaw_pointing(A21, B21), "kabsch2d": yaw_kabsch2d(A, B),
            "aina": np.arctan2(R_full[1, 0], R_full[0, 0])}  # = scipy as_euler("zyx")[0], as in AINA
    yaw = yaws[args.rotation]
    R = rot_z(yaw)
    tilt = np.degrees(np.arccos(np.clip((np.trace(R.T @ R_full) - 1) / 2, -1, 1)))
    ca, per_a = start_objects(d, args.frames, names)
    cb, per_b = start_objects(ref, args.frames, names)
    if not (np.isfinite(ca).all() and np.isfinite(cb).all()):
        raise ValueError("no object points with 3D at the start")
    t = cb - R @ ca
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t

    A_al = transform(T, A)
    shape = (A_al - A_al.mean(0)) - (B - B.mean(0))
    wrap = lambda x: float((np.degrees(x) + 180) % 360 - 180)
    checks = {"hand_shape_rms_mm": round(float(np.sqrt(np.mean(np.sum(shape ** 2, 1)))) * 1000, 1),
              "hand_offset_cm": np.round((A_al.mean(0) - B.mean(0)) * 100, 1).tolist(),
              "kabsch_tilt_deg": round(float(tilt), 1),
              "yaw_methods_deg": {k: round(wrap(v), 1) for k, v in yaws.items()},
              "object_err_cm": {k: np.round((transform(T, per_a[k][None])[0] - per_b[k]) * 100, 1).tolist()
                                for k in names if k in per_a and k in per_b}}
    if len(names) >= 2 and all(k in per_a and k in per_b for k in names[:2]):
        a0, a1 = transform(T, np.stack([per_a[names[0]], per_a[names[1]]]))
        dh = heading(a0, a1) - heading(per_b[names[0]], per_b[names[1]])
        checks["heading_diff_deg"] = round(float((dh + 180) % 360 - 180), 1)
        checks["object_dist_cm"] = {"aria": round(float(np.linalg.norm((a1 - a0)[:2])) * 100, 1),
                                    "ref": round(float(np.linalg.norm((per_b[names[1]] - per_b[names[0]])[:2])) * 100, 1)}
    return T, (float(np.degrees(yaw)) + 180) % 360 - 180, checks, fa, fb


def plot(path, ref, results, idx_tip):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [str(x) for x in ref["object_names"]]
    fig, axes = plt.subplots(1, 3, figsize=(21, 7))
    cmap = plt.get_cmap("viridis", max(len(results), 2))
    marks = ["s", "o", "^", "D"]

    def obj_cents(d, T=None):
        P = d["points_world"].astype(np.float64)
        out = {}
        for k, name in enumerate(str(x) for x in d["object_names"]):
            c = np.nanmedian(np.nanmean(P[:5, d["obj_id"] == k], 1), 0)
            out[name] = transform(T, c[None])[0] if T is not None else c
        return out

    for i, (stem, d, T, _) in enumerate(results):
        tip = transform(T, d["hand_landmarks_world"][:, RIGHT, idx_tip].astype(np.float64))
        for ax, (a, b) in zip(axes[:2], ((0, 1), (0, 2))):
            ax.plot(tip[:, a], tip[:, b], "-", color=cmap(i), lw=0.8, alpha=0.7)
            for k, (name, c) in enumerate(obj_cents(d, T).items()):
                ax.plot(c[a], c[b], marks[k % 4], color=cmap(i), ms=5, alpha=0.7)
    tip = ref["hand_landmarks_world"][:, RIGHT, idx_tip]
    for ax, (a, b), lab in zip(axes[:2], ((0, 1), (0, 2)), (("x", "y"), ("x", "z"))):
        ax.plot(tip[:, a], tip[:, b], "k-", lw=2.5, label="reference index fingertip")
        for k, (name, c) in enumerate(obj_cents(ref).items()):
            ax.plot(c[a], c[b], marks[k % 4], color="red", ms=14, mfc="none", mew=2.5, label=f"reference {name}")
        ax.set(xlabel=f"{lab[0]} (m)", ylabel=f"{lab[1]} (m)", aspect="equal")
        ax.grid(alpha=0.3)
    axes[0].set_title("top view: aligned Aria demos (colour) over the reference (black/red)\n"
                      + ", ".join(f"{m} = {n}" for m, n in zip(marks, names)) + " centroid at the start")
    axes[1].set_title("side view (x-z)")
    axes[0].legend(fontsize=8)
    ax = axes[2]
    stems = [r[0] for r in results]
    y = np.arange(len(stems))
    ax.barh(y - 0.2, [r[3].get("heading_diff_deg", np.nan) for r in results], 0.4, label="object heading diff (deg)")
    ax.barh(y + 0.2, [r[3]["hand_shape_rms_mm"] / 10 for r in results], 0.4, label="hand shape rms (cm)")
    ax.set_yticks(y, stems, fontsize=7)
    ax.axvline(0, color="k", lw=0.5)
    ax.legend(fontsize=8)
    ax.set_title("per-recording checks")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main():
    warnings.filterwarnings("ignore", "Mean of empty slice")
    warnings.filterwarnings("ignore", "All-NaN slice")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("aria", nargs="+", help="post_process.py output folders (or *_aina.npz)")
    ap.add_argument("--ref", default=DEFAULT_REF, help=f"in-scene reference demo output folder (default {DEFAULT_REF})")
    ap.add_argument("--frames", type=int, default=5,
                    help="first N frames with the right hand tracked (objects: first N frames); 1 = AINA (default 5)")
    ap.add_argument("--rotation", choices=["pointing", "kabsch2d", "aina"], default="pointing",
                    help="how the yaw is found from the start hands (default pointing, see above)")
    ap.add_argument("--hand-points", choices=["all", "tips"], default="all",
                    help="hand keypoints for the Kabsch: all 21 (AINA code) or the 5 fingertips (AINA paper)")
    ap.add_argument("--plot", default=os.path.join("output", "align_check.png"), help="check figure ('' = none)")
    args = ap.parse_args()

    ref_npz = find_npz(args.ref)
    ref = np.load(ref_npz)
    if str(ref.get("source", "")) != "scene":
        sys.exit(f"{ref_npz} is not an in-scene demo (scene_process.py)")
    ref_stem = os.path.basename(ref_npz)[:-len("_aina.npz")]
    idx = list(range(21)) if args.hand_points == "all" else TIPS
    print(f"reference {ref_stem} (calib {ref['calib_file']}), {args.frames} start frame(s), "
          f"{args.hand_points} hand keypoints, rotation {args.rotation}")

    results = []
    for path in args.aria:
        try:
            npz = find_npz(path)
        except FileNotFoundError as e:
            print(f"  skip: {e}")
            continue
        d = np.load(npz)
        stem = os.path.basename(npz)[:-len("_aina.npz")]
        if str(d.get("source", "")) == "scene":
            print(f"  skip {stem}: in-scene demo")
            continue
        sess = np.unique(d["session_idx"][d["session_idx"] >= 0])
        if len(sess) > 1:
            print(f"  skip {stem}: {len(sess)} VIO sessions (no single world frame)")
            continue
        try:
            T, yaw, checks, fa, fb = align_one(d, ref, args, idx)
        except ValueError as e:
            print(f"  skip {stem}: {e}")
            continue
        out = {"ref": ref_stem, "ref_npz": os.path.abspath(ref_npz), "ref_calib": str(ref["calib_file"]),
               "T_ref_world": T.tolist(), "yaw_deg": round(yaw, 2), "t_m": np.round(T[:3, 3], 4).tolist(),
               "frames": {"aria": fa.tolist(), "ref": fb.tolist()}, "object_frames": args.frames,
               "hand_points": args.hand_points, "rotation": args.rotation,
               "checks": checks}
        with open(os.path.join(os.path.dirname(npz), f"{stem}_align.json"), "w") as f:
            json.dump(out, f, indent=1)
        results.append((stem, d, T, checks))
        ym = checks["yaw_methods_deg"]
        print(f"  {stem:22s} yaw {yaw:7.1f} (pointing {ym['pointing']:6.1f} kabsch2d {ym['kabsch2d']:6.1f} aina "
              f"{ym['aina']:6.1f})  hand shape {checks['hand_shape_rms_mm']:4.0f} mm  offset "
              f"{checks['hand_offset_cm']} cm  heading diff {checks.get('heading_diff_deg', float('nan')):6.1f}")
    if not results:
        sys.exit("nothing aligned")
    hd = np.array([r[3].get("heading_diff_deg", np.nan) for r in results])
    hr = np.array([r[3]["hand_shape_rms_mm"] for r in results])
    print(f"{len(results)} aligned: hand shape rms median {np.median(hr):.0f} mm, |object heading diff| median "
          f"{np.nanmedian(np.abs(hd)):.0f} deg, max {np.nanmax(np.abs(hd)):.0f} deg")
    if args.plot:
        plot(args.plot, ref, results, INDEX_TIP)
        print(f"wrote {args.plot}")


if __name__ == "__main__":
    main()
