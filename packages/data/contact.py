"""Per-finger contact labels from the demos (for the contact head in aina_fit.py).

    contact, valid = label_episode(tips, cube)     # (T,5) soft 0..1, (T,) True where the label can be trusted

tips (T,8,3) hand points, cube (T,250,3) cube points with NaN where NOT VISIBLE (raw, before clean():
forward-filled points stay frozen in the air while the cube moves and would give wrong distances).

Not a plain "fingertip within 1.5 cm of the cube": in our demos the tracked hand is offset from the tracked cube
by about 5 cm (median while carrying), drifting by several cm, and thumb-index is ~3 cm apart while holding a 5.7 cm
cube. So the grasp is found from what the offset can't change (cube and palm move together, the hand is closed):

1. Cube pose: box of known size, rigid fit of the visible points to the first frame. Hidden gaps (often the whole
   grasp) are bridged by the cube resting or moving with the palm.
2. Grasp: frames where the cube moves with the palm, plus neighbouring frames where the closed hand is still at the
   cube. Runs that make no sense (cube far from the hand, hand open, cube never seen) are not trusted.
3. Fingers: remove the hand-cube offset of this grasp, then vote over the whole grasp: near the box = contact.
   Needs the thumb and at least one finger on another side of the cube, else the grasp is not trusted.
4. Smooth: soft ramps of 0.2 s.
valid is False around untrusted runs, where the cube pose is unknown, and for a whole episode without a trusted
grasp (the demos all contain one, so "no contact" labels there would be wrong). Mask these out of the loss.

    python packages/data/contact.py                  # table of the labels per episode
    python packages/data/contact.py --plot out.png   # labels + distances of every episode
"""
import argparse

import numpy as np

SIDE = 0.057          # m: cube edge (standard Rubik's cube). MEASURE YOURS
NEAR = 0.020          # m: fingertip to box after removing the offset (the landmark also sits inside the fingertip)
BOX_PERCENTILE = 98   # top of the cube = this percentile of z over the first-frame points
INLIER = 0.055        # m: first-frame points further than this from the middle of the cube are tracking outliers
FIT_TOL = 0.010       # m: rigid fit: points within this of the fit count as inliers
MIN_POINTS = 12       # visible inlier points needed for a pose
MAX_BRIDGE = 0.06     # m: a hidden gap is only bridged if palm motion explains both ends this well
MOVE_WIN = 3          # frames (0.3 s): window of the moves-with-hand test
MOVE_MIN = 0.015      # m: the cube moves at least this much in the window
MOVE_MATCH = 0.5      # cube and hand displacement may differ by this share of the larger one
MIN_HELD = 4          # frames: shorter moves-with-hand runs are noise
MIN_SEEN = 3          # frames of the run where the cube was really seen (bridged frames follow the palm by design)
MAX_OFFSET = 0.075    # m: hand-cube offset in a grasp larger than this: wrong object or lost track
MAX_SPAN = 0.07       # m: thumb-index distance in a grasp larger than this: hand not closed
EXTEND = 5            # frames: how far a grasp may reach before/after the cube moves
CLOSED = 0.025        # m: "still closed" = thumb-fingers opening at most this much above the grasp's
AT_CUBE = 0.04        # m: "still at the cube" = offset-corrected hand to cube centre
MIN_RUN = 3           # frames: shorter grasps are dropped
RAMP = 3              # frames: moving average -> 0, 1/3, 2/3, 1 (0.2 s between the ends)
OPPOSE_COS = 0.5      # thumb and finger directions from the cube centre: angle > 60 deg = another side
PALM = [5, 6, 7]


def kabsch(a, b):
    """R, p with b ~ a @ R.T + p."""
    ca, cb = a.mean(0), b.mean(0)
    U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


def robust_fit(a, b, tries=60):
    """RANSAC rigid fit; None if fewer than MIN_POINTS points agree."""
    if len(a) < MIN_POINTS:
        return None
    rng = np.random.default_rng(0)
    best = None
    for _ in range(tries):
        s = rng.choice(len(a), 4, replace=False)
        R, p = kabsch(a[s], b[s])
        ok = np.linalg.norm(a @ R.T + p - b, axis=1) < FIT_TOL
        if best is None or ok.sum() > best.sum():
            best = ok
    if best.sum() < MIN_POINTS:
        return None
    return kabsch(a[best], b[best])


def first_box(pts):
    """Box at rest on the table from the first frame: (inlier mask, centre (3,), yaw)."""
    mid = np.median(pts, axis=0)
    for _ in range(5):
        ok = np.linalg.norm(pts - mid, axis=1) < INLIER
        mid = np.median(pts[ok], axis=0)
    q = pts[ok]
    best = None
    for yaw in np.radians(np.arange(0, 90, 2)):              # smallest rectangle around the points, from above
        c, s = np.cos(yaw), np.sin(yaw)
        uv = q[:, :2] @ np.array([[c, -s], [s, c]])
        lo, hi = np.percentile(uv, 3, axis=0), np.percentile(uv, 97, axis=0)
        area = np.prod(hi - lo)
        if best is None or area < best[0]:
            best = (area, yaw, (lo + hi) / 2 @ np.array([[c, s], [-s, c]]))
    _, yaw, xy = best
    z = np.percentile(q[:, 2], BOX_PERCENTILE) - SIDE / 2
    return ok, np.r_[xy, z], yaw


def palm_frame(hand):
    """(...,8,3) -> R (...,3,3), p (...,3) from wrist + index/pinky knuckle.
    y: wrist to knuckles, x: pinky to index side, z: palm normal."""
    w, i, k = (hand[..., j, :] for j in PALM)
    y = (i + k) / 2 - w
    y = y / np.linalg.norm(y, axis=-1, keepdims=True)
    n = np.cross(i - k, y)
    n = n / np.linalg.norm(n, axis=-1, keepdims=True)
    return np.stack([np.cross(y, n), y, n], axis=-1), w


def track_cube(tips, cube):
    """Cube pose per frame: R (T,3,3), centre (T,3) (NaN = unknown), seen (T,) = fitted to visible points."""
    T = len(cube)
    vis = np.isfinite(cube).all(2)
    R, c, seen = np.full((T, 3, 3), np.nan), np.full((T, 3), np.nan), np.zeros(T, bool)
    start = next((t for t in range(T) if vis[t].sum() >= 50), None)
    if start is None:
        return R, c, seen
    idx = np.where(vis[start])[0]
    ok, c0, yaw = first_box(cube[start, idx])
    tmpl_idx = idx[ok]
    tmpl = cube[start, tmpl_idx]
    Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    for t in range(T):
        v = vis[t, tmpl_idx]
        fit = robust_fit(tmpl[v], cube[t, tmpl_idx][v])
        if fit:
            R[t], c[t], seen[t] = fit[0] @ Rz, fit[0] @ c0 + fit[1], True
    bridge(R, c, seen, tips)
    return R, c, seen


def bridge(R, c, seen, tips):
    """Fill hidden gaps in place: the cube rests, or moves rigidly with the palm, or rests then moves (or reverse)."""
    Rp, pp = palm_frame(tips)
    s = np.where(seen)[0]
    for a, b in zip(s[:-1], s[1:]):
        if b - a < 2:
            continue
        gap = np.arange(a + 1, b)
        if np.linalg.norm(c[b] - c[a]) < 0.015:
            R[gap], c[gap] = R[a], c[a]
            continue
        if not np.isfinite(tips[a:b + 1]).all():
            continue
        ts = np.arange(a, b + 1)

        def with_palm(ref):                                   # pose at every ts if glued to the palm since ref
            rel_R, rel_c = Rp[ref].T @ R[ref], Rp[ref].T @ (c[ref] - pp[ref])
            return Rp[ts] @ rel_R, Rp[ts] @ rel_c + pp[ts]

        Rf, cf = with_palm(a)                                 # glued since a, put down at the pose of b
        Rb, cb = with_palm(b)                                 # resting at the pose of a, then glued until b
        ef, eb = np.linalg.norm(cf - c[b], axis=1), np.linalg.norm(cb - c[a], axis=1)
        if min(ef.min(), eb.min()) > MAX_BRIDGE:
            continue                                          # unexplained: stays NaN = label not trusted
        if eb.min() < ef.min():
            k = eb.argmin()
            use, Rg, cg, rest = ts >= ts[k], Rb, cb, a
        else:
            k = ef.argmin()
            use, Rg, cg, rest = ts <= ts[k], Rf, cf, b
        for j in range(1, len(ts) - 1):
            R[ts[j]], c[ts[j]] = (Rg[j], cg[j]) if use[j] else (R[rest], c[rest])


def box_distance(p, R, c):
    """Distance of points p (...,3) to the box from outside (0 inside)."""
    q = np.abs((p - c) @ R) - SIDE / 2
    return np.linalg.norm(np.maximum(q, 0), axis=-1)


def runs(mask):
    """[(start, end)) of the True runs."""
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def moves_with_hand(tips, c):
    """(T,) True in frames of a window where cube and palm make the same clear movement."""
    T, out = len(c), np.zeros(len(c), bool)
    palm = tips[:, PALM].mean(1)
    for t in range(T - MOVE_WIN):
        dc, dp = c[t + MOVE_WIN] - c[t], palm[t + MOVE_WIN] - palm[t]
        lc, lp = np.linalg.norm(dc), np.linalg.norm(dp)
        if lc > MOVE_MIN and np.linalg.norm(dc - dp) < MOVE_MATCH * max(lc, lp):   # NaN -> False
            out[t:t + MOVE_WIN + 1] = True
    return out


def grasp_centre(tips):
    """Between the thumb and the mean of the other fingertips."""
    return (tips[:, 0] + tips[:, 1:5].mean(1)) / 2


def label_episode(tips, cube, details=False):
    T = len(tips)
    R, c, seen = track_cube(tips, cube)
    held = moves_with_hand(tips, c)
    centre = grasp_centre(tips)
    opening = np.linalg.norm(tips[:, 1:5] - tips[:, :1], axis=-1).mean(1)
    span = np.linalg.norm(tips[:, 1] - tips[:, 0], axis=-1)
    grasp = np.zeros((T, 5), bool)
    valid = np.isfinite(c).all(1) & np.isfinite(tips).all((1, 2))
    info = []

    for a, b in runs(held):
        if b - a < MIN_HELD:
            continue
        shift = np.median(c[a:b] - centre[a:b], axis=0)        # hand-cube offset of this grasp
        fingers = np.zeros(5, bool)
        if (seen[a:b].sum() >= MIN_SEEN and np.linalg.norm(shift) < MAX_OFFSET
                and np.median(span[a:b]) < MAX_SPAN):
            tip = tips[a:b, :5] + shift
            d = np.array([box_distance(tip[k], R[a + k], c[a + k]) for k in range(b - a)])
            near = np.median(d, axis=0) < NEAR
            u = tip - c[a:b, None]
            u = u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-6)
            oppose = np.median(np.einsum("tj,tfj->tf", u[:, 0], u[:, 1:]), axis=0) < OPPOSE_COS
            if near[0] and (near[1:] & oppose).any():          # opposition of the grasp as a whole: the tracked
                fingers = near                                 # thumb-index gap is too small to test each finger
        if not fingers.any():
            valid[max(0, a - EXTEND):b + EXTEND] = False
            continue
        closed = opening < np.median(opening[a:b]) + CLOSED

        def at_cube(t, ref):                                   # offset from the 3 grasp frames nearest to t
            return np.linalg.norm(centre[t] + np.median((c - centre)[ref], axis=0) - c[t]) < AT_CUBE

        lo, hi = a, b
        while hi - lo > MIN_RUN and not closed[lo]:            # cube window starts before the hand has closed
            lo += 1
        while 0 < lo <= a and lo > a - EXTEND and closed[lo - 1] and at_cube(lo - 1, slice(a, a + 3)):
            lo -= 1
        while hi - lo > MIN_RUN and not closed[hi - 1]:
            hi -= 1
        while b <= hi < min(T, b + EXTEND) and closed[hi] and at_cube(hi, slice(b - 3, b)):
            hi += 1
        grasp[lo:hi] |= fingers
        info.append((lo, hi, fingers, shift))
    for a, b in runs(grasp.any(1)):
        if b - a < MIN_RUN:
            grasp[a:b], valid[a:b] = False, False
    if not grasp.any():
        valid[:] = False

    pad = np.pad(grasp.astype(float), ((RAMP // 2, RAMP // 2), (0, 0)), mode="edge")
    soft = np.stack([np.convolve(pad[:, f], np.ones(RAMP) / RAMP, mode="valid") for f in range(5)], 1)
    if details:
        return soft.astype(np.float32), valid, dict(R=R, c=c, seen=seen, held=held, opening=opening, grasps=info)
    return soft.astype(np.float32), valid


def main():
    from load_dataset import CUBE, clean, first_stable, load_table, prepare_arrays, split_episodes
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plot", default=None)
    args = ap.parse_args()
    raw = split_episodes(*prepare_arrays(load_table()))
    cleaned = clean(raw)
    rows = {}
    print("ep  frames  seen%  valid%  held frames | contact frames: thumb index middle ring pinky | onset-release s")
    for i, e in raw.items():
        cube = e["obj"][first_stable(e["obj"]):][:, CUBE]
        y, valid, x = label_episode(cleaned[i]["tips"], cube, details=True)
        on = np.where(y[:, 0] > 0.5)[0]
        rows[i] = (y, valid, x)
        print(f"{i:>2} {len(y):>7} {100 * x['seen'].mean():>6.0f} {100 * valid.mean():>7.0f} {x['held'].sum():>6} | "
              + " ".join(f"{int((y[:, f] > 0.5).sum()):>5}" for f in range(5))
              + (f" | {on[0] / 10:.1f}-{on[-1] / 10:.1f}" if len(on) else " | NO GRASP"))
    print(f"episodes with a grasp: {sum((r[0] > 0.5).any() for r in rows.values())}/{len(rows)}")
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        n_rows = -(-len(rows) // 6)
        fig, axs = plt.subplots(n_rows, 6, figsize=(24, 2.2 * n_rows))
        for ax, (i, (y, valid, x)) in zip(axs.flat, rows.items()):
            ax.plot(100 * np.minimum(x["opening"], 0.15))                              # hand opening, cm
            ax.fill_between(range(len(y)), 0, 15, where=x["held"], alpha=0.15, color="k")   # cube moves with hand
            for f in range(5):
                ax.plot(10 * y[:, f] + 0.3 * f, "k" if f == 0 else f"C{f}", lw=1.5)    # labels, thumb black
            ax.plot(np.where(~valid)[0], np.full((~valid).sum(), 15.5), "r.")          # not trusted
            ax.set_title(f"ep {i}", fontsize=8)
        fig.tight_layout()
        fig.savefig(args.plot, dpi=60)


if __name__ == "__main__":
    main()
