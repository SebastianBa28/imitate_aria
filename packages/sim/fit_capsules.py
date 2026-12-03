"""Fit capsules to every robot link's mesh in the sim and write imitate_common/assets/collision_capsules.json.

The deploy side's collision guard (imitate_common/collision.py) is numpy only, so it uses these capsules instead of
the meshes. Each capsule is in its URDF link frame (= the MuJoCo body frame): segment a-b along the mesh's principal
axis, radius = the largest distance of a vertex to that axis, and the shortest segment whose capsule still contains
every vertex (covers the whole mesh: it is a safety check). Long or bent links get several capsules (the mesh cut
into equal slices along its main axis, one capsule per slice): one capsule around a whole Panda link was ~10 cm too
fat and made the guard block normal motions. Re-run after changing meshes or the hand mount.

    uv run python packages/sim/fit_capsules.py
"""
import json

import numpy as np

import sim  # noqa: F401  (sys.path)
from deploy import config as cfg
from imitate_common.collision import CAPSULES_PATH
from sim.model import VISUAL_GROUP, build


def fit(V):
    c = V.mean(0)
    _, _, Vt = np.linalg.svd(V - c, full_matrices=False)
    axis = Vt[0]
    t = (V - c) @ axis
    perp = np.linalg.norm((V - c) - np.outer(t, axis), axis=1)
    r = float(perp.max())
    # the shortest segment whose capsule still contains every vertex: a vertex at t with distance perp from the
    # axis is covered by the cap at lo when lo <= t + sqrt(r^2 - perp^2) (same for hi)
    reach = np.sqrt(np.maximum(r * r - perp * perp, 0.0))
    lo, hi = float(np.min(t + reach)), float(np.max(t - reach))
    if lo > hi:                       # shorter than it is wide: a sphere
        lo = hi = (t.min() + t.max()) / 2
        r = float(np.max(np.linalg.norm(V - (c + lo * axis), axis=1)))
    return c + lo * axis, c + hi * axis, r


PAD = 0.002     # m added to every radius: mesh triangles between two slices' vertices, rounding
# capsules per link: the Panda's links are bulky and bent, the hand's big parts less so, finger segments are small
PIECES = {**{f"right_link{i}": 3 for i in range(8)}, "forearm": 2, "tower": 2, "palm": 2}


def fit_pieces(V, k):
    """k capsules: the vertices cut into k equal slices along the main axis, each slice fitted on its own."""
    if k <= 1 or len(V) < 50 * k:
        return [fit(V)]
    c = V.mean(0)
    axis = np.linalg.svd(V - c, full_matrices=False)[2][0]
    t = (V - c) @ axis
    edges = np.linspace(t.min(), t.max(), k + 1)
    out, pending = [], np.zeros(len(V), dtype=bool)
    for i in range(k):
        pending |= (t >= edges[i]) & (t <= edges[i + 1])
        if pending.sum() >= 50 or i == k - 1:          # a nearly empty slice joins the next one: every vertex counts
            out.append(fit(V[pending]))
            pending[:] = False
    return out


def main():
    m = build(cfg.load())[0].compile()
    caps = {}
    for b in range(m.nbody):
        verts = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] != b or m.geom_group[g] != VISUAL_GROUP or m.geom_dataid[g] < 0:
                continue
            mid = m.geom_dataid[g]
            V = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            R = np.zeros(9)
            import mujoco
            mujoco.mju_quat2Mat(R, m.geom_quat[g])
            verts.append(V @ R.reshape(3, 3).T + m.geom_pos[g])   # geom frame -> body frame
        if not verts:
            continue
        name = m.body(b).name
        caps[name] = [{"a": np.round(a, 5).tolist(), "b": np.round(b_, 5).tolist(), "r": round(r + PAD, 5)}
                      for a, b_, r in fit_pieces(np.concatenate(verts), PIECES.get(name, 1))]
    CAPSULES_PATH.write_text(json.dumps(caps, indent=1) + "\n")
    for k, v in caps.items():
        print(f"{k:28s} {len(v)} capsule(s), radii " + ", ".join(f"{c['r'] * 100:.1f}" for c in v) + " cm")
    print(f"wrote {CAPSULES_PATH}")


if __name__ == "__main__":
    main()
