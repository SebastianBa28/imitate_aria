#!/usr/bin/env python3
"""Convert the Franka Panda and ORCA v2 visual meshes into one compact file for the dashboard (Arm card).

    pixi run python tools/convert_robot_meshes.py                 # from packages/deploy
    pixi run python tools/convert_robot_meshes.py --rwr ~/rwr_system --panda-cell 0.004 --orca-cell 0.0012 --palm-cell 0.0025

Sources (rwr_system, src/viz/models): franka_panda/meshes/visual/link0..7.dae (COLLADA, metres; the Franka
gripper hand/finger meshes are not mounted and skipped) and orcahand_v2/meshes/right/*.stl (binary STL in mm),
with the visual origins of orcahand_v2.urdf.xacro (the Panda links have none).

Output: assets/robot/meshes.bin + assets/robot/meshes.json (served by the station at /robot, see
station/server.py ROBOT_ASSETS). Each mesh is indexed triangles in the frame of the URDF link it belongs to:
    positions float32 xyz | normals int8 xyz_ (x127) | colours uint8 rgba | indices uint32
Panda: "right_link0".."right_link7" (the controller's link names, same geometry as panda_link0..7).
ORCA: its link names (tower, palm, index_ap, ...). The forearm is fixed to the tower, so it is baked into
"tower" (the part fixed to the flange through the adapter plate); "palm" and the finger links turn with the wrist
joint (tower -> palm) and the finger joints, posed in the browser.
Decimation: vertex clustering on a grid (cell size per robot), smooth normals per merged vertex.
"""
import argparse
import json
import re
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from imitate_common import hand
from imitate_common.orca_kinematics import OrcaHand
from imitate_common.urdf import rpy_matrix

DEPLOY = Path(__file__).resolve().parents[1]
ORCA_COLOUR = (0.86, 0.86, 0.84)


# --- readers ---------------------------------------------------------------------------------------------
def read_stl(path):
    """Binary STL -> (n, 3, 3) float64 triangles."""
    data = path.read_bytes()
    n = struct.unpack_from("<I", data, 80)[0]
    if 84 + 50 * n != len(data):
        raise ValueError(f"{path}: not a binary STL")
    rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n, offset=84)
    return rec["v"].astype(np.float64)


def _tag(el):
    return el.tag.split("}")[-1]


def read_dae(path):
    """COLLADA -> list of ((n, 3, 3) triangles in the file's root frame, rgb). Applies node matrices (nested)."""
    root = ET.parse(path).getroot()
    ns = {"c": root.tag[1:].split("}")[0]} if root.tag.startswith("{") else {}
    q = (lambda s: s.replace("c:", "")) if not ns else (lambda s: s)
    unit = root.find(q(".//c:asset/c:unit"), ns)
    meter = float(unit.get("meter", "1")) if unit is not None else 1.0

    # materials -> diffuse colour
    effect_colour = {}
    for eff in root.iterfind(q(".//c:library_effects/c:effect"), ns):
        col = eff.find(q(".//c:diffuse/c:color"), ns)
        if col is not None:
            effect_colour[eff.get("id")] = tuple(float(x) for x in col.text.split()[:3])
    material_colour = {}
    for mat in root.iterfind(q(".//c:library_materials/c:material"), ns):
        ie = mat.find(q("c:instance_effect"), ns)
        if ie is not None:
            material_colour[mat.get("id")] = effect_colour.get(ie.get("url", "#")[1:], (0.8, 0.8, 0.8))

    # geometries -> list of (triangles, material symbol)
    geoms = {}
    for g in root.iterfind(q(".//c:library_geometries/c:geometry"), ns):
        mesh = g.find(q("c:mesh"), ns)
        if mesh is None:
            continue
        sources = {}
        for src in mesh.iterfind(q("c:source"), ns):
            fa = src.find(q("c:float_array"), ns)
            acc = src.find(q(".//c:accessor"), ns)
            stride = int(acc.get("stride", "3")) if acc is not None else 3
            sources[src.get("id")] = np.array(fa.text.split(), dtype=np.float64).reshape(-1, stride)
        vert_alias = {}
        for v in mesh.iterfind(q("c:vertices"), ns):
            inp = v.find(q("c:input[@semantic='POSITION']"), ns)
            vert_alias[v.get("id")] = inp.get("source")[1:]
        parts = []
        for prim in list(mesh):
            kind = _tag(prim)
            if kind not in ("triangles", "polylist", "polygons"):
                continue
            inputs = prim.findall(q("c:input"), ns)
            n_off = max(int(i.get("offset", "0")) for i in inputs) + 1
            vin = next(i for i in inputs if i.get("semantic") == "VERTEX")
            pos = sources[vert_alias.get(vin.get("source")[1:], vin.get("source")[1:])][:, :3]
            voff = int(vin.get("offset", "0"))
            if kind == "polygons":
                plist = [np.array(p.text.split(), dtype=np.int64) for p in prim.iterfind(q("c:p"), ns)]
                counts = np.array([len(p) // n_off for p in plist])
                idx = np.concatenate(plist) if plist else np.zeros(0, np.int64)
            else:
                p = prim.find(q("c:p"), ns)
                idx = np.array(p.text.split(), dtype=np.int64) if p is not None and p.text else np.zeros(0, np.int64)
                if kind == "polylist":
                    counts = np.array(prim.find(q("c:vcount"), ns).text.split(), dtype=np.int64)
                else:
                    counts = np.full(len(idx) // (3 * n_off), 3)
            vi = idx.reshape(-1, n_off)[:, voff]
            tris, start = [], 0
            for cnt in counts:              # fan-triangulate polygons
                poly = vi[start:start + cnt]
                start += cnt
                for k in range(1, cnt - 1):
                    tris.append((poly[0], poly[k], poly[k + 1]))
            if tris:
                parts.append((pos[np.array(tris)], prim.get("material", "")))
        geoms[g.get("id")] = parts

    out = []

    def visit(node, T):
        for ch in list(node):
            kind = _tag(ch)
            if kind == "matrix":
                T = T @ np.array(ch.text.split(), dtype=np.float64).reshape(4, 4)
            elif kind == "translate":
                M = np.eye(4)
                M[:3, 3] = [float(x) for x in ch.text.split()]
                T = T @ M
            elif kind == "scale":
                M = np.diag([*(float(x) for x in ch.text.split()), 1.0])
                T = T @ M
            elif kind == "rotate":
                x, y, z, a = (float(v) for v in ch.text.split())
                axis = np.array([x, y, z]) / np.linalg.norm([x, y, z])
                c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
                K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
                M = np.eye(4)
                M[:3, :3] = np.eye(3) + s * K + (1 - c) * K @ K
                T = T @ M
        for ch in list(node):
            kind = _tag(ch)
            if kind == "instance_geometry":
                binds = {b.get("symbol"): b.get("target", "#")[1:]
                         for b in ch.iterfind(q(".//c:instance_material"), ns)}
                for tris, sym in geoms.get(ch.get("url", "#")[1:], []):
                    t = tris @ T[:3, :3].T + T[:3, 3]
                    out.append((t * meter, material_colour.get(binds.get(sym, sym), (0.8, 0.8, 0.8))))
            elif kind == "node":
                visit(ch, T)

    for scene in root.iterfind(q(".//c:library_visual_scenes/c:visual_scene"), ns):
        visit(scene, np.eye(4))
    return out


# --- decimation ------------------------------------------------------------------------------------------
def cluster(tris, colours, cell):
    """Vertex clustering: merge vertices on a grid of `cell` m, drop collapsed triangles. tris (n, 3, 3), colours
    (n, 3) per triangle. Returns positions (m, 3), normals (m, 3), vertex colours (m, 3), indices (k, 3)."""
    v = tris.reshape(-1, 3)
    keys = np.floor(v / cell).astype(np.int64)
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    nv = inv.max() + 1
    pos = np.zeros((nv, 3))
    cnt = np.zeros(nv)
    np.add.at(pos, inv, v)
    np.add.at(cnt, inv, 1)
    pos /= cnt[:, None]
    idx = inv.reshape(-1, 3)
    keep = (idx[:, 0] != idx[:, 1]) & (idx[:, 1] != idx[:, 2]) & (idx[:, 0] != idx[:, 2])
    idx, colours = idx[keep], colours[keep]
    # drop duplicate triangles (same vertex set)
    _, first = np.unique(np.sort(idx, axis=1), axis=0, return_index=True)
    idx, colours = idx[np.sort(first)], colours[np.sort(first)]
    # compact vertices
    used, idx = np.unique(idx, return_inverse=True)
    idx = idx.reshape(-1, 3)
    pos = pos[used]
    fn = np.cross(pos[idx[:, 1]] - pos[idx[:, 0]], pos[idx[:, 2]] - pos[idx[:, 0]])   # area-weighted
    nrm = np.zeros_like(pos)
    for k in range(3):
        np.add.at(nrm, idx[:, k], fn)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    col = np.zeros_like(pos)
    w = np.zeros(len(pos))
    for k in range(3):
        np.add.at(col, idx[:, k], colours)
        np.add.at(w, idx[:, k], 1)
    col /= np.maximum(w, 1)[:, None]
    return pos, nrm, col, idx


def transform(tris, T):
    return tris @ T[:3, :3].T + T[:3, 3]


def pose(xyz, rpy):
    T = np.eye(4)
    T[:3, :3] = rpy_matrix(*rpy)
    T[:3, 3] = xyz
    return T


# --- main ------------------------------------------------------------------------------------------------
def orca_visuals(xacro):
    """link name -> (stl file name, T_link_visual (4x4), scale) from orcahand_v2.urdf.xacro."""
    root = ET.fromstring(re.sub(r"\$\([^)]*\)", "right", xacro.read_text()))
    out = {}
    for link in root.iter("link"):
        vis = link.find("visual")
        if vis is None:
            continue
        o, m = vis.find("origin"), vis.find("geometry/mesh")
        xyz = [float(x) for x in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
        rpy = [float(x) for x in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
        scale = float(m.get("scale", "1 1 1").split()[0])
        out[link.get("name")] = (m.get("filename").split("/")[-1], pose(xyz, rpy), scale)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rwr", default=str(Path.home() / "rwr_system"), help="rwr_system checkout")
    ap.add_argument("--out", default=str(DEPLOY / "assets" / "robot"))
    ap.add_argument("--panda-cell", type=float, default=0.004, help="Panda clustering cell (m)")
    ap.add_argument("--orca-cell", type=float, default=0.0012, help="ORCA finger clustering cell (m)")
    ap.add_argument("--palm-cell", type=float, default=0.0025, help="ORCA palm and forearm + tower cell (m)")
    args = ap.parse_args()
    models = Path(args.rwr).expanduser() / "src" / "viz" / "models"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    meshes = {}   # name -> (tris (n,3,3), colours (n,3), cell)
    for i in range(8):
        parts = read_dae(models / "franka_panda" / "meshes" / "visual" / f"link{i}.dae")
        tris = np.concatenate([t for t, _ in parts])
        cols = np.concatenate([np.tile(c, (len(t), 1)) for t, c in parts])
        meshes[f"right_link{i}"] = (tris, cols, args.panda_cell)

    vis = orca_visuals(models / "orcahand_v2" / "orcahand_v2.urdf.xacro")
    stl_dir = models / "orcahand_v2" / "meshes" / "right"
    model = OrcaHand(base="hand_root")
    q0 = np.zeros(hand.NUM_JOINTS)
    T_root_tower = model.transform("hand_root", "tower", q0)
    for link, (fname, T_vis, scale) in vis.items():
        tris = transform(read_stl(stl_dir / fname) * scale, T_vis)
        if link == "forearm":   # fixed to the tower: bake into the tower frame
            T_tower_forearm = np.linalg.inv(T_root_tower) @ model.transform("hand_root", "forearm", q0)
            tris, link = transform(tris, T_tower_forearm), "tower"
        cols = np.tile(ORCA_COLOUR, (len(tris), 1))
        if link in meshes:
            t0, c0, _ = meshes[link]
            tris, cols = np.concatenate([t0, tris]), np.concatenate([c0, cols])
        meshes[link] = (tris, cols, args.palm_cell if link in ("palm", "tower") else args.orca_cell)

    blob, manifest, total_in, total_out = bytearray(), {}, 0, 0
    for name, (tris, cols, cell) in meshes.items():
        pos, nrm, col, idx = cluster(tris, cols, cell)
        total_in += len(tris)
        total_out += len(idx)
        entry = {"vertices": int(len(pos)), "triangles": int(len(idx))}
        for key, arr in (("positions", pos.astype("<f4")),
                         ("normals", np.c_[np.round(nrm * 127), np.zeros(len(nrm))].astype("i1")),
                         ("colours", np.c_[np.round(col * 255), np.full(len(col), 255)].astype("u1")),
                         ("indices", idx.astype("<u4"))):
            while len(blob) % 4:
                blob.append(0)
            entry[key] = [len(blob), arr.size]
            blob += arr.tobytes()
        manifest[name] = entry
        print(f"{name:28s} {len(tris):7d} -> {len(idx):6d} triangles")
    (out / "meshes.bin").write_bytes(bytes(blob))
    (out / "meshes.json").write_text(json.dumps({
        "format": "indexed triangles per link frame: positions f32 xyz, normals i8 xyz_ /127, colours u8 rgba, "
                  "indices u32; [byte offset, element count] into meshes.bin",
        "source": "tools/convert_robot_meshes.py (rwr_system src/viz/models)",
        "meshes": manifest}, indent=1))
    print(f"total {total_in} -> {total_out} triangles, meshes.bin {len(blob) / 1e6:.2f} MB in {out}")


if __name__ == "__main__":
    main()
