"""A virtual depth camera in the sim: the object points come from what one camera sees, sampled like the station's
tracker does it, instead of from every surface of the objects.

The real tracker (deploy/nodes/tracker_node.py) segments each object in the camera image at init, samples the
object's slots inside its mask where depth is valid (deploy/vision/queries.init_queries), lifts them with the depth
image (deploy/vision/lift.lift_points) and then follows them with CoTracker; a point the camera does not see is NaN
until it comes back. Here:
- the camera's depth and segmentation images are ray-cast in MuJoCo (mj_multiRay; no OpenGL, so it runs next to the
  viewer and headless). Rays hit the scene and the robot meshes (geom groups 0 and 1), not the hidden collision
  capsules (group 3);
- the slots are sampled by the same init_queries (one camera), so only the surfaces the camera sees get points,
  with the real lift's errors at the silhouettes;
- each slot then sticks to its object (perfect tracking) and is NaN in a tick where the camera cannot see the
  surface point it was sampled on: outside the image, or something nearer on its ray (the hand, the other object,
  the object's own front side once it turned).
Pinhole camera, no lens distortion, no depth noise, image horizon level (no roll). The camera is given by its
position, the point on the table it looks at, and its horizontal field of view.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SEE_GROUPS = np.array([1, 1, 0, 0, 0, 0], np.uint8)   # scene (0) + robot meshes (1), not the capsules (3)
SIZE = (960, 540)                                       # oak_node's published colour size: the tracker's K and radii
VISIBLE_TOL_M = 0.003                                   # a ray may stop this much before the slot's surface point


def look_at(pos, target):
    """T_base_cam (OpenCV axes: +z forward, +x image right, +y image down) at pos looking at target, horizon level.
    Straight down: image right = robot -y (top of the image = forward, +x)."""
    pos, target = np.asarray(pos, np.float64), np.asarray(target, np.float64)
    z = target - pos
    z /= max(np.linalg.norm(z), 1e-9)
    x = np.cross(z, [0.0, 0.0, 1.0])
    if np.linalg.norm(x) < 1e-6:
        x = np.array([0.0, -1.0, 0.0])
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.column_stack([x, np.cross(z, x), z]), pos
    return T


def intrinsics(hfov_deg, size):
    """Pinhole K with square pixels for a horizontal field of view; pixel centres at integer coordinates."""
    W, H = size
    f = (W / 2) / np.tan(np.deg2rad(hfov_deg) / 2)
    return np.array([[f, 0.0, (W - 1) / 2], [0.0, f, (H - 1) / 2], [0.0, 0.0, 1.0]])


def footprint(pos, target, hfov_deg, table_z, size=SIZE, far=2.0):
    """(4, 3) where the image corners' rays meet the table plane (or `far` m along the ray when they miss it):
    what the camera sees of the table, for the windows' maps and the viewer."""
    T, K = look_at(pos, target), intrinsics(hfov_deg, size)
    W, H = size
    out = []
    for u, v in ((0, 0), (W - 1, 0), (W - 1, H - 1), (0, H - 1)):
        r = T[:3, :3] @ np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
        r /= np.linalg.norm(r)
        s = (table_z - T[2, 3]) / r[2] if r[2] < -1e-6 else far
        out.append(T[:3, 3] + r * min(s, far))
    return np.array(out)


def calib_presets(conf, table_z):
    """{label: [x, y, z, target x, target y, hfov deg]} for the station's calibrated cameras (cameras.calibration):
    the position, where the optical axis meets the table, and the horizontal FOV of the real K (roll dropped)."""
    from deploy import config as cfg

    cc = conf.get("cameras") or {}
    path = cc.get("calibration")
    if not path or not cfg.resolve(path).exists():
        return {}
    calib = json.loads(Path(cfg.resolve(path)).read_text())
    labels = cc.get("label") or {}
    out = {}
    for name, c in (calib.get("cameras") or {}).items():
        T = np.asarray(calib["T_base_world"]) @ np.asarray(c["T_world_cam"])
        p, z = T[:3, 3], T[:3, 2]
        s = (table_z - p[2]) / z[2] if z[2] < -1e-6 else 1.0
        tgt = p + s * z
        hfov = float(np.rad2deg(2 * np.arctan(c["size"][0] / 2 / c["K"][0][0])))
        out[f"{labels.get(name, name)} OAK"] = [*map(float, p), float(tgt[0]), float(tgt[1]), round(hfov, 1)]
    return out


@dataclass
class Slots:
    """The sampled slots, each stuck to its object: points in the object's body frame (NaN rows = empty slots)."""
    body: np.ndarray        # (N,) MuJoCo body id of the slot's object, -1 = empty
    lifted: np.ndarray      # (N, 3) the point the tracker publishes (the lifted depth window), body frame
    surface: np.ndarray     # (N, 3) the surface point its pixel's ray hit at sampling (visibility), body frame
    report: dict


class SimCamera:
    def __init__(self, pos, target, hfov_deg=64.0, table_z=0.0, size=SIZE, z_range=(0.15, 1.5), name="sim_cam"):
        self.size, self.z_range, self.name, self.table_z = tuple(size), tuple(z_range), name, float(table_z)
        self.set(pos, target, hfov_deg)

    @classmethod
    def from_conf(cls, conf, table_z):
        """sim.camera: a preset (a calibrated camera's label or name, e.g. "Back OAK" / oak) and/or pos, target
        ([x, y] on the table), hfov_deg. Frame size and depth range from cameras.width/height and vision.z_range_m."""
        sc = (conf.get("sim") or {}).get("camera") or {}
        presets = calib_presets(conf, table_z)
        labels = (conf.get("cameras") or {}).get("label") or {}
        key = sc.get("preset")
        key = f"{labels.get(key, key)} OAK" if key and f"{labels.get(key, key)} OAK" in presets else key
        p = presets.get(key) or next(iter(presets.values()), [1.0, 0.0, 0.6, 0.5, 0.0, 64.0])
        pos, target, hfov = sc.get("pos", p[:3]), sc.get("target", p[3:5]), sc.get("hfov_deg", p[5])
        cc = conf.get("cameras") or {}
        size = (int(cc.get("width", SIZE[0])), int(cc.get("height", SIZE[1])))
        z_range = tuple((conf.get("vision") or {}).get("z_range_m", (0.15, 1.5)))
        return cls(pos, target, hfov, table_z, size, z_range)

    def set(self, pos, target, hfov_deg):
        """target: [x, y] (on the table) or [x, y, z]."""
        from deploy.vision.camera_model import CameraModel

        target = list(target) + ([self.table_z] if len(target) == 2 else [])
        self.pos, self.target, self.hfov = np.asarray(pos, np.float64), np.asarray(target, np.float64), float(hfov_deg)
        self.T = look_at(self.pos, self.target)
        self.model = CameraModel(self.name, intrinsics(self.hfov, self.size), [], self.size, self.T, None, self.z_range)

    def params(self):
        """[x, y, z, target x, target y, hfov deg] (the windows' slider layout)."""
        return [*map(float, self.pos), float(self.target[0]), float(self.target[1]), self.hfov]

    def footprint(self):
        return footprint(self.pos, self.target, self.hfov, self.table_z, self.size)

    # --- images ----------------------------------------------------------------------------------------------------
    def cast(self, m, d, scale=1.0):
        """Ray-cast images at scale x the camera's size: depth (H, W) m along the optical axis (NaN = nothing hit)
        and the MuJoCo body hit per pixel (-1 = nothing)."""
        import mujoco

        W, H = (int(round(self.size[0] * scale)), int(round(self.size[1] * scale)))
        K = intrinsics(self.hfov, (W, H))
        us, vs = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
        r = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones_like(us)], -1).reshape(-1, 3)
        r /= np.linalg.norm(r, axis=1, keepdims=True)
        n = len(r)
        geom, dist = np.zeros(n, np.int32), np.zeros(n)
        mujoco.mj_multiRay(m, d, self.pos, np.ascontiguousarray(r @ self.T[:3, :3].T).ravel(), SEE_GROUPS, True, -1,
                           geom, dist, None, n, 10.0)
        hit = geom >= 0
        depth = np.where(hit, dist * r[:, 2], np.nan).reshape(H, W)
        body = np.where(hit, m.geom_bodyid[np.maximum(geom, 0)], -1).reshape(H, W)
        return depth, body

    def sample(self, m, d, bodies, n_points, seed=0, queries=None, lift_radius=4):
        """The tracker's init on the ray-cast images: n_points[k] slots of object bodies[k], sampled inside its mask
        where depth is valid (init_queries, one camera). Returns Slots in the objects' body frames."""
        from deploy.vision.queries import init_queries

        depth, body = self.cast(m, d)
        depth_mm = np.where(np.isfinite(depth), np.round(depth * 1000.0), 0).clip(0, 65535).astype(np.uint16)
        masks = [body == b for b in bodies]
        q = {k: v for k, v in (queries or {}).items() if k in ("depth_tol_m", "depth_tol_rel", "mask_dilate_px")}
        tab = init_queries({self.name: self.model}, {self.name: depth_mm}, {self.name: masks}, list(n_points),
                           np.random.default_rng(seed), cross_camera=False, lift_radius=lift_radius, **q)
        N = tab.n
        slot_body = np.full(N, -1)
        lifted, surface = np.full((N, 3), np.nan), np.full((N, 3), np.nan)
        uv, idx = tab.uv[self.name], tab.slot[self.name]
        buf = self.model.depth_to_points(depth_mm)                 # the exact surface hit at each sampled pixel
        S = self.model.to_base(buf[uv[:, 1].astype(int), uv[:, 0].astype(int)]) if len(idx) else np.zeros((0, 3))
        for k, b in enumerate(bodies):
            R, x = d.xmat[b].reshape(3, 3), d.xpos[b]
            sel = tab.obj_id[idx] == k
            slot_body[idx[sel]] = b
            lifted[idx[sel]] = (tab.P0[idx[sel]] - x) @ R
            surface[idx[sel]] = (S[sel] - x) @ R
        rep = {"objects": [{"slots": int(o["slots"]), "sampled": int(o["per_camera"][self.name]["sampled"]),
                            "mask_px": int(o["per_camera"][self.name]["mask_px"])} for o in tab.report["objects"]]}
        return Slots(slot_body, lifted, surface, rep)

    def visible(self, m, d, P, body):
        """(N,) bool: the camera sees base-frame surface points P (N, 3) of the given bodies now: in front, inside
        the image, and the first thing on the ray from the camera is that body, at the point (VISIBLE_TOL_M)."""
        import mujoco

        P = np.asarray(P, np.float64)
        out = np.zeros(len(P), bool)
        ok = np.isfinite(P).all(1) & (body >= 0)
        if not ok.any():
            return out
        Pc = self.model.from_base(P[ok])
        ok_img = (Pc[:, 2] > 1e-6) & self.model.in_image(self.model.project(Pc))
        v = P[ok] - self.pos
        dist_pt = np.linalg.norm(v, axis=1)
        n = len(v)
        geom, dist = np.zeros(n, np.int32), np.zeros(n)
        mujoco.mj_multiRay(m, d, self.pos, np.ascontiguousarray(v / dist_pt[:, None]).ravel(), SEE_GROUPS, True, -1,
                           geom, dist, None, n, 10.0)
        hit_body = np.where(geom >= 0, m.geom_bodyid[np.maximum(geom, 0)], -2)
        out[ok] = ok_img & (hit_body == body[ok]) & (dist >= dist_pt - VISIBLE_TOL_M)
        return out

    def preview(self, m, d, bodies, points=None, scale=1 / 3):
        """(H, W, 3) uint8 picture of what the camera sees: grey by depth (near = light), the objects in their map
        colours (cube red, tray brown), the robot blue; points (N, 3) base frame drawn as yellow dots."""
        depth, body = self.cast(m, d, scale)
        g = np.where(np.isfinite(depth), 220 - 140 * np.clip((depth - 0.2) / 1.3, 0, 1), 30)
        img = np.repeat(g[..., None], 3, -1)
        colours = ((220, 50, 50), (184, 134, 75))
        for k, b in enumerate(bodies):
            img[body == b] = np.array(colours[k % 2]) * (0.55 + 0.45 * img[body == b][:, :1] / 220)
        robot = (body > 0) & ~np.isin(body, bodies)
        img[robot] = np.array((90, 130, 210)) * (0.55 + 0.45 * img[robot][:, :1] / 220)
        if points is not None and len(points):
            P = np.asarray(points)[np.isfinite(points).all(1)]
            uv = self.model.project(self.model.from_base(P)) * scale
            H, W = depth.shape
            u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
            keep = (u >= 0) & (v >= 0) & (u < W) & (v < H)
            img[v[keep], u[keep]] = (255, 230, 40)
        return img.astype(np.uint8)


def draw(scn, cam, points, mujoco, obj_id=None, rgba_points=((1.0, 0.85, 0.1, 0.9), (0.2, 0.9, 0.9, 0.9))):
    """Into a viewer's user_scn (after the caller's geoms): the camera (a box), its view pyramid down to the table,
    and the points it sees now (small spheres, cube yellow, tray cyan; NaN = not seen)."""
    def add(kind, size, pos=None, rgba=(1, 1, 1, 1), frm=None, to=None):
        if scn.ngeom >= scn.maxgeom:
            return
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, kind, np.asarray(size, float) if frm is None else np.zeros(3),
                            np.zeros(3) if pos is None else np.asarray(pos, float), np.eye(3).reshape(9),
                            np.asarray(rgba, np.float32))
        if frm is not None:
            mujoco.mjv_connector(g, kind, size[0], np.asarray(frm, float), np.asarray(to, float))
        scn.ngeom += 1

    purple = (0.75, 0.35, 1.0, 0.8)
    add(mujoco.mjtGeom.mjGEOM_SPHERE, [0.02, 0, 0], cam.pos, purple)
    corners = cam.footprint()
    for i, c in enumerate(corners):
        add(mujoco.mjtGeom.mjGEOM_CAPSULE, [0.0015], rgba=purple, frm=cam.pos, to=c)
        add(mujoco.mjtGeom.mjGEOM_CAPSULE, [0.0015], rgba=purple, frm=c, to=corners[(i + 1) % 4])
    if points is None:
        return
    for i, p in enumerate(points):
        if np.isfinite(p).all():
            add(mujoco.mjtGeom.mjGEOM_SPHERE, [0.0025, 0, 0], p,
                rgba_points[int(obj_id[i]) % 2] if obj_id is not None else rgba_points[0])
