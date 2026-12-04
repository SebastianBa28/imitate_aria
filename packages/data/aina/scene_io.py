"""Read in-scene recordings made by packages/deploy/tools/record_cams.py (branch in-scene), raw or packed.

Recording folder (one per demo or calibration clip):
    session.json                  cameras, note, start time
    <cam>/frames.csv              index, colour/depth frame numbers, t_capture_s (host clock), t_host_s
    <cam>/meta.json               device, sizes, colour intrinsics (fx, fy, ppx, ppy, coeffs)
    <cam>/color/000000.jpg ...    raw: RGB JPEG          | packed (scene_pack.py): <cam>/color.mp4 (H.264)
    <cam>/depth/000000.png ...    raw: uint16 mm, 0=none | packed: <cam>/depth.mkv (FFV1 gray16le, lossless)
Depth is aligned to colour (same pixel = same point), in millimetres along the optical axis.
Frame i of colour/depth = row i of frames.csv. Cameras are not hardware-synced: pair by t_capture_s.
OAK colour is distorted (OpenCV rational model, 14 coeffs); RealSense colour has zero coefficients.

Depth correction: a camera's `depth_corr` (cam_world_calib.json cameras.<cam>.depth_correction, fitted by scene_calib.py)
is applied in depth_to_points: 1/z = a/z_sensor + b (z in m). The raw depth images are never changed.
"""
import csv
import glob
import hashlib
import json
import os

import cv2
import numpy as np


def is_recording(folder):
    return os.path.isfile(os.path.join(folder, "session.json"))


class SceneCamera:
    """One camera of a recording. Frames are read lazily and in order (fast for both JPEG folders and videos)."""

    def __init__(self, cam_dir):
        self.dir = cam_dir
        self.id = os.path.basename(os.path.normpath(cam_dir))
        with open(os.path.join(cam_dir, "meta.json")) as f:
            self.meta = json.load(f)
        with open(os.path.join(cam_dir, "frames.csv")) as f:
            rows = list(csv.DictReader(f))
        self.t = np.array([float(r["t_capture_s"]) for r in rows])
        intr = self.meta["intrinsics"]
        self.size = (int(intr["width"]), int(intr["height"]))      # (W, H)
        self.K = np.array([[intr["fx"], 0, intr["ppx"]], [0, intr["fy"], intr["ppy"]], [0, 0, 1]], np.float64)
        coeffs = np.asarray(intr.get("coeffs", []), np.float64)
        self.dist = coeffs if np.any(coeffs) else np.zeros(5)
        self.packed = os.path.isfile(os.path.join(cam_dir, "color.mp4")) and \
            os.path.isfile(os.path.join(cam_dir, "depth.mkv"))
        if not self.packed:
            n_c = len(glob.glob(os.path.join(cam_dir, "color", "*.jpg")))
            n_d = len(glob.glob(os.path.join(cam_dir, "depth", "*.png")))
            if n_c == 0:
                raise FileNotFoundError(f"{cam_dir}: no color/*.jpg and no color.mp4 + depth.mkv")
            if not (n_c == n_d == len(self.t)):
                print(f"  WARNING {self.id}: {n_c} colour / {n_d} depth images, {len(self.t)} rows in frames.csv")
        self._rays = None
        self.depth_corr = None        # {"a", "b"} from cam_world_calib.json, set by the caller (scene_process.py)

    def __len__(self):
        return len(self.t)

    # ----------------------------------------------------------------- frames
    def colors(self, idxs):
        """RGB uint8 frames for the sorted indices idxs (generator)."""
        if not self.packed:
            for i in idxs:
                yield cv2.cvtColor(cv2.imread(os.path.join(self.dir, "color", f"{i:06d}.jpg")), cv2.COLOR_BGR2RGB)
            return
        yield from _decode(os.path.join(self.dir, "color.mp4"), idxs, "rgb24")

    def depths(self, idxs):
        """uint16 depth images (mm, 0 = none) for the sorted indices idxs (generator)."""
        if not self.packed:
            for i in idxs:
                yield cv2.imread(os.path.join(self.dir, "depth", f"{i:06d}.png"), cv2.IMREAD_UNCHANGED)
            return
        yield from _decode(os.path.join(self.dir, "depth.mkv"), idxs, "gray16le")

    def color(self, i):
        return next(self.colors([i]))

    # ----------------------------------------------------------------- geometry
    def undistort_px(self, uv):
        """(N,2) distorted pixels -> (N,2) normalized image coords (x/z, y/z). NaN stays NaN."""
        uv = np.asarray(uv, np.float64).reshape(-1, 2)
        out = np.full_like(uv, np.nan)
        ok = np.isfinite(uv).all(1)
        if ok.any():
            out[ok] = cv2.undistortPoints(uv[ok].reshape(-1, 1, 2), self.K, self.dist).reshape(-1, 2)
        return out

    def rays(self):
        """(H,W,2) normalized coords of every pixel (cached)."""
        if self._rays is None:
            W, H = self.size
            us, vs = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
            self._rays = self.undistort_px(np.stack([us, vs], -1).reshape(-1, 2)).reshape(H, W, 2)
        return self._rays

    def depth_to_points(self, depth_mm, z_range=(0.15, 3.0)):
        """uint16 depth image -> (H,W,3) points in the camera frame (m), NaN where no depth / out of range.
        Applies self.depth_corr if set."""
        z = depth_mm.astype(np.float64) / 1000.0
        z[z <= 0] = np.nan
        if self.depth_corr is not None:
            z = correct_depth(z, self.depth_corr)
        z[(z < z_range[0]) | (z > z_range[1])] = np.nan
        r = self.rays()
        return np.stack([r[..., 0] * z, r[..., 1] * z, z], -1)

    def project(self, P_cam):
        """(N,3) camera-frame points -> (N,2) distorted pixels, NaN behind the camera or for NaN input."""
        P = np.asarray(P_cam, np.float64).reshape(-1, 3)
        out = np.full((len(P), 2), np.nan)
        ok = np.isfinite(P).all(1) & (P[:, 2] > 1e-6)
        if ok.any():
            uv, _ = cv2.projectPoints(P[ok], np.zeros(3), np.zeros(3), self.K, self.dist)
            out[ok] = uv.reshape(-1, 2)
        return out


def correct_depth(z, corr):
    """Sensor depth z (m, any shape) -> calibrated depth: 1/z_true = a/z + b (stereo error is a disparity offset
    and gain, so the correction is affine in inverse depth). NaN stays NaN."""
    return 1.0 / (corr["a"] / z + corr["b"])


def _decode(path, idxs, fmt):
    import av

    want = list(idxs)
    if not want:
        return
    k = 0
    with av.open(path) as c:
        for i, frame in enumerate(c.decode(video=0)):
            if i < want[k]:
                continue
            arr = frame.to_ndarray(format=fmt)
            while k < len(want) and want[k] == i:
                yield arr
                k += 1
            if k == len(want):
                return
    if k < len(want):
        raise IndexError(f"{path}: frame {want[k]} requested, the video has fewer frames")


class SceneRecording:
    """A recording folder: its cameras plus session info."""

    def __init__(self, folder):
        if not is_recording(folder):
            raise FileNotFoundError(f"{folder}: no session.json (not a record_cams.py recording)")
        self.dir = os.path.abspath(folder)
        self.name = os.path.basename(os.path.normpath(folder))
        with open(os.path.join(folder, "session.json")) as f:
            self.session = json.load(f)
        self.cams = {c: SceneCamera(os.path.join(folder, c)) for c in self.session["cameras"]
                     if os.path.isdir(os.path.join(folder, c))}

    def pair(self, ref, stride=1, max_dt=0.020):
        """Frame pairing on camera `ref`'s timeline: every stride-th ref frame, and for each other camera the
        frame nearest in t_capture_s. Returns (t (T,), {cam: (T,) frame index, -1 if > max_dt away})."""
        r = self.cams[ref]
        ridx = np.arange(0, len(r), stride)
        t = r.t[ridx]
        out = {ref: ridx}
        for cid, cam in self.cams.items():
            if cid == ref:
                continue
            j = np.clip(np.searchsorted(cam.t, t), 1, len(cam.t) - 1)
            j = np.where(np.abs(cam.t[j - 1] - t) <= np.abs(cam.t[j] - t), j - 1, j)
            out[cid] = np.where(np.abs(cam.t[j] - t) <= max_dt, j, -1)
        return t, out


# A calibration clip folder holds two files:
#   cam_world_calib.json   scene_calib.py (ChArUco board on the table): per camera T_world_cam, K, dist, depth correction
#   world_base_calib.json  scene_handeye.py (AprilTag on the flange): T_base_world + the "handeye" block, and the
#                          sha256 of the cam_world_calib.json it was solved against
# Clips calibrated before the split have one calib.json with both; it is still read when the new file is absent.
CAM_WORLD_FILE = "cam_world_calib.json"
WORLD_BASE_FILE = "world_base_calib.json"
LEGACY_CALIB_FILE = "calib.json"


def calib_file(path):
    """The camera-world calibration file of a calibration clip folder (cam_world_calib.json, else a legacy
    calib.json), or path itself if it is a file. None if the folder has neither."""
    if not os.path.isdir(path):
        return path
    for name in (CAM_WORLD_FILE, LEGACY_CALIB_FILE):
        p = os.path.join(path, name)
        if os.path.isfile(p):
            return p
    return None


def world_base_file(cam_world_path):
    """world_base_calib.json next to a camera-world calibration file."""
    return os.path.join(os.path.dirname(os.path.abspath(cam_world_path)), WORLD_BASE_FILE)


def file_sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load_calib(path, with_base=True):
    """Camera-world calibration (a clip folder, cam_world_calib.json or a legacy calib.json) -> dict with numpy
    T_world_cam / K / dist per camera, plus T_base_world (and "handeye") from world_base_calib.json next to it when
    present (else a legacy calib.json's own T_base_world, else None). Raises if world_base_calib.json was solved
    against another version of the camera-world file (scene_calib.py rerun since: rerun scene_handeye.py).
    with_base=False: the camera-world part only (T_base_world None, world_base_calib.json not read)."""
    src = calib_file(path)
    if src is None:
        raise FileNotFoundError(f"{path}: no {CAM_WORLD_FILE} or {LEGACY_CALIB_FILE} (run scene_calib.py)")
    with open(src) as f:
        c = json.load(f)
    for cam in c["cameras"].values():
        for k in ("T_world_cam", "K", "dist"):
            cam[k] = np.asarray(cam[k], np.float64)
    wb_path = world_base_file(src)
    if not with_base:
        c.pop("handeye", None)
        c["T_base_world"] = None
        return c
    if os.path.isfile(wb_path):
        with open(wb_path) as f:
            wb = json.load(f)
        want = wb.get("cam_world_sha256")
        if want is not None and want != file_sha256(src):
            raise ValueError(f"{wb_path} was solved against another version of {src} (scene_calib.py was rerun): "
                             "rerun scene_handeye.py")
        c["T_base_world"] = wb.get("T_base_world")
        if "handeye" in wb:
            c["handeye"] = wb["handeye"]
    c.setdefault("T_base_world", None)
    if c["T_base_world"] is not None:
        c["T_base_world"] = np.asarray(c["T_base_world"], np.float64)
    return c


def find_calib(rec_dir):
    """The camera-world calibration file (calib_file) for a demo. If its session.json has "calib" (a calibration clip folder name next to the demo,
    e.g. "calib_nov30_1"), that one. Otherwise the calibration clip (folder name starting with 'calib', same parent
    folder, already solved by scene_calib.py) from the same day: the latest one recorded before this demo, else the
    first one after it. None if there is none."""
    parent = os.path.dirname(os.path.abspath(rec_dir))
    with open(os.path.join(rec_dir, "session.json")) as f:
        session = json.load(f)
    started = session["started"]
    if session.get("calib"):
        d = os.path.join(parent, session["calib"])
        cj = calib_file(d) if os.path.isdir(d) else None
        if cj is None:
            raise FileNotFoundError(f"{rec_dir}/session.json names calib {session['calib']!r}, but {d} has no "
                                    f"{CAM_WORLD_FILE} or {LEGACY_CALIB_FILE}")
        return cj
    before, after = None, None
    for d in glob.glob(os.path.join(parent, "calib*")):
        cj, sj = calib_file(d), os.path.join(d, "session.json")
        if not (cj and os.path.isfile(sj)):
            continue
        with open(sj) as f:
            s = json.load(f)["started"]
        if s[:10] != started[:10]:
            continue
        if s <= started and (before is None or s > before[0]):
            before = (s, cj)
        if s > started and (after is None or s < after[0]):
            after = (s, cj)
    best = before or after
    return best[1] if best else None
