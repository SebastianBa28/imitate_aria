"""Record a short RGB-D clip from one OAK and segment its first frame, as a FoundationPose test scene.

    cd packages/deploy
    pixi run -e pose python tools/fp_capture.py                          # oak_1, 10 s, station.yaml prompts
    pixi run -e pose python tools/fp_capture.py --seconds 20 --label grasp --prompts "rubiks cube" "tray"
    pixi run -e pose python tools/fp_scene.py ../../raw_data/fp_scenes/<dir>          # then: track it

oak_node (and anything else using the camera) must NOT be running. The camera opens as in deployment
(station.yaml cameras: size, fps, lens, IR projector). A preview window shows the colour with the depth overlaid;
Enter in the terminal (or space in the window) starts recording, q quits without recording. Keep the objects
uncovered for the first second: frame 0 is segmented (Grounding DINO + SAM 2, station.yaml vision.segment).

Writes <repo>/raw_data/fp_scenes/<label>_<mon><day>[_N]/ in FoundationPose's scene layout:
  rgb/000000.png ...        colour
  depth/000000.png ...      uint16 mm, with cam_world_calib.json's depth correction applied (as the tracker does)
  depth_raw/000000.png ...  uint16 mm, as the camera sent it
  cam_K.txt                 3x3 K at the recorded size: the calibrated K (cam_world_calib.json), else the camera's
  masks_<object>/000000.png frame 0 mask per object (255 = object); segment.png shows boxes and masks
  meta.json                 camera, size, fps, lens, prompts -> objects, frame times
"""
import argparse
import datetime
import json
import select
import sys
import time

import cv2
import numpy as np

from deploy import config as cfg

REPO = cfg.DEPLOY_ROOT.parents[1]


def out_dir(label):
    base = REPO / "raw_data" / "fp_scenes"
    stem = f"{label}_{datetime.date.today().strftime('%b%d').lower()}"
    d, k = base / stem, 1
    while d.exists():
        d, k = base / f"{stem}_{k}", k + 1
    return d


def open_camera(name, cc):
    """Open OAK `name` as in deployment -> (cam, K, depth correction or None, mxid, K source). K and the depth
    correction are the calibrated ones (cam_world_calib.json), as the tracker uses them; else the camera's own K."""
    from deploy.hw.oak import OakCamera, assign, connected_mxids, lens_for
    from deploy.vision.camera_model import scale_intrinsics

    w, h, fps = cc["width"], cc["height"], cc["fps"]
    mxid = assign([name], cc.get("mxid"), connected_mxids())[name]
    cam = OakCamera(mxid, w, h, fps, cc.get("ir_projector_ma", 0), **lens_for(cc, name))
    print(f"{name}: {mxid}, {w}x{h} @ {fps}, lens {cam.lens} (factory {cam.lens_factory}, "
          f"focal x{cam.focal_scale:.4f}), USB {cam.usb}")
    K, corr, k_src = np.array(cam.K, np.float64), None, "camera (factory x focal_scale)"
    try:
        calib = json.loads(cfg.resolve(cc["cam_world_calib"]).read_text())["cameras"][name]
        K = scale_intrinsics(calib["K"], tuple(calib["size"]), (w, h))
        corr, k_src = calib.get("depth_correction"), f"cam_world_calib.json ({calib['size'][0]}x{calib['size'][1]})"
    except (OSError, KeyError, TypeError) as e:
        print(f"no calibration for {name} ({e!r}): using the camera's K, no depth correction")
    print(f"K from {k_src}: fx {K[0, 0]:.1f} fy {K[1, 1]:.1f} cx {K[0, 2]:.1f} cy {K[1, 2]:.1f}; "
          f"depth correction {'on' if corr else 'off'}")
    return cam, K, corr, mxid, k_src


def corrected_depth_mm(depth, corr):
    """uint16 mm depth with the calibration's depth correction applied (0 = no depth stays 0)."""
    from deploy.vision.camera_model import correct_depth
    if not corr:
        return depth
    z = depth.astype(np.float64) / 1e3
    with np.errstate(divide="ignore", invalid="ignore"):
        zc = np.where(z > 0, correct_depth(z, corr), 0.0)
    return np.clip(np.round(zc * 1e3), 0, 65535).astype(np.uint16)


def make_segmenter(vc):
    from deploy.vision.segment import Segmenter
    sc = vc.get("segment") or {}
    return Segmenter(vc.get("device", "cuda"), sc.get("dino_model", "IDEA-Research/grounding-dino-base"),
                     sc.get("sam_backend", "transformers"), sc.get("sam_model", "facebook/sam2.1-hiera-large"),
                     sc.get("box_thr", 0.25), sc.get("box_max_area"))


def main():
    from kinematics import contract

    conf = cfg.load()
    cc, vc = conf["cameras"], conf["vision"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", default="oak_1", choices=contract.CAMERAS)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--label", default="scene")
    ap.add_argument("--prompts", nargs="+", default=list(vc["prompts"]), help="Grounding DINO prompt per object")
    ap.add_argument("--objects", nargs="+", default=["cube", "tray"],
                    help="object names, one per prompt (= config/meshes/<name>.obj for fp_scene.py)")
    args = ap.parse_args()
    if len(args.objects) != len(args.prompts):
        sys.exit(f"--objects {args.objects} and --prompts {args.prompts} must have the same length")

    w, h, fps = cc["width"], cc["height"], cc["fps"]
    cam, K, corr, mxid, k_src = open_camera(args.camera, cc)

    def grab():
        while True:
            g = cam.queue.get()
            if g is not None:
                return cam.bgr(g["rgb"]), g["depth"].getFrame(), time.time()

    def preview(bgr, depth, text):
        d = cv2.applyColorMap(cv2.convertScaleAbs(depth, alpha=255 / 1500), cv2.COLORMAP_JET)
        v = cv2.addWeighted(bgr, 0.7, d, 0.3, 0)
        cv2.putText(v, text, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow("fp_capture", v)
        return cv2.waitKey(1) & 0xFF

    def enter_pressed():
        return sys.stdin.isatty() and select.select([sys.stdin], [], [], 0)[0] and sys.stdin.readline() is not None

    print("preview: Enter (terminal) or space (window) = record, q = quit")
    frames = []
    try:
        while True:
            bgr, depth, _ = grab()
            k = preview(bgr, depth, "Enter/space: record, q: quit")
            if k == ord("q"):
                return 0
            if k == ord(" ") or enter_pressed():
                break
        print(f"recording {args.seconds:g} s ...", flush=True)
        t_end = time.time() + args.seconds
        while time.time() < t_end:
            bgr, depth, t = grab()
            frames.append((bgr, depth, t))
            preview(bgr, depth, f"REC {t_end - time.time():4.1f} s")
    finally:
        cv2.destroyAllWindows()
        cam.close()

    d = out_dir(args.label)
    for sub in ("rgb", "depth", "depth_raw"):
        (d / sub).mkdir(parents=True)
    for i, (bgr, depth, _) in enumerate(frames):
        name = f"{i:06d}.png"
        cv2.imwrite(str(d / "rgb" / name), bgr)
        cv2.imwrite(str(d / "depth_raw" / name), depth)
        cv2.imwrite(str(d / "depth" / name), corrected_depth_mm(depth, corr))
    np.savetxt(d / "cam_K.txt", K)
    ts = [t for *_, t in frames]
    rate = (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 1 else 0.0
    print(f"{len(frames)} frames ({rate:.1f} fps) -> {d}")

    print("segmenting frame 0 ...", flush=True)
    seg = make_segmenter(vc)
    rgb0 = cv2.cvtColor(frames[0][0], cv2.COLOR_BGR2RGB)
    masks = seg.segment(rgb0, args.prompts)
    vis = frames[0][0].copy()
    colours = [(0, 255, 0), (255, 128, 0), (0, 128, 255), (255, 0, 255)]
    found = {}
    for k, (obj, prompt, m, box) in enumerate(zip(args.objects, args.prompts, masks, seg.last_boxes)):
        c = colours[k % len(colours)]
        if m is None:
            print(f"  {obj} ({prompt!r}): NOT FOUND")
            continue
        (d / f"masks_{obj}").mkdir()
        cv2.imwrite(str(d / f"masks_{obj}" / "000000.png"), m.astype(np.uint8) * 255)
        vis[m] = (0.5 * vis[m] + 0.5 * np.array(c)).astype(np.uint8)
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(vis, (x1, y1), (x2, y2), c, 2)
        cv2.putText(vis, obj, (x1, max(y1 - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, c, 2, cv2.LINE_AA)
        z = frames[0][1][m]
        z = z[z > 0]
        found[obj] = prompt
        print(f"  {obj} ({prompt!r}): {int(m.sum())} px, depth {np.median(z) / 1e3:.3f} m median "
              f"({100 * len(z) / m.sum():.0f} % of the mask has depth)")
    cv2.imwrite(str(d / "segment.png"), vis)
    (d / "meta.json").write_text(json.dumps({
        "camera": args.camera, "mxid": mxid, "size": [w, h], "fps_set": fps, "fps_measured": rate,
        "lens": cam.lens, "lens_factory": cam.lens_factory, "focal_scale": cam.focal_scale, "K_source": k_src,
        "depth_correction": corr, "objects": dict(zip(args.objects, args.prompts)), "segmented": found,
        "t": [t - ts[0] for t in ts]}, indent=1))
    print(f"masks + segment.png in {d}\nnext: pixi run -e pose python tools/fp_scene.py {d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
