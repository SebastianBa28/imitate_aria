# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Imitation-learning data pipeline: record demonstrations with Meta Project Aria Gen2 glasses, turn each
`.vrs` into 3D object-point and hand trajectories (AINA recipe, arXiv 2511.16661), then pack all
recordings into a LeRobot dataset on the Hugging Face Hub. A second pipeline (`scene_*.py`) does the same for
in-scene demos from fixed RGB-D cameras (two OAKs; earlier demos D435 + OAK, recorded with `packages/deploy/tools/record_cams.py` on
branch `in-scene`), fused into a ChArUco-calibrated table frame. `packages/policy/il.py` and
`packages/deploy/control.py` are empty placeholders (the deploy code lives on other branches). All working code is
in `packages/data/`.

## Commands

Environment is managed by uv (Python 3.12, CUDA 12.8 torch, versions pinned in `uv.lock`). No tests,
linter or build step exist; these are standalone scripts (`package = false`). Scripts import their
siblings and the shared core package directly (`from dataset_io import ...`, `from aina.track import ...`), so run
them by path from the repo root, as below. Relative
defaults (`output/`, `datasets/`, `sam2.1_l.pt`) resolve against the cwd.

```bash
bash scripts/setup.sh                      # once: uv sync + FoundationStereo (pinned commit, patched) + checkpoint into third_party/
uv run python packages/data/record_session.py --name demo23 --data-dir raw_data/wild   # record, ENTER to stop (default dir is data/)
uv run python packages/data/post_process.py --vrs raw_data/wild/demo23_nov24.vrs   # full pipeline
uv run python packages/data/post_process.py --vrs ... --stop 60                    # quick test on first 60 frames
uv run python packages/data/post_process.py --vrs ... --append-to [DIR] [--keep-output]  # also append to datasets/imitate-aria, delete output folder
uv run python packages/data/log.py --overwrite | --append FOLDER... | --push [--public]  # build / append / upload (Hub: SebastianBa28/imitate-aria)
# in-scene (raw_data/scene/<demo>/, one folder per recording):
uv run python packages/data/scene_pack.py raw_data/scene/* [--delete-frames]     # JPEG/PNG -> color.mp4 + lossless FFV1 depth.mkv
uv run python packages/data/scene_calib.py --make-board   # printable ChArUco board (PNG+PDF) into packages/data/assets/
uv run python packages/data/scene_calib.py raw_data/scene/calib_nov30 [--square-mm 36]   # ChArUco clip -> cam_world_calib.json (T_world_cam, depth correction)
#   other board: --squares 10x5 --dictionary DICT_6X6_250 --square-mm 25 --marker-mm 18 --board-z-mm 3 (screen, nov29)
uv run python packages/data/scene_calib_view.py raw_data/scene/calib_nov30 [--ply]  # check: depth clouds fused in the table frame
uv run python packages/data/scene_handeye.py raw_data/scene/handeye_nov30* [--tag-mm 80] [--dry-run]  # -> world_base_calib.json (T_base_world)
uv run python packages/data/scene_process.py raw_data/scene/rubiks_insc_nov30 [--stop 60] [--calib none --cams oak] [--append-to]
uv run python packages/data/log.py --overwrite --input output/scene --repo-id SebastianBa28/imitate-aria-scene
# Aria -> in-scene reference demo's table frame (AINA domain alignment), then a separate aligned dataset:
uv run python packages/data/align.py output/wild/* output/rubiks_nov30* [--ref output/scene/<demo>] [--rotation pointing|kabsch2d|aina]
uv run python packages/data/log.py --overwrite --input output/wild output/scene --robot-frame --trim   # (or --align: table frame)
# batch QA: post-process every VRS into the dataset, one health line per npz, then summarize
bash logs/batch_nov27/run_batch.sh          # globs raw_data/*.vrs (VRS now live in raw_data/wild/: adjust)
uv run python logs/batch_nov27/health.py output/<stem>/<stem>_aina.npz
uv run python logs/batch_nov27/summarize.py   # stats.jsonl -> summary.md
```

Needs an NVIDIA GPU (developed on an 8 GB RTX 4060 Ti — keep memory use in mind; `--tracker online`
and `--scale` exist for this). First `post_process.py` run downloads SAM 2.1-L (`sam2.1_l.pt` into the
cwd), Grounding DINO (HF cache) and CoTracker3 (torch hub).

## Architecture

**Stages and their contracts** (each stage only reads the previous one's files):
1. `record_session.py` drives the `aria_gen2` CLI → `raw_data/<name>_<mon><day>.vrs`.
2. `post_process.py` (one file, all steps in `main()`) → `output/<stem>/`:
   auto-start (first frame with a VIO pose) → Grounding DINO boxes on **frame 0 only** (boxes over `--box-max-area` of the frame skipped: a hand over the
   cardboard box makes DINO box the whole table; if the cube is out of view or under the fingers, pass `--start`) → SAM 2
   masks → sample `N_POINTS` per mask → CoTracker3 tracks them through the clip (no re-detection) →
   rectify the two front SLAM cameras (`RectifiedStereo`) → FoundationStereo disparity → depth →
   project into RGB (`FastProjector`, z-buffered) → each tracked point reads depth in a
   `LIFT_RADIUS` window → VIO pose puts it in world. Hand landmarks come from on-device hand tracking
   (`read_hands`), wrist frames from landmarks 5/8/17 (`wrist_poses`).
   Main output is `<stem>_aina.npz`; its full schema is in the module docstring — keep that docstring
   and the README in sync when changing outputs.
3. `dataset_io.py` (`EpisodeWriter`) turns one output folder into one LeRobot episode (state/action =
   right-hand 5 fingertips + wrist + index/pinky knuckles = 24 values, action = next frame's state; object points; `*_valid` flags), creating the
   dataset from the first episode or reopening it with `LeRobotDataset.resume`. Used by both `log.py`
   and `post_process.py --append-to`; `meta/sources.json` (vrs stems) prevents duplicates,
   `meta/objects.json` holds the fixed per-object point-slot layout (`sum(N_POINTS)` slots).

**Shared core `packages/data/aina/`** (moved out of post_process.py, behaviour unchanged): `config.py` (PROMPTS,
N_POINTS, LIFT_RADIUS), `segment.py`, `track.py`, `lift.py` (window-median lift from a per-pixel 3D buffer),
`overlay.py`, `hands.py` (Aria landmark order, `openpose_to_aria`, `wrist_poses`), `geometry.py`, `scene_io.py`
(record_cams reader, raw or packed, frame pairing by `t_capture_s`, `find_calib`), `hands_wilor.py` (WiLoR +
`place_metric`).

**In-scene pipeline:** `scene_calib.py`: world = table frame from the board lying flat during the first `--flat-s`
seconds, then a joint least-squares fit over the frames both cameras see. `scene_process.py`: per camera seg/track/lift
with the aligned sensor depth (no FoundationStereo), `N_POINTS[k] // n_cams` points per camera, concatenated; WiLoR
hands triangulated across cameras or single view (metric shape + depth). Writes the Aria npz keys (plus per-camera
fields: `point_cam`, `T_world_cam`, `hand_uv` (C,T,...), `videos` JSON) to `output/scene/<demo>/`, so `dataset_io.py`
works unchanged. Scene episodes go into the Aria dataset (one camera, see Domain alignment) or a separate one. `scene_handeye.py` solves
`T_base_world` (robot base <- table) from hand-eye sessions (`record_handeye.py`: AprilTag on the flange, `poses.json`
with the ROS EE pose per still pose): loop `T_base_ee @ T_ee_tag = T_base_world @ T_world_cam @ T_cam_tag`,
`cv2.calibrateRobotWorldHandEye` init, then tag-corner reprojection least squares over all cameras; writes
`T_base_world` + a `handeye` block into `world_base_calib.json` next to the clip's `cam_world_calib.json` (written by
`scene_calib.py`), with the sha256 of the camera-world file it was solved against: after re-running `scene_calib.py`,
`load_calib` refuses the old `world_base_calib.json` until `scene_handeye.py` runs again (`load_calib(..., with_base=False)`
reads the camera part only). Clips from before the split have one `calib.json` with both, still read when
`cam_world_calib.json` is absent (`aina/scene_io.py`: `calib_file`, `load_calib`). The npz stays in the table frame; `log.py --robot-frame` applies `T_base_world`.
`docs/calibration.tex` explains frames, data flow and equations.

**Domain alignment (`align.py`, AINA Sec. III-B3):** one rigid transform per Aria recording into the in-scene
reference demo's table frame: yaw about z from the right hand at the start, translation = reference object-point
centroid minus the rotated Aria centroid (first `--frames` frames). Writes `<stem>_align.json` (`T_ref_world` + checks)
next to the npz and `output/align_check.png`. `dataset_io.py` applies frames at write time (npz untouched): native,
`--align` (reference table frame) or `--robot-frame` (`T_base_world` of the episode's / reference's calibration on top);
`--trim` cuts each episode after the right hand last was in the workspace (`trim_end`). `meta/settings.json` records
these; mismatching episodes are refused. Videos are always written. An in-scene episode can join an Aria dataset: one camera (`--scene-cam`, default the first) stands in for the Aria videos, letterboxed (`log.py --input output/wild output/scene`, Aria folders first since the first episode sets the video features). AINA's own yaw (full 3D Kabsch on 21 keypoints, then the Euler z angle) failed on our data: the
reference hand is held sideways and the Aria hands palm-down, so Kabsch wanted 60–140° of tilt. The default is the hand's
pointing direction (wrist → middle knuckle, xy), which agrees with a yaw-only 2D Kabsch within ~20°. The object heading
(cube → box) is only a check: layouts differ between demos. WiLoR comes from git; its pinned requirements are replaced via
`[[tool.uv.dependency-metadata]]` in pyproject (they would downgrade torch). Its MANO pickle is rewritten once
without chumpy.

**Conventions that span files:**
- Missing data is **NaN** in the npz (never zero/filled). `dataset_io.py` converts NaN → 0 plus a `*_valid`
  flag because LeRobot stats can't handle NaN.
- `T_a_b` maps b-frame points into frame a. "world" = on-device VIO frame (gravity-aligned, Z up),
  only consistent within one `session_idx`; data is never re-framed into a table/object frame.
- Row t of every per-frame array = frame t of every saved video (`_rgb`, `_overlay`, `_depth`).
- Objects tracked are set by the `PROMPTS` / `N_POINTS` constants in `aina/config.py` (not CLI
  flags). The first episode fixes prompts, `N_POINTS`, `--stride` and `--video-width` for the dataset;
  mismatching recordings are refused.
- Hand arrays have axis `(left, right)`; Aria landmark indices 0–4 are fingertips, 5 is wrist.
- `pyproject.toml` bans `opencv-python-headless` (pulled by lerobot) via `override-dependencies`;
  don't add xformers/flash-attn from FoundationStereo's environment (they downgrade torch).

`packages/data/legacy/visualize_hand_trajectories.py` predates the current pipeline: it expects files from older
`extract_hand_trajectories.py` / `extract_object_trajectories.py` scripts and an AprilTag table frame,
not `_aina.npz`.

## In-scene status (as of 2026-11-30)

- **Branches:** the recorders (`record_cams.py`, `record_handeye.py`) stay on `in-scene` (deploy, pixi env, shared
  with a collaborator); all processing is on `aina` (uv env), to be merged into `main`. The only contract between
  them is the recording folder format. `in-scene` already numbers OAKs by serial (`oak` = …AC0F00, `oak_1` = …9A2E00).
  IR dot projector on by default since `1397697` (`OAK_IR_MA = 800`, pushed 2026-11-30); worktree `../imitate_aria_in-scene`.
- **Data (`raw_data/scene/`, gitignored except `calib.json` + check images):** `calib_screen_nov29` (calibration,
  ChArUco 10x5 DICT_6X6 shown on a laptop screen, 25 mm squares by ruler, screen 3 mm above the table; its
  `calib.json` holds `T_world_cam` for both OAKs and a provisional `T_base_world`), `handeye_nov29_1` (tag seen by
  `oak_1` only) and `_2` (`oak` only), 18 poses each, unpacked (`scene_pack.py` needs `frames.csv`, hand-eye sessions
  have none), and one demo `rubiks_insc_nov29_2` (cube into a cardboard box), cropped in place to its first 8 s (241 frames per
  camera; the tail showed the operator walking to the PC, noted in its `session.json`) and processed into
  `output/scene/` with `calib_nov30_1` (cameras unmoved since nov29: tilts within 0.35°). Its `session.json` has
  `"calib": "calib_nov30_1"`: `find_calib` uses a demo's `"calib"` field first, then the same-day rule. `calib_nov30_1` = printed
  board 7x5, 30 mm squares / 22 mm markers, 5 mm thick, projector on, with depth correction.
  Originals of everything on the USB (`/media/sebas/USB/scene_nov29/`, demo folders still named `cup_insc_*`).
  The nov27 scene demos were deleted (cameras moved since).
- **Tested on real data:** two-camera calibration, hand-eye solve, two-camera fusion in `scene_process.py`
  (objects tracked 92–97 % visible, right hand triangulated in 57 % of frames, 7.5 px median reprojection).
- **Next session (printed ChArUco board):** measure a square and the flange AprilTag (nominal 80 mm, never measured);
  check `ir_dot_projector_ma: 800` in `session.json`; calibration clip with more tilt through both views; hand-eye poses incl. some seen by
  both cameras; `scene_calib.py` → `scene_calib_view.py` → `scene_handeye.py --tag-mm <measured>` → reprocess demos.
- **Licence:** WiLoR downloads the MANO hand model (non-commercial licence).
- **Pending:** `log.py --push` of `datasets/imitate-aria` (public repo is fine) awaits the user's go-ahead.

## Known problems (observed 2026-11-29, nov29 data)

1. **Sensor depth vs calibration (largest):** OAK depth reads too far, 8.3 % (`oak`) / 4.3 % (`oak_1`) on the
   table, so with raw depth the table lands at −43 / −25 mm instead of z = 0, and lifted points sit too low and
   too far from each camera (demo cube at ~0.6 cm height, centre should be ~3 cm). At least partly stereo bias with
   the IR projector off (`ir_dot_projector_ma: 0`): the cameras disagree, a wrong board size would scale both alike.
   The projector (on in `calib_nov30_1`) did not remove it: still 1.076 / 1.031 on the table. Now corrected: see to-do 2.
2. **Camera ↔ camera mismatch ~1–2 cm:** bias-corrected depth clouds still offset ~1 cm (median NN 14 mm, ICP
   ~9 mm / 3.5°); hand-eye solved per camera gives robot bases 22 mm / 0.5° apart; demo cube centroid differs 3 cm
   between cameras (partly different faces seen). Cause: weak stage-1 board (screen with glare in `oak`, small
   squares, little tilt). Self-consistency checks looked perfect (0.19 px RMS, 0.06 mm triangulation) but cannot
   see this.
3. **Absolute scale uncertain:** square size from a ruler on the screen; the triangulation check is blind to it.
   Depth ratios would imply 26–27 mm squares (confounded by problem 1); the hand-eye scale check gives 25.5 mm
   (+1.9 %, confounded by problem 2). Needs a measured printed board and a measured tag.
4. **Hand-eye limited by problem 2:** both sessions jointly 9.2 px RMS / 4.9 mm median, each alone 2.9–3.9 px;
   no pose links the cameras (each session saw the tag in one camera); tag size unmeasured (80 mm fits best of
   78/80/82). `T_base_world` in `calib_screen_nov29/calib.json` is provisional (~1–2 cm).
5. **Pipeline bugs / data handling:** fixed: `scene_calib.py` paired frames after a per-camera stride, so cameras
   one frame apart never matched (now pairs first, then detects); board layout was hardcoded (now `--squares`,
   `--dictionary`, `--board-z-mm`). Open: `scene_pack.py` cannot pack hand-eye sessions (no `frames.csv`, ~900 MB
   raw); two recording folders vanished from the repo copy for an unknown reason (restored from the USB) — keep the
   USB originals.

## To do: calibration / solver

Done: table frame (`scene_calib.py`), OAK ids by serial (`in-scene`), hand-eye capture tool (`record_handeye.py`),
solver (`scene_handeye.py`, synthetic test: 0.12 mm / 0.01°, scale 1.06 recovered as 1.060).

1. **Serial check (`scene_process.py`):** refuse a camera whose `meta.json` `device.serial` differs from the calib
   clip's (today only K and size are compared, too weak for two same-model OAKs). Store the serial per camera in
   `calib.json` (`scene_calib.py`); `scene_handeye.py` already compares it when present.
2. **Depth correction per camera** (problem 1). Reference = the ChArUco calibration (PnP/triangulation, metric
   through the measured square size); sensor depth is corrected to it, never the calibration to the depth. In order:
   (a) remove the cause: projector on + printed, caliper-measured board, re-calibrate; (b) measure the residual bias
   in `scene_calib_view.py`: sensor depth vs PnP depth of the board corners over the moving part of the clip (many
   distances, not just the table); (c) only if it stays > ~1 %: per-camera correction in `calib.json`, applied to
   depth in `scene_process.py`, modelled in disparity, `1/z_true = a/z_meas + b` (stereo error is a disparity
   offset, so a pure scale fitted at table distance would be wrong nearer/farther). **Done (2026-11-30):**
   `scene_calib.py` fits it on every board corner (refined poses) → `cameras.<cam>.depth_correction` +
   `depth_fit.png`; `SceneCamera.depth_corr` / `correct_depth` (scene_io) apply it in `depth_to_points`;
   `scene_process.py` sets it (`--no-depth-correction`), stores it in the npz; `scene_calib_view.py` uses it.
   `calib_nov30_1`: oak 5.6–6.9 %, oak_1 2.3–3.2 % far over 0.66–0.90 m, board error 48→4 / 21→3 mm. Open: on
   bare table wood oak still reads ~2 % far after correction (board corners, also flat on the table, are exact):
   surface-dependent stereo bias, cause unknown. `calib_screen_nov29` has no correction (re-running scene_calib.py
   would drop its hand-eye block).
3. **Robot-frame dataset option (`dataset_io.py`):** done 2026-11-30 (`--robot-frame`, for scene and aligned Aria
   episodes). `calib_nov30_1` has `T_base_world` (nov29 hand-eye sessions, cameras unmoved; tag 80 mm fits best,
   scale check 1.0025; joint 5.2 px / 4.8 mm median; per-session robot bases 6–7 mm / 0.5° apart, was 22 mm).
4. **Pack hand-eye sessions** (or teach `scene_pack.py` the `poses.json` layout).
5. **Later:** retarget human hand keypoints (fingertips, wrist) to the robot hand (AINA-style) at policy/deploy time.
6. **Real-data validation with the printed board:** calib RMS < ~1 px, `calib_check.jpg`, `scene_calib_view.py`
   (table at z = 0 for both cameras, clouds overlapping), hand-eye per-session agreement within a few mm, scale
   check ≈ 1, cross-camera centroid gap in `_stats.json`; end-of-session calib clip to detect drift.
