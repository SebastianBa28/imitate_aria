# imitate_aria

Record demonstrations with **Meta Project Aria Gen2** glasses and post-process them into 3D
object trajectories (AINA recipe: segment on the first frame, track points with CoTracker3,
lift them to 3D with FoundationStereo depth from the front SLAM cameras).

## Requirements

- Linux x86_64 with glibc 2.34+ (Ubuntu 22.04 / 24.04)
- NVIDIA GPU + driver (tested on an RTX 4060 Ti, 8 GB)
- [uv](https://docs.astral.sh/uv/): `curl -LsSf https://astral.sh/uv/install.sh | sh`

## Setup (once)

```bash
git clone <this repo> && cd imitate_aria
bash scripts/setup.sh
```

This creates `.venv` from `uv.lock` (identical versions for everyone, CUDA 12.8 torch) and puts
FoundationStereo + its checkpoints in `third_party/FoundationStereo` (~5 GB). Re-running it is safe.

Pair the glasses once (needs the Aria Companion App on your phone):

```bash
uv run aria_doctor
uv run aria_gen2 auth pair
```

## Record

```bash
uv run python packages/data/record_session.py --name demo23 --data-dir raw_data
```

Press ENTER to stop; the `.vrs` is downloaded into `raw_data/` as `<name>_<mon><day>.vrs` (e.g. `demo23_nov24.vrs`; `_1`, `_2`, ... for repeats on the same day).

**Objects are detected on the first frame only.** Before starting, put the cube on the table next
to the tray and look down at both from 40–60 cm. Then start, hold still ~2 s, pick the cube, put it
in the tray, hold still ~1 s, stop.

## Post-process

```bash
uv run python packages/data/post_process.py --vrs raw_data/demo23_nov24.vrs
```

Useful options: `--stop N` (only the first N RGB frames, quick test),
`--start N` (start at RGB frame N; by default the script starts where the camera's exposure has settled and the glasses have a pose, and prints which frame it picked).
It prints, per object, the share of points with depth, the median depth and the point jitter while
still, and writes its files to `output/<recording>/` (change the base folder with `--out-dir`):

- `<recording>_aina.npz`: per frame the timestamp and glasses pose; per tracked point its 3D world
  position, depth, 2D pixel position and visibility; which object each point belongs to; the
  first-frame boxes and masks; metadata (fps, stride, ...). Missing values are NaN.
- `<recording>_rgb.mp4`: the same frames, downscaled to 640 px wide (`--video-width`, 0 = no video).
  Video frame t matches row t of every per-frame array.
- `<recording>_overlay.mp4`: the same video with the tracked points drawn on, for checking quality
  (`--no-overlay` to skip). One colour per object; filled dot = visible with a 3D position, hollow =
  visible but no depth, small red dot = hidden. Hand skeletons from the glasses' hand tracking: left
  white, right yellow (also saved in the npz as `hand_landmarks_*` / `hand_uv`).
- `<recording>_depth.mp4`: stereo depth from the front SLAM cameras (rectified left view, 768x768) in
  turbo colours (red = near, blue = far) shaded by surface orientation so edges show, black = no depth (`--no-depth-video` to skip).
- `<recording>_seg.jpg`: the first frame with the Grounding DINO boxes and SAM 2 masks drawn on.
  Check this first: points are only sampled inside these masks, so a bad mask means bad tracking.

The first run downloads more models: SAM 2.1-L (`sam2.1_l.pt`, into the folder you run from),
Grounding DINO (Hugging Face cache) and CoTracker3 (torch hub cache).

## Build the LeRobot dataset

```bash
uv run hf auth login                                   # once, token with write access
uv run python packages/data/log.py --push              # every output/<recording>/ becomes one episode
```

Builds `datasets/imitate-aria` locally and uploads it to `SebastianBa28/imitate-aria` (private; add
`--public` to change). Without `--push` it only builds locally; `--overwrite` rebuilds an existing local copy.
All recordings must share the same `--stride` (fps), `--video-width` and prompts (`PROMPTS` in `post_process.py`). Per frame it stores the RGB
video, `observation.state` (right-hand 5 fingertips), `observation.object_points`, `action` (fingertips at
the next frame) and `*_valid` flags (missing values are 0, never filled), all in each recording's VIO world
frame. Which object each point belongs to is in `meta/objects.json`. The overlay and depth videos are uploaded too, as
`debug.overlay` and `debug.depth` (for viewing only, not policy inputs).

## Contact head and grip force

`packages/policy/aina_fit.py` also trains a contact head (`CONTACT = True`): for each fingertip and each of the 30
future steps, the probability of contact. At deployment the contact becomes a joint offset that squeezes the cube.

```bash
uv run python packages/data/contact.py --plot labels.png      # labels of every demo. LOOK AT THESE FIRST
uv run python packages/policy/aina_fit.py                     # val/contact_* in wandb
```

The labels come from "cube moves with the palm + hand closed", not from fingertip distance: in the Dec 1 dataset the
tracked hand is ~5 cm off the tracked cube while carrying. The grasp timing is good (47 of 54 episodes; the other 7
are masked out), but which finger touches is not visible in the data: almost every grasp is labelled "all fingers".

The ORCA steps need [orca_core](https://github.com/orcahand/orca_core): `uv pip install -e path/to/orca_core`, or
`ORCA_CORE=path/to/orca_core`.

```bash
uv run python packages/deploy/orca_kin.py calibrate --free-motion free.npz   # scale per finger (tips (T,8,3))
uv run python packages/deploy/orca_kin.py check               # can ORCA reach the demos?
# then MAP_ORCA = True in packages/policy/dataset.py to train on the points ORCA reaches
uv run python packages/deploy/control.py identify forces.npz  # joint stiffness from load cell data
uv run --with pytest pytest packages/deploy/test_deploy.py    # no robot needed
```

`packages/deploy/control.py` is the control loop (`Deployer`). You connect your arm, hand and camera drivers and fill
in what must be measured in `Config`: cube mass, friction, joint stiffness, flange to ORCA mount.
