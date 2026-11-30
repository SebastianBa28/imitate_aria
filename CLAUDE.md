# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Imitation learning from human demos recorded with Meta Project Aria Gen2 glasses, deployed on an ORCA v2 right hand + Franka Panda arm + two Luxonis OAK-D Pro AF cameras (the RealSense D435 was replaced on 2026-11-29). Three stages, each in `packages/`:

1. **data** (`packages/data/`): record `.vrs` → post-process into 3D object point tracks + hand landmarks → build a LeRobot dataset.
2. **policy** (`packages/policy/`): training; `il.py` is an empty placeholder. No trained policy exists yet.
3. **deploy** (`packages/deploy/`): ROS 2 nodes, policy runner, manual control and the dashboard server for the robot station; the dashboard page is in `packages/dashboard/web/`.

More docs: `README.md` (data pipeline, user-facing), `packages/deploy/README.md` (node/topic table, dashboard), `packages/deploy/spike/README.md` (first-time hardware checks), `docs/notes.md` (dated status, hardware history, design decisions, open ideas: read it before hardware work or when picking up teleop).

The system was ported from rwr_system (ETH RWR course code), checked out at `~/rwr_system`. Look there for how the hand and arm were driven before (`src/hand_control/hand_control_node.py`, `experiments/run_keyboard_teleop_franka.py`, `experiments/model_inference_node.py`).

## Shared code: `packages/common/imitate_common/`

Numpy only (no ROS or torch), used by both sides.

- `hand.py`: hand joint order/limits, `contract.py`: ROS topic/service names, `transforms.py`: pose helpers (quaternions `(x, y, z, w)`; `T_a_b` maps b-frame points into frame a).
- **Hand IK** (`orca_kinematics.py`, `hand_ik.py`): ORCA v2 right-hand FK from `assets/orcahand_v2_right.urdf` (kinematics-only copy of rwr_system's `src/viz/models/orcahand_v2/orcahand_v2.urdf.xacro`), and per-finger Levenberg-Marquardt IK from 5 fingertip targets to the 17 joints.
  - Palm frame: +z along the fingers, +x index→pinky, +y out of the palm. `transforms.wrist_frame` builds the same axes from Aria landmarks 5/8/17.
  - The ORCA `wrist` joint is set from outside (`solve(..., wrist_q=)`, default 0).
  - Optional `lock` (joints set elsewhere, e.g. thumb IP) and per-joint `posture_weight` (cost of leaving the warm start; default 0).
  - The wrist's zero matches orca_core's. The other joints' signs/zeros vs orca_core are unverified.
- **Arm kinematics** (`arm_kinematics.py`, `urdf.py` = shared URDF parser): Panda FK/Jacobian from `assets/panda_right.urdf`, a kinematics-only copy of the controller's `/paco/robot_description`.
  - Its flange `right_link8` *is* the controller's `/right/arm/end_effector_pose` (world offset 0, checked in `tests/test_arm_kinematics.py`).
  - Joint angles come from `contract.ARM_JOINT_STATE` (`/paco/joint_states`, `right_joint1..7`, 30 Hz). Match them by name: `/paco/franka/joint_states` has a different order.
  - The damped-least-squares `Panda.ik` is only for `mock_arm`, not for control.
- `retarget.py`, `arm_retarget.py`: Aria → ORCA / flange retargeting (see Teleop).

## Two separate environments

- **Data/training: uv** (root `pyproject.toml`, `uv.lock`, Python 3.12, CUDA 12.8 torch). `[tool.uv] package = false`: the scripts are standalone, not an installed package. Setup: `bash scripts/setup.sh` (runs `uv sync`, clones FoundationStereo at a pinned commit into `third_party/`, patches its deprecated autocast calls, downloads checkpoints).
  - Never add `opencv-python-headless`: it is overridden out because it clashes with `opencv-python`.
  - Never add `xformers`/`flash-attn` from FoundationStereo's environment.yml: they downgrade torch.
- **Robot: pixi** (`packages/deploy/pixi.toml`, ROS 2 Jazzy from RoboStack, `linux-64` + `osx-arm64`; `pixi.lock` is committed). Installs `imitate_common` and `deploy` as editable packages.
  - Envs `default` and `hw` (orca_core, pyrealsense2, depthai 2.32) share a solve group, so `hw`-only pins constrain `default` too.
  - `uvicorn` is pinned to `>=0.34.2,<0.35` because `orca_core==0.5.2` requires it. Without the pin, even `pixi install` fails.
  - No torch in this env yet; a trained policy will need it.
- The station runs on an Ubuntu laptop (RTX 5060, needs CUDA ≥ 12.8 builds), not a Mac as first planned: real-time vision needs an NVIDIA GPU. `osx-arm64` is still listed in the pixi platforms.

## Commands

Data pipeline (repo root):
```bash
uv run aria_doctor && uv run aria_gen2 auth pair                                    # once: pair the glasses (needs the Aria Companion App)
uv run python packages/data/record_session.py --name demo23 --data-dir raw_data   # ENTER stops; saves raw_data/<name>_<mon><day>.vrs
uv run python packages/data/post_process.py --vrs raw_data/demo23_nov24.vrs        # add --stop 60 for a quick test
uv run python packages/data/log.py [--push] [--overwrite]                           # output/*/ -> datasets/imitate-aria (LeRobot); --push needs `uv run hf auth login` once
```

Robot side (`cd packages/deploy`; tasks set `ROS_DOMAIN_ID` themselves, see "ROS networking"):
```bash
pixi run test                        # pytest -q tests ../common/tests (no ROS or hardware needed)
pixi run pytest -q tests/test_manual.py::test_jog_accumulates_and_stays_in_the_workspace   # one test
pixi run mock                        # everything simulated, domain 0; dashboard at http://127.0.0.1:8000
pixi run -e hw real-arm              # real Franka + both OAKs, simulated hand (domain 7); append camera:=mock oak:=mock to also simulate the cameras
pixi run -e hw real                  # real hand + both OAKs + Franka (domain 7); the hand moves to neutral on startup
pixi run -e hw spike-ping arm        # arm link check: expect "OK: ~30 Hz, frame 'world', position x y z"
pixi run spike-env                   # checks the pixi env imports (no hardware)
pixi run station                     # dashboard alone (domain 0); start/stop the mock nodes from its Processes card
pixi run -e hw station-real          # dashboard alone, real profile (domain 7): start the real hand/OAKs/policy from the card
pixi run -e hw station-real-arm      # same with a simulated hand
pixi run -e hw spike-orca            # reads hand joints, moves nothing; needs config/orca/right/calibration.yaml
pixi run -e hw ros2 launch launch/robot.launch.py profile:=real calibrate:=true   # recalibrate the hand (fingers sweep full range)
pixi run teleop                      # Aria-glasses teleop of the hand, all simulated (domain 0)
pixi run teleop-glasses              # real glasses (+ `uv run python packages/data/aria_stream.py` from the repo root), simulated hand
pixi run -e hw station-teleop-real   # dashboard; start hand, "Aria glasses" and the teleop policy node from the card (domain 7)
```

Launch options (`launch/robot.launch.py`, run from `packages/deploy/`):
- `profile:=mock|real`
- `hand:=mock|real`, `camera:=mock|real` (main OAK) and `oak:=mock|real|off` (second OAK) override the profile. The arm is never mocked in `real`.
- `station:=false`, `policy:=false`, `calibrate:=true`
- `aria:=mock|real` (teleop, default off)

The launch passes its selection to the station (`IMITATE_STATION_*`), so the Processes card matches what it started.

No linter or formatter is configured.

## Data pipeline architecture (`post_process.py`)

The AINA recipe (arXiv 2511.16661):
1. Grounding DINO box → SAM 2 mask on the **first sampled frame only**.
2. Sample `N_POINTS` per object inside each mask.
3. CoTracker3 tracks them through the whole clip (no re-detection).
4. FoundationStereo on the rectified front SLAM pair gives depth.
5. Points are lifted to 3D and put in the world frame with the VIO glasses pose.

- Detection runs on the first frame only, so recordings must start with every object in view: look down at them from 40–60 cm and hold still ~2 s before acting (README "Record"). By default the script skips ahead to the first frame where exposure has settled and a pose exists; `--start N` overrides that.
- Objects to track and point counts are `PROMPTS` / `N_POINTS` at the top of `post_process.py` (same order = `obj_id`). Other tuning constants are next to them.
- Output goes to `output/<recording>/`: `<stem>_aina.npz` plus `_rgb.mp4`, `_overlay.mp4`, `_depth.mp4`, `_seg.jpg`. Video frame t matches row t of every per-frame npz array. The module docstring documents every npz field; keep it in sync when changing outputs.
- Conventions: missing data is **NaN, never zero**. "world" is the on-device VIO frame (gravity-aligned, Z up), consistent only within one `session_idx`.
- `log.py` turns each `output/<recording>/` into one LeRobot episode:
  - `observation.state` = right-hand 5 fingertips, `action` = fingertips at the next frame, plus `observation.object_points`.
  - `*_valid` flags: missing values become 0 there, flagged invalid, never filled.
  - All recordings must share stride/fps, `--video-width` and `PROMPTS`.
  - Pushes to `SebastianBa28/imitate-aria` (private unless `--public`).

## Deploy architecture (`packages/deploy/`)

### Nodes and config
- Each node is its own Python process (`python -m deploy.nodes.<x>`):
  - `hand_node`: real ORCA via `deploy/hw/orca.py`, or a first-order-lag mock.
  - Cameras: two OAKs, both `oak_node`. The main one runs with `-p camera:=camera` (node `oak_camera`, `CAMERA_*` topics, the ones `policy_node` reads, `station.yaml` `camera:`); the second with the default `camera:=oak` (`OAK_*` topics, `oak:`). Each section's `device` MxId picks the unit and `label` is the dashboard's name for it. Mocks: `mock_camera` / `mock_camera -p camera:=oak` (node `mock_oak`).
  - `realsense_node` is unused (the RealSense was replaced; the `camera:` section now describes an OAK).
  - `mock_arm` (mock profile only), `aria_node`, `policy_node`, and the station server (`deploy.station.server`).
- Which nodes a profile runs, with which parameters, is defined once in `deploy/components.py` (ROS-free) and used by both the launch file and the dashboard.
- All topic names come from `imitate_common.contract`. All rates, limits, workspace and paths come from `config/station.yaml` (loaded by `deploy/config.py`; override the whole file with `IMITATE_DEPLOY_CONFIG=/path.yaml`). Don't hardcode either in nodes.
- Topics carry radians. `hand.py` tables are degrees, with `*_RAD` arrays derived from them. Joint order is `hand.JOINT_NAMES` (17 joints, same as orca_core's `joint_ids`).

### Safety: `policy_node` is the only node that commands the robot
Preserve all of these guarantees when editing.
- Statuses `idle | running | homing | manual | fault`. Commands on `/policy/command`: `start stop reset home manual live preview`.
- Starts in **preview**: actions go to `/policy/action_*` only. **live** also sends them to `/right/hand/command` and `/right/arm/end_effector_pose_cmd`. The mode changes only while idle.
- Every action is clamped to the hand ROMs and `arm.workspace`, and the arm moves at most `arm.max_step_m`/`max_step_deg` per tick.
- Start with the arm is refused when the measured arm pose is outside `arm.workspace` (otherwise targets clip to the box face and Live pulls the arm there). Home is still allowed from outside.
- Live only: an arm command is never more than `arm.max_lead_m` (2 cm) from the **measured** pose, so there is no wind-up if the arm lags or is blocked (rwr_system's arm init uses the same rule).
- Start/home/manual are refused when no node other than the station subscribes to the arm command topic, or when the arm pose's frame isn't `world`.
- Stale hand/arm observations (`*.stale_s`) or a policy exception → `fault`.
- **Hand speed is not limited** (user's explicit choice). `hand.max_step_deg` and `manual.hand_max_step_deg` are `null` (= no limit, as in rwr_system); the motors run `current_based_position`, which limits force. Only the ROMs are enforced. In manual mode, hand targets are sent the moment they arrive (`policy_node.send_hand_now`), not on the 10 Hz tick. Setting a number brings back a per-command cap.

### Manual control and policies
- **Manual control** (status `manual`): hand targets + arm jog (±x/y/z, 0.5–5 cm, Hold). There's no dashboard card for it; the backend is `POST /api/manual` → JSON on `/policy/manual`.
  - Targets are validated/clamped in the ROS-free `deploy/manual.py` (`tests/test_manual.py`).
  - Targets start at the measured state (no jump on entering), and the arm keeps its entry orientation.
  - The arm moves at `manual.arm_max_step_m` (2 mm/tick = 2 cm/s).
  - Manual refuses to start when the arm is outside `arm.workspace`.
- **Policies**: subclass `deploy.policies.base.Policy` (`reset(obs)`, `act(obs) -> Action`; `needs_images = True` to get camera frames, `needs_aria = True` for `obs.aria_hand`/`aria_age`) and set `policy.plugin: module:Class` + `policy.checkpoint` in `station.yaml`. `DemoPolicy` is the default. A trained policy should run at the rate its data was recorded at (`policy.hz`, 10).

### Station server (`deploy/station/`)
- `server.py` is one process with a ROS bridge on a background thread (`bridge.py`) and a FastAPI app:
  - `GET /api/config`, `POST /api/command`, `POST /api/manual`, `POST /api/process`, `GET /api/processes`.
  - WebSocket `/ws`: JSON snapshot/ticks + binary JPEG frames. The first byte is the channel: 0/1 main camera colour/depth, 2/3 second camera colour/depth (`server.CHANNELS` = `app.js` `CHANNELS`).
- `buffers.py`, `monitor.py`, `supervisor.py`, `robot_view.py` are ROS-free, which is why `tests/test_station_core.py` and `tests/test_supervisor.py` run without ROS. Keep logic testable that way.
- The bridge logs refused policy commands (`"<cmd>: <reason>"`) as warnings.
- No login: keep `station.host: 127.0.0.1`.

### Processes card (`deploy/station/supervisor.py`)
- `POST /api/process` with `{"name": arm|hand|camera|oak|policy|all, "action": start|stop|restart, "confirmed": bool}` starts/stops/restarts one profile's nodes. State and log lines arrive in the WS ticks.
- The profile is fixed when the station starts (a ROS process can't change domain): `IMITATE_STATION_PROFILE=mock|real` (+ `IMITATE_STATION_HAND`/`_CAMERA`/`_OAK` overrides; `_OAK=off` drops the OAK and its health rows). The `station*` pixi tasks set these, and `components.station_selection` parses them.
- Real profile:
  - The arm (NUC controller) is a monitored-only row (`components.monitored`, live/no data).
  - A component with a `confirm` warning (the real hand, which moves to neutral on start) is refused with 409 + the warning until the request has `confirmed: true` (the page asks via `confirm()`).
  - Hardware nodes whose driver (`requires`: orca_core, depthai) is missing are refused, so the real profile needs the hw env.
  - Calibration is never started from the dashboard.
- Child processes:
  - Each child gets its own process group. Stop = SIGINT → SIGTERM → SIGKILL, 5 s apart, like the launch file.
  - Each child runs through `deploy/station/child.py`, which sets `PR_SET_PDEATHSIG` so nodes die even if the station is SIGKILLed. The kernel ties that signal to the spawning *thread*, so all spawns go through one long-lived spawner thread.
  - Crashes are shown with their exit code and never auto-restarted.
- Refusals: the mock profile is refused on domain 7. Any start is refused when the component's topic is already live (started elsewhere, e.g. by `pixi run mock`; shown as "external").

### Dashboard (`packages/dashboard/web/`)
Static ES-module page served as-is by `server.py`: no build step, no external libraries, must work offline at the robot.
- `app.js`: series store, WebSocket client and panels (processes, policy, camera, topic health, policy metrics, events). Tracking errors (`derived.arm_err`, `derived.hand_err`) and the arm lag estimate are computed here, not on the server. It reads everything from `/api/config` and the WS payloads, so new series or metrics appear without frontend changes (`METRIC_NAMES` gives nicer titles).
- `chart.js`: canvas time-series chart. Layout: CSS `grid-template-areas` (`style.css`).
- `skeleton.js`: Arm and Hand cards, an orthographic 3D view on a 2D canvas (drag to rotate).
  - FK runs in the browser from the joint chains in `/api/config` `kinematics` (built ROS-free by `deploy/station/robot_view.py` from the URDFs).
  - Arm card: `arm.q` skeleton + measured/commanded (`arm.cmd`) end effector with trails. `policy.arm` shows in green, only in Preview. The default view is the operator's (behind the base, along +x). The card has no text labels; its legend explains the markers.
  - Projection pitch term is `+sp*y1`; `-sp*y1` mirrors the scene.
- `mesh3d.js`: hand-written WebGL renderer for the real robot meshes, drawn on a canvas under the transparent 2D overlay with the same camera, so the grid, box and markers line up.
  - Meshes are posed per URDF link from the same FK (`skeleton.chainLinkFrames`; chain joints carry `child`).
  - The ORCA is placed via `kinematics.arm.T_flange_tower` (forearm + tower, fixed to the flange) and `kinematics.arm.wrist` (tower → palm, at the live `hand.q[0]`), so the drawn palm equals `arm_retarget.flange_to_palm(mount, wrist)` (checked in `tests/test_station_core.py`).
  - Without WebGL or the assets, the line skeleton is drawn instead.
  - Assets: `packages/deploy/assets/robot/meshes.{json,bin}` (served at `/robot`), regenerated with `pixi run python tools/convert_robot_meshes.py` (in `packages/deploy`) from rwr_system's `src/viz/models`.
- Esc = E-stop (`all/estop`: stops the policy and e-stops the hand, which disconnects it until hand_node restarts).

## Teleop from the Aria glasses (branch `tele-op`)

Status, test settings and the design history are in `docs/notes.md`.

- **Path**:
  1. `packages/data/aria_stream.py` (uv env: the Aria SDK is not in pixi) streams the glasses over USB with profile `profile9`, which gives hand tracking at 30 Hz (the SDK default `mp_streaming_demo` is 10 Hz). It sends one JSON datagram per result to `127.0.0.1:aria.udp_port`.
  2. `deploy/nodes/aria_node.py` (`source:=udp`, or `source:=mock`: a synthetic ORCA-shaped hand at 1.15x scale with a 1 s tracking gap every 8 s) publishes `contract.ARIA_HAND_RIGHT`: a PoseArray of the 21 Aria landmarks, empty = not tracked.
  3. `policy_node -p teleop:=true` runs `components.TELEOP_PLUGIN` (`deploy/policies/aria_teleop.py`) at `aria.teleop_hz` through the normal safety path. `uses_arm` = (`aria.arm` != off).

  Lost or stale (> `aria.hold_s`) tracking means hold, not fault.
- `aria_stream.py` follows the SDK sample (`.venv/lib/python3.12/site-packages/aria/gen2_samples/device_streaming.py`): connect, then `start_streaming()` **before** creating the `StreamReceiver`, because `start_streaming()` generates the TLS certs in `~/.aria/streaming-certs/`. The other order fails with "No streaming certificates found". Landmark order matches `projectaria_tools.core.mps.hand_tracking.HandLandmark`.
- `aria_stream.py` also adds the glasses' head pose (`T_odom_device`, matched by timestamp). With it, `aria_node` publishes in `contract.ARIA_ODOM_FRAME` (gravity-aligned, Z up, head motion removed); without it, in `ARIA_FRAME` (fingers only, the arm holds).
- **Hand retargeting** (`imitate_common/retarget.py`, `tests/test_retarget.py`):
  - The wrist frame from landmarks 5/8/17 is rotated onto the ORCA palm frame.
  - Each fingertip relative to its knuckle is scaled by ORCA/human finger length (bone-path lengths measured live and smoothed, so there's no calibration pose). The thumb MCP is placed by the whole-hand scale.
  - Exact for an ORCA-shaped hand at zero abduction; within ~15 mm with abduction.
  - Fingertip IK follows. Teleop uses `aria.ik_posture_abd`/`ik_posture_flex` and `ik_restart_tol` to stop abduction from flipping between limits.
  - Thumb IP is set directly (`aria.thumb_ip_direct`, `thumb_ip_gain`). `Retargeter.thumb_ip` (angle between bones 6→7 and 7→0, signed about the ORCA thumb_dip axis; hyperextension negative) is locked onto `thumb_dip`, and IK places the tip with cmc/abd/mcp. Metric `policy.thumb_ip_deg`.
- Hand card: the operator's hand in the ORCA palm frame (`Retargeter.mapped_landmarks`), the 5 fingertip targets and the achieved hand. The station bridge computes these itself (series `aria.palm`, `aria.targets`, its own `Retargeter`), so they show while the policy is idle too.
- **Arm teleop** (`imitate_common/arm_retarget.py`, `tests/test_arm_retarget.py`; `aria.arm: off|position|pose`, `arm_scale`, `arm_heading_deg`):
  - The arm takes the wrist and the ORCA takes the fingers.
  - The operator's wrist landmark maps to the ORCA **wrist joint** (palm origin), not to the flange. The controller only takes flange poses, so the flange command is the wrist target minus the mount.
  - `Clutch` (relative): at Start it stores the operator's palm pose (`palm_pose`) and the flange pose. Target = flange0 + scale · R_heading · (palm − palm0). Robot +x = horizontal direction of the fingers at Start.
  - `position` keeps the flange orientation. `pose` uses `arm.T_flange_mount` = `[0, 0, 0.008, 0, 0, 45]` (m, deg; adapter plate + 45° confirmed at the robot).
  - `arm_retarget.flange_to_palm` = that × `orca_mount_to_palm()` (150.3 mm along the finger axis): 45° about the flange axis, 158.3 mm along it.
  - Start is refused without a tracked hand in the odometry frame.
- **ORCA wrist split** (`aria.wrist: orca|arm`):
  - With `orca`, the operator's wrist bend drives the ORCA wrist joint (`Clutch.wrist`, ROM −65..35°, started from the measured angle). The bend is measured as the twist of the palm rotation since Start about the ORCA wrist axis (palm −x), via `arm_retarget.twist_angle`.
  - The arm takes the remaining rotation plus anything beyond the ORCA wrist's range, and the flange target uses `flange_to_palm(mount, wrist)`. The split also applies in position mode. Metric `policy.orca_wrist_deg`.
  - With `arm`, the ORCA wrist is held and the arm does all the rotation.
  - The ORCA wrist only does flexion/extension, so twisting about the fingers still needs joint 7.
  - No forearm is tracked, so the wrist bend is relative to Start: press Start with the wrist straight.

## ROS networking (hard-won, keep)

- **Franka controller**: multipanda_ros2 in Docker (`multipanda-container`) on the NUC `172.16.0.254`.
  - ROS 2 **Humble**, **CycloneDDS**, **`ROS_DOMAIN_ID=7`** (hardcoded at the top of its `run` script), `--network host`.
  - Topics `/right/arm/end_effector_pose` (~30 Hz) and `/right/arm/end_effector_pose_cmd`, PoseStamped in frame **`world`**.
  - The world→arm offset is in `franka_bringup/config/hardware_layout.yaml` on the NUC (`[0,0,0]` single arm, `[0,-0.26,0]` bimanual; check it on first runs).
  - Start sequence:
    1. In Franka Desk (Chrome, `172.16.0.4` or `.6`), unlock the brakes and activate FCI.
    2. On the NUC: `cd multipanda_ros2 && ./run`, then `source install/setup.bash`.
    3. `ros2 launch franka_bringup multimode_franka.launch.py robot_ip_1:=172.16.0.<4|6>`.
  - Lab notes: Notion page "NUC and Franka controller".
- **Domains**: pixi tasks set 7 for `real`/`real-arm`/`spike-ping` and 0 for `mock`. The launch file refuses `profile:=mock` on domain 7, where the mock arm would talk to the real one. Never run anything on domain 7 without the user knowing the robot is live.
- **Fast DDS profile** (`config/fastdds.xml`, loaded via `[activation.env]`):
  - It sets a 16 MB shared-memory segment. The default 512 KB is smaller than one camera frame, and images dropped from 30 Hz to ~5 Hz.
  - It restricts UDP to `${ROBOT_NET_IP}` and loopback. `config/station_env.sh` (pixi activation script) sets `ROBOT_NET_IP` to this machine's `172.16.0.x` address (DHCP, so it's detected each time; `ROBOT_NET_PREFIX` overrides the subnet; fallback 127.0.0.1). Without the restriction the laptop's Wi-Fi/docker interfaces were also advertised: topics were discovered but no pose data arrived.
  - Fast DDS (here, Jazzy) ↔ CycloneDDS (NUC, Humble) works once that's set. The type hash shows `INVALID`, which is normal across distros.
  - This Fast DDS version supports `${ENV}` in the XML but not interface names.

## Hardware essentials

Full history and known faults: `docs/notes.md`.

- Two OAK-D Pro AF (depthai 2.x API): `19443010914B9A2E00` = main camera ("Side"), `1844301041F9AC0F00` = second ("Back").
  - 1080p colour scaled on the device to 960x540 (full FOV), autofocus locked at the calibrated lens position, 640x400 stereo depth aligned to colour on the device at the output size (aligning at 1080p capped it at ~26 fps, ~150 ms latency).
  - Both need USB 3; 30 Hz on all four topics with both running. Only one process can open a unit.
  - `dai.Device` needs a `DeviceInfo` from `getAllAvailableDevices()` (matched by MxId), not one built from the id, in this version.
- ORCA hand: `/dev/ttyACM0`/`ACM1` (`port: auto`), group `dialout`.
  - `config/orca/right/calibration.yaml` is gitignored. hand_node refuses to start without it unless `calibrate:=true`.
  - The neutral wrist is 0°, set in both `hand.NEUTRAL_DEG` and `config/orca/right/config.yaml` `neutral_position`; keep them equal.
- Franka: `arm.home` is `[0.45, 0, 0.50, 1, 0, 0, 0]` (gripper down). The ORCA palm origin is 158 mm below the flange and the fingertips ~34 cm below it, so mind the table.
  - The controller and Home only set the flange pose, so the elbow can drift after teleop; fixing that needs a joint-space move.
  - Only Live moves the arm. Home moves at policy speed.

## Testing without disturbing a running station

- The user often runs a station on port 8000 themselves. Test on an isolated copy instead, e.g. `IMITATE_DEPLOY_CONFIG=<copy of station.yaml with station.port 8001>` and `pixi run mock` (domain 0), or another `ROS_DOMAIN_ID`. Never kill processes you didn't start.
- Children started from a test station's Processes card stop with the station. Check with `ps` afterwards that no `deploy.nodes` process is left.
- `ros2` puts its env's `bin/` first on `sys.path`, and an env with PySide6 has an unrelated `bin/deploy.py` that shadows our package (hence the `sys.path.insert` in `robot.launch.py`).
- Start test stations in their own process group (`setsid bash -c 'echo $$ > pgid; exec <cmd>' &`; `$!` after `setsid <cmd> &` is not the PGID because setsid may fork) and stop them with `kill -INT -- -<pgid>`. Signalling only `pixi` leaves the ros2 launch children running and holding port 8000.
- `pkill -f`/`pgrep -f` patterns like `deploy.nodes.mock_arm` also match your own shell's command line and kill it. Anchor them to the interpreter path (`^/home/.../packages/deploy/.pixi/envs/<env>/bin/python`).
- `ros2 topic pub/echo` under pixi take several seconds to start; wait ≥ 6 s before asserting on them. `ros2 topic echo` truncates strings unless `--full-length`.
- Dashboard UI checks: headless Chrome via CDP (`google-chrome --headless=new --remote-debugging-port=...`, driven from the pixi Python's `websockets`), screenshots + `Runtime.evaluate`. Override `window.confirm` for the Live/manual dialogs.

## Repo notes

- **Before merging `tele-op` into `main`**: `station.yaml` holds teleop test settings. Restore `arm.workspace` z to [0.05, 0.60] (see the comment there) and decide the `aria.arm`/`aria.wrist` defaults (currently `pose`/`orca`; the code default is `off`).
- Large artifacts are gitignored: `*.vrs`, `output/`, `*.npz`, `*.mp4`, model weights (`*.pt`, `*.pth`), `third_party/`, `datasets/`, `.pixi/`, `*.egg-info/`, `config/orca/*/calibration.yaml`, `packages/deploy/assets/cad/` (adapter CAD). The robot meshes `packages/deploy/assets/robot/meshes.{json,bin}` are tracked (`.gitignore` has an exception for `meshes.bin`, since `*.bin` is ignored).
- `packages/data/visualize_hand_trajectories.py` is from an older pipeline: it reads `*_hands.npz`/`*_objects.npz`/`*_table.npz` (from a removed `extract_hand_trajectories.py`, AprilTag table frame), not the current `_aina.npz`.
- The first post-process run downloads SAM 2.1-L (`sam2.1_l.pt`, into the current directory), Grounding DINO (HF cache) and CoTracker3 (torch hub cache).
