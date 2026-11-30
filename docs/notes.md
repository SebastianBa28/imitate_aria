# Lab notes

These are dated status notes, hardware history, design decisions and open ideas, moved out of `CLAUDE.md` so it holds
only lasting guidance. Newest state first where it matters. Check a claim against the code before relying on it.

## Teleop status and history (branch `tele-op`)

- **Status (2026-11-29)**: hand teleop works on the real hand. Tracking is good, but the user wants better
  retargeting, especially the thumb. Arm teleop in **position** mode was verified on the real arm in all directions
  (Preview + Live, scale 0.5, test workspace ±10 cm around `arm.home`). **Pose** mode and the ORCA wrist split are
  implemented and unit-tested but not yet verified on the robot.
- The goal is not teleop itself but checking that wrist/fingertip keypoints transfer smoothly to the robot (the
  deployed policy will output them). Agreed test order: position first, then orientation.
- `station.yaml` holds teleop **test** settings: `aria.arm: "pose"`, `aria.wrist: "orca"`, `arm.workspace` x [0.25,0.75]
  y [-0.40,0.40] z [0.25,0.75]. The floor was moved up from 0.05 to 0.25 because the ORCA hangs ~34 cm below the flange
  and the fingertips reach ~9 cm below base level, so check the table. The full box was z [0.05, 0.60].
- Measured on the mock stack: hand teleop at 30 Hz, ~2 ms per tick, 0.3 mm IK error. The mock wrist circle gives a
  50.0 mm commanded circle that the arm follows within 1.8 mm.
- Thumb IP direct (2026-11-28): with fingertip IK alone, an IP-only bend on the real hardware was reached with the
  thumb's base joints and the ORCA's IP never bent (user report), hence `aria.thumb_ip_direct`.
- IK posture weights: without them a curled finger's slightly unreachable target threw abduction from limit to limit
  (60°/tick). With them, steady motion stays < 4°/tick.
- Hand card shows only the tracked view (user's choice, 2026-11-28). The commanded pose is no longer drawn.
- Clutch is relative (user's choice). A marker for the ORCA wrist on the Arm card was discussed but not built.
- Hand mount 45° confirmed at the robot 2026-11-28. In the gripper-down home pose the palm faces the base, turned 45°
  to the robot's right, with the thumb towards the base on the robot's left. The ORCA forearm's flat bottom face sits
  on the plate. The adapter plate (`packages/deploy/assets/cad/FrankaConnector.step`, gitignored) is Ø63 × 8 mm.
  The Franka side has 4×M6 on Ø50 at 0/90/180/270°. The hand side has M4/M5 tapped holes on Ø34. Both patterns are
  centred and there is no alignment pin, so the rotation can only be read at the robot.
- ORCA wrist split (`aria.wrist: orca`, on since 2026-11-29). The user asked for it because "the franka wrist motor is
  limited in range, which makes it hard to grasp". The model's wrist zero/sign vs orca_core is unverified: check it in
  Preview.
- **No forearm is tracked**: the glasses give only 21 hand landmarks, so "wrist bend" means the palm's rotation about
  its knuckle line since Start. A bent wrist at Start becomes the baseline, and tilting the whole forearm also counts
  as wrist bend. For now, press Start with the wrist straight. Options discussed for a true hand-vs-forearm angle:
  - the tracker's `wrist_and_palm_normal_device` / `transform_device_wrist` (unchecked whether the wrist normal is on
    the forearm side; a recording test was proposed)
  - an arm-IK estimate from the head and wrist poses
  - a forearm IMU (the SDK supports a Meta Neural Band)

  The ORCA wrist moves 1:1 from Start. A per-operator range calibration mapping full flexion/extension onto the ORCA's
  −65..35° was proposed but not built.
- Open: after a tracking gap the hand jumps to the new pose at full speed (hand speed is unlimited by choice). A short
  ramp on reacquire may be wanted on the real hand.
- With the ORCA unmounted, the configured load over-lifts the arm and Home stalls 2 cm above its targets (max_lead).

## Design history

- Start with the arm refuses when the arm is outside `arm.workspace` (added 2026-11-28). The arm was 23 cm above a test
  box and every target got clipped to the box's face, which in Live would have pulled the arm there.
- The manual-control dashboard card was removed on 2026-11-27 (user's choice). The backend is still there.
- The skeleton projection was mirrored until 2026-11-28 (pitch term `-sp*y1`), so the scene looked as if seen from
  below and rotations showed reversed. It was caught at the robot and fixed to `+sp*y1`.
- Text labels were removed from the Arm card on 2026-11-29 (user's choice). The legend explains the markers.
- Hand speed is unlimited, by the user's explicit choice: "this hand is pretty responsive and robust".
- `arm.home` was raised from 30 cm to 50 cm on 2026-11-28 because the mounted ORCA got too close to the table.
- Neutral/home wrist is 0° (user's choice). It was orca_core's default −20°, bent back.

## Hardware notes (as of 2026-11-29)

- **RealSense D435** must be on a USB 3 port/cable. On USB 2 it enumerated but delivered no frames in any mode. The
  stream is `848x480@30`, which is 16:9 and gives the full ~70° colour FOV; 640x480 crops it to ~56°. 1280x720 gives no
  extra FOV, raises the minimum depth to ~28 cm and costs bandwidth. A "wider" view in a camera app is the laptop
  webcam or the RealSense IR imagers (87°×58°, grayscale).
- **OAK-D Pro AF** (second camera, `oak_node`, depthai 2.x API):
  - 1080p colour, scaled on the device to 960x540 (full FOV).
  - Autofocus locked at the calibrated lens position, which keeps the intrinsics valid.
  - 640x400 stereo depth, aligned to colour on the device at the output size. Aligning at full 1080p capped it at
    ~26 fps with ~150 ms latency.
  - Extended disparity off (with subpixel on, it disables the median filter).
  - Needs USB 3. Measured 30 Hz on both topics next to the D435.
  - Only one process can open it: either the recorder on branch `d435-demos` or `oak_node`.
  - In this depthai version, `dai.Device` needs the `DeviceInfo` from `getFirstAvailableDevice()`.
- **ORCA hand**:
  - It shows up as `/dev/ttyACM0` and `/dev/ttyACM1` with the same serial, so `port: auto` works. The devices are
    `root:dialout`. The station account (`imitate-x`) was added to `dialout` on 2026-11-28. A new group only applies
    after *all* of the account's sessions end (GNOME runs under `systemd --user`, so it took a reboot); until then use
    `sg dialout -c "<cmd>"`.
  - `config/orca/right/calibration.yaml` (gitignored) was recalibrated on 2026-11-28 because the copy from rwr_system
    was lost. The backup is in `~/orca_calibration_backups/`. rwr_system has no standalone calibration script, only
    `src/hand_control/orca/tensioning_v2.py`; it calibrates through its ROS controller with the same orca_core call as
    ours.
  - Held naturally straight, the wrist reads +3.4° (`hand.WRIST_STRAIGHT_DEG`).
  - Suspected board brown-out (unconfirmed; `sudo dmesg -w` during startup would show it). On 2026-11-29 Torque off
    failed on all 17 motors and the ttyACM devices re-enumerated. In one `real` run every motor stopped answering after
    the move to neutral, again with re-enumeration. Check the hand's power supply and cable.
  - Motor 12 intermittently misses sync reads at rest.
  - The serial bus handles ~140–160 sync reads/s; hand_node reads at 100 Hz.
- **Franka**:
  - The arm is redundant (7 joints), and the controller and Home only set the flange pose. After teleop the elbow can
    drift into odd configurations (seen 2026-11-28: elbow behind/right of the base, joints within limits). Fixing it
    needs a joint-space move (from Franka Desk, or a controller joint mode / null-space target; not checked yet).
  - Payload: rwr's `experiments/calibrate_franka_load.py`, run inside `multipanda-container` on the NUC (`ssh paco`),
    read 27 g uncompensated with the ORCA mounted, so Desk's load setting is fine.
  - rwr's start pose for the right arm is `[0.45, 0.0, 0.2]`, gripper down (quat `[1, 0, 0, 0]`).
  - First live tests: shrink `arm.workspace` to ±5 cm around the pose `spike-ping arm` prints, jog 0.5 cm in Preview,
    then go Live with a hand on the physical E-stop.

## Open items / ideas (not implemented)

- **Torque handling (ported from rwr_system, recommended)**: on these Feetech motors any position command re-enables
  torque. rwr's hand node drops commands while torque is off and sets the goal to the current pose before re-enabling
  (`hold_current_pose`). Ours does neither, so after "Torque off" a slider move or the policy re-enables the hand, and
  "Torque on" can snap it.
- hand_node should detect a lost hand connection (all motors unavailable) and report it clearly instead of repeating
  driver warnings.
- Optional hand smoothing: interpolate to the latest target at a fixed motor rate (e.g. 50 Hz) independent of
  `policy.hz`, and express the remaining speed limits per second instead of per tick.
- Station: switch profile from the page (the bridge would need to restart on the new domain), and add a heartbeat so
  policy_node stops when the dashboard is gone.
- Dashboard ideas discussed:
  - Start/stop the Franka controller over SSH: `docker start multipanda-container && docker exec -d ... ros2 launch
    franka_bringup ...`, with SSH key auth and the robot IP in `station.yaml`. Check `docker ps` first, since the NUC is
    shared.
  - A robot setup checklist panel: NUC reachable, container running, FCI/brakes from
    `/paco/franka_robot_state_broadcaster/robot_state`, arm pose frame/rate, hand calibrated, camera on USB 3.
  - A "Recover arm" button.
  - Start-on-boot for the station.

  Keep unlocking the brakes a deliberate human action.
- The Arm card's meshes are small at the default zoom (the view fits the whole workspace box). Fitting the view to
  the robot or adding wheel zoom was suggested.
- The NUC controller's log floods with `string data is not null-terminated` / `invalid data size` (serdata.cpp) from
  its Humble nodes while our Jazzy nodes run on domain 7. The cause is probably shared topics (`/parameter_events`,
  `/rosout`) whose message layout differs between distros. Harmless so far; check whether it starts with the station.
