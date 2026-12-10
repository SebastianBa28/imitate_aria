# Record the real Franka for the simulation (temporary: delete this file at the end, step 6)

Goal: make the sim's arm controller behave like the real one. The arm runs a **fixed scripted motion** (always the
same, ~3 min) while we record what was commanded and where the arm really went; the sim then replays the same
commands and its controller is fitted until it follows the same path. Plus a copy of the real controller's settings.

The motion (`packages/sim/robot_id/excite_policy.py`) runs **as a policy inside policy_node**, so the station's usual
guarantees apply (Preview first, workspace clip, stale data -> fault). All relative to `arm.home`, never more than
**5 cm / 8 deg** from it: holds, ±3 cm steps along x/y/z, ±8 deg rotation steps, slow-to-fast sine sweeps (2 cm),
constant-speed moves (5 and 10 cm/s), a fixed smooth random path. It refuses to start unless the arm is at home. The
hand is not moved. In the MuJoCo Franka it stays >= 9.5 deg from every joint limit (joint 4, the elbow, is the tight
one: 15.5 deg from its limit at home).

Everything is saved into `packages/sim/recordings/<name>/` on this branch (`sim/fp-tips-policy`), committed and pushed.

**Safety:** the robot is live in step 4 (ROS domain 7): hand on the physical E-stop, clear the space ~10 cm around the
hand, Preview before Start. If `arm.home` was changed today, check the new home is a sensible place to wiggle around.

---

## 0. Get this branch next to the station checkout (don't switch branches there)

```bash
cd <your imitate_aria checkout>          # the one the station runs from (branch control)
git fetch origin sim/fp-tips-policy
git worktree add ../imitate_aria_rec sim/fp-tips-policy
```

(If git complains the branch doesn't exist locally:
`git worktree add -b sim/fp-tips-policy ../imitate_aria_rec origin/sim/fp-tips-policy`.)

Set these in **every terminal you use below** (same values each time):

```bash
export TOOLS=$(realpath ../imitate_aria_rec)/packages/sim/robot_id
export REC_NAME=arm_dec11                # pick a name once: arm_<date>, add _2 for a second session
export REC=$(realpath ../imitate_aria_rec)/packages/sim/recordings/$REC_NAME
mkdir -p $REC
```

## 1. Make the station config for the scripted motion

From the station checkout, copy **today's** station.yaml with only the policy swapped (arm.home, workspace, mount etc.
stay exactly as the station has them now):

```bash
cd <your imitate_aria checkout>/packages/deploy
pixi run -e hw python $TOOLS/make_config.py config/station.yaml $REC/station_excite.yaml
cp config/station.yaml $REC/station.yaml          # keep the original too (the fit needs home, mount, ...)
```

## 2. Start the robot with that config

Franka Desk (unlock brakes, FCI) and the controller on the NUC (`cd multipanda_ros2 && ./run`, then the usual
`ros2 launch franka_bringup multimode_franka.launch.py robot_ip_1:=...`), as always. Then the station, **with the new
config and the tools folder on the Python path**:

```bash
cd <your imitate_aria checkout>/packages/deploy
IMITATE_DEPLOY_CONFIG=$REC/station_excite.yaml PYTHONPATH=$TOOLS:$PYTHONPATH pixi run -e hw real
```

Check policy_node's log says **`policy excite_policy:ExcitePolicy at 10 Hz, idle`**. If it says PointTrackPolicy or
fails to import `excite_policy`, stop: the config or PYTHONPATH didn't get through.

## 3. Copy the controller's settings from the NUC (read-only, while the controller runs)

On the NUC:

```bash
docker exec -it multipanda-container bash
# inside the container:
cd ~/multipanda_ros2 2>/dev/null || cd $(find / -maxdepth 4 -type d -name multipanda_ros2 2>/dev/null | head -1)
source install/setup.bash
ros2 control list_controllers | tee /tmp/controllers.txt
# for EVERY controller listed as active, except the *_broadcaster ones:
ros2 param dump /<controller name> > /tmp/params_<controller name>.yaml
ros2 topic info -v /right/arm/end_effector_pose_cmd > /tmp/cmd_topic.txt
grep -rln end_effector_pose_cmd src > /tmp/cmd_sources.txt
pwd                                       # note it: <path>
exit
```

Back on the NUC, outside the container (`<path>` = what `pwd` printed):

```bash
mkdir -p ~/rec_controller && cd ~/rec_controller
for f in controllers.txt cmd_topic.txt cmd_sources.txt; do docker cp multipanda-container:/tmp/$f .; done
for f in $(docker exec multipanda-container bash -c 'ls /tmp/params_*.yaml'); do docker cp multipanda-container:$f .; done
docker cp multipanda-container:<path>/src/franka_bringup/config ./franka_bringup_config
for f in $(cat cmd_sources.txt); do mkdir -p src_copy/$(dirname $f); docker cp multipanda-container:<path>/$f src_copy/$f; done
```

Bring `~/rec_controller` to the laptop as `$REC/controller/` (from the laptop:
`scp -r <user>@172.16.0.254:rec_controller $REC/controller`, or a USB stick).

## 4. Record the scripted motion (robot live)

Terminal A, start the recording (from the station checkout, `$REC` set):

```bash
cd <your imitate_aria checkout>/packages/deploy
ROS_DOMAIN_ID=7 pixi run -e hw ros2 bag record -o $REC/bag \
  /right/arm/end_effector_pose_cmd /right/arm/end_effector_pose /paco/joint_states \
  /right/hand/joint_states /policy/state /policy/command /policy/metrics /policy/action_arm
```

Then in the station GUI (or with the commands below):

1. **Home**, wait until idle.
2. **Preview** for ~10 s: the arm must NOT move; the GUI shows the commanded targets wiggling a few cm around home.
   **Stop**.
3. **Home** again, then **Start**. The arm runs the motion for ~3 min (`policy.progress` in the metrics goes to 1)
   and then holds still at home. **Stop**.
4. Repeat 3. once more (two identical runs = we also see how repeatable the real arm is).

Commands instead of the GUI (terminal B, `cd <your imitate_aria checkout>/packages/deploy`):

```bash
ROS_DOMAIN_ID=7 pixi run -e hw ros2 topic pub --once /policy/command std_msgs/msg/String "data: 'home'"
ROS_DOMAIN_ID=7 pixi run -e hw ros2 topic pub --once /policy/command std_msgs/msg/String "data: 'start'"
ROS_DOMAIN_ID=7 pixi run -e hw ros2 topic pub --once /policy/command std_msgs/msg/String "data: 'stop'"
```

If Start is refused with "arm is ... from arm.home": press Home first. If the arm stops (Franka reflex, red light),
note when, recover as usual, and record that in the notes; still keep the bag.

Stop the recording with Ctrl-C in terminal A. Write a few lines in `$REC/notes.md`: date, hand mount (no bracket / L
bracket), anything odd (reflex, E-stop, a run cut short). Then restart the station normally (without the two
variables) for the rest of the day.

## 5. Check the size, commit

```bash
cd $REC/../../../..          # = ../imitate_aria_rec
du -sh $REC                  # expect a few MB; if it's > 50 MB tell Ziad before committing
git add packages/sim/recordings/$REC_NAME
git commit -m "Real arm recording $REC_NAME: scripted excitation bag + NUC controller settings"
```

## 6. Delete this file, push

```bash
git rm ROBOT_RECORDING.md
git commit -m "Remove the robot recording instructions (recording done)"
git push origin sim/fp-tips-policy
# optional, remove the extra folder from the robot laptop:
cd <your imitate_aria checkout> && git worktree remove ../imitate_aria_rec
```
