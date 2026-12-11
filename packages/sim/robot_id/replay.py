"""Watch the simulated arm next to what the real arm did, on the same commands. No ROS, no robot.

From the repo root:
    uv run --no-project --with mujoco --with numpy --with pyyaml --with scipy python packages/sim/robot_id/replay.py
    ... replay.py --headless        # no window: only the error numbers
    ... replay.py --speed 2 --run 0

In the window: the robot = the sim; red ball = where the REAL flange was, green ball = the command. The terminal prints
the distance sim <-> real. (macOS: the window needs `mjpython` instead of `python`.)"""
import argparse
import os
import sys
import time
from pathlib import Path

PACKAGES = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PACKAGES / "common"), str(PACKAGES / "deploy"), str(PACKAGES / "sim"), str(Path(__file__).parent)]

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import fit_dynamics as fd  # noqa: E402
from sim.real_arm import RealArmController, load_params  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--recording", default=str(PACKAGES / "sim/recordings/arm_dec10"))
ap.add_argument("--run", type=int, default=1, help="0 = the run the model was fitted on, 1 = unseen (default)")
ap.add_argument("--speed", type=float, default=1.0)
ap.add_argument("--headless", action="store_true")
a = ap.parse_args()

replay = fd.Replay(Path(a.recording))
params = load_params()
run = replay.runs[a.run]

if a.headless:
    pos, rot, q = replay(params, a.run)
    rms, p95, r, j = fd.metrics(pos, rot, q, run, np.ones(len(pos), bool))
    print(f"run {a.run}: sim vs real flange: position RMS {rms:.1f} mm (p95 {p95:.1f}), rotation RMS {r:.2f} deg, "
          f"joints RMS {j:.2f} deg")
    sys.exit()

import mujoco.viewer  # noqa: E402

from imitate_common import hand  # noqa: E402

st, m, d = replay.st, replay.st.m, replay.st.d
mujoco.mj_resetData(m, d)
d.qpos[replay.arm_qadr] = run["q0"]
d.qpos[st.hand_qadr] = d.ctrl[st.hand_acts] = hand.NEUTRAL_RAD
mujoco.mj_forward(m, d)
ctl = RealArmController(m, d, params)
ctl.reset()
cmd = replay.cmd
i = np.searchsorted(cmd[:, 0], run["a"] - 0.05)
target = ctl.pose()[0]
try:
    with mujoco.viewer.launch_passive(m, d) as v:
        wall = time.time()
        for n, ts in enumerate(run["t"]):
            if not v.is_running():
                break
            while d.time < ts - run["a"]:
                while i < len(cmd) and cmd[i, 0] - run["a"] <= d.time:
                    ctl.set_target(cmd[i, 1:4], cmd[i, 4:8])
                    target = cmd[i, 1:4]
                    i += 1
                ctl.compute()
                mujoco.mj_step(m, d)
            v.user_scn.ngeom = 0
            for p, color in ((run["pos"][n], (1, 0.1, 0.1, 0.8)), (target, (0.1, 0.9, 0.2, 0.6))):
                mujoco.mjv_initGeom(v.user_scn.geoms[v.user_scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, [0.012, 0, 0],
                                    np.asarray(p, float), np.eye(3).reshape(9), np.asarray(color, np.float32))
                v.user_scn.ngeom += 1
            v.sync()
            if n % 30 == 0:
                print(f"t {ts - run['a']:6.1f} s   sim vs real {np.linalg.norm(ctl.pose()[0] - run['pos'][n]) * 1e3:5.1f} mm",
                      flush=True)
            time.sleep(max(0.0, (ts - run["a"]) / a.speed - (time.time() - wall)))
except KeyboardInterrupt:          # Ctrl-C: stop cleanly
    pass
# skip the interpreter's teardown: GLFW's Wayland/EGL cleanup crashes or hangs after the viewer closed (as in
# tips_sim.py)
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)
