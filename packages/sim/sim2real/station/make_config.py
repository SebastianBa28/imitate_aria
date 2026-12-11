"""Station config for one sim-to-real test: today's station.yaml with only the policy swapped for the plan player.

    cd ~/imitate_aria/packages/deploy
    pixi run --as-is -e hw python $S2R/station/make_config.py <test> $REC/station_<test>.yaml

<test> = a plan in $S2R/plans/<test>.npz (built and sim-checked by plans.py). Changes policy.plugin
(s2r_policy:PlanPlayer), policy.checkpoint (null), policy.s2r.plan, and vision.enabled (true only for plans that need
the cube). Everything else (home, workspace, mount, hand, cameras) stays as the station has it. Refuses when arm.home,
arm.T_flange_mount or arm.workspace differ from what the plan was built for (re-run sync_station.py and plans.py on
the sim side)."""
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from s2r_common import sha256  # noqa: E402

test, out = sys.argv[1:3]
src = Path("config/station.yaml")
if not src.exists():
    sys.exit("run this from the station checkout's packages/deploy")
plan_path = HERE.parent / "plans" / f"{test}.npz"
if not plan_path.exists():
    sys.exit(f"{plan_path}: no such plan (built by plans.py on the sim side, then committed)")
P = np.load(plan_path)
conf = yaml.safe_load(src.read_text())
snap = yaml.safe_load((HERE.parents[2] / "deploy/config/s2r/station.yaml").read_text())
for key in ("home", "T_flange_mount", "workspace"):
    if conf["arm"].get(key) != snap["arm"].get(key):
        sys.exit(f"arm.{key} in config/station.yaml differs from the snapshot the plans were built for "
                 f"({conf['arm'].get(key)} vs {snap['arm'].get(key)}): re-run sync_station.py and plans.py first")
if sha256(src) != str(P["station_sha"]):
    print("note: station.yaml changed since the plan was built (arm settings are the same, so it is used anyway)")
conf["policy"]["plugin"] = "s2r_policy:PlanPlayer"
conf["policy"]["checkpoint"] = None
conf["policy"]["s2r"] = {"plan": str(plan_path), "test": test}
needs_cube = bool(P["cube_rel"].any())
conf.setdefault("vision", {})["enabled"] = needs_cube
Path(out).write_text(yaml.safe_dump(conf, sort_keys=False))
n = len(P["seg"])
print(f"{out}: plan {test} ({n / float(P['hz']) / 60:.1f} min, {int(P['capture'].max())} snapshots), "
      f"tracker {'on' if needs_cube else 'off'}, home {[round(v, 4) for v in conf['arm']['home']]}")
