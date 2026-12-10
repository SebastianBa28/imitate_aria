"""Copy the station's current station.yaml with the policy swapped for the scripted excitation (excite_policy.py).

    python make_config.py <station checkout>/packages/deploy/config/station.yaml <out.yaml>

Changes only policy.plugin (excite_policy:ExcitePolicy), policy.checkpoint (null) and vision.enabled (false: no
object tracker needed). Everything else (arm.home, workspace, mount, hand, cameras) stays as the station has it today.
Needs pyyaml (the station's pixi env has it)."""
import sys

import yaml

src, out = sys.argv[1:3]
conf = yaml.safe_load(open(src))
if not (conf.get("arm") or {}).get("home"):
    sys.exit(f"{src}: arm.home is not set; the excitation is planned around it")
conf["policy"]["plugin"] = "excite_policy:ExcitePolicy"
conf["policy"]["checkpoint"] = None
conf.setdefault("vision", {})["enabled"] = False
yaml.safe_dump(conf, open(out, "w"), sort_keys=False)
print(f"{out}: policy = excite_policy:ExcitePolicy at {conf['policy']['hz']} Hz, around arm.home "
      f"{[round(v, 4) for v in conf['arm']['home']]}")
