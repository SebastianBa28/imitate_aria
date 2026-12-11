"""Copy the station's current settings into this branch: station.yaml and the two calibration files, from the
station checkout (control-fp) to packages/deploy/config/s2r/. The sim-to-real tests build the sim from this snapshot,
so the sim follows the station and never the other way round. Rerun after the station's config or calibration change.

    python packages/sim/sim2real/sync_station.py [~/imitate_aria]      # default: ~/imitate_aria
"""
import hashlib
import shutil
import sys
from pathlib import Path

import yaml

src = Path(sys.argv[1] if len(sys.argv) > 1 else "~/imitate_aria").expanduser() / "packages/deploy/config"
dst = Path(__file__).resolve().parents[2] / "deploy/config/s2r"
dst.mkdir(parents=True, exist_ok=True)
conf = yaml.safe_load((src / "station.yaml").read_text())
cams = conf["cameras"]
files = {"config/station.yaml": "station.yaml", cams["cam_world_calib"]: "cam_world_calib.json",
         cams["world_base_calib"]: "world_base_calib.json"}
for s, d in files.items():
    s = src.parent / s if not Path(s).is_absolute() else Path(s)
    shutil.copyfile(s, dst / d)
    print(f"{s} -> {dst / d}  sha256 {hashlib.sha256((dst / d).read_bytes()).hexdigest()[:12]}")
