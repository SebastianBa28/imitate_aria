"""MuJoCo simulation of the robot station (Franka Panda + ORCA v2 hand). Puts packages/deploy and packages/common
on sys.path so the sim runs the deploy side's own code (policies, safety filter, kinematics) in the uv env."""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for p in (REPO / "packages" / "deploy", REPO / "packages" / "common"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
