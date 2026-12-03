"""Starts the whole robot station with one command: ORCA hand, the OAK cameras, policy node and dashboard.
The Franka controller runs on its own machine (the NUC).

    ros2 launch launch/robot.launch.py
Options: station:=false (no dashboard server), policy:=false, calibrate:=true (the hand's fingers sweep
their full range), tracker:=true|false (object tracker; default: station.yaml vision.enabled; needs the pixi
`station` env), sim:=true (the MuJoCo simulation instead of the hardware; viewer:=true opens its window; pixi
`sim` env, never ROS domain 7). Run from packages/deploy/ (the pixi tasks do).
"""
import os
import sys

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction

DEPLOY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# ros2 puts its bin/ dir first on sys.path; some envs have an unrelated bin/deploy.py (PySide6's tool)
sys.path.insert(0, DEPLOY_ROOT)
from deploy import config as cfg  # noqa: E402
from deploy.components import components  # noqa: E402


def process(cmd, name):
    return ExecuteProcess(cmd=cmd, cwd=DEPLOY_ROOT, output="screen", name=name,
                          sigterm_timeout="5", sigkill_timeout="5")


def setup(context):
    get = lambda name: context.launch_configurations[name].lower()  # noqa: E731
    tracker = get("tracker")
    if tracker == "auto":
        tracker = "true" if (cfg.load().get("vision") or {}).get("enabled") else "false"
    sim = get("sim") == "true"
    if sim and os.environ.get("ROS_DOMAIN_ID") == "7":
        raise RuntimeError("sim:=true on ROS_DOMAIN_ID 7 (the real Franka's): use another domain (pixi task: 42)")
    comps = components(calibrate=get("calibrate") == "true", policy=get("policy") == "true", tracker=tracker == "true",
                       sim=sim, viewer=get("viewer") == "true",
                       controls=get("controls") == "true")
    nodes = [process(c.argv(), c.label) for c in comps]
    if get("station") == "true":
        nodes.append(process([sys.executable, "-m", "deploy.station.server"], "station"))
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("policy", default_value="true"),
        DeclareLaunchArgument("station", default_value="true"),
        DeclareLaunchArgument("calibrate", default_value="false", description="calibrate the hand on startup (moves)"),
        DeclareLaunchArgument("tracker", default_value="auto", description="object tracker: true, false or auto (vision.enabled)"),
        DeclareLaunchArgument("sim", default_value="false", description="MuJoCo simulation instead of the hardware"),
        DeclareLaunchArgument("viewer", default_value="true", description="sim: open the MuJoCo window"),
        DeclareLaunchArgument("controls", default_value="false",
                              description="sim: the setup window (place objects, arm start, run the policy)"),
        OpaqueFunction(function=setup),
    ])
