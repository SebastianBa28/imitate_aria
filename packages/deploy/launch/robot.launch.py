"""Starts the whole robot station with one command.

    ros2 launch launch/robot.launch.py profile:=mock     # simulated hand, arm and camera (dev machine)
    ros2 launch launch/robot.launch.py profile:=real     # ORCA hand + both OAKs; the Franka controller runs on its own machine
Options: station:=false (no dashboard server), policy:=false, calibrate:=true (real hand, it moves),
hand:=mock|real, camera:=mock|real (main OAK) and oak:=mock|real|off (second OAK) override the profile;
aria:=mock|real (default off) adds teleop from the Aria glasses' hand tracking (aria_node + AriaTeleopPolicy)
(e.g. profile:=real hand:=mock tests the real arm and cameras without the ORCA hand; the arm is never mocked
in the real profile).
Run from packages/deploy/ (the pixi tasks do).
"""
import os
import sys

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction

DEPLOY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# ros2 puts its bin/ dir first on sys.path; some envs have an unrelated bin/deploy.py (PySide6's tool)
sys.path.insert(0, DEPLOY_ROOT)
from deploy.components import (ARIA_ENV, CAMERA_ENV, HAND_ENV, OAK_ENV, PROFILE_ENV,  # noqa: E402
                               components, domain_refusal)


def process(cmd, name, env=None):
    return ExecuteProcess(cmd=cmd, cwd=DEPLOY_ROOT, output="screen", name=name, additional_env=env,
                          sigterm_timeout="5", sigkill_timeout="5")


def setup(context):
    get = lambda name: context.launch_configurations[name].lower()  # noqa: E731
    profile = get("profile")
    refusal = domain_refusal(profile, os.environ.get("ROS_DOMAIN_ID", "0"))
    if refusal:
        raise RuntimeError(refusal)
    comps = components(profile, hand=get("hand"), camera=get("camera"), oak=get("oak"),   # raises on bad values
                       calibrate=get("calibrate") == "true", policy=get("policy") == "true", aria=get("aria"))
    nodes = [process(c.argv(), c.label) for c in comps]
    if get("station") == "true":
        # the station's Processes card and config must describe what this launch started
        env = {PROFILE_ENV: profile, HAND_ENV: get("hand"), CAMERA_ENV: get("camera"), OAK_ENV: get("oak"),
               ARIA_ENV: get("aria")}
        nodes.append(process([sys.executable, "-m", "deploy.station.server"], "station", env))
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("profile", default_value="mock", description="mock or real"),
        DeclareLaunchArgument("policy", default_value="true"),
        DeclareLaunchArgument("station", default_value="true"),
        DeclareLaunchArgument("calibrate", default_value="false", description="real hand: calibrate on startup (moves)"),
        DeclareLaunchArgument("hand", default_value="", description="mock or real; default: the profile"),
        DeclareLaunchArgument("camera", default_value="", description="main camera (OAK): mock or real; default: the profile"),
        DeclareLaunchArgument("oak", default_value="", description="second camera (OAK): mock, real or off; default: the profile"),
        DeclareLaunchArgument("aria", default_value="off",
                              description="teleop from the Aria glasses: mock, real (needs aria_stream.py) or off"),
        OpaqueFunction(function=setup),
    ])
