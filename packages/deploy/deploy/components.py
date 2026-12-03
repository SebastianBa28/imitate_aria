"""The station's processes and how to start them, shared by launch/robot.launch.py and the dashboard's
process supervisor (deploy/station/supervisor.py) so the two can't drift apart. No ROS imports.
"""
import sys
from dataclasses import dataclass

from imitate_common import contract

LIVE_AGE_S = 2.5        # a component's topic newer than this means it runs (policy state comes at 1 Hz)


@dataclass(frozen=True)
class Component:
    name: str               # short key used by the dashboard: hand, cameras, tracker, policy
    module: str             # python -m <module>
    title: str
    topic: str              # a topic it publishes: live means it is running, wherever it was started
    params: tuple = ()      # ROS parameters, "name:=value"

    @property
    def label(self):
        """Process name in launch output, e.g. hand_node."""
        return self.module.rsplit(".", 1)[-1]

    def argv(self, python=None):
        cmd = [python or sys.executable, "-m", self.module]
        if self.params:
            cmd += ["--ros-args"] + [x for p in self.params for x in ("-p", p)]
        return cmd


def components(calibrate=False, policy=True, tracker=False, sim=False, viewer=False, controls=False):
    """The station's processes, in start order. The arm is not one of them: its controller runs on the NUC.
    tracker: the object tracker (needs the pixi `vision` env and a GPU).
    sim: the MuJoCo simulation instead of the hand, cameras, tracker and arm (deploy.nodes.sim_node, pixi `sim` env;
    never on ROS domain 7); viewer: open its MuJoCo window; controls: its setup window (deploy/sim_controls.py)."""
    if sim:
        out = [Component("sim", "deploy.nodes.sim_node", "Simulation (MuJoCo: arm, hand, objects)", contract.ARM_POSE,
                         (f"viewer:={str(viewer).lower()}", f"controls:={str(controls).lower()}"))]
        if policy:
            out.append(Component("policy", "deploy.nodes.policy_node", "Policy node", contract.POLICY_STATE))
        return out
    out = [
        Component("hand", "deploy.nodes.hand_node", "Hand (ORCA)", contract.HAND_STATE,
                  (f"calibrate:={str(calibrate).lower()}",)),
        Component("cameras", "deploy.nodes.oak_node", "Cameras (OAK-D Pro x2)", contract.camera_color(contract.CAMERAS[0])),
    ]
    if tracker:
        out.append(Component("tracker", "deploy.nodes.tracker_node", "Object tracker", contract.TRACKER_STATE))
    if policy:
        out.append(Component("policy", "deploy.nodes.policy_node", "Policy node", contract.POLICY_STATE))
    return out


def is_live(health_entry):
    """True if a topic health entry (deploy.station.monitor) shows recent messages."""
    age = (health_entry or {}).get("age_s")
    return age is not None and age < LIVE_AGE_S
