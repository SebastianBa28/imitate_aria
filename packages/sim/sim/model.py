"""Builds the MuJoCo scene: Franka Panda + ORCA v2 right hand on its flange, the table, the objects, the cameras.

The kinematic trees come from the same URDFs the deploy side uses (imitate_common/assets: panda_right.urdf,
orcahand_v2_right.urdf), joint by joint, so MuJoCo's forward kinematics is the one the policy and IK assume
(check_model.py tests this). Meshes are copies of rwr_system's viz models (src/viz/models/orcahand_v2/meshes/right,
franka_panda/meshes/collision) and are only drawn (geom group 1). The robot collides through the capsules of
imitate_common/assets/collision_capsules.json (group 3, hidden; packages/sim/fit_capsules.py fits them to these meshes):
the same model the station's collision guard uses, so the sim's contacts and reflexes are what the guard protects
against. (MuJoCo collides meshes as convex hulls, which fill every concave region: far coarser than the real parts.)

Glue: flange (right_link8) -> adapter plate (station.yaml arm.T_flange_mount) -> ORCA `mount` link, the same chain as
imitate_common.hand_points.flange_to_palm.

Frames: the MuJoCo world is the robot base frame (= contract.ARM_FRAME "world" of the controller = the frame of the
policy's keypoints and object points). The table top and the cameras come from the station calibration
(cameras.calibration: T_base_world, T_world_cam).

Names: arm joints right_joint1..7, hand joints = hand.JOINT_NAMES, bodies = URDF link names, sites "flange",
"palm", "<finger>_tip", "index_knuckle", "pinky_knuckle"; actuators "arm_<joint>" (torque) and "hand_<joint>"
(position); objects "obj_<k>" (free bodies, vision.prompts order).
"""
import json
from pathlib import Path

import mujoco
import numpy as np

from imitate_common import contract, hand
from imitate_common.arm_kinematics import URDF_PATH as PANDA_URDF
from imitate_common.orca_kinematics import FINGERS, ORCA_VISUALS
from imitate_common.orca_kinematics import URDF_PATH as ORCA_URDF
from imitate_common.urdf import load_joints, rpy_matrix

ASSETS = Path(__file__).parent / "assets"
MESHES = ASSETS / "meshes"
DEPLOY_DIR = Path(__file__).resolve().parents[2] / "deploy"     # station.yaml paths (arm.parts meshes) are relative to it

# rough masses (kg); the real links' inertias are unknown (the xacro's are in other units)
PANDA_MASS = {"right_link1": 4.97, "right_link2": 0.65, "right_link3": 3.23, "right_link4": 3.59,
              "right_link5": 1.23, "right_link6": 1.67, "right_link7": 0.74}
ORCA_MASS = {"forearm": 0.35, "tower": 0.15, "palm": 0.15, "thumb_tp": 0.03}
FINGER_SEGMENT_MASS = 0.02

# contact groups: robot geoms touch the scene and each other (self-collision; MuJoCo skips parent-child pairs, pairs
# touching in the rest poses are excluded in build), the scene touches both
ROBOT_CONTYPE, ROBOT_CONAFF = 2, 3
VISUAL_GROUP, COLLISION_GROUP = 1, 3     # robot meshes (drawn, no contacts) / capsules (contacts, hidden)
SCENE_CONTYPE, SCENE_CONAFF = 1, 3

DEFAULTS = {
    "timestep": 0.001,
    # True: no Panda; the hand's mount hangs from a mocap body at the flange, placed exactly where commanded (a hand
    # with perfect arm tracking, to test a policy without the arm or its controller)
    "floating": False,
    # "real" (fitted to the robot, real_arm.py) | "impedance" (guessed gains) | None = real if fitted
    "arm_controller": None,
    "arm_params": None,           # fitted real-arm parameter file (relative to sim/), default real_arm_params.json
    # robot link pairs that collide with their meshes' convex hulls instead of the fitted capsules: the capsules of
    # link3 and link5 overlap when the elbow bends (to ~-95 deg) while the real links are still up to ~7 cm apart,
    # which locked the sim's elbow (2026-12-10); the meshes still stop the links where they really touch
    "mesh_pairs": [["right_link3", "right_link5"]],
    # x 0.15-1.0, y +-0.55: room to place the objects anywhere the arm reaches without them falling off
    "table": {"size": [0.85, 1.1], "center": [0.575, 0.0], "board_z_m": 0.005},
    "arm": {"damping": 1.0, "armature": 0.1},
    # the wrist carries the whole palm + fingers on a lever: with the finger gains it sagged ~10 deg
    "hand": {"kp": 1.5, "kv": 0.03, "force": 1.0, "damping": 0.02, "armature": 0.002,
             "wrist_kp": 30.0, "wrist_kv": 0.5, "wrist_force": 6.0},
    # objects in vision.prompts order: box half-sizes (m), mass, start position on the table (x, y), yaw (deg)
    "objects": [
        {"shape": "cube", "half": [0.0285, 0.0285, 0.0285], "mass": 0.09, "xy": [0.45, 0.12], "yaw": 20},
        {"shape": "tray", "half": [0.12, 0.09, 0.035], "wall": 0.004, "mass": 0.2, "xy": [0.50, -0.12], "yaw": 0},
    ],
}


def _pose(T):
    """4x4 -> (pos, MuJoCo quat (w, x, y, z))."""
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(T[:3, :3]).reshape(9))
    return T[:3, 3].copy(), q


def _rot_z_to(n):
    """Rotation taking +z to the unit vector n (smallest angle)."""
    n = np.asarray(n, float) / np.linalg.norm(n)
    v, c = np.cross([0.0, 0.0, 1.0], n), n[2]
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def _tree(joints):
    """children[link] = joints whose parent is link (URDF order)."""
    children = {}
    for j in joints:
        children.setdefault(j.parent, []).append(j)
    return children


def _add_chain(spec, body, link, children, visuals, masses, default_mass, prefix, hinge):
    """Adds the URDF subtree below `link` under MuJoCo `body` (whose frame is `link`'s frame)."""
    for j in children.get(link, []):
        pos, quat = _pose(j.origin)
        child = body.add_body(name=j.child, pos=pos, quat=quat)
        m = masses.get(j.child, default_mass if j.type == "revolute" else 0.0)
        if m > 0:
            child.mass, child.ipos = m, [0, 0, 0]
            child.inertia = [m * 2.5e-4] * 3 if m < 0.5 else [m * 4e-3] * 3
            child.explicitinertial = True
        if j.type == "revolute":
            hinge(child, j)
        if j.child in visuals:
            mesh, offset = visuals[j.child]
            child.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{prefix}{mesh}", pos=offset,
                           contype=0, conaffinity=0, group=VISUAL_GROUP, material=f"{prefix}mat")
        _add_chain(spec, child, j.child, children, visuals, masses, default_mass, prefix, hinge)


def load_calibration(conf):
    """{"T_base_world", "cameras": {name: {T_world_cam, K, size, ...}}, "board"?}: from cameras.calibration (one
    calib.json, the older layout) or the station's two files cameras.cam_world_calib + cameras.world_base_calib
    (control-fp, Dec 2026)."""
    from deploy import config as cfg

    cc = conf.get("cameras") or {}
    if cc.get("cam_world_calib") and cc.get("world_base_calib"):
        cw, wb = (cfg.resolve(cc[k]) for k in ("cam_world_calib", "world_base_calib"))
        if not (cw.exists() and wb.exists()):
            raise FileNotFoundError(f"camera calibration missing: {cw} / {wb}")
        cam_world = json.loads(cw.read_text())
        return {"T_base_world": json.loads(wb.read_text())["T_base_world"], "cameras": cam_world["cameras"],
                "board": cam_world.get("board")}
    path = cc.get("calibration")
    if not path:
        return None
    path = cfg.resolve(path)
    return json.loads(Path(path).read_text()) if path.exists() else None


def table_height(calib, board_z_m):
    """Table top z in the robot base frame: the calibration board's plane, board_z_m below its surface (the
    calibration's own board.z_mm when it records one)."""
    if calib is None:
        return 0.0
    if (calib.get("board") or {}).get("z_mm") is not None:
        board_z_m = calib["board"]["z_mm"] * 1e-3
    T = np.asarray(calib["T_base_world"])
    return float((T @ [0.3, 0.1, -board_z_m, 1.0])[2])


def build(conf, sim_conf=None):
    """MjSpec of the whole scene. conf = station.yaml, sim_conf overrides DEFAULTS (shallow per section)."""
    sc = {k: (dict(v, **(sim_conf or {}).get(k, {})) if isinstance(v, dict) else (sim_conf or {}).get(k, v))
          for k, v in DEFAULTS.items()}
    spec = mujoco.MjSpec()
    spec.modelname = "imitate_station"
    spec.option.timestep = sc["timestep"]
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.noslip_iterations = 3
    spec.compiler.autolimits = True
    spec.compiler.degree = False   # joint ranges in rad (MJCF's default is degrees)
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 720
    spec.stat.center, spec.stat.extent = [0.4, 0.0, 0.2], 1.0

    # --- assets
    spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.25, 0.27, 0.3], rgb2=[0.2, 0.22, 0.25], width=300, height=300)
    spec.add_material(name="floor", textures=["", "grid"], texrepeat=[8, 8])
    spec.add_material(name="table", rgba=[0.62, 0.5, 0.38, 1])
    spec.add_material(name="panda_mat", rgba=[0.92, 0.92, 0.94, 1])
    spec.add_material(name="orca_mat", rgba=[0.97, 0.97, 0.97, 1])
    spec.add_material(name="plate", rgba=[0.15, 0.15, 0.15, 1])
    for f in sorted((MESHES / "orca").glob("*.stl")):
        spec.add_mesh(name=f"orca_{f.stem}", file=str(f), scale=[0.001] * 3)
    for f in sorted((MESHES / "panda").glob("*.stl")):
        spec.add_mesh(name=f"panda_{f.stem}", file=str(f))

    wb = spec.worldbody
    spec.add_texture(type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.55, 0.65, 0.8], rgb2=[0.1, 0.1, 0.15], width=256, height=256)
    wb.add_light(pos=[0.5, 0, 2.0], dir=[0, 0, -1], diffuse=[0.7, 0.7, 0.7], castshadow=True)
    wb.add_light(pos=[-0.5, 1.0, 1.5], dir=[0.5, -0.6, -0.6], diffuse=[0.3, 0.3, 0.3], castshadow=False)

    # --- table (its top is the calibrated board plane)
    calib = load_calibration(conf)
    z_table = table_height(calib, sc["table"]["board_z_m"])
    if sc["table"].get("z") is not None:     # a fixed table top instead (a dataset's own robot frame)
        z_table = float(sc["table"]["z"])
    tx, ty = sc["table"]["size"]
    cx, cy = sc["table"]["center"]
    tquat = [1.0, 0.0, 0.0, 0.0]
    tpos = [cx, cy, z_table - 0.02]
    if sc["table"].get("tilt_from_calibration") and calib is not None and sc["table"].get("z") is None:
        # the calibrated board plane itself (it is tilted ~0.6 deg in the robot frame on Dec 11: ~3 mm over the
        # reach): the box's top face lies in that plane, its centre under (cx, cy)
        T = np.asarray(calib["T_base_world"])
        bz = (calib.get("board") or {}).get("z_mm", sc["table"]["board_z_m"] * 1e3) * 1e-3
        n = T[:3, 2] * np.sign(T[2, 2])
        p0 = (T @ [0.0, 0.0, -bz, 1.0])[:3]
        z_c = p0[2] - (n[0] * (cx - p0[0]) + n[1] * (cy - p0[1])) / n[2]      # plane height over (cx, cy)
        tpos = list(np.array([cx, cy, z_c]) - 0.02 * n)
        tquat = list(_pose(np.block([[_rot_z_to(n), np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]]))[1])
        z_table = float(z_c)
    if sc["table"].get("offset_m"):          # a measured correction of the table height (sim2real touch fit)
        tpos = list(np.asarray(tpos, float) + [0.0, 0.0, float(sc["table"]["offset_m"])])
        z_table += float(sc["table"]["offset_m"])
    wb.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[tx / 2, ty / 2, 0.02],
                pos=tpos, quat=tquat, material="table", contype=SCENE_CONTYPE, conaffinity=SCENE_CONAFF)
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1], pos=[0, 0, z_table - 0.75],
                material="floor", contype=SCENE_CONTYPE, conaffinity=SCENE_CONAFF)
    wb.add_geom(name="pedestal", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.12, 0.12, 0.375],
                pos=[-0.04, 0, z_table - 0.375 - 0.001], rgba=[0.3, 0.3, 0.32, 1], contype=0, conaffinity=0)

    # --- Panda, or (floating) a mocap flange the hand hangs from
    floating = bool(sc["floating"])
    ac = sc["arm"]
    panda = load_joints(PANDA_URDF)
    lims = {j.name: (j.lower, j.upper) for j in panda}
    effort = {f"right_joint{i}": e for i, e in enumerate([87, 87, 87, 87, 12, 12, 12], 1)}

    def arm_hinge(body, j):
        body.add_joint(name=j.name, type=mujoco.mjtJoint.mjJNT_HINGE, axis=j.axis, range=list(lims[j.name]),
                       damping=ac["damping"], armature=ac["armature"])

    if floating:
        flange = wb.add_body(name="right_link8", mocap=True, pos=[0.45, 0.0, 0.40], quat=[0, 1, 0, 0])
    else:
        base = wb.add_body(name="right_link0")
        base.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="panda_link0", contype=0, conaffinity=0,
                      group=VISUAL_GROUP, material="panda_mat")
        panda_vis = {f"right_link{i}": (f"link{i}", (0, 0, 0)) for i in range(1, 8)}
        _add_chain(spec, base, "right_link0", _tree(panda), panda_vis, PANDA_MASS, 0.0, "panda_", arm_hinge)
        flange = spec.body("right_link8")
    flange.add_site(name="flange", size=[0.01] * 3, rgba=[1, 0.3, 0.1, 0.6])

    # --- adapter plate + ORCA (hand_root placed so that its `mount` link sits on the plate)
    v = np.asarray(conf["arm"]["T_flange_mount"], dtype=np.float64)
    T_flange_plate = np.eye(4)
    T_flange_plate[:3, :3] = rpy_matrix(*np.deg2rad(v[3:]))
    T_flange_plate[:3, 3] = v[:3]
    orca = load_joints(ORCA_URDF)
    T_root_mount = next(j.origin for j in orca if j.child == "mount")
    plate = flange.add_body(name="adapter_plate", pos=_pose(T_flange_plate)[0], quat=_pose(T_flange_plate)[1])
    parts = conf["arm"].get("parts") or []
    if not parts:                         # no mount hardware listed: a plain plate between flange and mount face
        plate.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.04, v[2] / 2], pos=[0, 0, -v[2] / 2],
                       material="plate", contype=ROBOT_CONTYPE, conaffinity=ROBOT_CONAFF)
    # station.yaml arm.parts (the L bracket, the adapter): each mesh drawn, and colliding as its convex hull with
    # the scene (contacts with the arm / hand it is bolted to are excluded with the rest-pose pairs below)
    for k, part in enumerate(parts):
        f = DEPLOY_DIR / part["mesh"]
        mesh = f"part_{part.get('name', k)}"
        spec.add_mesh(name=mesh, file=str(f), scale=[float(part.get("mesh_scale", 1.0))] * 3)
        t = np.asarray(part.get("T", [0] * 6), dtype=np.float64)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = rpy_matrix(*np.deg2rad(t[3:])), t[:3]
        body = flange if part.get("parent", "flange") == "flange" else plate
        ppos, pquat = _pose(T)
        body.add_geom(name=f"{mesh}_vis", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh, pos=ppos, quat=pquat,
                      material="plate", contype=0, conaffinity=0, group=VISUAL_GROUP, mass=0.0)
        body.add_geom(name=f"{mesh}_col", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh, pos=ppos, quat=pquat,
                      contype=ROBOT_CONTYPE, conaffinity=ROBOT_CONAFF, group=COLLISION_GROUP,
                      mass=float(part.get("mass", 0.15)), rgba=[1, 0.5, 0.2, 0.3])
    pos, quat = _pose(np.linalg.inv(T_root_mount))
    root = plate.add_body(name="hand_root", pos=pos, quat=quat)

    hc = sc["hand"]
    rom = {n: (lo, hi) for n, lo, hi in zip(hand.JOINT_NAMES, hand.LOWER_RAD, hand.UPPER_RAD)}
    # sim.hand.stops_deg {joint: [lo, hi]}: where the real joint is physically blocked inside its ROM (measured at
    # the motor's current limit). Only the joint range changes: commands keep the station's ROM, so the servo pushes
    # against the stop at its force limit, as the real one does.
    stops = {n: tuple(np.radians(v)) for n, v in (hc.get("stops_deg") or {}).items()}

    def hand_hinge(body, j):
        body.add_joint(name=j.name, type=mujoco.mjtJoint.mjJNT_HINGE, axis=j.axis,
                       range=list(stops.get(j.name, rom[j.name])), damping=hc["damping"], armature=hc["armature"])

    orca_vis = {k: (m, o) for k, (m, o) in ORCA_VISUALS.items()}
    _add_chain(spec, root, "hand_root", _tree(orca), orca_vis, ORCA_MASS, FINGER_SEGMENT_MASS,
               "orca_", hand_hinge)

    # collision capsules (the collision guard's model)
    from imitate_common.collision import CAPSULES_PATH
    if CAPSULES_PATH.exists():
        for link, caps in json.loads(CAPSULES_PATH.read_text()).items():
            if link == "right_link0" or (floating and link.startswith("right_link")):
                continue          # the base sits on its pedestal beside the table; floating: no arm links
            body = spec.body(link)
            for c in (caps if isinstance(caps, list) else [caps]):
                a, b = np.asarray(c["a"]), np.asarray(c["b"])
                if np.linalg.norm(b - a) < 1e-6:
                    body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[c["r"], 0, 0], pos=a,
                                  contype=ROBOT_CONTYPE, conaffinity=ROBOT_CONAFF, group=COLLISION_GROUP,
                                  friction=[1.0, 0.02, 0.001], condim=4, rgba=[1, 0.5, 0.2, 0.3])
                else:
                    body.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[*a, *b], size=[c["r"], 0, 0],
                                  contype=ROBOT_CONTYPE, conaffinity=ROBOT_CONAFF, group=COLLISION_GROUP,
                                  friction=[1.0, 0.02, 0.001], condim=4, rgba=[1, 0.5, 0.2, 0.3])

    # no contacts inside the hand: the convex hulls of palm and finger bases overlap (the thumb base sits in the palm's
    # hull), and how the fingers touch each other is the hand's own mechanics, not something the arm would feel.
    # Hand vs arm and arm vs arm stay on (self-collision).
    hand_bodies = ["adapter_plate"] + [j.child for j in orca]
    for i, b1 in enumerate(hand_bodies):
        for b2 in hand_bodies[i + 1:]:
            spec.add_exclude(bodyname1=b1, bodyname2=b2)

    # keypoint sites, hand_points.orca_keypoints: tips, wrist = palm origin, knuckle = MCP joint (= *_pp origin)
    for f in FINGERS:
        spec.body(f"{f}_fingertip").add_site(name=f"{f}_tip", size=[0.004] * 3, rgba=[0.1, 0.8, 0.2, 1])
    spec.body("palm").add_site(name="palm", size=[0.006] * 3, rgba=[0.1, 0.4, 1, 1])
    spec.body("index_pp").add_site(name="index_knuckle", size=[0.004] * 3, rgba=[0.1, 0.4, 1, 1])
    spec.body("pinky_pp").add_site(name="pinky_knuckle", size=[0.004] * 3, rgba=[0.1, 0.4, 1, 1])

    # --- actuators: arm torque (the Python controller computes it), hand position servos
    for n in [] if floating else contract.ARM_JOINT_NAMES:
        spec.add_actuator(name=f"arm_{n}", target=n, trntype=mujoco.mjtTrn.mjTRN_JOINT,
                          ctrlrange=[-effort[n], effort[n]])
    for n in hand.JOINT_NAMES:
        a = spec.add_actuator(name=f"hand_{n}", target=n, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        is_wrist = n == "wrist"
        g = (hc.get("joints") or {}).get(n, {})        # sim.hand.joints {joint: {kp, kv}}: fitted per joint
        a.set_to_position(kp=g.get("kp", hc["wrist_kp" if is_wrist else "kp"]),
                          kv=g.get("kv", hc["wrist_kv" if is_wrist else "kv"]))
        a.ctrlrange = list(rom[n])
        f = hc["wrist_force" if is_wrist else "force"]
        a.forcerange = [-f, f]

    # --- objects (free bodies on the table)
    for k, oc in enumerate(sc["objects"]):
        half = np.asarray(oc["half"], dtype=np.float64)
        yaw = np.deg2rad(oc.get("yaw", 0.0))
        body = wb.add_body(name=f"obj_{k}", pos=[*oc["xy"], z_table + half[2] + 1e-4],
                           quat=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
        body.add_freejoint(name=f"obj_{k}_free")
        geom = dict(contype=SCENE_CONTYPE, conaffinity=SCENE_CONAFF, friction=oc.get("friction", [1.0, 0.02, 0.001]),
                    condim=int(oc.get("condim", 4)))
        if oc["shape"] == "cube":
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=half, mass=oc["mass"], rgba=[0.85, 0.2, 0.15, 1],
                          **geom)
        else:  # open tray: floor + 4 walls
            w = oc["wall"]
            parts = [([half[0], half[1], w / 2], [0, 0, -half[2] + w / 2])]
            parts += [([w / 2, half[1], half[2]], [s * (half[0] - w / 2), 0, 0]) for s in (-1, 1)]
            parts += [([half[0], w / 2, half[2]], [0, s * (half[1] - w / 2), 0]) for s in (-1, 1)]
            for size, pos in parts:
                body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=size, pos=pos, mass=oc["mass"] / 5,
                              rgba=[0.72, 0.55, 0.35, 1], **geom)

    # --- the station cameras (OpenCV convention in calib.json -> MuJoCo camera looks along -z, y up)
    if calib is not None:
        T_base_world = np.asarray(calib["T_base_world"])
        for name in contract.CAMERAS:
            c = calib["cameras"].get(name)
            if c is None:
                continue
            T = T_base_world @ np.asarray(c["T_world_cam"]) @ np.diag([1.0, -1.0, -1.0, 1.0])
            K, (w, h) = np.asarray(c["K"]), c["size"]
            pos, quat = _pose(T)
            wb.add_camera(name=name, pos=pos, quat=quat, fovy=float(np.rad2deg(2 * np.arctan(h / 2 / K[1, 1]))))
    wb.add_camera(name="overview", pos=[1.35, -0.85, 0.75], xyaxes=[0.53, 0.85, 0, -0.35, 0.22, 0.91])
    if not floating:
        _exclude_rest_contacts(spec)
        _mesh_pairs(spec, sc["mesh_pairs"])
    return spec, {"z_table": z_table, "sim_conf": sc, "calib": calib}


def _mesh_pairs(spec, pairs):
    """For each body pair: no capsule contact (exclude) but explicit contact pairs between their visual meshes (MuJoCo
    collides meshes as convex hulls; explicit pairs ignore contype, and an exclude does not remove them)."""
    for b1, b2 in pairs:
        spec.add_exclude(bodyname1=b1, bodyname2=b2)
        meshes = []
        for b in (b1, b2):
            gs = [g for g in spec.body(b).geoms if g.type == mujoco.mjtGeom.mjGEOM_MESH and g.group == VISUAL_GROUP]
            for i, g in enumerate(gs):
                if not g.name:
                    g.name = f"{b}_mesh{i}"
            meshes.append(gs)
        for g1 in meshes[0]:
            for g2 in meshes[1]:
                spec.add_pair(geomname1=g1.name, geomname2=g2.name, condim=4, friction=[1.0, 1.0, 0.02, 0.001, 0.001])


def _exclude_rest_contacts(spec):
    """Exclude robot-robot pairs whose capsules touch in the rest poses (capsules are fatter than the parts)."""
    from imitate_common.arm_kinematics import READY_Q, Panda

    m = spec.compile()
    d = mujoco.MjData(m)
    arm = [m.joint(n).qposadr[0] for n in contract.ARM_JOINT_NAMES]
    hq = [m.joint(n).qposadr[0] for n in hand.JOINT_NAMES]
    q_down = Panda().ik([0.45, 0.0, 0.40], [1.0, 0.0, 0.0, 0.0], iters=300)[0]
    pairs = set()
    for qa in (READY_Q, q_down):
        for qh in (hand.NEUTRAL_RAD, np.zeros(hand.NUM_JOINTS)):
            d.qpos[:] = 0
            d.qpos[arm], d.qpos[hq] = qa, np.clip(qh, hand.LOWER_RAD, hand.UPPER_RAD)
            mujoco.mj_forward(m, d)
            for c in d.contact[:d.ncon]:
                if m.geom_contype[c.geom1] == ROBOT_CONTYPE and m.geom_contype[c.geom2] == ROBOT_CONTYPE:
                    pairs.add(tuple(sorted((m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name))))
    for b1, b2 in sorted(pairs):
        spec.add_exclude(bodyname1=b1, bodyname2=b2)
