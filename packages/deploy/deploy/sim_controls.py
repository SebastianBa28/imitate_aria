"""The sim's setup window (sim_node controls:=true): place the cube and the tray, choose the arm's start pose (the palm
triangle's centre + roll/pitch/yaw), then run the policy from there.

- Map (top view, robot base at the bottom, x forward = up, y + = left): drag the cube or the tray, mouse wheel over one
  turns it; they move in the sim at once (/sim/objects). Their sliders do the same. Drag the blue palm marker to set
  the arm's start x, y.
- Arm start: Move arm sends the palm pose to sim_node (/sim/setup, JSON): it puts the arm in a natural posture
  holding the palm there (or reports that none reaches it). Default arm = the config's start (sim.palm_start).
- Chunk settings (deploy/policies/palm_track.py): steps played per 30-step plan (0 = predict every tick and blend),
  anchor, cross-fade, slowdown; combine freely, presets fill them. Sent to policy_node (POLICY_CHUNK) at Run policy.
- Camera (packages/sim/sim/camera.py): "points from the camera" makes the sim publish the object points one virtual
  depth camera sees (sampled like the station's tracker, NaN while hidden) instead of every surface. Drag the purple
  camera square and its aim cross on the map, or use the sliders (height, field of view); presets = the station's
  calibrated OAKs. Sent to sim_node (/sim/camera, JSON), which samples the points again, as the tracker's init does:
  after a change, after an object moved, and at Run policy. The MuJoCo viewer draws the camera, its view and the
  points.
- Demo starts (sim.demo_layouts, config/demo_layouts/*.json): every training demo's start drawn faintly on the map
  (tray, cube, palm); pick one to highlight it, Load demo start puts the cube, the tray and the arm (Move arm) where
  that demo started.
- Run policy = (camera sample,) Reset, chunk settings, Live, Start on policy_node; Stop stops it.
The window is its own process (Tk next to the MuJoCo viewer in one process segfaults X11).

Palm orientation: roll/pitch/yaw (deg, base axes z-y-x) applied to the level palm with the fingers along +x;
pitch + = fingertips down. The ORCA wrist takes pitch first (palm controller), the arm the rest.
"""
import json
import time

import numpy as np

SETUP_TOPIC = "/sim/setup"
OBJECTS_TOPIC = "/sim/objects"
CAMERA_TOPIC = "/sim/camera"
R_LEVEL = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])   # triangle frame: palm down, fingers +x
NAMES = ("Cube", "Tray")
COLOURS = ("#d33", "#b8864b")


def palm_rotation(roll, pitch, yaw):
    """Triangle-frame rotation (base frame) from degrees."""
    r, p, y = np.deg2rad([roll, pitch, yaw])
    Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    Ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    return Rz @ Ry @ Rx @ R_LEVEL


def palm_rpy(R):
    """Inverse of palm_rotation: (roll, pitch, yaw) degrees."""
    M = np.asarray(R) @ R_LEVEL.T
    return [float(np.rad2deg(v)) for v in (np.arctan2(M[2, 1], M[2, 2]), np.arcsin(np.clip(-M[2, 0], -1, 1)),
                                            np.arctan2(M[1, 0], M[0, 0]))]


def _corners(x, y, yaw_deg, half):
    c, s = np.cos(np.deg2rad(yaw_deg)), np.sin(np.deg2rad(yaw_deg))
    return [(x + c * a - s * b, y + s * a + c * b) for a, b in
            ((half[0], half[1]), (-half[0], half[1]), (-half[0], -half[1]), (half[0], -half[1]))]


def window(initial):
    """initial (sim_node.controls_initial): objects [[x, y, yaw], ...], palm, rpy, default_palm, default_rpy, table,
    halves (object half-sizes x, y)."""
    import tkinter as tk

    import rclpy
    from std_msgs.msg import String

    from deploy.ros_util import LATCHED_QOS
    from imitate_common import contract

    rclpy.init()
    node = rclpy.create_node("sim_controls")
    cmd = node.create_publisher(String, contract.POLICY_COMMAND, 10)
    setup = node.create_publisher(String, SETUP_TOPIC, 10)
    chunk_pub = node.create_publisher(String, contract.POLICY_CHUNK, 10)
    objects_pub = node.create_publisher(String, OBJECTS_TOPIC, 10)
    camera_pub = node.create_publisher(String, CAMERA_TOPIC, 10)
    state = {"policy": {}, "sim": {}, "metrics": {}}
    node.create_subscription(String, contract.POLICY_STATE,
                             lambda m: state.__setitem__("policy", json.loads(m.data)), LATCHED_QOS)
    node.create_subscription(String, contract.POLICY_METRICS,
                             lambda m: state.__setitem__("metrics", json.loads(m.data)), 10)
    node.create_subscription(String, "/sim/state", lambda m: state.__setitem__("sim", json.loads(m.data)), LATCHED_QOS)

    objs = [list(o) for o in initial["objects"]]
    halves = initial["halves"]
    (tw, th), (tcx, tcy) = initial["table"]["size"], initial["table"]["center"]

    window = tk.Tk()
    window.title("Sim setup: objects, arm start, run the policy")
    # everything sits in a scrollable frame: the window is taller than a laptop screen
    view = tk.Canvas(window, highlightthickness=0)
    bar_y = tk.Scrollbar(window, orient="vertical", command=view.yview)
    view.configure(yscrollcommand=bar_y.set)
    bar_y.pack(side="right", fill="y")
    view.pack(side="left", fill="both", expand=True)
    root = tk.Frame(view)
    view.create_window((0, 0), window=root, anchor="nw")
    root.bind("<Configure>", lambda e: (view.configure(scrollregion=view.bbox("all"), width=root.winfo_reqwidth()),
                                        window.geometry(f"{root.winfo_reqwidth() + 20}x"
                                                        f"{min(root.winfo_reqheight(), window.winfo_screenheight() - 80)}")))

    def scroll(e, step):                                  # mouse wheel scrolls, except over the map (it turns objects)
        if e.widget is not canvas:
            view.yview_scroll(step, "units")
    window.bind_all("<Button-4>", lambda e: scroll(e, -3), add="+")
    window.bind_all("<Button-5>", lambda e: scroll(e, 3), add="+")
    window.bind_all("<MouseWheel>", lambda e: scroll(e, -3 if e.delta > 0 else 3), add="+")

    # --- map: x forward = up, y + = left; the robot base at the bottom ------------------------------------------
    S, PAD = 520.0, 20                                    # px per m
    W, H = int(th * S) + 2 * PAD, int((tcx + tw / 2 + 0.08) * S) + 2 * PAD
    canvas = tk.Canvas(root, width=W, height=H, bg="#2b2b2b", highlightthickness=0)
    canvas.grid(row=1, column=0, rowspan=40, padx=8, pady=8)

    def to_px(x, y):
        return PAD + (tcy + th / 2 - y) * S, H - PAD - (x + 0.08) * S

    def to_m(u, v):
        return (H - PAD - v) / S - 0.08, tcy + th / 2 - (u - PAD) / S

    from sim.camera import footprint

    sliders, guard = {}, {"on": False}
    last_sent = [0.0]
    cam = initial["camera"]
    cam_on = tk.IntVar(value=int(cam["on"]))
    CAM_KEYS = ("cx", "cy", "cz", "ax", "ay", "fov")
    pending = {"camera": None}
    demos = initial.get("demos") or []                    # the training demos' starts (sim.demo_layouts)
    show_demos = tk.IntVar(value=int(bool(demos)))
    demo_sel = {"i": None}

    def cam_params():
        return [float(sliders[k].get()) for k in CAM_KEYS]

    def send_camera(delay_ms=400, tag=None):
        """/sim/camera once the camera or the objects stop changing (each send samples the points again, ~0.7 s at
        960 x 540). tag: comes back as /sim/state "camera_done" once that request is handled."""
        if pending["camera"] is not None:
            root.after_cancel(pending["camera"])

        def go():
            pending["camera"] = None
            c = cam_params()
            camera_pub.publish(String(data=json.dumps({"on": bool(cam_on.get()), "pos": c[:3], "target": c[3:5],
                                                       "hfov_deg": c[5], "id": tag})))
        pending["camera"] = root.after(delay_ms, go)

    def send_objects(force=False):
        now = time.monotonic()
        if force or now - last_sent[0] > 0.03:
            objects_pub.publish(String(data=json.dumps(objs)))
            last_sent[0] = now

    def palm_xy():
        return float(sliders["px"].get()), float(sliders["py"].get())

    def draw():
        canvas.delete("all")
        canvas.create_rectangle(*to_px(tcx + tw / 2, tcy + th / 2), *to_px(tcx - tw / 2, tcy - th / 2),
                                fill="#c9a77c", outline="")
        u, v = to_px(0, 0)
        canvas.create_oval(u - 14, v - 14, u + 14, v + 14, fill="#999", outline="")
        canvas.create_text(u, v + 22, text="robot", fill="#ccc")
        if show_demos.get():                               # the demos' starts, faint; the selected one bright
            for i, e in enumerate(demos):
                hi = i == demo_sel["i"]
                for k, key, faint, bright in ((1, "tray", "#8a7350", "#ffe0a0"), (0, "cube", "#9a4a4a", "#ff9090")):
                    pts = [c for p in _corners(*e[key]["xy"], e[key]["yaw"], halves[k]) for c in to_px(*p)]
                    canvas.create_polygon(*pts, fill="", outline=bright if hi else faint, width=3 if hi else 1,
                                          dash=() if hi else (3, 3))
                u, v = to_px(*e["palm_start"][:2])
                r = 6 if hi else 3
                canvas.create_oval(u - r, v - r, u + r, v + r, fill="#9df" if hi else "#3f6f8f", outline="")
            canvas.create_text(PAD + 4, PAD + 4, anchor="nw", fill="#ddd",
                               text=f"{len(demos)} demo starts: tray, cube (dashed), palm (dot)" +
                                    ("" if demo_sel["i"] is None else f"; bright = ep {demos[demo_sel['i']]['episode']}"))
        for k in (1, 0):                                   # tray below the cube
            pts = [c for p in _corners(*objs[k], halves[k]) for c in to_px(*p)]
            canvas.create_polygon(*pts, fill=COLOURS[k], outline="black", width=2 if k else 1)
            u, v = to_px(*objs[k][:2])
            canvas.create_text(u, v, text=NAMES[k], fill="white")
        px, py = palm_xy()
        yaw = np.deg2rad(float(sliders["yaw"].get()))
        u, v = to_px(px, py)
        u2, v2 = to_px(px + 0.08 * np.cos(yaw), py + 0.08 * np.sin(yaw))
        canvas.create_line(u, v, u2, v2, fill="#4af", width=3, arrow="last")
        canvas.create_oval(u - 7, v - 7, u + 7, v + 7, fill="#4af", outline="white")
        canvas.create_text(u, v - 14, text="palm start", fill="#4af")
        if cam_on.get():                                   # the camera, its aim and what it sees of the table
            c = cam_params()
            fp = footprint(c[:3], [c[3], c[4], cam["table_z"]], c[5], cam["table_z"])
            canvas.create_polygon(*[q for p in fp for q in to_px(*p[:2])], fill="", outline="#c6f", width=2,
                                  dash=(4, 3))
            (u, v), (ut, vt) = to_px(c[0], c[1]), to_px(c[3], c[4])
            canvas.create_line(u, v, ut, vt, fill="#c6f", width=2)
            canvas.create_line(ut - 7, vt - 7, ut + 7, vt + 7, fill="#c6f", width=3)
            canvas.create_line(ut - 7, vt + 7, ut + 7, vt - 7, fill="#c6f", width=3)
            canvas.create_rectangle(u - 8, v - 8, u + 8, v + 8, fill="#c6f", outline="white")
            canvas.create_text(u, v - 16, text=f"camera z {c[2]:.2f}", fill="#c6f")

    def set_sliders(keys_values):
        guard["on"] = True
        for k, v in keys_values:
            sliders[k].set(v)
        guard["on"] = False

    drag = {"what": None}

    def hit(x, y):
        if np.hypot(*(np.subtract(palm_xy(), (x, y)))) < 0.025:
            return "palm"
        if cam_on.get():
            c = cam_params()
            if np.hypot(c[0] - x, c[1] - y) < 0.025:
                return "cam"
            if np.hypot(c[3] - x, c[4] - y) < 0.025:
                return "aim"
        for k in (0, 1):                                    # the cube first: it may sit in the tray
            ox, oy, yaw = objs[k]
            c, s = np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw))
            a, b = c * (x - ox) + s * (y - oy), -s * (x - ox) + c * (y - oy)
            if abs(a) <= halves[k][0] + 0.01 and abs(b) <= halves[k][1] + 0.01:
                return k
        return None

    def on_press(e):
        drag["what"] = hit(*to_m(e.x, e.y))

    def on_motion(e):
        w = drag["what"]
        if w is None:
            return
        x, y = to_m(e.x, e.y)
        if w == "palm":
            set_sliders([("px", x), ("py", y)])
        elif w in ("cam", "aim"):
            set_sliders([("cx", x), ("cy", y)] if w == "cam" else [("ax", x), ("ay", y)])
            send_camera()
        else:
            objs[w][0], objs[w][1] = x, y
            set_sliders([(f"o{w}x", x), (f"o{w}y", y)])
            send_objects()
        draw()

    def on_release(e):
        if isinstance(drag["what"], int):
            send_objects(force=True)
            if cam_on.get():
                send_camera()
        drag["what"] = None

    def on_wheel(e, step):
        w = hit(*to_m(e.x, e.y))
        if isinstance(w, int):
            objs[w][2] = (objs[w][2] + step + 180) % 360 - 180
            set_sliders([(f"o{w}yaw", objs[w][2])])
            send_objects(force=True)
            if cam_on.get():
                send_camera()
            draw()

    canvas.bind("<ButtonPress-1>", on_press)
    canvas.bind("<B1-Motion>", on_motion)
    canvas.bind("<ButtonRelease-1>", on_release)
    canvas.bind("<Button-4>", lambda e: on_wheel(e, 5))
    canvas.bind("<Button-5>", lambda e: on_wheel(e, -5))
    canvas.bind("<MouseWheel>", lambda e: on_wheel(e, 5 if e.delta > 0 else -5))

    # --- sliders ----------------------------------------------------------------------------------------------
    row = [0]

    def heading(text):
        tk.Label(root, text=text, font=("sans", 10, "bold")).grid(row=row[0], column=1, columnspan=2, sticky="w",
                                                                  pady=(6, 0))
        row[0] += 1

    def slider(key, label, lo, hi, res, v, on_change):
        tk.Label(root, text=label).grid(row=row[0], column=1, sticky="w")
        s = tk.Scale(root, from_=lo, to=hi, resolution=res, orient="horizontal", length=260,
                     command=lambda _v: None if guard["on"] else on_change())
        s.set(v)
        s.grid(row=row[0], column=2, padx=8)
        sliders[key] = s
        row[0] += 1

    def objects_from_sliders():
        for k in (0, 1):
            objs[k] = [float(sliders[f"o{k}{a}"].get()) for a in ("x", "y", "yaw")]
        send_objects()
        if cam_on.get():
            send_camera()
        draw()

    def camera_changed():
        send_camera()
        draw()

    guard["on"] = True                       # no callbacks while the sliders are built
    for k, name in enumerate(NAMES):
        heading(f"{name} (moves at once; or drag it on the map, wheel turns it)")
        slider(f"o{k}x", "x (m, forward)", tcx - tw / 2, tcx + tw / 2, 0.005, objs[k][0], objects_from_sliders)
        slider(f"o{k}y", "y (m, + = left)", tcy - th / 2, tcy + th / 2, 0.005, objs[k][1], objects_from_sliders)
        slider(f"o{k}yaw", "yaw (deg)", -180, 180, 1, objs[k][2], objects_from_sliders)

    p, a = initial["palm"], initial["rpy"]
    heading("Arm start (palm triangle centre; press Move arm)")
    for key, label, lo, hi, res, v in (("px", "x (m)", 0.10, 0.80, 0.005, p[0]), ("py", "y (m)", -0.45, 0.45, 0.005, p[1]),
                                       ("pz", "z (m)", 0.0, 0.55, 0.005, p[2]), ("roll", "roll (deg)", -90, 90, 1, a[0]),
                                       ("pitch", "pitch (deg, + = fingertips down)", -60, 90, 1, a[1]),
                                       ("yaw", "yaw (deg)", -120, 120, 1, a[2])):
        slider(key, label, lo, hi, res, v, draw)
    heading("Camera (object points; drag the purple square and its aim cross on the map)")
    tk.Checkbutton(root, text="points from the camera (off: every surface, always seen)", variable=cam_on,
                   command=camera_changed).grid(row=row[0], column=1, columnspan=2, sticky="w")
    row[0] += 1
    cp = cam["params"]
    for key, label, lo, hi, res, v in (("cx", "camera x (m)", -0.3, 1.2, 0.005, cp[0]),
                                       ("cy", "camera y (m)", -0.8, 0.8, 0.005, cp[1]),
                                       ("cz", "camera z (m)", 0.05, 1.5, 0.005, cp[2]),
                                       ("ax", "aim x (m, on the table)", tcx - tw / 2, tcx + tw / 2, 0.005, cp[3]),
                                       ("ay", "aim y (m)", tcy - th / 2, tcy + th / 2, 0.005, cp[4]),
                                       ("fov", "horizontal field of view (deg)", 20, 120, 1, cp[5])):
        slider(key, label, lo, hi, res, v, camera_changed)
    cpre = tk.Frame(root)
    cpre.grid(row=row[0], column=1, columnspan=2, sticky="w")
    row[0] += 1
    tk.Label(cpre, text="camera presets:").pack(side="left")
    for name, values in cam["presets"].items():
        tk.Button(cpre, text=name, command=lambda v=values: (set_sliders(list(zip(CAM_KEYS, v))),
                                                             camera_changed())).pack(side="left", padx=2)
    chunk = initial["chunk"]
    heading("Chunk settings (combine freely; sent at Run policy)")
    for key, label, lo, hi, res in (("execute_steps", "steps played per plan (of 30; 0 = blend every tick)", 0, 30, 1),
                                    ("anchor_steps", "anchor: fade from the hand over (steps)", 0, 15, 1),
                                    ("crossfade_steps", "cross-fade overlap (steps)", 0, 15, 1),
                                    ("slowdown", "slowdown (x)", 1.0, 5.0, 0.5)):
        slider(key, label, lo, hi, res, chunk["now"][key], lambda: None)
    pre = tk.Frame(root)
    pre.grid(row=row[0], column=1, columnspan=2, sticky="w")
    row[0] += 1
    tk.Label(pre, text="presets:").pack(side="left")
    for name, values in chunk["presets"].items():
        tk.Button(pre, text=name, command=lambda v=values: set_sliders(list(v.items()))).pack(side="left", padx=2)
    guard["on"] = False

    def send(c):
        cmd.publish(String(data=c))

    def move_arm():
        send("stop")
        g = {k: float(sliders[k].get()) for k in ("px", "py", "pz", "roll", "pitch", "yaw")}
        setup.publish(String(data=json.dumps({"palm": [g["px"], g["py"], g["pz"]],
                                              "rpy": [g["roll"], g["pitch"], g["yaw"]]})))

    def default_arm():
        d, r = initial["default_palm"], initial["default_rpy"]
        set_sliders(list(zip(("px", "py", "pz", "roll", "pitch", "yaw"), [*d, *r])))
        draw()
        move_arm()

    def send_chunk():
        c = {k: float(sliders[k].get()) for k in chunk["now"]}
        chunk_pub.publish(String(data=json.dumps(c)))

    def run():
        steps = (lambda: send("reset"), send_chunk, lambda: send("live"), lambda: send("start"))

        def go():
            for i, f in enumerate(steps):
                root.after(300 * i, f)

        if not cam_on.get():
            go()
            return
        # the tracker's init: sample from what the camera sees now (seconds of ray casting), after any sample asked
        # for just before (an object or the camera moved, Load demo start): start once sim_node reports this request
        # done, so the policy starts on the points of the scene as it is now (sim_node keeps the previous ones
        # published meanwhile)
        tag = f"run {time.monotonic():.3f}"
        send_camera(0, tag)
        t0 = time.monotonic()

        def wait_sample():
            if state["sim"].get("camera_done") == tag or time.monotonic() - t0 > 20.0:
                go()
            else:
                root.after(100, wait_sample)
        root.after(100, wait_sample)

    def select_demo(i):
        demo_sel["i"] = i
        draw()

    def load_demo():
        """The selected demo's start: the cube and tray where they were, the arm holding the palm where the hand was."""
        if demo_sel["i"] is None:
            select_demo(0)
        e = demos[demo_sel["i"]]
        for k, key in ((0, "cube"), (1, "tray")):
            objs[k] = [*map(float, e[key]["xy"]), float(e[key]["yaw"])]
            set_sliders([(f"o{k}x", objs[k][0]), (f"o{k}y", objs[k][1]), (f"o{k}yaw", objs[k][2])])
        set_sliders(list(zip(("px", "py", "pz", "roll", "pitch", "yaw"), [*e["palm_start"], *e["palm_rpy"]])))
        send_objects(force=True)
        if cam_on.get():
            send_camera()
        draw()
        move_arm()

    top = tk.Frame(root)
    top.grid(row=0, column=0, pady=8)   # above the map: always on screen
    bar = tk.Frame(top)
    bar.pack()
    tk.Button(bar, text="Move arm", command=move_arm).pack(side="left", padx=3)
    tk.Button(bar, text="Default arm", command=default_arm).pack(side="left", padx=3)
    tk.Button(bar, text="Run policy", command=run, bg="#3a7").pack(side="left", padx=3)
    tk.Button(bar, text="Stop", command=lambda: send("stop"), bg="#c55").pack(side="left", padx=3)
    if demos:
        dbar = tk.Frame(top)
        dbar.pack(pady=(4, 0))
        tk.Checkbutton(dbar, text="demo starts", variable=show_demos, command=draw).pack(side="left")
        names = [f"ep {e['episode']}" + (" (val)" if e.get("val") else "") for e in demos]
        choice = tk.StringVar(value="pick a demo")
        tk.OptionMenu(dbar, choice, *names, command=lambda n: select_demo(names.index(n))).pack(side="left", padx=3)
        tk.Button(dbar, text="Load demo start", command=load_demo).pack(side="left", padx=3)
    label = tk.Label(root, font=("monospace", 9), justify="left", wraplength=420)
    label.grid(row=41, column=0, sticky="nw", padx=8, pady=(0, 8))

    def grasp_line(m):
        """The scripted grasp (grasp:=true) from the policy metrics, while the policy runs."""
        if "policy.phase" not in m:
            return "grasp mode: off (the policy moves the fingers)" if m else "grasp mode: - (shown while running)"
        phase = ("reach", "grasp", "release")[int(m["policy.phase"])]
        return (f"grasp mode: {phase}, grasp point {m['policy.grasp_gap_mm'] / 10:.1f} cm from the cube "
                f"(closes under 5), hand {m['policy.grip'] * 100:.0f} % closed")

    def poll():
        for _ in range(10):                   # metrics come at 10 Hz on top of the other topics
            rclpy.spin_once(node, timeout_sec=0.0)
        pol, sim = state["policy"], state["sim"]
        c = pol.get("chunk") or {}
        chunk_now = (("blend every tick" if not c.get("execute_steps") else
                      f"{c['execute_steps']} steps/plan, anchor {c['anchor_steps']}, cross-fade {c['crossfade_steps']}, "
                      f"slowdown {c['slowdown']}") if c else "-")
        label.config(text=(f"policy: {pol.get('status', '?')} ({pol.get('mode', '?')}), {pol.get('steps', 0)} steps  "
                           f"{pol.get('message', '')}\n"
                           f"chunk in use: {chunk_now}\n"
                           f"{grasp_line(state['metrics'])}\n"
                           f"arm: {sim.get('setup', '-')}\n"
                           f"camera: {sim.get('camera', '-')}\n"
                           f"touching: {', '.join(sim.get('contacts', [])) or 'nothing'}"))
        root.after(50, poll)

    draw()
    root.after(50, poll)
    root.mainloop()
    node.destroy_node()
    rclpy.try_shutdown()
