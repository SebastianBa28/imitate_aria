"""Robot 3D: the Panda + ORCA meshes at the measured joints, end-effector markers and trails, the workspace and the
tracked object points, in the robot base frame (the controller's "world"). Port of the web dashboard's Arm card
(app.js drawArm, mesh3d.js). Drag to rotate, wheel to zoom, double-click to reset the view.

Colours: blue = measured, orange = commanded, green = the policy's target (only in Preview/Running and < 1 s old).
"""
import math

import numpy as np
import pyqtgraph.opengl as gl
from OpenGL import GL
from pyqtgraph.opengl.GLGraphicsItem import GLOptions
from pyqtgraph.opengl import shaders
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QMatrix4x4
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

from deploy.station import derived, robot_model
from deploy.station.views.base import StationDock
from kinematics import hand

TRAIL_S = 3.0             # end-effector trails
PREVIEW_MAX_AGE_S = 1.0   # policy targets older than this are not drawn
BG = (246, 246, 243)
MEASURED = (0.16, 0.42, 0.80, 1.0)
COMMANDED = (0.90, 0.50, 0.10, 1.0)
POLICY = (0.16, 0.62, 0.36, 1.0)
GRID = (205, 205, 200, 255)   # GLGridItem takes 0-255 (mkColor)
WORKSPACE = (0.45, 0.45, 0.43, 1.0)
OBJECT_COLORS = [(0.95, 0.55, 0.10), (0.20, 0.45, 0.85), (0.60, 0.30, 0.75), (0.20, 0.65, 0.55)]  # by obj_id

# two-sided Lambert with per-vertex colours, light from the viewer (a little above and right); decimated meshes
# may have flipped faces, hence abs() (as in web/mesh3d.js)
LAMBERT = shaders.ShaderProgram("station_lambert", [
    shaders.VertexShader("""
        uniform mat4 u_mvp;
        uniform mat3 u_normal;
        attribute vec4 a_position;
        attribute vec3 a_normal;
        attribute vec4 a_color;
        varying vec4 v_color;
        varying vec3 v_normal;
        void main() {
            v_normal = normalize(u_normal * a_normal);
            v_color = a_color;
            gl_Position = u_mvp * a_position;
        }
    """),
    shaders.FragmentShader("""
        #ifdef GL_ES
        precision mediump float;
        #endif
        varying vec4 v_color;
        varying vec3 v_normal;
        void main() {
            float d = abs(dot(normalize(v_normal), normalize(vec3(0.3, 0.45, 1.0))));
            gl_FragColor = vec4(v_color.rgb * (0.35 + 0.65 * d), v_color.a);
        }
    """),
])


def qmatrix(T):
    return QMatrix4x4(*np.asarray(T, dtype=np.float64).ravel().tolist())


def finite(v):
    return v is not None and bool(np.all(np.isfinite(v)))


def fresh_policy(ctx, name, now):
    """(t, v) of the policy's latest target if it should be drawn (Preview/Running and fresh), else None."""
    t, v = ctx.store.last(name)
    if t is None or ctx.policy_status() not in ("preview", "running") or now - t > PREVIEW_MAX_AGE_S:
        return None
    return t, v


def age_text(t, now):
    if t is None:
        return "never"
    a = now - t
    return f"{a * 1000:.0f} ms ago" if a < 1 else f"{a:.1f} s ago" if a < 120 else f"{a / 60:.0f} min ago"


def dashed_box(lo, hi, dash=0.02):
    """Segments ('lines' mode) of a dashed axis-aligned box."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    segs = []
    for i in range(8):
        for j in range(i + 1, 8):
            if np.sum(corners[i] != corners[j]) != 1:
                continue
            a, b = corners[i], corners[j]
            n = max(1, int(np.linalg.norm(b - a) / dash))
            ts = np.linspace(0, 1, n + 1)
            for k in range(0, n, 2):
                segs += [a + (b - a) * ts[k], a + (b - a) * ts[k + 1]]
    return np.array(segs)


def make_view(center, distance, elevation, azimuth):
    view = gl.GLViewWidget()
    view.setBackgroundColor(BG)
    home = dict(pos=center, distance=distance, elevation=elevation, azimuth=azimuth)
    view.setCameraPosition(**home)

    def reset(_e=None):
        view.setCameraPosition(**home)
    view.mouseDoubleClickEvent = reset
    return view


# markers drawn over the meshes (no depth test), like the web dashboard's 2D overlay; add them after the meshes
OVERLAY = {**GLOptions["translucent"], GL.GL_DEPTH_TEST: False}


def line(overlay=False, **kw):
    return gl.GLLinePlotItem(glOptions=_opts(overlay), antialias=True, **kw)


def dots(overlay=False, **kw):
    return gl.GLScatterPlotItem(glOptions=_opts(overlay), pxMode=True, **kw)


def _opts(overlay):
    return OVERLAY if overlay else "translucent"


def text(**kw):
    return gl.GLTextItem(glOptions="translucent", font=QFont("Sans", 9), **kw)


class Robot3DDock(StationDock):
    TITLE, AREA = "Robot 3D", Qt.RightDockWidgetArea

    def __init__(self, ctx):
        super().__init__(ctx)
        from PySide6.QtGui import QVector3D
        self.model = robot_model.for_context(ctx)
        ws = ctx.conf["arm"]["workspace"]
        cx = 0.5 * (ws["x"][0] + ws["x"][1])
        # the operator's view: behind the base looking along +x, a little from the robot's right, from above
        self.view = make_view(QVector3D(cx, 0.0, 0.15), 2.0, 38, 205)
        v = self.view

        grid = gl.GLGridItem(color=GRID, glOptions="translucent")
        grid.setSize(1.4, 1.2)
        grid.setSpacing(0.1, 0.1)
        grid.translate(0.4, 0.0, 0.0)
        v.addItem(grid)
        for axis, c in zip(np.eye(3), [(0.85, 0.2, 0.2, 1), (0.2, 0.65, 0.2, 1), (0.2, 0.35, 0.85, 1)]):
            v.addItem(line(pos=np.array([np.zeros(3), 0.12 * axis]), color=c, width=2.5, mode="lines"))
        v.addItem(text(pos=(0.0, -0.05, -0.03), text="base", color=QColor(120, 120, 115)))
        v.addItem(line(pos=dashed_box([ws["x"][0], ws["y"][0], ws["z"][0]], [ws["x"][1], ws["y"][1], ws["z"][1]]),
                       color=WORKSPACE, width=1, mode="lines"))

        # meshes, one item per link, in its link frame (built once, moved with setTransform)
        self.meshes = {}
        try:
            for name, (p, n, c, f) in robot_model.load_meshes().items():
                md = gl.MeshData(vertexes=p, faces=f, vertexColors=c)
                md._vertexNormals = n          # the converted normals (MeshData would recompute them slowly)
                item = gl.GLMeshItem(meshdata=md, smooth=True, shader=LAMBERT, glOptions="opaque")
                item.setVisible(False)
                v.addItem(item)
                self.meshes[name] = item
        except FileNotFoundError as e:
            ctx.events.add("warn", "station", f"robot meshes not found, drawing a skeleton: {e}")
        self.skeleton = line(color=(*MEASURED[:3], 0.85), width=5, mode="line_strip")
        v.addItem(self.skeleton)

        self.trail_meas = line(True, color=(*MEASURED[:3], 0.6), width=1.5, mode="line_strip")
        self.trail_cmd = line(True, color=(*COMMANDED[:3], 0.7), width=1.5, mode="line_strip")
        self.err_line = line(True, color=COMMANDED, width=1.5, mode="lines")
        self.markers = dots(True, size=10)
        for it in (self.trail_meas, self.trail_cmd, self.err_line, self.markers):
            v.addItem(it)
        self.labels = {k: text(color=QColor(*(int(255 * x) for x in col[:3])))
                       for k, col in (("ee", MEASURED), ("cmd", COMMANDED), ("policy", POLICY))}
        for it in self.labels.values():
            v.addItem(it)

        self.obj_points = dots(size=4)
        self.obj_centroids = dots(True, size=14)
        v.addItem(self.obj_points)
        v.addItem(self.obj_centroids)
        self.obj_labels = []

        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(v, 1)
        row = QHBoxLayout()
        row.setContentsMargins(6, 2, 6, 4)
        self.r_err, self.r_lag, self.r_age, self.hint = QLabel("–"), QLabel("–"), QLabel("–"), QLabel("")
        for title, lab in (("cmd − measured", self.r_err), ("lag", self.r_lag), ("last command", self.r_age)):
            t = QLabel(title)
            t.setStyleSheet("color: #8a8a85")
            row.addWidget(t)
            row.addWidget(lab)
            row.addSpacing(14)
        row.addStretch(1)
        lay.addLayout(row)
        self.hint.setStyleSheet("color: #8a8a85; padding: 0 6px 4px 6px")
        self.hint.setWordWrap(True)
        lay.addWidget(self.hint)
        self.setWidget(w)
        self._key = None
        self._arm_mesh = [n for n in self.meshes if n.startswith("right_link")]
        self._hand_mesh = [n for n in self.meshes if n not in self._arm_mesh]

    # --- refresh ---------------------------------------------------------------------------------
    def refresh(self, now):
        ctx, store = self.ctx, self.ctx.store
        derived.update(ctx, now)
        q_t, q = store.last("arm.q")
        m_t, m = store.last("arm.pos")
        c_t, c = store.last("arm.cmd")
        h_t, h = store.last("hand.q")
        pol = fresh_policy(ctx, "policy.arm", now)
        objs = ctx.bridge.latest_objects()
        key = (q_t, m_t, c_t, h_t, pol and pol[0], objs and objs[0], math.floor(now * 4))
        if key == self._key:
            return
        self._key = key

        links = self.model.arm_links(q) if finite(q) else None
        ee = None
        if links is not None:
            T_flange = links["right_link8"]
            ee = T_flange[:3, 3]
            hq = h if finite(h) else hand.NEUTRAL_RAD
            hand_links = self.model.hand_links(T_flange, hq) or {}
            all_links = {**links, **hand_links}
            for name, item in self.meshes.items():
                T = all_links.get(name)
                item.setVisible(T is not None)
                if T is not None:
                    item.setTransform(qmatrix(T))
            if not self.meshes:
                pts = [links[k][:3, 3] for k in [f"right_link{i}" for i in range(9)] if k in links]
                pts.append(hand_links["palm"][:3, 3] if "palm" in hand_links else ee)
                self.skeleton.setData(pos=np.array(pts))
            self.skeleton.setVisible(not self.meshes)
        else:
            for item in self.meshes.values():
                item.setVisible(False)
            self.skeleton.setVisible(False)
            if finite(m):
                ee = m   # no joint angles: the end effector alone

        # trails, markers
        self._set_line(self.trail_meas, store.window("arm.pos", now - TRAIL_S)[1])
        has_cmd = finite(c)
        self._set_line(self.trail_cmd, store.window("arm.cmd", now - TRAIL_S)[1] if has_cmd else None)
        self._set_line(self.err_line, np.array([ee, c]) if has_cmd and ee is not None else None)
        pts, cols, sizes = [], [], []
        for k, p, col, size, label in (("ee", ee, MEASURED, 11, "end effector" if links is not None else
                                        "end effector (no joint data)"),
                                       ("cmd", c if has_cmd else None, COMMANDED, 13, "commanded"),
                                       ("policy", pol[1] if pol and finite(pol[1]) else None, POLICY, 13, "policy")):
            lab = self.labels[k]
            lab.setVisible(p is not None)
            if p is not None:
                pts.append(p)
                cols.append(col)
                sizes.append(size)
                lab.setData(pos=np.asarray(p, float) + [0, 0, 0.03 if k == "ee" else -0.04], text=label)
        self.markers.setVisible(bool(pts))
        if pts:
            self.markers.setData(pos=np.array(pts), color=np.array(cols), size=np.array(sizes, float))

        self._draw_objects(objs, now)

        # readouts
        measured = m if finite(m) else ee
        self.r_err.setText(f"{np.linalg.norm(c - measured) * 1000:.1f} mm" if has_cmd and measured is not None else "–")
        lag = derived.arm_lag(store, measured, m_t if m_t is not None else now) if has_cmd else None
        self.r_lag.setText("–" if not has_cmd else "settled" if lag is None else
                           "> 3 s / off path" if math.isinf(lag) else f"{lag * 1000:.0f} ms")
        self.r_age.setText(age_text(c_t, now))
        self.hint.setText("No arm data: is the arm controller running?" if q is None and m is None
                          else "No joint angles (arm.q): showing the end effector only." if links is None
                          else "No commands yet: they are sent while a policy runs (Start)." if not has_cmd
                          else "Drag to rotate, wheel to zoom, double-click to reset.")

    @staticmethod
    def _set_line(item, pts):
        if pts is not None:
            pts = np.asarray(pts, dtype=float)
            pts = pts[np.all(np.isfinite(pts), axis=1)] if pts.ndim == 2 else pts[None][:0]
        ok = pts is not None and len(pts) >= 2
        item.setVisible(ok)
        if ok:
            item.setData(pos=pts)

    def _draw_objects(self, objs, now):
        if objs is None:
            self.obj_points.setVisible(False)
            self.obj_centroids.setVisible(False)
            for lab in self.obj_labels:
                lab.setVisible(False)
            return
        _, _, xyz, ids = objs
        xyz = np.asarray(xyz, float)
        ids = np.asarray(ids, int)
        ok = np.all(np.isfinite(xyz), axis=1)
        palette = np.array([(*OBJECT_COLORS[i % len(OBJECT_COLORS)], 0.75) for i in range(max(ids.max(initial=0) + 1, 1))])
        self.obj_points.setVisible(bool(ok.any()))
        if ok.any():
            self.obj_points.setData(pos=xyz[ok], color=palette[ids[ok]], size=4)
        cents, cols, names = [], [], []
        for k in np.unique(ids):
            sel = ok & (ids == k)
            name = self.ctx.prompts[k] if k < len(self.ctx.prompts) else f"object {k}"
            if sel.any():
                cents.append(xyz[sel].mean(0))
                cols.append((*OBJECT_COLORS[k % len(OBJECT_COLORS)], 1.0))
                names.append(f"{name} ({sel.sum()}/{(ids == k).sum()})")
        self.obj_centroids.setVisible(bool(cents))
        if cents:
            self.obj_centroids.setData(pos=np.array(cents), color=np.array(cols), size=14)
        while len(self.obj_labels) < len(cents):
            lab = text(color=QColor(60, 60, 55))
            self.view.addItem(lab)
            self.obj_labels.append(lab)
        for i, lab in enumerate(self.obj_labels):
            lab.setVisible(i < len(cents))
            if i < len(cents):
                lab.setData(pos=cents[i] + [0, 0, 0.04 + 0.04 * i], text=names[i])   # staggered: no overlap

    def grab_gl(self, path):
        self.view.grabFramebuffer().save(path)
