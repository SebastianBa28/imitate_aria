"""Arm card: the Panda + ORCA meshes at the measured joints, end-effector markers and trails, the workspace and the
tracked object points, in the robot base frame (the controller's "world"), with the old dashboard's readouts, error
chart and hint under the view. Port of the web dashboard's Arm card (app.js drawArm, mesh3d.js). Drag to rotate,
wheel to zoom, double-click to reset the view.

Colours (theme.S1/S2/S3, as in the header legend): blue = measured, orange = commanded, green = the policy's target
(only in Preview/Running and < 1 s old).
"""
import math

import numpy as np
import pyqtgraph.opengl as gl
from OpenGL import GL
from pyqtgraph.opengl.GLGraphicsItem import GLOptions
from pyqtgraph.opengl import shaders
from PySide6.QtCore import QPointF, QRectF
from PySide6.QtGui import QColor, QFont, QFontMetrics, QMatrix4x4, QVector3D
from PySide6.QtWidgets import QFrame, QHBoxLayout, QVBoxLayout, QWidget

from deploy.station import derived, overlays, robot_model, theme
from deploy.station.views.base import StationCard
from kinematics import contract, hand

TRAIL_S = 3.0             # end-effector trails
PREVIEW_MAX_AGE_S = 1.0   # policy targets older than this are not drawn
CHART_S = 10.0            # error charts: the last 10 s
CHART_PERIOD_S = 0.1      # redraw them at most at 10 Hz


def rgba(hex_color, alpha=1.0):
    c = QColor(hex_color)
    return (c.redF(), c.greenF(), c.blueF(), alpha)


BG = QColor(theme.SURFACE_2)
MEASURED = rgba(theme.S1)
COMMANDED = rgba(theme.S2)
POLICY = rgba(theme.S3)
GRID = (203, 202, 194, 255)   # GLGridItem takes 0-255 (mkColor)
WORKSPACE = (0.45, 0.45, 0.43, 1.0)
OBJECT_COLORS = [tuple(x / 255 for x in c) for c in overlays.OBJECT_COLORS]
# predicted keypoints (kinematics.hand_points order): thumb, index, middle, ring, pinky tips, wrist, index/pinky knuckle
KEYPOINT_COLORS = np.array([(0.92, 0.33, 0.33, 1), (0.95, 0.75, 0.10, 1), (0.25, 0.75, 0.35, 1), (0.20, 0.65, 0.95, 1),
                            (0.70, 0.40, 0.95, 1), (0.15, 0.15, 0.15, 1), (0.55, 0.55, 0.55, 1), (0.55, 0.55, 0.55, 1)])   # by obj_id, same as the camera overlays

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


class Label(gl.GLTextItem):
    """Text next to a 3D point, shifted on screen by a pixel offset (like the old page's labelDy): dx px beside the
    point (side "right", or "left" = ending dx px before it), dy px below it (negative = above). The View moves
    overlapping labels apart before each frame."""

    def __init__(self, color, text="", dx=9, dy=4, side="right"):
        super().__init__(glOptions="translucent", font=QFont("Sans", 9), color=QColor(color), text=text)
        self.dx, self.dy, self.side = dx, dy, side
        self.shift = (dx, dy)

    def align_text(self, pos):
        return QPointF(pos.x() + self.shift[0], pos.y() + self.shift[1])

    def place(self, p, text=None, dy=None, side=None):
        if text is not None:
            self.text = text
        if dy is not None:
            self.dy = dy
        if side is not None:
            self.side = side
        self.setData(pos=np.asarray(p, float))


def layout_labels(labels):
    """Sets each label's on-screen shift: its preferred offset, moved down past the labels placed before it that it
    would overlap (first come = keeps its place). Screen space, so it follows the camera."""
    placed = []
    for lab in labels:
        if not lab.visible() or not lab.text:
            continue
        p = lab.compute_projection().map(QVector3D(*lab.pos)).toPointF()
        r = QFontMetrics(lab.font).tightBoundingRect(lab.text)
        w, h = r.width(), max(r.height(), 9)
        dx = lab.dx if lab.side == "right" else -lab.dx - w
        box = QRectF(p.x() + dx, p.y() + lab.dy - h, w, h).adjusted(-2, -2, 2, 2)
        for _ in range(len(placed) + 1):
            hit = next((b for b in placed if b.intersects(box)), None)
            if hit is None:
                break
            box.translate(0, hit.bottom() - box.top() + 1)
        placed.append(box)
        lab.shift = (dx, box.bottom() - 2 - p.y())


class View(gl.GLViewWidget):
    """GL view on the card's grey box; double-click resets the camera; lays out its Labels before each frame."""

    def __init__(self, center, distance, elevation, azimuth):
        super().__init__()
        self.setBackgroundColor(BG)
        self.home = dict(pos=center, distance=distance, elevation=elevation, azimuth=azimuth)
        self.setCameraPosition(**self.home)
        self.labels = []

    def add_label(self, lab):
        self.addItem(lab)
        self.labels.append(lab)
        return lab

    def mouseDoubleClickEvent(self, _e):  # noqa: N802
        self.setCameraPosition(**self.home)

    def paint(self, *, region, viewport, useItemNames=False):  # noqa: N803
        if self.labels and not useItemNames:
            self.setProjection(region, viewport)
            self.setModelview()
            layout_labels(self.labels)
        super().paint(region=region, viewport=viewport, useItemNames=useItemNames)


def make_view(center, distance, elevation, azimuth):
    return View(center, distance, elevation, azimuth)


def framed(view, height):
    """The view in a rounded SURFACE_2 box (the old page's .skel), fixed height."""
    box = QFrame()
    box.setObjectName("glBox")
    box.setStyleSheet(f"QFrame#glBox {{ background: {theme.SURFACE_2}; border: none; border-radius: 6px; }}")
    lay = QVBoxLayout(box)
    lay.setContentsMargins(4, 4, 4, 4)
    lay.addWidget(view)
    box.setFixedHeight(height)
    return box


def card_body(view_box, readouts, chart, hint):
    """View, a row of three readouts, the error chart and the hint, top-aligned (the old card's order)."""
    w = QWidget()
    lay = QVBoxLayout(w)
    lay.setContentsMargins(0, 2, 0, 0)
    lay.setSpacing(6)
    lay.addWidget(view_box)
    row = QHBoxLayout()
    row.setContentsMargins(0, 2, 0, 0)
    row.setSpacing(6)
    for r in readouts:
        row.addWidget(r, 1)
    lay.addLayout(row)
    lay.addWidget(chart)
    lay.addWidget(hint)
    lay.addStretch(1)
    return w


def error_chart(title):
    chart = theme.mini_chart(title, "mm", theme.S2, height=64)
    chart.set_span(CHART_S)   # x = the last CHART_S seconds, ticks "-10s ... now"
    return chart


def update_chart(chart, store, name, now):
    """chart <- the last CHART_S s of a derived error series (m), in mm against seconds before now."""
    t, v = store.window(name, now - CHART_S)
    y = np.asarray(v, float).reshape(len(t), -1)[:, 0] * 1000 if len(t) else np.empty(0)
    chart.set(np.asarray(t, float) - now, y, f"{y[-1]:.1f} mm" if len(y) and np.isfinite(y[-1]) else "–")


# markers drawn over the meshes (no depth test), like the web dashboard's 2D overlay; add them after the meshes
OVERLAY = {**GLOptions["translucent"], GL.GL_DEPTH_TEST: False}


def line(overlay=False, **kw):
    return gl.GLLinePlotItem(glOptions=_opts(overlay), antialias=True, **kw)


def dots(overlay=False, **kw):
    return gl.GLScatterPlotItem(glOptions=_opts(overlay), pxMode=True, **kw)


def _opts(overlay):
    return OVERLAY if overlay else "translucent"


class Robot3DDock(StationCard):
    TITLE = "Arm"
    GRID = (0, 2, 1, 1)

    def __init__(self, ctx):
        super().__init__(ctx)
        self.add_header_widget(theme.legend([("measured", theme.S1), ("commanded", theme.S2),
                                             ("policy target", theme.S3)]))
        self.model = robot_model.for_context(ctx)
        ws = ctx.conf["arm"]["workspace"]
        cx = 0.5 * (ws["x"][0] + ws["x"][1])
        # the operator's view: behind the base looking along +x, a little from the robot's right, from above
        self.view = make_view(QVector3D(cx, 0.0, 0.15), 1.9, 34, 205)
        v = self.view

        grid = gl.GLGridItem(color=GRID, glOptions="translucent")
        grid.setSize(1.4, 1.2)
        grid.setSpacing(0.1, 0.1)
        grid.translate(0.4, 0.0, 0.0)
        v.addItem(grid)
        for axis, c in zip(np.eye(3), [(0.85, 0.2, 0.2, 1), (0.2, 0.65, 0.2, 1), (0.2, 0.35, 0.85, 1)]):
            v.addItem(line(pos=np.array([np.zeros(3), 0.12 * axis]), color=c, width=2.5, mode="lines"))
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
        # mount hardware between flange and ORCA (station.yaml arm.parts: bracket, adapter), light grey
        from kinematics.hand_points import mount_matrix
        self.T_flange_mount = mount_matrix(ctx.conf["arm"]["T_flange_mount"])
        self.parts = []                        # [(item, parent, T_parent_part)]
        try:
            for name, parent, p, n, f, T in robot_model.load_parts(ctx.conf):
                md = gl.MeshData(vertexes=p, faces=f, vertexColors=np.tile([[0.86, 0.86, 0.84, 1.0]], (len(p), 1)))
                md._vertexNormals = n          # face normals per vertex (load_stl): flat, sharp CAD edges
                item = gl.GLMeshItem(meshdata=md, smooth=True, shader=LAMBERT, glOptions="opaque")
                item.setVisible(False)
                v.addItem(item)
                self.parts.append((item, parent, T))
        except Exception as e:  # noqa: BLE001
            ctx.events.add("warn", "station", f"mount part meshes not loaded: {e}")
        self.skeleton = line(color=(*MEASURED[:3], 0.85), width=5, mode="line_strip")
        v.addItem(self.skeleton)

        self.trail_meas = line(True, color=(*MEASURED[:3], 0.6), width=1.5, mode="line_strip")
        self.trail_cmd = line(True, color=(*COMMANDED[:3], 0.7), width=1.5, mode="line_strip")
        self.err_line = line(True, color=COMMANDED, width=1.5, mode="lines")
        self.markers = dots(True, size=10)
        for it in (self.trail_meas, self.trail_cmd, self.err_line, self.markers):
            v.addItem(it)

        # the policy's prediction (/policy/debug): each keypoint's path over the chunk's horizon + where they are now
        self.pred_lines = line(True, width=2, mode="lines")
        self.pred_dots = dots(True, size=5)
        self.pred_now = dots(True, size=9)
        for it in (self.pred_lines, self.pred_dots, self.pred_now):
            it.setVisible(False)
            v.addItem(it)

        self.obj_points = dots(size=4)
        self.obj_centroids = dots(True, size=14)
        v.addItem(self.obj_points)
        v.addItem(self.obj_centroids)

        # the training episode picked in the Policy card: its start objects, the demo hand, its wrist path
        self.ep_points = dots(size=5)
        self.ep_hand = line(True, color=(1.0, 0.9, 0.24, 0.95), width=3, mode="lines")
        self.ep_path = line(True, color=(1.0, 0.9, 0.24, 0.35), width=1.5, mode="line_strip")
        self.ep_label = None
        for it in (self.ep_points, self.ep_hand, self.ep_path):
            it.setVisible(False)
            v.addItem(it)

        # labels, in layout priority order (earlier ones keep their place, later ones move down past them);
        # dy as the old page: end effector below its dot, commanded/policy above theirs
        self.labels = {"ee": v.add_label(Label(theme.S1, dy=14)),
                       "cmd": v.add_label(Label(theme.S2, dy=-8)),
                       "policy": v.add_label(Label(theme.S3, dy=-8))}
        v.add_label(Label(theme.MUTED, "base", dy=12)).place((0.0, 0.0, 0.0))
        self.obj_labels = []

        self.r_err, self.r_lag, self.r_age = (theme.readout(t) for t in ("Cmd − measured", "Lag", "Last command"))
        self.chart = error_chart("Cmd − measured")
        self.hint = theme.hint("Drag to rotate, double-click to reset.")
        self.setWidget(card_body(framed(v, 400), (self.r_err, self.r_lag, self.r_age), self.chart, self.hint))
        self._key = None
        self._chart_t = -math.inf

    # --- refresh ---------------------------------------------------------------------------------
    def refresh(self, now):
        ctx, store = self.ctx, self.ctx.store
        derived.update(ctx, now)
        if now - self._chart_t >= CHART_PERIOD_S:
            self._chart_t = now
            update_chart(self.chart, store, "derived.arm_err", now)
        q_t, q = store.last("arm.q")
        m_t, m = store.last("arm.pos")
        c_t, c = store.last("arm.cmd")
        h_t, h = store.last("hand.q")
        pol = fresh_policy(ctx, "policy.arm", now)
        objs = ctx.bridge.latest_objects()
        dbg = ctx.bridge.latest_policy_debug()
        key = (q_t, m_t, c_t, h_t, pol and pol[0], objs and objs[0], dbg and dbg[0], id(ctx.episode),
               math.floor(now * 4))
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
            for item, parent, T in self.parts:
                base = T_flange if parent == "flange" else T_flange @ self.T_flange_mount
                item.setVisible(True)
                item.setTransform(qmatrix(base @ T))
            if not self.meshes:
                pts = [links[k][:3, 3] for k in [f"right_link{i}" for i in range(9)] if k in links]
                pts.append(hand_links["palm"][:3, 3] if "palm" in hand_links else ee)
                self.skeleton.setData(pos=np.array(pts))
            self.skeleton.setVisible(not self.meshes)
        else:
            for item in self.meshes.values():
                item.setVisible(False)
            for item, _, _ in self.parts:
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
                lab.place(p, label)
        self.markers.setVisible(bool(pts))
        if pts:
            self.markers.setData(pos=np.array(pts), color=np.array(cols), size=np.array(sizes, float))

        self._draw_objects(objs, now)
        self._draw_episode(ctx.episode)

        self._draw_prediction(dbg, now)

        # readouts
        measured = m if finite(m) else ee
        self.r_err.set(f"{np.linalg.norm(c - measured) * 1000:.1f} mm" if has_cmd and measured is not None else "–")
        lag = derived.arm_lag(store, measured, m_t if m_t is not None else now) if has_cmd else None
        self.r_lag.set("–" if not has_cmd else "settled" if lag is None else
                       "> 3 s / off path" if math.isinf(lag) else f"{lag * 1000:.0f} ms")
        self.r_age.set(age_text(c_t, now))
        hint = ("No arm data: is the arm controller running?" if q is None and m is None
                else f"No joint angles on {contract.ARM_JOINT_STATE}: showing the end effector only." if links is None
                else "No commands yet: they are sent while a policy runs (Start). Drag to rotate, double-click to "
                     "reset." if not has_cmd
                else "Drag to rotate, double-click to reset.")
        if self.hint.text() != hint:
            self.hint.setText(hint)

    @staticmethod
    def _set_line(item, pts):
        if pts is not None:
            pts = np.asarray(pts, dtype=float)
            pts = pts[np.all(np.isfinite(pts), axis=1)] if pts.ndim == 2 else pts[None][:0]
        ok = pts is not None and len(pts) >= 2
        item.setVisible(ok)
        if ok:
            item.setData(pos=pts)

    def _draw_prediction(self, dbg, now):
        """The predicted chunk: per keypoint a line through its T future positions (fading towards the end of the
        horizon) and the current keypoints, while the policy previews or runs."""
        ok = (dbg is not None and now - dbg[0] < PREVIEW_MAX_AGE_S and self.ctx.policy_status() in ("preview", "running")
              and "chunk" in dbg[1] and np.ndim(dbg[1]["chunk"]) == 3)
        for it in (self.pred_lines, self.pred_dots, self.pred_now):
            it.setVisible(bool(ok))
        if not ok:
            return
        chunk = dbg[1]["chunk"]                                   # (T, K, 3)
        T, K = chunk.shape[:2]
        cols = np.array([KEYPOINT_COLORS[k % len(KEYPOINT_COLORS)] for k in range(K)])
        fade = np.linspace(1.0, 0.25, T)                          # alpha along the horizon
        seg_pos, seg_col = [], []
        for k in range(K):
            p = chunk[:, k]
            seg_pos.append(np.repeat(p, 2, axis=0)[1:-1])         # (2(T-1), 3): consecutive pairs for mode="lines"
            a = np.repeat(fade, 2)[1:-1]
            seg_col.append(np.c_[np.tile(cols[k, :3], (len(a), 1)), a])
        self.pred_lines.setData(pos=np.vstack(seg_pos), color=np.vstack(seg_col), width=2, mode="lines")
        dot_col = np.concatenate([np.c_[np.tile(cols[k, :3], (T, 1)), fade] for k in range(K)])
        self.pred_dots.setData(pos=chunk.transpose(1, 0, 2).reshape(-1, 3), color=dot_col, size=5)
        cur = dbg[1].get("now")
        if cur is not None and np.ndim(cur) == 2:
            self.pred_now.setData(pos=cur, color=np.c_[cols[:len(cur), :3], np.ones(len(cur))], size=9)
        else:
            self.pred_now.setVisible(False)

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
            self.obj_labels.append(self.view.add_label(Label(theme.INK_2, dx=11, dy=5)))
        for i, lab in enumerate(self.obj_labels):
            lab.setVisible(i < len(cents))
            if i < len(cents):
                lab.place(cents[i], names[i])   # beside the centroid; View.paint moves overlapping ones apart

    def _draw_episode(self, ep):
        if self.ep_label is None:
            self.ep_label = self.view.add_label(Label("#e6cf3c", dx=11, dy=5))
        for it in (self.ep_points, self.ep_hand, self.ep_path, self.ep_label):
            it.setVisible(ep is not None)
        if ep is None:
            return
        ok = np.isfinite(ep.obj).all(1)
        cols = np.array([(*OBJECT_COLORS[k % len(OBJECT_COLORS)], 0.3) for k in ep.obj_id])
        self.ep_points.setData(pos=ep.obj[ok], color=cols[ok], size=5)
        kp = ep.kp_start
        segs = np.array([kp[i] for ab in overlays._HAND_LINES for i in ab])
        self.ep_hand.setVisible(bool(np.isfinite(segs).all()))
        if np.isfinite(segs).all():
            self.ep_hand.setData(pos=segs)
        self._set_line(self.ep_path, ep.kp_path[:, 5])
        if np.isfinite(kp[5]).all():
            self.ep_label.place(kp[5], f"demo {ep.index} wrist")

    def grab_gl(self, path):
        self.view.grabFramebuffer().save(path)
