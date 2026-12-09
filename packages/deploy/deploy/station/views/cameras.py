"""Camera views: one image per camera (colour or depth) with switchable overlays (deploy/station/overlays.py)."""
from collections import deque

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QGridLayout, QHBoxLayout, QLabel, QRadioButton, QButtonGroup, QVBoxLayout, QWidget

from deploy.ros_util import image_to_numpy
from deploy.station import overlays
from deploy.station.imageutil import colorize_depth
from deploy.station.views.base import StationDock

STALE_S = 1.0          # robot state older than this is not drawn
OBJECTS_STALE_S = 5.0  # object points older than this are not drawn (the tracker refreshes every ~0.8 s)
FPS_WINDOW_S = 2.0
OVERLAY_IDLE_S = 0.2   # without new frames, overlays still refresh this often


def _rgba(c):
    return tuple(int(x) for x in c)


class _ItemPool:
    """Reusable graphics items of one kind in a ViewBox: take() returns the next one (shown), finish() hides the rest."""

    def __init__(self, vb, make, z=10):
        self.vb, self.make, self.z, self.items, self.used = vb, make, z, [], 0

    def start(self):
        self.used = 0

    def take(self):
        if self.used == len(self.items):
            item = self.make()
            item.setZValue(self.z)
            self.vb.addItem(item)
            self.items.append(item)
        item = self.items[self.used]
        self.used += 1
        item.setVisible(True)
        return item

    def finish(self):
        for item in self.items[self.used:]:
            item.setVisible(False)


class CameraView(QWidget):
    def __init__(self, ctx, cam, label):
        super().__init__()
        self.ctx, self.cam_name = ctx, cam
        self.model = ctx.cams.get(cam)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)

        head = QHBoxLayout()
        title = QLabel(f"<b>{label}</b> <span style='color:#8a8a85'>({cam})</span>")
        head.addWidget(title)
        self.kind_group = QButtonGroup(self)
        for i, (kind, text) in enumerate((("color", "Colour"), ("depth", "Depth"))):
            rb = QRadioButton(text)
            rb.setChecked(i == 0)
            self.kind_group.addButton(rb, i)
            head.addWidget(rb)
        self.kind_group.idToggled.connect(lambda *_: self._force())
        head.addStretch(1)
        self.status = QLabel("no frames")
        self.status.setStyleSheet("color: #d03b3b")
        head.addWidget(self.status)
        lay.addLayout(head)

        boxes = QHBoxLayout()
        self.checks = {}
        for name, ov in overlays.OVERLAYS.items():
            cb = QCheckBox(name)
            cb.setChecked(ov.default and self.model is not None)
            cb.setEnabled(self.model is not None)
            cb.setToolTip(ov.tooltip)
            cb.toggled.connect(lambda *_: self._force())
            boxes.addWidget(cb)
            self.checks[name] = cb
        if self.model is None:
            note = QLabel("no calibration for this camera: overlays off")
            note.setStyleSheet("color: #d98a1c")
            boxes.addWidget(note)
        boxes.addStretch(1)
        lay.addLayout(boxes)

        self.glw = pg.GraphicsLayoutWidget()
        self.glw.setBackground("#202020")
        self.vb = self.glw.addViewBox()
        self.vb.setAspectLocked(True)
        self.vb.invertY(True)
        self.vb.setMenuEnabled(False)
        self.image = pg.ImageItem()
        self.vb.addItem(self.image)
        lay.addWidget(self.glw, 1)

        self.scatters = _ItemPool(self.vb, lambda: pg.ScatterPlotItem(pen=None))
        self.curves = _ItemPool(self.vb, lambda: pg.PlotCurveItem(connect="finite"), z=11)
        self.texts = _ItemPool(self.vb, lambda: pg.TextItem(anchor=(0, 1), fill=pg.mkBrush(0, 0, 0, 140)), z=13)
        self.marks = _ItemPool(self.vb, lambda: pg.ScatterPlotItem(), z=12)

        self.shown = None          # (channel, seq) of the image on screen
        self.img_size = None       # (W, H)
        self.changes = deque()     # (t, seq) when a new frame was seen
        self.last_overlay = 0.0
        self.errors = {}

    @property
    def kind(self):
        return "depth" if self.kind_group.checkedId() == 1 else "color"

    def _force(self):
        self.shown = None
        self.last_overlay = 0.0

    # --- refresh ------------------------------------------------------------------------------------
    def refresh(self, now, data):
        channel = f"{self.cam_name}.{self.kind}"
        latest = self.ctx.bridge.latest_image(channel)
        new_frame = False
        if latest is not None:
            msg, seq = latest
            if not self.changes or self.changes[-1][1] != seq or self.changes[-1][2] != channel:
                self.changes.append((now, seq, channel))
            if self.shown != (channel, seq):
                self._show(msg)
                self.shown = (channel, seq)
                new_frame = True
        while self.changes and (now - self.changes[0][0] > FPS_WINDOW_S or self.changes[0][2] != channel):
            self.changes.popleft()
        self._status(now, latest)
        if new_frame or now - self.last_overlay >= OVERLAY_IDLE_S:
            self.last_overlay = now
            self._overlays(data)

    def _show(self, msg):
        a = image_to_numpy(msg)
        img = colorize_depth(a) if a.dtype == np.uint16 else a
        if img.ndim == 2:
            img = np.repeat(img[..., None], 3, 2)
        self.image.setImage(img, autoLevels=False, levels=(0, 255))
        size = (img.shape[1], img.shape[0])
        if size != self.img_size:
            self.img_size = size
            self.vb.setRange(xRange=(0, size[0]), yRange=(0, size[1]), padding=0)

    def _status(self, now, latest):
        if latest is None:
            text, color = "no frames", "#d03b3b"
        elif not self.changes or now - self.changes[-1][0] > STALE_S:
            text, color = "no new frames", "#d03b3b"
        else:
            (t0, s0, _), (t1, s1, _) = self.changes[0], self.changes[-1]
            fps = (s1 - s0) / (t1 - t0) if t1 > t0 else 0.0
            w, h = self.img_size or (0, 0)
            text, color = f"{w}x{h}  {fps:.1f} fps", "#8a8a85"
        if self.status.text() != text:
            self.status.setText(text)
            self.status.setStyleSheet(f"color: {color}")

    def _overlays(self, data):
        for pool in (self.scatters, self.curves, self.texts, self.marks):
            pool.start()
        if self.model is not None:
            enabled = {n: cb.isChecked() for n, cb in self.checks.items()}
            # overlays work in the camera model's pixels; scale if the image has another size (+0.5: pixel centres)
            sx, sy = ((self.img_size[0] / self.model.size[0], self.img_size[1] / self.model.size[1])
                      if self.img_size else (1.0, 1.0))
            to_view = lambda uv: (np.asarray(uv, np.float64).reshape(-1, 2) + 0.5) * (sx, sy)  # noqa: E731
            for name, prims in overlays.render(self.model, data, enabled).items():
                if isinstance(prims, Exception):
                    self._error(name, prims)
                    continue
                self.errors.pop(name, None)
                for p in prims:
                    self._draw(p, to_view)
        for pool in (self.scatters, self.curves, self.texts, self.marks):
            pool.finish()

    def _error(self, name, e):
        if str(e) != self.errors.get(name):
            self.errors[name] = str(e)
            self.ctx.events.add("warn", "station", f"{self.cam_name} overlay {name!r} failed: {e}")
            self.checks[name].setToolTip(f"failed: {e}")

    def _draw(self, p, to_view):
        if isinstance(p, overlays.Points):
            uv = to_view(p.uv)
            ok = np.isfinite(uv).all(1)
            colors = np.asarray(p.color)
            if colors.ndim == 1:
                groups = [(colors, ok)]
            else:   # one scatter per distinct colour (per-point brushes are slow)
                colors = colors.reshape(-1, colors.shape[-1])
                uniq, inv = np.unique(colors, axis=0, return_inverse=True)
                groups = [(u, ok & (inv.reshape(-1) == i)) for i, u in enumerate(uniq)]
            for color, m in groups:
                if m.any():
                    self.scatters.take().setData(pos=uv[m], size=p.size, symbol=p.symbol,
                                                 brush=pg.mkBrush(*_rgba(color)), pen=None)
        elif isinstance(p, overlays.Polyline):
            uv = to_view(p.uv)
            if np.isfinite(uv).all(1).sum() >= 2:
                self.curves.take().setData(uv[:, 0], uv[:, 1], pen=pg.mkPen(_rgba(p.color), width=p.width))
        elif isinstance(p, overlays.Marker):
            uv = to_view(p.uv)[0]
            if not np.isfinite(uv).all():
                return
            c = _rgba(p.color)
            self.marks.take().setData(pos=[uv], size=p.size, symbol=p.symbol, pen=pg.mkPen(c, width=2),
                                      brush=pg.mkBrush(*c[:3], 60))
            if p.text:
                t = self.texts.take()
                t.setText(p.text, color=c)
                t.setPos(uv[0] + p.size / 4, uv[1] - p.size / 4)


class CamerasDock(StationDock):
    TITLE, AREA = "Cameras", Qt.RightDockWidgetArea
    MIN_PERIOD_S = 1 / 30

    def __init__(self, ctx):
        super().__init__(ctx)
        w = QWidget()
        grid = QGridLayout(w)
        grid.setContentsMargins(2, 2, 2, 2)
        self.views = []
        cols = len(ctx.cameras) if len(ctx.cameras) <= 2 else 2
        for i, cam in enumerate(ctx.cameras):
            v = CameraView(ctx, cam, ctx.labels.get(cam, cam))
            grid.addWidget(v, i // max(cols, 1), i % max(cols, 1))
            self.views.append(v)
        if not self.views:
            grid.addWidget(QLabel("no cameras in use (cameras.use)"), 0, 0)
        self.setWidget(w)

    def overlay_data(self, now):
        ctx = self.ctx

        def fresh(key):
            t, v = ctx.store.last(key)
            return v if t is not None and now - t <= STALE_S else None
        objects = ctx.bridge.latest_objects()
        if objects is not None and now - objects[0] > OBJECTS_STALE_S:
            objects = None
        return {"objects": objects, "prompts": ctx.prompts,
                "arm_pos": fresh("arm.pos"), "arm_quat": fresh("arm.quat"), "hand_q": fresh("hand.q"),
                "policy_arm": fresh("policy.arm"), "policy_status": ctx.policy_status(),
                "robot_hand": ctx.robot_hand, "now": now}

    def refresh(self, now):
        if not self.views:
            return
        data = self.overlay_data(now) if self.ctx.cams else {}
        for v in self.views:
            v.refresh(now, data)
