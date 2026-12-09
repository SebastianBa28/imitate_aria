"""Hand: the ORCA's finger skeletons in the palm frame (+z along the fingers, +x index -> pinky, +y out of the palm):
achieved (hand.q, blue), commanded (hand.cmd, orange) and the policy's target (policy.hand, green, only in
Preview/Running and < 1 s old). Port of the web dashboard's Hand card (app.js drawHand).
"""
import math

import numpy as np
import pyqtgraph.opengl as gl
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QVector3D
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

from deploy.station import derived, robot_model
from deploy.station.views.base import StationDock
from deploy.station.views.robot3d import (COMMANDED, GRID, MEASURED, POLICY, age_text, dots, fresh_policy, line,
                                          make_view, text)
from kinematics import hand
from kinematics.orca_kinematics import FINGERS


class HandDock(StationDock):
    TITLE, AREA = "Hand", Qt.RightDockWidgetArea

    def __init__(self, ctx):
        super().__init__(ctx)
        self.model = robot_model.for_context(ctx)
        # looking at the palm (from +y), fingers up
        self.view = make_view(QVector3D(0.0, 0.0, 0.1), 0.5, 12, 75)
        v = self.view
        grid = gl.GLGridItem(color=GRID, glOptions="translucent")
        grid.setSize(0.2, 0.2)
        grid.setSpacing(0.02, 0.02)
        v.addItem(grid)
        for axis, c in zip(np.eye(3), [(0.85, 0.2, 0.2, 1), (0.2, 0.65, 0.2, 1), (0.2, 0.35, 0.85, 1)]):
            v.addItem(line(pos=np.array([np.zeros(3), 0.03 * axis]), color=c, width=2, mode="lines"))
        # drawn back to front: policy, commanded, achieved on top
        self.layers = {}
        for key, col, width in (("policy", POLICY, 2.0), ("cmd", COMMANDED, 2.0), ("q", MEASURED, 3.5)):
            lines = line(color=col, width=width, mode="lines")
            tips = dots(color=col, size=9 if width > 2.5 else 7)
            v.addItem(lines)
            v.addItem(tips)
            self.layers[key] = (lines, tips)
        self.thumb_label = text(color=QColor(120, 120, 115), text="thumb")
        v.addItem(self.thumb_label)

        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(v, 1)
        row = QHBoxLayout()
        row.setContentsMargins(6, 2, 6, 4)
        self.r_err, self.r_jerr, self.r_age = QLabel("–"), QLabel("–"), QLabel("–")
        for title, lab in (("fingertip error", self.r_err), ("worst joint", self.r_jerr), ("last command", self.r_age)):
            t = QLabel(title)
            t.setStyleSheet("color: #8a8a85")
            row.addWidget(t)
            row.addWidget(lab)
            row.addSpacing(14)
        row.addStretch(1)
        lay.addLayout(row)
        self.setWidget(w)
        self._key = None

    def _show(self, key, pose):
        lines, tips = self.layers[key]
        lines.setVisible(pose is not None)
        tips.setVisible(pose is not None)
        if pose is None:
            return
        fingers, tip_pts = pose
        segs = []
        for poly in [self.model.palm_outline(fingers)] + [fingers[f] for f in FINGERS]:
            segs += [p for a, b in zip(poly[:-1], poly[1:]) for p in (a, b)]
        lines.setData(pos=np.array(segs))
        tips.setData(pos=tip_pts)

    def refresh(self, now):
        ctx, store = self.ctx, self.ctx.store
        derived.update(ctx, now)
        a_t, a = store.last("hand.q")
        c_t, c = store.last("hand.cmd")
        pol = fresh_policy(ctx, "policy.hand", now)
        key = (a_t, c_t, pol and pol[0], math.floor(now * 4))
        if key == self._key:
            return
        self._key = key

        achieved = self.model.hand_pose(a)
        commanded = self.model.hand_pose(c)
        self._show("policy", self.model.hand_pose(pol[1]) if pol else None)
        self._show("cmd", commanded)
        self._show("q", achieved)
        shown = achieved or commanded
        self.thumb_label.setVisible(shown is not None)
        if shown is not None:
            self.thumb_label.setData(pos=shown[1][0] + [0, 0, 0.01])

        if achieved and commanded:
            d = np.linalg.norm(achieved[1] - commanded[1], axis=1)
            self.r_err.setText(f"{d.mean() * 1000:.1f} mm (max {d.max() * 1000:.1f})")
        else:
            self.r_err.setText("–")
        if a is not None and c is not None:
            e = np.abs(np.asarray(a) - np.asarray(c))
            e = np.where(np.isfinite(e), e, -1)
            i = int(np.argmax(e))
            self.r_jerr.setText("–" if e[i] <= 0 else f"{np.degrees(e[i]):.1f}° {hand.JOINT_NAMES[i]}")
        else:
            self.r_jerr.setText("–")
        self.r_age.setText(age_text(c_t, now))

    def grab_gl(self, path):
        self.view.grabFramebuffer().save(path)
