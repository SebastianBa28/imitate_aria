"""Policy, tracker and hand controls (the "Policy" card), topic health and the event log, styled like the old web page."""
import time

from PySide6.QtCore import QPoint, QRect, QSize, Qt
from PySide6.QtGui import QColor, QFontMetrics, QPen
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QGridLayout, QHeaderView, QLabel, QLayout, QMessageBox,
                               QSizePolicy, QStyle, QStyledItemDelegate, QTableWidget, QTableWidgetItem, QVBoxLayout,
                               QWidget)

import json

import numpy as np

from deploy.station import theme
from deploy.station.episodes import demo_start_target, offsets
from deploy.station.views.base import StationCard

ZW = "​"   # zero-width space: a line-break opportunity for word-wrapped labels/cells

# status -> (marker, colour), like the old page's .status badges (shape + colour, never colour alone)
MARK_DOT, MARK_RING, MARK_DIAMOND = "●", "○", "◆"
HEALTH_MARK = {"ok": (MARK_DOT, theme.GOOD), "slow": (MARK_DOT, theme.WARNING), "stale": (MARK_DOT, theme.SERIOUS),
               "missing": (MARK_DIAMOND, theme.CRITICAL), "quiet": (MARK_RING, theme.MUTED),
               "idle": (MARK_RING, theme.MUTED)}
EVENT_MARK = {"info": ("·", theme.MUTED), "warn": ("!", theme.WARNING), "warning": ("!", theme.WARNING),
              "error": ("✕", theme.CRITICAL)}
MARK_ROLE = Qt.UserRole + 1     # item data: (marker, colour) drawn before the item's text


def status_mark(status):
    if status in ("fault", "lost"):
        return MARK_DIAMOND, theme.CRITICAL
    if status in (None, "idle") or status not in theme.STATUS_COLOR:
        return MARK_RING, theme.MUTED
    return MARK_DOT, theme.STATUS_COLOR[status]


def status_text(status, text=None):
    mark, color = status_mark(status)
    return f'<span style="color:{color}">{mark}</span>&nbsp;{text or status or "no node"}'


def breakable(text, after="/"):
    for ch in after:
        text = text.replace(ch, ch + ZW)
    return text


class FlowLayout(QLayout):
    """Left-to-right items that wrap to the next row (the old page's flex-wrap button rows)."""

    def __init__(self, parent=None, spacing=8):
        super().__init__(parent)
        self.items = []
        self.setContentsMargins(0, 0, 0, 0)
        self.setSpacing(spacing)

    def addItem(self, item):  # noqa: N802
        self.items.append(item)

    def count(self):
        return len(self.items)

    def itemAt(self, i):  # noqa: N802
        return self.items[i] if 0 <= i < len(self.items) else None

    def takeAt(self, i):  # noqa: N802
        return self.items.pop(i) if 0 <= i < len(self.items) else None

    def expandingDirections(self):  # noqa: N802
        return Qt.Orientation(0)

    def hasHeightForWidth(self):  # noqa: N802
        return True

    def heightForWidth(self, w):  # noqa: N802
        return self._do(QRect(0, 0, w, 0), True)

    def setGeometry(self, rect):  # noqa: N802
        super().setGeometry(rect)
        self._do(rect, False)

    def sizeHint(self):  # noqa: N802
        return self.minimumSize()

    def minimumSize(self):  # noqa: N802
        s = QSize()
        for it in self.items:
            s = s.expandedTo(it.minimumSize())
        return s

    def _do(self, rect, test):
        x, y, line_h, sp = rect.x(), rect.y(), 0, self.spacing()
        for it in self.items:
            hint = it.sizeHint()
            if x + hint.width() > rect.right() + 1 and line_h > 0:
                x, y, line_h = rect.x(), y + line_h + sp, 0
            if not test:
                it.setGeometry(QRect(QPoint(x, y), hint))
            x += hint.width() + sp
            line_h = max(line_h, hint.height())
        return y + line_h - rect.y()


def flow(buttons):
    w = QWidget()
    lay = FlowLayout(w)
    for b in buttons:
        lay.addWidget(b)
    return w


def muted(text):
    lab = QLabel(text)
    lab.setStyleSheet(f"color: {theme.MUTED};")
    return lab


class ControlDock(StationCard):
    TITLE = "Policy"
    MIN_PERIOD_S = 0.1

    def __init__(self, ctx):
        super().__init__(ctx)
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)

        # facts (old .facts: grey dt left, dd right)
        pc = ctx.conf["policy"]
        facts = QGridLayout()
        facts.setContentsMargins(0, 0, 0, 0)
        facts.setHorizontalSpacing(12)
        facts.setVerticalSpacing(3)
        self.p_status, self.p_steps = QLabel(), QLabel("–")
        plugin = QLabel(pc["plugin"].replace(":", ZW + ":"))   # wraps only before the class, like the old page
        checkpoint = QLabel(breakable(str(pc.get("checkpoint") or "none"), "/"))
        for lab in (plugin, checkpoint):
            lab.setFont(theme.mono_font(11))
            lab.setWordWrap(True)
            lab.setTextInteractionFlags(Qt.TextSelectableByMouse)
        plugin.setToolTip(pc["plugin"])
        rows = [("Status", self.p_status), ("Steps", self.p_steps), ("Plugin", plugin), ("Checkpoint", checkpoint),
                ("Arm home", QLabel("configured" if ctx.conf["arm"].get("home") else "not set (hand only)"))]
        for r, (name, value) in enumerate(rows):
            facts.addWidget(muted(name), r, 0, Qt.AlignTop | Qt.AlignLeft)
            facts.addWidget(value, r, 1, Qt.AlignTop)
            value.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        facts.setColumnStretch(1, 1)
        lay.addLayout(facts)

        # message (old .message: grey box; refused = amber bar + "! ", fault = red wash; hidden when empty)
        self.p_msg = QLabel()
        self.p_msg.setWordWrap(True)
        self.p_msg.hide()
        self._msg_state = None
        lay.addWidget(self.p_msg)

        self.p_buttons = {}
        for cmd, label in [("preview", "Preview"), ("start", "Start"), ("stop", "Stop"), ("home", "Home"),
                           ("reset", "Reset")]:
            b = theme.button(label, kind="danger" if cmd == "start" else "")
            b.clicked.connect(lambda _=False, c=cmd: self.policy(c))
            self.p_buttons[cmd] = b
        lay.addWidget(flow(self.p_buttons.values()))

        # objects (tracker)
        lay.addWidget(theme.card_title("Objects"))
        row = QGridLayout()
        row.setHorizontalSpacing(12)
        self.t_status, self.t_msg = QLabel(), theme.hint("")
        row.addWidget(muted("Tracker"), 0, 0)
        row.addWidget(self.t_status, 0, 1)
        row.setColumnStretch(1, 1)
        lay.addLayout(row)
        lay.addWidget(self.t_msg)
        self.t_msg.hide()
        tb = []
        for cmd, label in [("init", "Track objects"), ("stop", "Stop tracking")]:
            b = theme.button(label)
            b.clicked.connect(lambda _=False, c=cmd: ctx.run_command("tracker", c))
            tb.append(b)
        lay.addWidget(flow(tb))

        # training layout: pick a demo, show its start on the cameras / 3D view, readouts of what to move where
        lay.addWidget(theme.card_title("Training layout"))
        self.ep_combo = QComboBox()
        self.ep_combo.addItem("off", None)
        for ep in ctx.episodes:
            self.ep_combo.addItem(ep.label, ep.index)
        self.ep_combo.setEnabled(bool(ctx.episodes))
        self.ep_combo.setToolTip("Show a training episode's start (objects + demo hand) on the cameras (overlay "
                                 "\"Training layout\") and in the 3D view, then move the cube, the tray and the "
                                 "robot hand until they match.")
        self.ep_combo.currentIndexChanged.connect(self._pick_episode)
        lay.addWidget(self.ep_combo)
        self.ep_rows = {}
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(3)
        names = [(k, f"Move the {ctx.prompts[k] if k < len(ctx.prompts) else f'object {k}'} by") for k in range(2)]
        for r, (key, name) in enumerate(names + [("wrist", "Move the robot wrist by")]):
            val = QLabel("–")
            val.setFont(theme.mono_font(11))
            grid.addWidget(muted(name), 2 * r, 0)
            grid.addWidget(val, 2 * r + 1, 0)
            self.ep_rows[key] = val
        grid.setColumnStretch(0, 1)
        self.ep_grid = QWidget()
        self.ep_grid.setLayout(grid)
        self.ep_grid.hide()
        lay.addWidget(self.ep_grid)
        self.ep_hint = theme.hint("No layouts: run tools/export_episodes.py." if not ctx.episodes else
                                  "Robot base frame, mm (+x away from the robot base, +y left, +z up). Object "
                                  "centroids are seen from one side: a 1–2 cm offset can remain, check the camera "
                                  "overlay.")
        self.ep_goto = theme.button("Go to demo start", kind="danger")
        self.ep_goto.setToolTip("Move the arm and hand to the demo hand's start pose (the same retargeting as the "
                                "policy: palm from the wrist + knuckles, fixed ORCA wrist, fingertip IK), through "
                                "policy_node like Home.")
        self.ep_goto.clicked.connect(self._goto_demo)
        self.ep_goto.hide()
        lay.addWidget(flow([self.ep_goto]))
        lay.addWidget(self.ep_hint)

        # hand
        lay.addWidget(theme.card_title("Hand"))
        hb = []
        for cmd, label in [("torque_on", "Torque on"), ("torque_off", "Torque off"), ("estop", "Hand E-stop")]:
            b = theme.button(label, kind="danger" if cmd == "estop" else "")
            b.clicked.connect(lambda _=False, c=cmd: ctx.run_command("hand", c))
            hb.append(b)
        lay.addWidget(flow(hb[:2]))
        lay.addWidget(flow(hb[2:]))
        lay.addStretch(1)
        self.setWidget(w)

    def _pick_episode(self, _i):
        idx = self.ep_combo.currentData()
        self.ctx.episode = next((e for e in self.ctx.episodes if e.index == idx), None)
        self.ep_grid.setVisible(self.ctx.episode is not None)
        self.ep_goto.setVisible(self.ctx.episode is not None)

    def _goto_demo(self):
        ep = self.ctx.episode
        if ep is None:
            return
        try:
            pos, quat, q, info = demo_start_target(self.ctx.conf, ep)
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "Go to demo start", f"No target for demo {ep.index}: {e}")
            return
        p = ", ".join(f"{v:.3f}" for v in pos)
        if info["outside_mm"] > 0.5:
            text = (f"Demo {ep.index}'s start flange pose is outside arm.workspace by {info['outside_mm']:.0f} mm "
                    f"({info['outside']}).\n\nGo to the nearest pose inside it instead?\nFlange ({p}) m, hand as in "
                    f"the demo.\n\nThe robot moves.")
        else:
            text = (f"Move the robot to demo {ep.index}'s start?\n\nFlange ({p}) m, hand as in the demo "
                    f"(fingertip IK error up to {info['tip_err_mm']:.0f} mm).\n\nThe robot moves.")
        if QMessageBox.question(self, "Go to demo start", text) != QMessageBox.Yes:
            return
        msg = json.dumps({"pos": np.round(pos, 5).tolist(), "quat": np.round(quat, 6).tolist(),
                          "hand_q": np.round(q, 5).tolist()})
        self.ctx.run_command("policy", f"goto {msg}")

    def _episode_readouts(self, now):
        ep = self.ctx.episode
        if ep is None:
            return
        store = self.ctx.store
        kp = None
        (tp, pos), (tq, quat), (th, q) = store.last("arm.pos"), store.last("arm.quat"), store.last("hand.q")
        if None not in (tp, tq, th) and now - min(tp, tq, th) < 1.0:
            kp = self.ctx.robot_hand.keypoints(pos, quat, q, human=False)
        objs = self.ctx.bridge.latest_objects()
        if objs is not None and now - objs[0] > 2.0:
            objs = None
        for key, d in offsets(ep, objs, kp).items():
            lab = self.ep_rows.get(key)
            if lab is None:
                continue
            if d is None:
                lab.setText("–  (not tracked)" if key != "wrist" else "–  (no arm/hand data)")
                lab.setStyleSheet(f"color: {theme.MUTED};")
                continue
            mm = 1e3 * d
            n = float(np.linalg.norm(mm))
            color = theme.GOOD if n < 20 else theme.WARNING if n < 50 else theme.CRITICAL
            lab.setText(f"x{mm[0]:+5.0f} y{mm[1]:+5.0f} z{mm[2]:+5.0f} = {n:.0f} mm")
            lab.setStyleSheet(f"color: {color};")

    def policy(self, cmd):
        if cmd in ("start", "home"):
            text = ("Start the policy?\n\nIts actions are sent to the hand and arm: the robot moves."
                    if cmd == "start" else "Move the robot home?\n\nHand to neutral, arm to arm.home.")
            if QMessageBox.question(self, cmd.capitalize(), text) != QMessageBox.Yes:
                return
        self.ctx.run_command("policy", cmd)

    def set_message(self, msg, level):
        if (msg, level) == self._msg_state:
            return
        self._msg_state = (msg, level)
        if not msg:
            self.p_msg.hide()
            return
        base = "border-radius: 6px; padding: 6px 10px; font-size: 13px;"
        if level == "error":
            style = f"background: {theme.CRITICAL_WASH}; color: {theme.CRITICAL_INK}; {base}"
            html = msg
        elif level == "warn":
            style = (f"background: {theme.SURFACE_2}; color: {theme.INK}; border-left: 3px solid {theme.WARNING}; "
                     f"{base}")
            html = f'<b style="color:{theme.WARNING}">!</b> {msg}'
        else:
            style = f"background: {theme.SURFACE_2}; color: {theme.INK}; {base}"
            html = msg
        self.p_msg.setStyleSheet(f"QLabel {{ {style} }}")
        self.p_msg.setText(html)
        self.p_msg.show()

    def refresh(self, now):
        p = self.ctx.bridge.policy_state or {}
        status = p.get("status")
        self.p_status.setText(status_text(status))
        self.p_steps.setText(str(p.get("steps", "–")))
        msg = p.get("message") or ""
        refused = ": " in msg and not msg.endswith(": ok") and not msg.startswith(("home:", "goto:", "grasp:"))
        self.set_message(msg, "error" if status == "fault" else "warn" if refused else "")
        idle = status in ("idle", "fault")
        active = status in ("running", "homing", "preview")
        enable = {"preview": idle, "start": idle, "home": idle, "stop": active, "reset": status is not None}
        for cmd, b in self.p_buttons.items():
            b.setEnabled(enable[cmd])
        self.ep_goto.setEnabled(idle and self.ctx.episode is not None)

        self._episode_readouts(now)

        t = self.ctx.bridge.tracker_state or {}
        self.t_status.setText(status_text(t.get("status"), None if t else "no tracker_node"))
        tmsg = t.get("message") or ""
        self.t_msg.setText(tmsg)
        self.t_msg.setVisible(bool(tmsg))


class MarkDelegate(QStyledItemDelegate):
    """Draws an item's MARK_ROLE (marker, colour) in colour, then its text in the item's own colour."""

    def paint(self, painter, option, index):
        mark = index.data(MARK_ROLE)
        if not mark:
            return super().paint(painter, option, index)
        self.initStyleOption(option, index)
        text = option.text
        option.text = ""
        style = option.widget.style() if option.widget else None
        style.drawControl(QStyle.CE_ItemViewItem, option, painter, option.widget)
        painter.save()
        r = option.rect.adjusted(6, 0, -4, 0)
        fm = option.fontMetrics
        painter.setFont(option.font)
        painter.setPen(QPen(QColor(mark[1])))
        painter.drawText(r, Qt.AlignVCenter | Qt.AlignLeft, mark[0])
        fg = index.data(Qt.ForegroundRole)
        painter.setPen(QPen(fg.color() if fg is not None else QColor(theme.INK)))
        painter.drawText(r.adjusted(fm.horizontalAdvance(mark[0] + " ") + 1, 0, 0, 0),
                         Qt.AlignVCenter | Qt.AlignLeft, text)
        painter.restore()

    def sizeHint(self, option, index):
        s = super().sizeHint(option, index)
        mark = index.data(MARK_ROLE)
        if mark:
            s.setWidth(s.width() + option.fontMetrics.horizontalAdvance(mark[0] + " ") + 4)
        return s


def plain_table(cols):
    t = QTableWidget(0, cols)
    t.verticalHeader().setVisible(False)
    t.setEditTriggers(QAbstractItemView.NoEditTriggers)
    t.setSelectionMode(QAbstractItemView.NoSelection)
    t.setFocusPolicy(Qt.NoFocus)
    t.setShowGrid(False)
    t.setWordWrap(True)
    t.setTextElideMode(Qt.ElideNone)
    t.setFrameShape(QTableWidget.NoFrame)
    t.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    t.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
    t.setItemDelegate(MarkDelegate(t))
    t.setStyleSheet(f"QTableWidget {{ background: {theme.SURFACE}; border: none; }}"
                    f"QTableWidget::item {{ border-bottom: 1px solid {theme.GRID}; padding: 0px 4px; color: {theme.INK}; }}"
                    f"QHeaderView::section {{ background: {theme.SURFACE}; color: {theme.MUTED}; border: none; "
                    f"border-bottom: 1px solid {theme.GRID}; padding: 3px 4px; font-size: 12px; font-weight: 400; }}")
    return t


def set_cell(table, r, c, text, align=None, font=None, color=None, mark=None):
    item = table.item(r, c)
    if item is None:
        item = QTableWidgetItem()
        if align is not None:
            item.setTextAlignment(align)
        if font is not None:
            item.setFont(font)
        table.setItem(r, c, item)
    if item.text() != text:
        item.setText(text)
    if color is not None:
        item.setForeground(QColor(color))
    if mark is not None and item.data(MARK_ROLE) != mark:
        item.setData(MARK_ROLE, mark)
    return item


class HealthDock(StationCard):
    TITLE = "Topic health"
    MIN_PERIOD_S = 0.5
    RIGHT = Qt.AlignRight | Qt.AlignVCenter
    LEFT = Qt.AlignLeft | Qt.AlignVCenter

    def __init__(self, ctx):
        super().__init__(ctx)
        self.table = t = plain_table(4)
        t.setStyleSheet(t.styleSheet() + "QTableWidget { font-size: 12px; }")
        t.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        for c, (name, align) in enumerate([("Topic", self.LEFT), ("Status", self.LEFT), ("Rate", self.RIGHT),
                                           ("Age", self.RIGHT)]):
            item = QTableWidgetItem(name)
            item.setTextAlignment(align)
            t.setHorizontalHeaderItem(c, item)
        h = t.horizontalHeader()
        h.setHighlightSections(False)
        h.setSectionResizeMode(0, QHeaderView.Stretch)
        for i in (1, 2, 3):
            h.setSectionResizeMode(i, QHeaderView.ResizeToContents)
        self.mono = theme.mono_font(11)
        self._layout_key = None
        self.setWidget(t)

    def fit(self):
        """Row heights to the wrapped topic text, the table (and the card) to all rows: the page scrolls, not the table."""
        t = self.table
        key = (t.rowCount(), t.columnWidth(0), tuple(t.item(r, 0).text() for r in range(t.rowCount()) if t.item(r, 0)))
        if key == self._layout_key:
            return
        self._layout_key = key
        fm = QFontMetrics(self.mono)
        w = max(20, t.columnWidth(0) - 22)              # minus the item padding and the style's text margins
        for r in range(t.rowCount()):
            item = t.item(r, 0)
            text_h = fm.boundingRect(QRect(0, 0, w, 10000), Qt.TextWordWrap, item.text() if item else "").height()
            t.setRowHeight(r, max(26, text_h + 8))
        h = t.horizontalHeader().height() + sum(t.rowHeight(r) for r in range(t.rowCount())) + 2
        t.setFixedHeight(h)

    def resizeEvent(self, e):  # noqa: N802
        super().resizeEvent(e)
        self._layout_key = None

    def refresh(self, now):
        snap = self.ctx.health.snapshot(now)
        expected = [t for t, h in snap.items() if h.get("expected_hz")]          # station.expected_hz order
        topics = expected + sorted(t for t in snap if t not in expected)
        t = self.table
        if t.rowCount() != len(topics):
            t.setRowCount(len(topics))
        for r, topic in enumerate(topics):
            h = snap[topic]
            status = "quiet" if not h.get("expected_hz") and h["status"] == "missing" else h["status"]
            hz, exp, age = h.get("hz"), h.get("expected_hz"), h.get("age_s")
            set_cell(t, r, 0, breakable(topic).replace("_", ZW + "_"), self.LEFT, self.mono)
            set_cell(t, r, 1, status, self.LEFT, mark=HEALTH_MARK.get(status, (MARK_RING, theme.MUTED)))
            set_cell(t, r, 2, "–" if hz is None else (f"{hz:.1f} / {exp:g} Hz" if exp else f"{hz:.1f} Hz"), self.RIGHT)
            set_cell(t, r, 3, "–" if age is None else f"{max(age, 0.0):.2f} s", self.RIGHT)
        self.fit()


class EventsDock(StationCard):
    TITLE = "Events"
    MIN_PERIOD_S = 0.2
    KEEP = 300
    ROWS_MIN, ROWS_MAX = 6, 12

    def __init__(self, ctx):
        super().__init__(ctx)
        self.table = t = plain_table(4)
        t.horizontalHeader().setVisible(False)
        t.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        t.setWordWrap(False)
        t.setStyleSheet(t.styleSheet() + "QTableWidget { font-size: 13px; }")
        h = t.horizontalHeader()
        for c, w in enumerate((76, 64, 90)):
            h.setSectionResizeMode(c, QHeaderView.Fixed)
            t.setColumnWidth(c, w + 8)
        h.setSectionResizeMode(3, QHeaderView.Stretch)
        t.verticalHeader().setDefaultSectionSize(26)
        t.verticalHeader().setSectionResizeMode(QHeaderView.Fixed)
        self.mono = theme.mono_font(12)
        self.last_id = -1
        clear = theme.button("Clear")
        clear.clicked.connect(self.clear)
        self.add_header_widget(clear)
        self.setWidget(t)
        self.fit()

    def clear(self):
        self.table.setRowCount(0)
        self.fit()

    def fit(self):
        n = min(max(self.table.rowCount(), self.ROWS_MIN), self.ROWS_MAX)
        self.table.setFixedHeight(n * self.table.verticalHeader().defaultSectionSize() + 2)

    def refresh(self, now):
        new = self.ctx.events.since(self.last_id)
        if not new:
            return
        t = self.table
        for e in new:
            self.last_id = e["id"]
            level = e["level"]
            t.insertRow(0)
            set_cell(t, 0, 0, time.strftime("%H:%M:%S", time.localtime(e["t"])), color=theme.MUTED)
            set_cell(t, 0, 1, level, color=theme.INK_2, mark=EVENT_MARK.get(level, ("·", theme.MUTED)))
            set_cell(t, 0, 2, e["source"], font=self.mono, color=theme.INK_2)
            set_cell(t, 0, 3, e["text"], color=theme.CRITICAL_INK if level == "error" else theme.INK)
            t.item(0, 3).setToolTip(e["text"])
        if t.rowCount() > self.KEEP:
            t.setRowCount(self.KEEP)
        self.fit()
