"""Policy, tracker and hand controls (one dock), plus topic health and the event log."""
import time

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QFormLayout, QGridLayout, QGroupBox, QHeaderView, QLabel, QListWidget,
                               QListWidgetItem, QMessageBox, QPushButton, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from deploy.station.views.base import StationDock

STATUS_COLOR = {"idle": "#8a8a85", "preview": "#2a9d5c", "running": "#d98a1c", "homing": "#d98a1c",
                "fault": "#d03b3b", "tracking": "#2a9d5c", "initializing": "#d98a1c", "lost": "#d03b3b"}
HEALTH_COLOR = {"ok": "#2a9d5c", "slow": "#d98a1c", "stale": "#d03b3b", "missing": "#d03b3b", "quiet": "#8a8a85",
                "idle": "#8a8a85"}
EVENT_COLOR = {"info": None, "warn": "#d98a1c", "error": "#d03b3b"}


def status_text(status):
    c = STATUS_COLOR.get(status or "", "#8a8a85")
    return f'<span style="color:{c}">●</span> {status or "no node"}'


class ControlDock(StationDock):
    TITLE, AREA = "Control", Qt.LeftDockWidgetArea
    MIN_PERIOD_S = 0.1

    def __init__(self, ctx):
        super().__init__(ctx)
        w = QWidget()
        lay = QVBoxLayout(w)

        # policy
        g = QGroupBox("Policy")
        f = QFormLayout(g)
        self.p_status, self.p_steps, self.p_msg = QLabel(), QLabel(), QLabel()
        self.p_msg.setWordWrap(True)
        pc = ctx.conf["policy"]
        f.addRow("Status", self.p_status)
        f.addRow("Steps", self.p_steps)
        plugin = QLabel(pc["plugin"].split(":")[-1])
        plugin.setToolTip(pc["plugin"])
        f.addRow("Plugin", plugin)
        f.addRow("Checkpoint", QLabel(str(pc.get("checkpoint") or "none")))
        f.addRow("Arm home", QLabel("configured" if ctx.conf["arm"].get("home") else "not set (hand only)"))
        f.addRow(self.p_msg)
        grid = QGridLayout()
        self.p_buttons = {}
        for i, (cmd, label) in enumerate([("preview", "Preview"), ("start", "Start"), ("stop", "Stop"),
                                          ("home", "Home"), ("reset", "Reset")]):
            b = QPushButton(label)
            b.clicked.connect(lambda _=False, c=cmd: self.policy(c))
            if cmd == "start":
                b.setStyleSheet("QPushButton:enabled { color: #d03b3b; font-weight: bold; }")
            grid.addWidget(b, i // 3, i % 3)
            self.p_buttons[cmd] = b
        f.addRow(grid)
        hint = QLabel("Preview runs the policy without moving the robot. Start moves it: targets clamped to the hand "
                      "ROMs and clipped to the arm workspace, no speed limit. Stop a preview before starting. Esc = E-stop.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #8a8a85")
        f.addRow(hint)
        lay.addWidget(g)

        # tracker
        g = QGroupBox("Objects")
        f = QFormLayout(g)
        self.t_status, self.t_msg = QLabel(), QLabel()
        self.t_msg.setWordWrap(True)
        f.addRow("Tracker", self.t_status)
        f.addRow(self.t_msg)
        row = QGridLayout()
        for i, (cmd, label) in enumerate([("init", "Track objects"), ("stop", "Stop tracking")]):
            b = QPushButton(label)
            b.clicked.connect(lambda _=False, c=cmd: ctx.run_command("tracker", c))
            row.addWidget(b, 0, i)
        f.addRow(row)
        lay.addWidget(g)

        # hand
        g = QGroupBox("Hand")
        row = QGridLayout(g)
        for i, (cmd, label) in enumerate([("torque_on", "Torque on"), ("torque_off", "Torque off"), ("estop", "Hand E-stop")]):
            b = QPushButton(label)
            b.clicked.connect(lambda _=False, c=cmd: ctx.run_command("hand", c))
            if cmd == "estop":
                b.setStyleSheet("color: #d03b3b")
            row.addWidget(b, 0, i)
        lay.addWidget(g)
        lay.addStretch(1)
        self.setWidget(w)

    def policy(self, cmd):
        if cmd in ("start", "home"):
            text = ("Start the policy?\n\nIts actions are sent to the hand and arm: the robot moves."
                    if cmd == "start" else "Move the robot home?\n\nHand to neutral, arm to arm.home.")
            if QMessageBox.question(self, cmd.capitalize(), text) != QMessageBox.Yes:
                return
        self.ctx.run_command("policy", cmd)

    def refresh(self, now):
        p = self.ctx.bridge.policy_state or {}
        status = p.get("status")
        self.p_status.setText(status_text(status))
        self.p_steps.setText(str(p.get("steps", "–")))
        msg = p.get("message") or ""
        self.p_msg.setText(msg)
        refused = ": " in msg and not msg.endswith(": ok") and not msg.startswith("home:")
        self.p_msg.setStyleSheet(f"color: {'#d03b3b' if status == 'fault' else '#d98a1c' if refused else '#8a8a85'}")
        idle = status in ("idle", "fault")
        active = status in ("running", "homing", "preview")
        enable = {"preview": idle, "start": idle, "home": idle, "stop": active, "reset": status is not None}
        for cmd, b in self.p_buttons.items():
            b.setEnabled(enable[cmd])

        t = self.ctx.bridge.tracker_state or {}
        self.t_status.setText(status_text(t.get("status") or ("no tracker_node" if not t else None)))
        self.t_msg.setText(t.get("message") or "")


class HealthDock(StationDock):
    TITLE, AREA = "Topic health", Qt.LeftDockWidgetArea
    MIN_PERIOD_S = 0.5

    def __init__(self, ctx):
        super().__init__(ctx)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Topic", "Status", "Rate", "Age"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionMode(QTableWidget.NoSelection)
        h = self.table.horizontalHeader()
        h.setSectionResizeMode(0, QHeaderView.Stretch)
        for i in (1, 2, 3):
            h.setSectionResizeMode(i, QHeaderView.ResizeToContents)
        self.setWidget(self.table)

    def refresh(self, now):
        snap = self.ctx.health.snapshot(now)
        expected = [t for t, h in snap.items() if h.get("expected_hz")]          # station.expected_hz order
        topics = expected + sorted(t for t in snap if t not in expected)
        self.table.setRowCount(len(topics))
        for r, topic in enumerate(topics):
            h = snap[topic]
            status = "quiet" if not h.get("expected_hz") and h["status"] == "missing" else h["status"]
            hz, exp, age = h.get("hz"), h.get("expected_hz"), h.get("age_s")
            cells = [topic, status,
                     "–" if hz is None else (f"{hz:.1f} / {exp:g} Hz" if exp else f"{hz:.1f} Hz"),
                     "–" if age is None else f"{age:.2f} s"]
            for c, text in enumerate(cells):
                item = self.table.item(r, c)
                if item is None:
                    item = QTableWidgetItem()
                    self.table.setItem(r, c, item)
                item.setText(text)
            self.table.item(r, 1).setForeground(QColor(HEALTH_COLOR.get(status, "#8a8a85")))


class EventsDock(StationDock):
    TITLE, AREA = "Events", Qt.BottomDockWidgetArea
    MIN_PERIOD_S = 0.2
    KEEP = 300

    def __init__(self, ctx):
        super().__init__(ctx)
        self.list = QListWidget()
        self.last_id = -1
        self.setWidget(self.list)

    def refresh(self, now):
        for e in self.ctx.events.since(self.last_id):
            self.last_id = e["id"]
            ts = time.strftime("%H:%M:%S", time.localtime(e["t"]))
            item = QListWidgetItem(f"{ts}  {e['level']:<5}  {e['source']:<8}  {e['text']}")
            if EVENT_COLOR.get(e["level"]):
                item.setForeground(QColor(EVENT_COLOR[e["level"]]))
            self.list.insertItem(0, item)
        while self.list.count() > self.KEEP:
            self.list.takeItem(self.list.count() - 1)
