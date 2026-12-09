"""The robot station's native GUI (PySide6 + pyqtgraph): one window, docked panels, ROS on a background thread.

    python -m deploy.station.app          # robot.launch.py starts it (station:=false skips it)
    python -m deploy.station.app --screenshot /tmp/x.png --after 8     # tests: save the window after 8 s, quit

ROS: one StationBridge node ("station": policy_node excludes it from its arm-controller check) on a
SingleThreadedExecutor in a background thread (rclpy's MultiThreadedExecutor dropped camera frames to 1-8 Hz).
It fills thread-safe buffers; a QTimer at station.gui_hz refreshes the visible panels from them on the GUI thread.
Commands go through StationContext.run_command (worker threads). Esc anywhere = E-stop (policy stop + hand estop).
Panels: deploy/station/views/*, each a StationCard (views/base.py) on the page grid, listed in CARDS; look: theme.py.
Closing the window stops only this process, never the robot nodes.
"""
import argparse
import importlib
import signal
import sys
import threading
import traceback

import rclpy
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.signals import SignalHandlerOptions

import pyqtgraph as pg
from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QApplication, QGridLayout, QHBoxLayout, QLabel, QMainWindow, QPushButton, QScrollArea,
                               QSizePolicy, QVBoxLayout, QWidget)

from deploy import config as cfg
from deploy.components import camera_names
from deploy.station import derived
from deploy.station.bridge import EventLog, StationBridge
from deploy.station.buffers import SeriesStore
from deploy.station.context import StationContext
from deploy.station.monitor import HealthBoard
from deploy.station import theme
from deploy.station.views.base import StationCard
from kinematics import contract

# panels: "module:Class" -> (row, col, rowspan, colspan) on the page grid, the old web dashboard's areas:
#   "policy camera arm" / "health camera hand" / "plots plots plots" / "events events events".
# A module that doesn't exist yet or fails to import shows a placeholder card.
CARDS = {
    "deploy.station.views.controls:ControlDock": (0, 0, 1, 1),
    "deploy.station.views.cameras:CamerasDock": (0, 1, 2, 1),
    "deploy.station.views.robot3d:Robot3DDock": (0, 2, 1, 1),
    "deploy.station.views.controls:HealthDock": (1, 0, 1, 1),
    "deploy.station.views.hand:HandDock": (1, 2, 1, 1),
    "deploy.station.views.metrics:MetricsDock": (2, 0, 1, 3),
    "deploy.station.views.controls:EventsDock": (3, 0, 1, 3),
}


def expected_hz(conf):
    """station.expected_hz without the topics of cameras that are not in use."""
    unused = [c for c in contract.CAMERAS if c not in camera_names(conf)]
    return {t: hz for t, hz in conf["station"]["expected_hz"].items() if not any(t.startswith(f"/{c}/") for c in unused)}


class Placeholder(StationCard):
    def __init__(self, ctx, title, why):
        self.TITLE = title
        super().__init__(ctx)
        label = QLabel(why)
        label.setAlignment(Qt.AlignCenter)
        label.setStyleSheet("color: #8a8a85")
        self.setWidget(label)


def make_dock(spec, ctx):
    module, cls = spec.split(":")
    title = cls.removesuffix("Dock")
    try:
        return getattr(importlib.import_module(module), cls)(ctx)
    except ModuleNotFoundError as e:
        if e.name != module:
            traceback.print_exc()
        return Placeholder(ctx, title, f"{title}: not built yet ({module})" if e.name == module else f"{title}: {e}")
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        ctx.events.add("error", "station", f"{title} panel failed: {e}")
        return Placeholder(ctx, title, f"{title} failed: {e}")


class MainWindow(QMainWindow):
    def __init__(self, ctx, hidden=False, size=None):
        """hidden: render without showing the window (tests: --screenshot); also ignores the saved layout."""
        super().__init__()
        self.ctx, self.hidden = ctx, hidden
        if hidden:
            self.setAttribute(Qt.WA_DontShowOnScreen, True)
        self.setWindowTitle(f"imitate_aria station · ROS domain {ctx.domain}"
                            + ("  ·  ROBOT LIVE (domain 7)" if ctx.domain == "7" else ""))

        # header (fixed, always visible): title, banner, E-STOP. The "shell" agent styles it like the old page.
        top = QWidget()
        tl = QVBoxLayout(top)
        tl.setContentsMargins(0, 0, 0, 0)
        tl.setSpacing(0)
        head = QWidget()
        hl = QHBoxLayout(head)
        hl.setContentsMargins(24, 10, 24, 10)
        title = QLabel(f"<b>imitate_aria station</b><br><span style='color:{theme.MUTED}; font-family:monospace; "
                       f"font-size:12px'>{ctx.conf['policy']['plugin']} @ {ctx.conf['policy']['hz']} Hz</span>")
        hl.addWidget(title)
        self.pill_conn, self.pill_policy = theme.pill("Connected"), theme.pill("Policy: –")
        hl.addWidget(self.pill_conn)
        hl.addWidget(self.pill_policy)
        hl.addStretch(1)
        stop = QPushButton("E-STOP  (Esc)")
        stop.setStyleSheet(f"background: {theme.CRITICAL}; color: white; font-weight: bold; font-size: 16px;"
                           "padding: 8px 22px; border-radius: 8px;")
        stop.clicked.connect(self.estop)
        hl.addWidget(stop)
        tl.addWidget(head)
        self.banner = QLabel("")
        self.banner.setAlignment(Qt.AlignCenter)
        self.banner.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.banner.hide()
        tl.addWidget(self.banner)

        # page: the cards on a grid in a scroll area
        page = QWidget()
        page.setObjectName("page")
        grid = QGridLayout(page)
        grid.setContentsMargins(24, 16, 24, 24)
        grid.setSpacing(16)
        grid.setColumnStretch(0, 0)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(2, 0)
        grid.setColumnMinimumWidth(0, 260)
        grid.setColumnMinimumWidth(2, 320)
        self.docks = []
        for spec, pos in CARDS.items():
            d = make_dock(spec, ctx)
            if pos[1] == 0 and pos[3] == 1:
                d.setMaximumWidth(320)
            if pos[1] == 2:
                d.setMaximumWidth(420)
            grid.addWidget(d, *pos)
            self.docks.append(d)
        self.page_grid = grid
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setWidget(page)
        tl.addWidget(scroll, 1)
        self.setCentralWidget(top)

        QShortcut(QKeySequence(Qt.Key_Escape), self, self.estop, context=Qt.ApplicationShortcut)
        self.settings = QSettings("imitate_aria", "station")
        if size:
            self.resize(*size)
        elif self.settings.value("geometry") and not hidden:
            self.restoreGeometry(self.settings.value("geometry"))
        else:
            self.resize(1600, 1000)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(int(1000 / float(ctx.conf["station"].get("gui_hz", 30))))

    def estop(self):
        self.ctx.run_command("all", "estop")

    def tick(self):
        now = self.ctx.now()
        status = self.ctx.policy_status()
        self.pill_policy.set(f"Policy: {status or 'no node'}", theme.STATUS_COLOR.get(status or "", theme.MUTED))
        t_last = max((m._times[-1] for m in self.ctx.health.monitors.values() if m._times), default=None)
        live = t_last is not None and now - t_last < 2.0
        self.pill_conn.set("Connected" if live else "No data", theme.GOOD if live else theme.MUTED)
        text, style = {
            "running": ("RUNNING: the policy is moving the robot", "background: #d03b3b; color: white;"),
            "homing": ("HOMING: the robot is moving", "background: #d98a1c; color: white;"),
            "preview": ("PREVIEW: the policy runs, the robot does not move", f"background: {theme.S3}; color: white;"),
            "fault": (f"FAULT: {(self.ctx.bridge.policy_state or {}).get('message', '')}", "background: #fbe3e3; color: #a02020;"),
        }.get(status, ("", ""))
        self.banner.setVisible(bool(text))
        if self.banner.text() != text:
            self.banner.setText(text)
            self.banner.setStyleSheet(style + " font-weight: bold; padding: 6px")
        try:
            derived.update(self.ctx, now)   # tracking-error series for the metrics, even with the 3D panels hidden
        except Exception:  # noqa: BLE001
            traceback.print_exc()
        for d in self.docks:
            try:
                d.maybe_refresh(now)
            except Exception:  # noqa: BLE001  one broken panel must not stop the others (or the E-stop)
                traceback.print_exc()

    def screenshot(self, path):
        """Saves the window. GL panels (QOpenGLWidget) are included by grab() on most drivers; panels with a
        grab_gl(path_stem) method also save their GL view separately (<path>.<dock>.png)."""
        self.grab().save(path)
        stem = path.rsplit(".", 1)[0]
        for d in self.docks:
            if hasattr(d, "grab_gl"):
                d.grab_gl(f"{stem}.{type(d).__name__}.png")

    def closeEvent(self, e):
        if self.hidden:
            return super().closeEvent(e)
        self.settings.setValue("geometry", self.saveGeometry())
        super().closeEvent(e)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--screenshot", help="render hidden, save the window to this PNG after --after seconds, quit (tests)")
    ap.add_argument("--after", type=float, default=8.0)
    ap.add_argument("--size", help="window size WxH, e.g. 1585x1850 (tests: compare with the old dashboard)")
    args, qt_args = ap.parse_known_args()
    conf = cfg.load()
    sc = conf["station"]
    store, health, events = SeriesStore(sc["history_s"]), HealthBoard(expected_hz(conf)), EventLog()

    # Ctrl-C / SIGTERM (the launch file) close the window; ROS is shut down after the event loop ends
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    bridge = StationBridge(store, health, events, camera_names(conf))
    executor = SingleThreadedExecutor()
    executor.add_node(bridge)

    def spin():
        try:
            executor.spin()
        except ExternalShutdownException:
            pass
    threading.Thread(target=spin, daemon=True).start()

    pg.setConfigOptions(antialias=True, imageAxisOrder="row-major")
    app = QApplication(sys.argv[:1] + qt_args)
    app.setApplicationName("imitate_aria station")
    theme.apply(app)
    ctx = StationContext(conf, bridge, store, health, events)
    events.add("info", "station", "station started")
    size = tuple(int(v) for v in args.size.lower().split("x")) if args.size else None
    win = MainWindow(ctx, hidden=bool(args.screenshot), size=size)
    win.show()
    if args.screenshot:
        QTimer.singleShot(int(args.after * 1000), lambda: (win.screenshot(args.screenshot), app.quit()))
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: app.quit())
    try:
        app.exec()
    finally:
        executor.shutdown(timeout_sec=2.0)
        bridge.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
