"""The robot station's native GUI (PySide6 + pyqtgraph): one window, docked panels, ROS on a background thread.

    python -m deploy.station.app          # robot.launch.py starts it (station:=false skips it)
    python -m deploy.station.app --screenshot /tmp/x.png --after 8     # tests: save the window after 8 s, quit

ROS: one StationBridge node ("station": policy_node excludes it from its arm-controller check) on a
SingleThreadedExecutor in a background thread (rclpy's MultiThreadedExecutor dropped camera frames to 1-8 Hz).
It fills thread-safe buffers; a QTimer at station.gui_hz refreshes the visible panels from them on the GUI thread.
Commands go through StationContext.run_command (worker threads). Esc anywhere = E-stop (policy stop + hand estop).
Panels: deploy/station/views/*, each a StationDock (views/base.py), listed in DOCKS.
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
from PySide6.QtWidgets import QApplication, QLabel, QMainWindow, QPushButton, QSizePolicy, QToolBar, QWidget

from deploy import config as cfg
from deploy.components import camera_names
from deploy.station import derived
from deploy.station.bridge import EventLog, StationBridge
from deploy.station.buffers import SeriesStore
from deploy.station.context import StationContext
from deploy.station.monitor import HealthBoard
from deploy.station.views.base import StationDock
from kinematics import contract

# panels in creation order: "module:Class". A module that doesn't exist yet or fails to import shows a placeholder.
DOCKS = [
    "deploy.station.views.controls:ControlDock",
    "deploy.station.views.cameras:CamerasDock",
    "deploy.station.views.robot3d:Robot3DDock",
    "deploy.station.views.hand:HandDock",
    "deploy.station.views.metrics:MetricsDock",
    "deploy.station.views.controls:HealthDock",
    "deploy.station.views.controls:EventsDock",
]


def expected_hz(conf):
    """station.expected_hz without the topics of cameras that are not in use."""
    unused = [c for c in contract.CAMERAS if c not in camera_names(conf)]
    return {t: hz for t, hz in conf["station"]["expected_hz"].items() if not any(t.startswith(f"/{c}/") for c in unused)}


class Placeholder(StationDock):
    def __init__(self, ctx, title, why):
        self.TITLE = title
        super().__init__(ctx)
        self.setObjectName(title.replace(" ", ""))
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
    def __init__(self, ctx, hidden=False):
        """hidden: render without showing the window (tests: --screenshot); also ignores the saved layout."""
        super().__init__()
        self.ctx, self.hidden = ctx, hidden
        if hidden:
            self.setAttribute(Qt.WA_DontShowOnScreen, True)
        self.setWindowTitle(f"imitate_aria station · ROS domain {ctx.domain}"
                            + ("  ·  ROBOT LIVE (domain 7)" if ctx.domain == "7" else ""))
        self.setDockNestingEnabled(True)

        # top bar: status banner + E-STOP, always visible
        bar = QToolBar("Status")
        bar.setObjectName("StatusBar")
        bar.setMovable(False)
        self.banner = QLabel("")
        self.banner.setAlignment(Qt.AlignCenter)
        self.banner.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        bar.addWidget(self.banner)
        stop = QPushButton("E-STOP  (Esc)")
        stop.setStyleSheet("background: #d03b3b; color: white; font-weight: bold; padding: 6px 18px")
        stop.clicked.connect(self.estop)
        bar.addWidget(stop)
        self.addToolBar(Qt.TopToolBarArea, bar)
        self.setCentralWidget(None)

        self.docks = []
        for spec in DOCKS:
            d = make_dock(spec, ctx)
            self.addDockWidget(d.AREA, d)
            self.docks.append(d)
        self.default_layout()

        QShortcut(QKeySequence(Qt.Key_Escape), self, self.estop, context=Qt.ApplicationShortcut)
        self.settings = QSettings("imitate_aria", "station")
        if self.settings.value("geometry") and not hidden:
            self.restoreGeometry(self.settings.value("geometry"))
            self.restoreState(self.settings.value("state"))
        else:
            self.resize(1600, 1000)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(int(1000 / float(ctx.conf["station"].get("gui_hz", 30))))

    def default_layout(self):
        """Control | Cameras | Robot 3D over Hand, with Metrics and Health/Events along the bottom."""
        by = {d.objectName(): d for d in self.docks}
        get = lambda *names: next((by[n] for n in names if n in by), None)  # noqa: E731
        control, cams = get("ControlDock"), get("CamerasDock", "Cameras")
        robot, handd = get("Robot3DDock", "Robot3D"), get("HandDock", "Hand")
        metrics, health, events = get("MetricsDock", "Metrics"), get("HealthDock"), get("EventsDock")
        self.addDockWidget(Qt.LeftDockWidgetArea, control)
        self.splitDockWidget(control, cams, Qt.Horizontal)
        self.splitDockWidget(cams, robot, Qt.Horizontal)
        self.splitDockWidget(robot, handd, Qt.Vertical)
        self.addDockWidget(Qt.BottomDockWidgetArea, metrics)
        self.splitDockWidget(metrics, health, Qt.Horizontal)
        self.tabifyDockWidget(health, events)
        events.raise_()
        self.resizeDocks([control, cams, robot], [330, 820, 450], Qt.Horizontal)
        self.resizeDocks([metrics, health], [1100, 500], Qt.Horizontal)
        self.resizeDocks([cams, metrics], [620, 330], Qt.Vertical)

    def estop(self):
        self.ctx.run_command("all", "estop")

    def tick(self):
        now = self.ctx.now()
        status = self.ctx.policy_status()
        text, style = {
            "running": ("RUNNING: the policy is moving the robot", "background: #d03b3b; color: white;"),
            "homing": ("HOMING: the robot is moving", "background: #d98a1c; color: white;"),
            "preview": ("PREVIEW: the policy runs, the robot does not move", "background: #2a9d5c; color: white;"),
            "fault": (f"FAULT: {(self.ctx.bridge.policy_state or {}).get('message', '')}", "background: #fbe3e3; color: #a02020;"),
        }.get(status, (f"policy {status or 'not running'}", "color: #8a8a85;"))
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
                d.grab_gl(f"{stem}.{d.objectName()}.png")

    def closeEvent(self, e):
        if self.hidden:
            return super().closeEvent(e)
        self.settings.setValue("geometry", self.saveGeometry())
        self.settings.setValue("state", self.saveState())
        super().closeEvent(e)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--screenshot", help="render hidden, save the window to this PNG after --after seconds, quit (tests)")
    ap.add_argument("--after", type=float, default=8.0)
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
    ctx = StationContext(conf, bridge, store, health, events)
    events.add("info", "station", "station started")
    win = MainWindow(ctx, hidden=bool(args.screenshot))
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
