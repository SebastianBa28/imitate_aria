"""The panel interface: every view is a StationDock.

    class MyDock(StationDock):
        TITLE, AREA = "My panel", Qt.RightDockWidgetArea
        def __init__(self, ctx):
            super().__init__(ctx)
            ...build widgets, self.setWidget(...)
        def refresh(self, now):      # GUI thread, ~station.gui_hz, only while the dock is visible
            ...read ctx.store / ctx.bridge, update widgets; keep it cheap (skip when nothing changed)

app.py creates the docks and calls refresh(now) from one QTimer. Docks never call rclpy.
"""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDockWidget


class StationDock(QDockWidget):
    TITLE = "Panel"
    AREA = Qt.LeftDockWidgetArea
    MIN_PERIOD_S = 0.0   # refresh at most this often (0 = every timer tick)

    def __init__(self, ctx):
        super().__init__(self.TITLE)
        self.ctx = ctx
        self.setObjectName(type(self).__name__)   # QSettings saves the layout by object name
        self.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable)
        self._last_refresh = 0.0

    def maybe_refresh(self, now):
        if not self.isVisible() or now - self._last_refresh < self.MIN_PERIOD_S:
            return
        self._last_refresh = now
        self.refresh(now)

    def refresh(self, now):
        pass
