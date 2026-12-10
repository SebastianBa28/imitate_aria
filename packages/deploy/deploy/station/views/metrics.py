"""Metrics: one small time-series plot per policy/tracker metric and per tracking error, grouped in sections.

Series (from ctx.store, created by bridge.on_metrics / on_tracker_metrics, or by the panel that derives them):
  metric.<k>          policy_node: latency_ms, loop_hz, obs_age_ms.<hand|arm|objects|cam>, hand_clip_deg,
                      arm_clip_mm, policy.<info key>
  metric.tracker.<k>  tracker_node: compute.<cam> (s), valid.<object>, lag (s), dropped, published, two_view, disagree
  derived.*_err       tracking errors in metres (arm_err, hand_err), shown in mm
A plot appears the first time its series exists. X axis = seconds before now; the header shows the latest value.
"""
import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QGridLayout, QLabel, QVBoxLayout, QWidget

from deploy.station import theme
from deploy.station.views.base import StationCard

GROUPS = ("Policy", "Tracker", "Tracking errors")
WINDOWS_S = (10, 30, 60)
PLOT_MIN_W, PLOT_H, GAP = 220, 150, 10      # old .multiples: repeat(auto-fill, minmax(220px, 1fr)), .chart 150 px
AXIS_W = 40                                  # left axis (chart.js pad.l = 44 incl. the label gap)
COLORS = (theme.S1, theme.S2, theme.S3, "#a03cc0", theme.CRITICAL, theme.MUTED)

# policy_node metrics (after "metric."): title, unit, min y span, scale (same as the web dashboard's METRIC_NAMES)
POLICY = {
    "latency_ms": ("Policy latency", "ms", 10, 1),
    "loop_hz": ("Loop rate", "Hz", 4, 1),
    "obs_age_ms.hand": ("Hand obs. age", "ms", 20, 1),
    "obs_age_ms.arm": ("Arm obs. age", "ms", 20, 1),
    "obs_age_ms.objects": ("Object points age", "ms", 20, 1),
    "hand_clip_deg": ("Hand clipped", "deg", 2, 1),
    "arm_clip_mm": ("Arm clipped", "mm", 2, 1),
}
# tracker_node metrics (after "metric.tracker.")
TRACKER = {
    "lag": ("Tracker lag", "ms", 100, 1000),
    "dropped": ("Dropped ticks / frames", "", 2, 1),
    "published": ("Points published", "0/1", 1, 1),
    "two_view": ("Points from two views", "pts", 10, 1),
    "disagree": ("Views disagree", "slots", 5, 1),
}
ERRORS = {
    "arm_err": ("Arm tracking error", "mm", 5, 1000),
    "hand_err": ("Hand tracking error", "mm", 5, 1000),
}


def spec(name, labels=None):
    """(group, sort key, title, unit, min span, scale) for a store series name, or None if it is not a metric."""
    labels = labels or {}
    if name.startswith("metric.tracker."):
        k = name[len("metric.tracker."):]
        if k.startswith("compute."):
            cam = k[len("compute."):]
            return "Tracker", (0, k), f"Tracker compute: {labels.get(cam, cam)}", "ms", 50, 1000
        if k.startswith("valid."):
            return "Tracker", (1, k), f"Valid points: {k[len('valid.'):]}", "pts", 10, 1
        if k.startswith("fit."):
            return "Tracker", (1.5, k), f"Pose fit: {k[len('fit.'):]}", "0-1", 0.2, 1
        order = list(TRACKER)
        title, unit, span, scale = TRACKER.get(k, (k, "", 1, 1))
        return "Tracker", (2 + (order.index(k) if k in order else 99), k), title, unit, span, scale
    if name.startswith("metric."):
        k = name[len("metric."):]
        order = list(POLICY)
        if k in POLICY:
            title, unit, span, scale = POLICY[k]
            return "Policy", (order.index(k), k), title, unit, span, scale
        if k.startswith("obs_age_ms."):
            cam = k[len("obs_age_ms."):]
            return "Policy", (50, k), f"{labels.get(cam, cam)} camera obs. age", "ms", 20, 1
        if k.startswith("policy."):
            return "Policy", (99, k), f"policy: {k[len('policy.'):]}", "", 1, 1
        return "Policy", (98, k), k, "", 1, 1
    if name.startswith("derived.") and name.endswith("_err"):
        k = name[len("derived."):]
        title, unit, span, scale = ERRORS.get(k, (k.replace("_", " "), "mm", 5, 1000))
        return "Tracking errors", (list(ERRORS).index(k) if k in ERRORS else 99, k), title, unit, span, scale
    return None


def fmt(x):
    if x is None or not np.isfinite(x):
        return "–"
    return f"{x:.0f}" if abs(x) >= 1000 else f"{x:.1f}" if abs(x) >= 100 else f"{x:.2f}" if abs(x) < 1 else f"{x:.1f}"


def x_ticks(window_s):
    step = 2 if window_s <= 10 else 10 if window_s <= 30 else 20
    return [[(-s, "now" if s == 0 else f"-{s}s") for s in range(0, window_s + 1, step)]]


class MetricPlot:
    """One chart like chart.js's TimeChart: no box, horizontal grid only, title + bold value inside the top-left."""

    def __init__(self, name, title, unit, min_span, scale, width, col_labels):
        self.name, self.title, self.unit, self.min_span, self.scale = name, title, unit, min_span, scale
        self.header = None
        self.window_s = None
        w = pg.PlotWidget(background=theme.SURFACE)
        w.setFixedHeight(PLOT_H)
        w.setMinimumWidth(PLOT_MIN_W)
        w.setMouseEnabled(False, False)
        w.setMenuEnabled(False)
        w.hideButtons()
        w.setFrameShape(pg.QtWidgets.QFrame.NoFrame)
        pi = w.getPlotItem()
        pi.disableAutoRange()
        pi.setContentsMargins(0, 18, 12, 0)          # room for the title line (chart.js pad.t = 18)
        pi.getViewBox().setBorder(None)
        font = QFont()
        font.setPixelSize(10)
        left, bottom = pi.getAxis("left"), pi.getAxis("bottom")
        left.setPen(pg.mkPen(theme.GRID))
        left.setTextPen(pg.mkPen(theme.MUTED))
        left.setGrid(255)                            # full-width horizontal lines in the axis pen (GRID)
        left.setStyle(tickFont=font, tickTextOffset=6, maxTickLevel=1)
        left.setWidth(AXIS_W)
        bottom.setPen(pg.mkPen(theme.AXIS))
        bottom.setTextPen(pg.mkPen(theme.MUTED))
        bottom.setStyle(tickFont=font, tickLength=0, tickTextOffset=3, hideOverlappingLabels=False)
        bottom.setHeight(18)
        if width > 1:
            leg = w.addLegend(offset=(-4, 2), labelTextColor=theme.INK_2, labelTextSize="8pt")
            leg.setBrush(None)
            leg.setPen(None)
        self.curves = [w.plot([], [], pen=pg.mkPen(COLORS[i % len(COLORS)], width=2), connect="finite",
                              name=col_labels[i] if width > 1 else None) for i in range(width)]
        self.label = QLabel(w)                       # title overlay, like chart.js's .chart-title
        self.label.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.label.setStyleSheet(f"background: transparent; color: {theme.INK_2}; font-size: 12px;")
        self.label.move(AXIS_W + 2, 0)
        self.widget = w
        self.set_header(None)

    def set_header(self, value):
        text = (f'{self.title}&nbsp;&nbsp;<b style="color:{theme.INK}">{fmt(value)}'
                f'{" " + self.unit if self.unit and value is not None and np.isfinite(value) else ""}</b>')
        if text != self.header:
            self.header = text
            self.label.setText(text)
            self.label.adjustSize()

    def update(self, t, v, now, window_s):
        v = v * self.scale
        x = t - now
        for i, c in enumerate(self.curves):
            c.setData(x, v[:, i], connect="finite")
        finite = v[np.isfinite(v)]
        if finite.size:
            lo, hi = float(finite.min()), float(finite.max())
        else:
            lo, hi = 0.0, 0.0
        if hi - lo < self.min_span:
            mid = (hi + lo) / 2
            lo, hi = mid - self.min_span / 2, mid + self.min_span / 2
            if finite.size and finite.min() >= 0 and lo < 0:    # non-negative metric: keep 0 as the floor
                lo, hi = 0.0, self.min_span
        pi = self.widget.getPlotItem()
        if window_s != self.window_s:
            self.window_s = window_s
            pi.getAxis("bottom").setTicks(x_ticks(window_s))
        pi.setXRange(-window_s, 0, padding=0)
        pi.setYRange(lo, hi, padding=0.08)
        last = None
        if len(t):
            col = v[:, 0]
            ok = np.isfinite(col)
            last = float(col[ok][-1]) if ok[-1] else None    # NaN now = missing now: show "–"
        self.set_header(last)


def visible(w):
    """Some part of w is on screen (hidden test renders report an empty visibleRegion: treat them as visible)."""
    return w.isVisible() and (w.window().testAttribute(Qt.WA_DontShowOnScreen) or not w.visibleRegion().isEmpty())


class MetricsDock(StationCard):
    TITLE = "Policy metrics"
    MIN_PERIOD_S = 0.1

    def __init__(self, ctx):
        super().__init__(ctx)
        self.window_s = 30
        self.paused_at = None
        self.plots = {}          # series name -> MetricPlot
        self.n_series = -1
        self.cols = 0

        self.add_header_widget(theme.segmented([(str(s), f"{s} s") for s in WINDOWS_S], str(self.window_s),
                                               lambda k: self.set_window(int(k))))
        self.pause = theme.button("Pause")
        self.pause.setCheckable(True)
        self.pause.toggled.connect(self.set_paused)
        self.add_header_widget(self.pause)

        root = QWidget()
        lay = QVBoxLayout(root)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.sections = {}
        for g in GROUPS:
            label = theme.card_title(g)
            grid = QGridLayout()
            grid.setContentsMargins(0, 0, 0, 0)
            grid.setHorizontalSpacing(GAP)
            grid.setVerticalSpacing(GAP)
            lay.addWidget(label)
            lay.addLayout(grid)
            label.hide()
            self.sections[g] = (label, grid)
        self.empty = theme.hint("No metrics yet: they arrive while the policy node is running (Preview or Start), "
                                "and from tracker_node while it tracks.")
        lay.addWidget(self.empty)
        lay.addStretch(1)
        self.setWidget(root)

    # --- controls -----------------------------------------------------------------------------
    def set_window(self, s):
        self.window_s = s
        self.render(self.paused_at or self.ctx.now())

    def set_paused(self, on):
        self.paused_at = self.ctx.now() if on else None
        self.pause.setText("Paused" if on else "Pause")
        if not on:
            self.render(self.ctx.now())

    # --- plots --------------------------------------------------------------------------------
    def resizeEvent(self, e):  # noqa: N802
        super().resizeEvent(e)
        self.sync_plots()

    def sync_plots(self):
        """Creates plots for series seen for the first time; lays the grid out again when that or the width changed."""
        names = self.ctx.store.names()
        m = self.layout().contentsMargins()
        cols = max(1, (self.width() - m.left() - m.right() + GAP) // (PLOT_MIN_W + GAP))
        if len(names) == self.n_series and cols == self.cols:
            return
        self.n_series, changed = len(names), cols != self.cols
        self.cols = cols
        for name in names:
            if name in self.plots:
                continue
            sp = spec(name, self.ctx.labels)
            if sp is None:
                continue
            group, key, title, unit, span, scale = sp
            s = self.ctx.store.get(name)
            self.plots[name] = MetricPlot(name, title, unit, span, scale, s.width, s.labels)
            self.plots[name].group, self.plots[name].key = group, key
            changed = True
        if not changed:
            return
        for g in GROUPS:
            label, grid = self.sections[g]
            members = sorted((p for p in self.plots.values() if p.group == g), key=lambda p: p.key)
            for p in members:
                grid.removeWidget(p.widget)
            for i, p in enumerate(members):
                grid.addWidget(p.widget, i // cols, i % cols)
            for c in range(max(cols, grid.columnCount())):
                grid.setColumnStretch(c, 1 if c < cols else 0)
            label.setVisible(bool(members) and g != GROUPS[0])   # the first group has no heading, like the old page
        self.empty.setVisible(not self.plots)

    def render(self, now):
        store = self.ctx.store
        t_from = now - self.window_s
        for name, p in self.plots.items():
            if not visible(p.widget):
                continue    # scrolled out of view
            t, v = store.window(name, t_from)
            if self.paused_at is not None and len(t):
                keep = t <= now
                t, v = t[keep], v[keep]
            p.update(t, v, now, self.window_s)

    def refresh(self, now):
        self.sync_plots()
        if self.paused_at is None:
            self.render(now)
