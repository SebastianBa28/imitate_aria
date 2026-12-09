"""Look of the station GUI: the old web dashboard's palette (packages/dashboard/web/style.css :root) and small
widget helpers so every card looks the same. Cards use these instead of their own colours.

Helpers (signatures are a contract between the cards; restyle freely, don't change them):
    card_title(text) -> QLabel                section heading inside a card (like the web h3)
    legend([(label, color), ...]) -> QWidget  coloured line swatch + label per item (card headers)
    readout(label) -> Readout                 small grey label over a bold value; .set(text)
    pill(text="", color=MUTED) -> Pill        rounded "● text" pill; .set(text, color)
    segmented([(key, label), ...], current, on_change) -> Segmented   exclusive button group; .key()
    hint(text) -> QLabel                      muted 12 px wrapped text
    mini_chart(title, unit, color=S2, height=90) -> MiniChart   small time chart; .set(t_rel, y, value_text)
    button(text, kind="") -> QPushButton      kind: "" | "danger" (red outline) | "primary"
    apply(app)                                Fusion style + the app-wide QSS
"""
import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import (QButtonGroup, QHBoxLayout, QLabel, QPushButton, QStyleFactory, QVBoxLayout,
                               QWidget)

# --- palette (style.css :root, light) -------------------------------------------------------------
PAGE = "#f9f9f7"
SURFACE = "#fcfcfb"
SURFACE_2 = "#f0efec"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
BORDER = "rgba(11, 11, 11, 0.10)"
BORDER_HEX = "#e7e7e5"         # BORDER over SURFACE, for places that can't take rgba
S1 = "#2a78d6"                 # measured / achieved
S2 = "#eb6834"                 # commanded
S3 = "#1baf7a"                 # policy target
GOOD = "#0ca30c"
WARNING = "#fab219"
SERIOUS = "#ec835a"
CRITICAL = "#d03b3b"
CRITICAL_WASH = "#fbe9e9"
CRITICAL_INK = "#a32020"
FOCUS = "#2a78d6"
MONO = "DejaVu Sans Mono"

STATUS_COLOR = {"idle": MUTED, "preview": GOOD, "running": WARNING, "homing": WARNING, "fault": CRITICAL,
                "tracking": GOOD, "initializing": WARNING, "lost": CRITICAL}

QSS = f"""
QMainWindow, QScrollArea, QScrollArea > QWidget > QWidget#page {{ background: {PAGE}; }}
QWidget {{ color: {INK}; font-size: 14px; }}
QFrame#card {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 10px; }}
QFrame#card QLabel {{ background: transparent; border: none; }}
QLabel#cardTitle {{ font-size: 15px; font-weight: 600; }}
QLabel#sectionTitle {{ font-size: 13px; font-weight: 600; color: {INK_2}; margin-top: 8px; }}
QLabel#hint {{ color: {MUTED}; font-size: 12px; }}
QLabel#readoutLabel {{ color: {MUTED}; font-size: 12px; }}
QLabel#readoutValue {{ font-size: 13px; font-weight: 600; }}
QPushButton {{ background: {SURFACE_2}; border: 1px solid {BORDER}; border-radius: 6px; padding: 5px 12px; }}
QPushButton:hover {{ border-color: {AXIS}; }}
QPushButton:disabled {{ color: {AXIS}; background: {SURFACE}; }}
QPushButton[kind="danger"] {{ color: {CRITICAL}; background: {SURFACE}; border: 1px solid {CRITICAL}; }}
QPushButton[kind="danger"]:disabled {{ color: #e8a9a9; border-color: #f0c9c9; }}
QPushButton[kind="primary"] {{ color: white; background: {INK}; border-color: {INK}; }}
QPushButton[seg="true"] {{ border-radius: 0; padding: 4px 12px; background: {SURFACE}; }}
QPushButton[seg="true"]:checked {{ background: {INK}; color: white; border-color: {INK}; }}
QLabel#pill {{ border: 1px solid {BORDER}; border-radius: 12px; padding: 3px 10px; background: {SURFACE}; }}
QTableWidget, QListWidget {{ background: {SURFACE}; border: none; gridline-color: {GRID}; }}
QHeaderView::section {{ background: {SURFACE}; color: {MUTED}; border: none; border-bottom: 1px solid {GRID};
                        padding: 4px; font-size: 12px; }}
QCheckBox {{ spacing: 6px; }}
"""


def apply(app):
    app.setStyle(QStyleFactory.create("Fusion"))
    pal = app.palette()
    pal.setColor(QPalette.Window, QColor(PAGE))
    pal.setColor(QPalette.Base, QColor(SURFACE))
    pal.setColor(QPalette.Text, QColor(INK))
    pal.setColor(QPalette.WindowText, QColor(INK))
    app.setPalette(pal)
    app.setStyleSheet(QSS)


def mono_font(size=12):
    f = QFont(MONO)
    f.setStyleHint(QFont.Monospace)
    f.setPointSizeF(size * 0.75)
    return f


def card_title(text):
    lab = QLabel(text)
    lab.setObjectName("sectionTitle")
    return lab


def hint(text):
    lab = QLabel(text)
    lab.setObjectName("hint")
    lab.setWordWrap(True)
    return lab


def button(text, kind=""):
    b = QPushButton(text)
    if kind:
        b.setProperty("kind", kind)
    return b


def legend(items):
    """items: [(label, color), ...] -> a row of '▬ label'."""
    w = QWidget()
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(12)
    for label, color in items:
        lab = QLabel(f'<span style="color:{color}; font-weight:900">▬</span> '
                     f'<span style="color:{INK_2}; font-size:12px">{label}</span>')
        lay.addWidget(lab)
    return w


class Readout(QWidget):
    def __init__(self, label):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.label = QLabel(label)
        self.label.setObjectName("readoutLabel")
        self.value = QLabel("–")
        self.value.setObjectName("readoutValue")
        lay.addWidget(self.label)
        lay.addWidget(self.value)

    def set(self, text):
        if self.value.text() != text:
            self.value.setText(text)


def readout(label):
    return Readout(label)


class Pill(QLabel):
    def __init__(self, text="", color=MUTED):
        super().__init__()
        self.setObjectName("pill")
        self._state = None
        self.set(text, color)

    def set(self, text, color=MUTED):
        if (text, color) != self._state:
            self._state = (text, color)
            self.setText(f'<span style="color:{color}">●</span> {text}')


def pill(text="", color=MUTED):
    return Pill(text, color)


class Segmented(QWidget):
    def __init__(self, items, current, on_change=None):
        super().__init__()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self.buttons = {}
        for key, label in items:
            b = QPushButton(label)
            b.setCheckable(True)
            b.setProperty("seg", "true")
            b.setChecked(key == current)
            self.group.addButton(b)
            lay.addWidget(b)
            self.buttons[key] = b
            if on_change:
                b.clicked.connect(lambda _=False, k=key: on_change(k))

    def key(self):
        return next((k for k, b in self.buttons.items() if b.isChecked()), None)


def segmented(items, current, on_change=None):
    return Segmented(items, current, on_change)


class MiniChart(QWidget):
    """Small time chart like the old dashboard's: title + value top-left, light grid, x = seconds before now."""

    def __init__(self, title, unit, color=S2, height=90):
        super().__init__()
        self.unit = unit
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.head = QLabel()
        self.head.setStyleSheet(f"color: {INK_2}; font-size: 12px;")
        self.title = title
        lay.addWidget(self.head)
        self.plot = pg.PlotWidget(background=SURFACE)
        self.plot.setFixedHeight(height)
        self.plot.setMenuEnabled(False)
        self.plot.setMouseEnabled(False, False)
        self.plot.hideButtons()
        pi = self.plot.getPlotItem()
        pi.showGrid(x=True, y=True, alpha=0.6)
        for ax in ("left", "bottom"):
            a = pi.getAxis(ax)
            a.setPen(pg.mkPen(AXIS))
            a.setTextPen(pg.mkPen(MUTED))
            a.setStyle(tickFont=QFont("", 8))
        self.curve = self.plot.plot(pen=pg.mkPen(color, width=1.5), connect="finite")
        lay.addWidget(self.plot)
        self.set(np.empty(0), np.empty(0), "–")

    def set(self, t_rel, y, value_text):
        self.head.setText(f"{self.title}&nbsp;&nbsp;<b style='color:{INK}'>{value_text}</b>")
        self.curve.setData(np.asarray(t_rel, float), np.asarray(y, float), connect="finite")


def mini_chart(title, unit, color=S2, height=90):
    return MiniChart(title, unit, color, height)
