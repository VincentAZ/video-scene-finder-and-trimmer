"""Colours, stylesheet and the few painted icons the app uses."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPalette, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QApplication, QLabel, QSizePolicy

def short_path(path: str | Path) -> str:
    """A folder as the user would type it: ~/Videos/clips instead of /home/name/Videos/clips."""
    text = str(path)
    home = str(Path.home())
    if text == home:
        return "~"
    if text.startswith(home + "/"):
        return "~" + text[len(home):]
    return text


BG = "#16181d"
PANEL = "#1d2027"
RAISED = "#262a33"
BORDER = "#343944"
TEXT = "#e6e8ec"
MUTED = "#9aa1ad"
FAINT = "#6b7280"
ACCENT = "#4c9ffe"
ACCENT_DIM = "#2f6fbe"
GOOD = "#3ecf8e"
WARN = "#f2b84b"
BAD = "#f2686f"
SCENE = "#3ecf8e"
CLIP = "#4c9ffe"

STYLESHEET = f"""
QWidget {{ color: {TEXT}; font-size: 13px; }}
QMainWindow, QDialog {{ background: {BG}; }}
QToolTip {{ background: {RAISED}; color: {TEXT}; border: 1px solid {BORDER}; padding: 4px 6px; }}
QSplitter::handle {{ background: {BG}; }}
QSplitter::handle:horizontal {{ width: 5px; }}
QSplitter::handle:vertical {{ height: 5px; }}

#panel {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 8px; }}
#heading {{ font-size: 14px; font-weight: 600; color: {TEXT}; }}
#subtle {{ color: {MUTED}; }}
#faint {{ color: {FAINT}; font-size: 12px; }}
#fieldLabel {{ color: {MUTED}; font-size: 12px; }}
#pathLabel {{ color: {MUTED}; }}
#good {{ color: {GOOD}; }}
#warn {{ color: {WARN}; }}
#bad {{ color: {BAD}; }}

QPushButton {{ background: {RAISED}; border: 1px solid {BORDER}; border-radius: 6px; padding: 6px 12px; }}
QPushButton:hover {{ border-color: {FAINT}; background: #2d323d; }}
QPushButton:pressed {{ background: #20242c; }}
QPushButton:disabled {{ color: {FAINT}; background: {PANEL}; border-color: #2a2e37; }}
QPushButton#primary {{ background: {ACCENT_DIM}; border-color: {ACCENT}; font-weight: 600; }}
QPushButton#primary:hover {{ background: #387bd0; }}
QPushButton#primary:disabled {{ background: #26364d; border-color: #2f4566; color: {FAINT}; }}
QPushButton#danger {{ border-color: #7a3a3f; }}
QPushButton#danger:hover {{ background: #4a262a; }}
QPushButton#compact {{ padding: 6px 6px; }}
QToolButton {{ background: transparent; border: 1px solid transparent; border-radius: 6px; padding: 5px; }}
QToolButton:hover {{ background: {RAISED}; border-color: {BORDER}; }}
QToolButton:disabled {{ color: {FAINT}; }}

QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background: {BG}; border: 1px solid {BORDER}; border-radius: 6px; padding: 4px 7px;
    selection-background-color: {ACCENT_DIM}; }}
QLineEdit:focus, QPlainTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
    border-color: {ACCENT}; }}
QLineEdit:disabled, QPlainTextEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{
    color: {FAINT}; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox QAbstractItemView {{ background: {RAISED}; border: 1px solid {BORDER};
    selection-background-color: {ACCENT_DIM}; outline: none; }}
QSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{
    width: 16px; border: none; background: transparent; }}

QListWidget {{ background: transparent; border: none; outline: none; }}
QListWidget::item {{ border: none; }}
QCheckBox {{ spacing: 7px; }}
QCheckBox::indicator {{ width: 15px; height: 15px; border: 1px solid {BORDER}; border-radius: 4px; background: {BG}; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; }}

QProgressBar {{ background: {BG}; border: 1px solid {BORDER}; border-radius: 5px; height: 10px; text-align: center; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 4px; }}

QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {BORDER}; border-radius: 4px; min-height: 28px; }}
QScrollBar::handle:vertical:hover {{ background: {FAINT}; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {BORDER}; border-radius: 4px; min-width: 28px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

QSlider::groove:horizontal {{ height: 4px; background: {BORDER}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {TEXT}; width: 12px; height: 12px; margin: -4px 0; border-radius: 6px; }}

QMenu {{ background: {RAISED}; border: 1px solid {BORDER}; padding: 4px; }}
QMenu::item {{ padding: 6px 22px 6px 12px; border-radius: 4px; }}
QMenu::item:selected {{ background: {ACCENT_DIM}; }}
QMenu::item:disabled {{ color: {FAINT}; }}
QMenu::separator {{ height: 1px; background: {BORDER}; margin: 4px 6px; }}
QMenuBar {{ background: {BG}; }}
QMenuBar::item {{ padding: 5px 10px; background: transparent; border-radius: 4px; }}
QMenuBar::item:selected {{ background: {RAISED}; }}
QStatusBar {{ background: {BG}; color: {MUTED}; }}
QStatusBar::item {{ border: none; }}
QMessageBox {{ background: {PANEL}; }}
"""


class ElidedLabel(QLabel):
    """A one-line label that shortens its text with an ellipsis instead of forcing its parent wider."""

    def __init__(self, text: str = "", mode: Qt.TextElideMode = Qt.TextElideMode.ElideRight) -> None:
        super().__init__(text)
        self._mode = mode
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt naming
        painter = QPainter(self)
        rect = self.contentsRect()
        text = self.fontMetrics().elidedText(self.text(), self._mode, rect.width())
        painter.setPen(self.palette().color(self.foregroundRole()))
        painter.drawText(rect, int(self.alignment()) | Qt.TextFlag.TextSingleLine, text)
        painter.end()
        self.setToolTip(self.text() if text != self.text() else "")


def apply(app: QApplication) -> None:
    app.setStyle("Fusion")
    palette = QPalette()
    roles = {
        QPalette.ColorRole.Window: BG,
        QPalette.ColorRole.WindowText: TEXT,
        QPalette.ColorRole.Base: BG,
        QPalette.ColorRole.AlternateBase: PANEL,
        QPalette.ColorRole.ToolTipBase: RAISED,
        QPalette.ColorRole.ToolTipText: TEXT,
        QPalette.ColorRole.Text: TEXT,
        QPalette.ColorRole.Button: RAISED,
        QPalette.ColorRole.ButtonText: TEXT,
        QPalette.ColorRole.BrightText: "#ffffff",
        QPalette.ColorRole.Highlight: ACCENT_DIM,
        QPalette.ColorRole.HighlightedText: "#ffffff",
        QPalette.ColorRole.PlaceholderText: FAINT,
        QPalette.ColorRole.Link: ACCENT,
    }
    for role, colour in roles.items():
        palette.setColor(role, QColor(colour))
    for role in (QPalette.ColorRole.Text, QPalette.ColorRole.WindowText, QPalette.ColorRole.ButtonText):
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor(FAINT))
    app.setPalette(palette)
    app.setStyleSheet(STYLESHEET)


def icon(kind: str, colour: str = TEXT, size: int = 20) -> QIcon:
    """Small flat icons drawn in the theme's colours, so they stay visible on the dark surface."""
    scale = 2  # draw at 2x for crisp high-DPI rendering
    pixmap = QPixmap(size * scale, size * scale)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.scale(scale, scale)
    pen = QPen(QColor(colour), 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    s = float(size)
    if kind == "play":
        painter.setBrush(QColor(colour))
        painter.drawPolygon(QPolygonF([QPointF(s * 0.3, s * 0.2), QPointF(s * 0.8, s * 0.5), QPointF(s * 0.3, s * 0.8)]))
    elif kind == "pause":
        painter.setBrush(QColor(colour))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(QRectF(s * 0.26, s * 0.2, s * 0.17, s * 0.6), 1.5, 1.5)
        painter.drawRoundedRect(QRectF(s * 0.57, s * 0.2, s * 0.17, s * 0.6), 1.5, 1.5)
    elif kind in ("prev", "next"):
        flip = -1 if kind == "prev" else 1
        cx = s * 0.5
        painter.setBrush(QColor(colour))
        painter.drawPolygon(
            QPolygonF([QPointF(cx - flip * s * 0.22, s * 0.25), QPointF(cx + flip * s * 0.12, s * 0.5),
                       QPointF(cx - flip * s * 0.22, s * 0.75)])  # fmt: skip
        )
        painter.drawLine(QPointF(cx + flip * s * 0.25, s * 0.25), QPointF(cx + flip * s * 0.25, s * 0.75))
    elif kind == "plus":
        painter.drawLine(QPointF(s * 0.5, s * 0.22), QPointF(s * 0.5, s * 0.78))
        painter.drawLine(QPointF(s * 0.22, s * 0.5), QPointF(s * 0.78, s * 0.5))
    elif kind == "folder":
        painter.drawRoundedRect(QRectF(s * 0.14, s * 0.32, s * 0.72, s * 0.46), 2, 2)
        painter.drawLine(QPointF(s * 0.14, s * 0.34), QPointF(s * 0.2, s * 0.22))
        painter.drawLine(QPointF(s * 0.2, s * 0.22), QPointF(s * 0.42, s * 0.22))
        painter.drawLine(QPointF(s * 0.42, s * 0.22), QPointF(s * 0.5, s * 0.32))
    elif kind == "refresh":
        painter.drawArc(QRectF(s * 0.2, s * 0.2, s * 0.6, s * 0.6), 40 * 16, 280 * 16)
        painter.setBrush(QColor(colour))
        painter.drawPolygon(QPolygonF([QPointF(s * 0.62, s * 0.12), QPointF(s * 0.86, s * 0.26), QPointF(s * 0.6, s * 0.38)]))
    elif kind == "scissors":
        painter.drawEllipse(QPointF(s * 0.28, s * 0.3), s * 0.11, s * 0.11)
        painter.drawEllipse(QPointF(s * 0.28, s * 0.7), s * 0.11, s * 0.11)
        painter.drawLine(QPointF(s * 0.37, s * 0.36), QPointF(s * 0.84, s * 0.74))
        painter.drawLine(QPointF(s * 0.37, s * 0.64), QPointF(s * 0.84, s * 0.26))
    elif kind == "trash":
        painter.drawLine(QPointF(s * 0.2, s * 0.3), QPointF(s * 0.8, s * 0.3))
        painter.drawLine(QPointF(s * 0.4, s * 0.3), QPointF(s * 0.42, s * 0.18))
        painter.drawLine(QPointF(s * 0.42, s * 0.18), QPointF(s * 0.58, s * 0.18))
        painter.drawLine(QPointF(s * 0.58, s * 0.18), QPointF(s * 0.6, s * 0.3))
        painter.drawRoundedRect(QRectF(s * 0.28, s * 0.3, s * 0.44, s * 0.52), 2, 2)
    elif kind == "volume":
        painter.setBrush(QColor(colour))
        painter.drawPolygon(
            QPolygonF([QPointF(s * 0.16, s * 0.4), QPointF(s * 0.32, s * 0.4), QPointF(s * 0.5, s * 0.24),
                       QPointF(s * 0.5, s * 0.76), QPointF(s * 0.32, s * 0.6), QPointF(s * 0.16, s * 0.6)])  # fmt: skip
        )
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawArc(QRectF(s * 0.42, s * 0.3, s * 0.34, s * 0.4), -50 * 16, 100 * 16)
    elif kind == "muted":
        painter.setBrush(QColor(colour))
        painter.drawPolygon(
            QPolygonF([QPointF(s * 0.16, s * 0.4), QPointF(s * 0.32, s * 0.4), QPointF(s * 0.5, s * 0.24),
                       QPointF(s * 0.5, s * 0.76), QPointF(s * 0.32, s * 0.6), QPointF(s * 0.16, s * 0.6)])  # fmt: skip
        )
        painter.drawLine(QPointF(s * 0.62, s * 0.4), QPointF(s * 0.84, s * 0.6))
        painter.drawLine(QPointF(s * 0.84, s * 0.4), QPointF(s * 0.62, s * 0.6))
    elif kind == "back":
        painter.drawLine(QPointF(s * 0.2, s * 0.5), QPointF(s * 0.8, s * 0.5))
        painter.drawLine(QPointF(s * 0.2, s * 0.5), QPointF(s * 0.42, s * 0.3))
        painter.drawLine(QPointF(s * 0.2, s * 0.5), QPointF(s * 0.42, s * 0.7))
    elif kind == "spark":
        painter.drawLine(QPointF(s * 0.5, s * 0.15), QPointF(s * 0.5, s * 0.85))
        painter.drawLine(QPointF(s * 0.15, s * 0.5), QPointF(s * 0.85, s * 0.5))
        painter.drawLine(QPointF(s * 0.28, s * 0.28), QPointF(s * 0.72, s * 0.72))
        painter.drawLine(QPointF(s * 0.72, s * 0.28), QPointF(s * 0.28, s * 0.72))
    painter.end()
    pixmap.setDevicePixelRatio(scale)
    return QIcon(pixmap)
