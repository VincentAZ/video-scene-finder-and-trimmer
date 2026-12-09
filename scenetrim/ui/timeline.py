"""The strip under the player: shot cuts, matched scenes, trimmed clips and the playhead."""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QToolTip, QWidget

from ..detect import Scene
from ..pipeline import fmt_time
from . import theme

_PAD = 10
_SCENE_ROW = (8, 12)  # y, height
_CLIP_ROW = (24, 16)
_RULER_Y = 46
_RULER_STEPS = (1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600)


@dataclass
class ClipMark:
    file: str
    start: float
    length: float
    ok: bool = True


class Timeline(QWidget):
    seekRequested = Signal(float)
    clipActivated = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(66)
        self.setMaximumHeight(66)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._duration = 0.0
        self._cuts: list[float] = []
        self._scenes: list[Scene] = []
        self._clips: list[ClipMark] = []
        self._selected: set[str] = set()
        self._position = 0.0
        self._dragging = False

    # ---- data ------------------------------------------------------------------------------

    def set_data(self, duration: float, cuts: list[float], scenes: list[Scene], clips: list[ClipMark]) -> None:
        self._duration = max(0.0, duration)
        self._cuts = list(cuts or [])
        self._scenes = list(scenes or [])
        self._clips = list(clips or [])
        self.update()

    def clear(self) -> None:
        self.set_data(0.0, [], [], [])
        self._position = 0.0
        self._selected = set()

    def set_position(self, seconds: float) -> None:
        if abs(seconds - self._position) > 1e-4:
            self._position = seconds
            self.update()

    def set_selected(self, files: set[str]) -> None:
        self._selected = set(files)
        self.update()

    # ---- geometry --------------------------------------------------------------------------

    def _span(self) -> float:
        return max(1.0, self.width() - 2 * _PAD)

    def _x(self, seconds: float) -> float:
        if self._duration <= 0:
            return float(_PAD)
        return _PAD + self._span() * min(max(seconds / self._duration, 0.0), 1.0)

    def _time(self, x: float) -> float:
        if self._duration <= 0:
            return 0.0
        return min(max((x - _PAD) / self._span(), 0.0), 1.0) * self._duration

    def _clip_rect(self, clip: ClipMark) -> QRectF:
        left = self._x(clip.start)
        width = max(3.0, self._x(clip.start + clip.length) - left)
        return QRectF(left, _CLIP_ROW[0], width, _CLIP_ROW[1])

    def _clip_at(self, pos: QPointF) -> ClipMark | None:
        if not (_CLIP_ROW[0] - 2 <= pos.y() <= _CLIP_ROW[0] + _CLIP_ROW[1] + 2):
            return None
        best, best_distance = None, 4.0
        for clip in self._clips:
            rect = self._clip_rect(clip)
            if rect.left() - 2 <= pos.x() <= rect.right() + 2:
                distance = abs(pos.x() - rect.center().x())
                if best is None or distance < best_distance:
                    best, best_distance = clip, distance
        return best

    def _scene_at(self, pos: QPointF) -> Scene | None:
        if not (_SCENE_ROW[0] - 2 <= pos.y() <= _SCENE_ROW[0] + _SCENE_ROW[1] + 2):
            return None
        t = self._time(pos.x())
        return next((scene for scene in self._scenes if scene.start <= t <= scene.end), None)

    # ---- painting --------------------------------------------------------------------------

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt naming
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        track = QRectF(_PAD, _SCENE_ROW[0] - 3, self._span(), _CLIP_ROW[0] + _CLIP_ROW[1] - _SCENE_ROW[0] + 6)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(theme.RAISED))
        painter.drawRoundedRect(track, 5, 5)
        if self._duration <= 0:
            painter.setPen(QColor(theme.FAINT))
            painter.drawText(track, Qt.AlignmentFlag.AlignCenter, "Select a video to see its scenes and clips")
            painter.end()
            return

        painter.setPen(QPen(QColor("#3b414d"), 1))
        for cut in self._cuts:
            x = round(self._x(cut)) + 0.5
            painter.drawLine(QPointF(x, track.top() + 2), QPointF(x, track.bottom() - 2))

        painter.setPen(Qt.PenStyle.NoPen)
        scene_colour = QColor(theme.SCENE)
        scene_colour.setAlpha(190)
        painter.setBrush(scene_colour)
        for scene in self._scenes:
            left = self._x(scene.start)
            painter.drawRoundedRect(
                QRectF(left, _SCENE_ROW[0], max(2.0, self._x(scene.end) - left), _SCENE_ROW[1]), 2.5, 2.5
            )

        for clip in self._clips:
            rect = self._clip_rect(clip)
            selected = clip.file in self._selected
            painter.setBrush(QColor(theme.CLIP if clip.ok else theme.BAD))
            painter.setPen(QPen(QColor("#ffffff"), 1.4) if selected else QPen(QColor(theme.RAISED), 0.6))
            painter.drawRoundedRect(rect, 2, 2)

        # Ruler
        step = next((s for s in _RULER_STEPS if self._span() * s / self._duration >= 72), _RULER_STEPS[-1])
        font = QFont(self.font())
        font.setPixelSize(10)
        painter.setFont(font)
        painter.setPen(QColor(theme.FAINT))
        t = 0.0
        while t <= self._duration + 1e-6:
            x = self._x(t)
            painter.drawLine(QPointF(x, _RULER_Y), QPointF(x, _RULER_Y + 4))
            label = fmt_time(t)[:-3]
            if x + 44 < self.width():
                painter.drawText(QRectF(x + 3, _RULER_Y, 60, 14), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, label)
            t += step

        # Playhead
        x = self._x(self._position)
        painter.setPen(QPen(QColor("#ffffff"), 1.4))
        painter.drawLine(QPointF(x, 3), QPointF(x, _RULER_Y + 2))
        painter.setBrush(QColor("#ffffff"))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawPolygon(QPolygonF([QPointF(x - 4.5, 0), QPointF(x + 4.5, 0), QPointF(x, 6)]))
        painter.end()

    # ---- interaction -----------------------------------------------------------------------

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton or self._duration <= 0:
            return
        clip = self._clip_at(event.position())
        if clip is not None:
            self.clipActivated.emit(clip.file)
            return
        self._dragging = True
        self.seekRequested.emit(self._time(event.position().x()))

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._duration <= 0:
            return
        if self._dragging:
            self.seekRequested.emit(self._time(event.position().x()))
            return
        clip = self._clip_at(event.position())
        scene = self._scene_at(event.position())
        if clip is not None:
            text = f"Clip at {fmt_time(clip.start)}" + ("" if clip.ok else " (fails the checks)")
        elif scene is not None:
            text = f"Match {fmt_time(scene.start)} to {fmt_time(scene.end)} · {scene.confidence}%"
            if scene.seen:
                text += f"\n{scene.seen}"
        else:
            text = fmt_time(self._time(event.position().x()))
        QToolTip.showText(event.globalPosition().toPoint(), text, self)

    def mouseReleaseEvent(self, _event: QMouseEvent) -> None:  # noqa: N802
        self._dragging = False
