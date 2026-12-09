"""Video player for originals and trimmed clips, with the trainer's centre-crop drawn on top."""

from __future__ import annotations

from functools import partial
from pathlib import Path

from PySide6.QtCore import QRectF, QSize, QSizeF, Qt, QUrl, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtMultimediaWidgets import QGraphicsVideoItem
from PySide6.QtWidgets import (
    QFrame,
    QGraphicsItem,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .. import h3rules
from ..pipeline import fmt_time
from . import theme


class CropOverlay(QGraphicsItem):
    """Dims the part of the frame the trainer's centre cover-crop throws away."""

    def __init__(self) -> None:
        super().__init__()
        self._outer = QRectF()
        self._inner = QRectF()
        self.setZValue(10)

    def set_rects(self, outer: QRectF, inner: QRectF) -> None:
        self.prepareGeometryChange()
        self._outer, self._inner = QRectF(outer), QRectF(inner)
        self.update()

    def boundingRect(self) -> QRectF:  # noqa: N802 - Qt naming
        return self._outer

    def paint(self, painter: QPainter, _option, _widget=None) -> None:
        if self._outer.isEmpty() or self._inner.isEmpty():
            return
        lost = (self._outer.width() * self._outer.height()) - (self._inner.width() * self._inner.height())
        if lost < 0.004 * self._outer.width() * self._outer.height():
            return  # the crop keeps (practically) the whole frame
        outside = QPainterPath()
        outside.addRect(self._outer)
        keep = QPainterPath()
        keep.addRect(self._inner)
        painter.fillPath(outside.subtracted(keep), QColor(0, 0, 0, 165))
        pen = QPen(QColor(255, 255, 255, 200), 0)  # cosmetic: one device pixel at any zoom
        pen.setStyle(Qt.PenStyle.DashLine)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(self._inner)


class _VideoView(QGraphicsView):
    def __init__(self, scene: QGraphicsScene) -> None:
        super().__init__(scene)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setBackgroundBrush(QColor("#000000"))
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(QSize(320, 180))
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

    def refit(self) -> None:
        rect = self.scene().sceneRect()
        if not rect.isEmpty():
            self.fitInView(rect, Qt.AspectRatioMode.KeepAspectRatio)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.refit()


class PlayerPanel(QWidget):
    positionChanged = Signal(float)  # seconds on the ORIGINAL video's clock
    clipFromHere = Signal(float)
    backToOriginal = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._mode = ""  # "", "original" or "clip"
        self._offset = 0.0  # where the playing clip starts in its original
        self._frame = 1.0 / h3rules.FPS
        self._canvas = (1344, 768)
        self._pending_seek: float | None = None
        self._autoplay = False
        self._ready = False  # the current player has finished loading its media
        self._path = ""

        self.title = theme.ElidedLabel("No video selected", Qt.TextElideMode.ElideMiddle)
        self.title.setObjectName("heading")
        self.title.setMinimumWidth(60)
        self.detail = QLabel("")
        self.detail.setObjectName("subtle")

        self.scene = QGraphicsScene(self)
        self.video_item = QGraphicsVideoItem()
        self.scene.addItem(self.video_item)
        self.overlay = CropOverlay()
        self.scene.addItem(self.overlay)
        self.view = _VideoView(self.scene)

        self.audio = QAudioOutput(self)
        self.audio.setVolume(0.8)
        self.player = self._new_player()

        self.play_button = QToolButton()
        self.play_button.setIcon(theme.icon("play"))
        self.play_button.setIconSize(QSize(20, 20))
        self.play_button.setToolTip("Play / pause (Space)")
        self.prev_button = QToolButton()
        self.prev_button.setIcon(theme.icon("prev"))
        self.prev_button.setToolTip("Back one frame (Left)")
        self.next_button = QToolButton()
        self.next_button.setIcon(theme.icon("next"))
        self.next_button.setToolTip("Forward one frame (Right)")
        self.time_label = QLabel("00:00.00 / 00:00.00")
        self.time_label.setObjectName("subtle")
        self.time_label.setMinimumWidth(116)
        self.note = theme.ElidedLabel("")
        self.note.setObjectName("faint")
        self.mute_button = QToolButton()
        self.mute_button.setIcon(theme.icon("volume"))
        self.mute_button.setToolTip("Mute")
        self.volume = QSlider(Qt.Orientation.Horizontal)
        self.volume.setRange(0, 100)
        self.volume.setValue(80)
        self.volume.setFixedWidth(56)
        self.volume.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.clip_button = QPushButton("  Clip from here")
        self.clip_button.setIcon(theme.icon("scissors"))
        self.clip_button.setToolTip("Cut one training clip starting at the current frame (C)")
        self.back_button = QPushButton("  Back to original")
        self.back_button.setIcon(theme.icon("back"))
        self.back_button.setToolTip("Show this moment in the original video")
        self.back_button.hide()
        for button in (self.play_button, self.prev_button, self.next_button, self.mute_button,
                       self.clip_button, self.back_button):  # fmt: skip
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        head.addWidget(self.title, 1)
        head.addWidget(self.detail)

        controls = QHBoxLayout()
        controls.setContentsMargins(0, 0, 0, 0)
        controls.setSpacing(4)
        controls.addWidget(self.prev_button)
        controls.addWidget(self.play_button)
        controls.addWidget(self.next_button)
        controls.addSpacing(6)
        controls.addWidget(self.time_label)
        controls.addWidget(self.note, 1)
        controls.addWidget(self.mute_button)
        controls.addWidget(self.volume)
        controls.addSpacing(4)
        controls.addWidget(self.clip_button)
        controls.addWidget(self.back_button)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addLayout(head)
        layout.addWidget(self.view, 1)
        layout.addLayout(controls)

        self.play_button.clicked.connect(self.toggle_play)
        self.prev_button.clicked.connect(lambda: self.step(-1))
        self.next_button.clicked.connect(lambda: self.step(1))
        self.mute_button.clicked.connect(self._toggle_mute)
        self.volume.valueChanged.connect(lambda value: self.audio.setVolume(value / 100.0))
        self.clip_button.clicked.connect(lambda: self.clipFromHere.emit(self.current_time()))
        self.back_button.clicked.connect(self.backToOriginal)
        self.video_item.nativeSizeChanged.connect(self._on_native_size)
        self._set_enabled(False)

    # ---- loading ---------------------------------------------------------------------------

    def _set_enabled(self, enabled: bool) -> None:
        for widget in (self.play_button, self.prev_button, self.next_button, self.clip_button):
            widget.setEnabled(enabled)

    def _new_player(self) -> QMediaPlayer:
        """A fresh QMediaPlayer per file: status signals of the previous file can then never be
        mistaken for the new one's (a reused player reports the old file's "loaded" late)."""
        player = QMediaPlayer(self)
        player.setAudioOutput(self.audio)
        player.setVideoOutput(self.video_item)
        player.positionChanged.connect(partial(self._on_position, player))
        player.durationChanged.connect(lambda _ms, p=player: self._on_position(p, p.position()))
        player.playbackStateChanged.connect(partial(self._on_state, player))
        player.mediaStatusChanged.connect(partial(self._on_status, player))
        player.errorOccurred.connect(partial(self._on_error, player))
        return player

    def _retire_player(self) -> None:
        old = self.player
        old.stop()
        old.setVideoOutput(None)
        old.setAudioOutput(None)
        old.deleteLater()

    def _load(self, path: str, seek: float | None, autoplay: bool, loop: bool) -> None:
        self._pending_seek = seek
        self._autoplay = autoplay
        if path == self._path and self._ready:
            self.player.setLoops(-1 if loop else 1)
            self._apply_pending()
            return
        self._retire_player()
        self._path = path
        self._ready = False
        self.player = self._new_player()
        self.player.setLoops(-1 if loop else 1)
        self.player.setSource(QUrl.fromLocalFile(path))

    def show_original(self, path: str, name: str, detail: str, fps: float, canvas: tuple[int, int],
                      seek: float | None = None, clip_enabled: bool = True) -> None:  # fmt: skip
        self._mode, self._offset = "original", 0.0
        self._frame = 1.0 / fps if fps > 0 else 1.0 / h3rules.FPS
        self._canvas = canvas
        self.title.setText(name)
        self.detail.setText(detail)
        self.note.setText("")
        self.back_button.hide()
        self.clip_button.show()
        self._set_enabled(True)
        self.clip_button.setEnabled(clip_enabled)
        self._load(path, seek, autoplay=False, loop=False)
        self._update_overlay()

    def show_clip(self, path: str, name: str, detail: str, offset: float) -> None:
        self._mode, self._offset = "clip", offset
        self._frame = 1.0 / h3rules.FPS
        self.title.setText(name)
        self.detail.setText(detail)
        self.note.setText(f"Unsloth trains the first {h3rules.TRAIN_FRAMES} frames ({h3rules.TRAIN_SECONDS:.2f} s)")
        self.clip_button.hide()
        self.back_button.show()
        self._set_enabled(True)
        self._load(path, 0.0, autoplay=True, loop=True)
        self._update_overlay()

    def clear(self) -> None:
        self._retire_player()
        self.player = self._new_player()
        self._ready = False
        self._mode, self._path, self._offset = "", "", 0.0
        self.title.setText("No video selected")
        self.detail.setText("")
        self.note.setText("")
        self.time_label.setText("00:00.00 / 00:00.00")
        self.back_button.hide()
        self.clip_button.show()
        self._set_enabled(False)
        self.overlay.set_rects(QRectF(), QRectF())

    def release(self, path: str) -> None:
        """Stop using a file that is about to be deleted."""
        if self._path and Path(self._path) == Path(path):
            self.clear()

    @property
    def mode(self) -> str:
        return self._mode

    # ---- transport -------------------------------------------------------------------------

    def current_time(self) -> float:
        """Position on the original's clock."""
        return self._offset + self.player.position() / 1000.0

    def seek(self, seconds: float) -> None:
        """Jump to a time on the original's clock (only meaningful while the original is shown)."""
        if self._mode != "original":
            return
        if not self._ready:
            self._pending_seek = max(0.0, seconds)
            return
        self.player.setPosition(int(round(max(0.0, seconds) * 1000)))

    def toggle_play(self) -> None:
        if not self._mode:
            return
        if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()
        else:
            self.player.play()

    def step(self, frames: int) -> None:
        if not self._mode:
            return
        self.player.pause()
        target = self.player.position() + frames * self._frame * 1000.0
        self.player.setPosition(int(round(min(max(0.0, target), max(0, self.player.duration())))))

    def _toggle_mute(self) -> None:
        muted = not self.audio.isMuted()
        self.audio.setMuted(muted)
        self.mute_button.setIcon(theme.icon("muted" if muted else "volume"))

    # ---- player callbacks ------------------------------------------------------------------

    def _apply_pending(self) -> None:
        if self._pending_seek is not None:
            self.player.setPosition(int(round(self._pending_seek * 1000)))
            self._pending_seek = None
        if self._autoplay:
            self.player.play()
        else:
            self.player.pause()  # pausing (rather than stopping) keeps a frame on screen

    def _on_status(self, player: QMediaPlayer, status: QMediaPlayer.MediaStatus) -> None:
        if player is not self.player or self._ready:
            return
        if status in (QMediaPlayer.MediaStatus.LoadedMedia, QMediaPlayer.MediaStatus.BufferedMedia):
            self._ready = True
            self._apply_pending()

    def _on_position(self, player: QMediaPlayer, position_ms: int) -> None:
        if player is not self.player:
            return
        position = position_ms / 1000.0
        duration = max(0, self.player.duration()) / 1000.0
        if self._mode == "clip":
            frame = min(h3rules.EXPORT_FRAMES, int(position * h3rules.FPS + 1e-6) + 1)
            self.time_label.setText(f"frame {frame} / {h3rules.EXPORT_FRAMES}")
        else:
            self.time_label.setText(f"{fmt_time(position)} / {fmt_time(duration)}")
        self.positionChanged.emit(self._offset + position)

    def _on_state(self, player: QMediaPlayer, state: QMediaPlayer.PlaybackState) -> None:
        if player is not self.player:
            return
        playing = state == QMediaPlayer.PlaybackState.PlayingState
        self.play_button.setIcon(theme.icon("pause" if playing else "play"))

    def _on_error(self, player: QMediaPlayer, _error, message: str) -> None:
        if player is self.player and message:
            self.note.setText(f"Player: {message}")

    def _on_native_size(self, size: QSizeF) -> None:
        if size.isEmpty():
            return
        self.video_item.setSize(size)
        self.scene.setSceneRect(QRectF(0, 0, size.width(), size.height()))
        self.view.refit()
        self._update_overlay()

    def _update_overlay(self) -> None:
        size = self.video_item.nativeSize()
        if self._mode != "original" or size.isEmpty():
            self.overlay.set_rects(QRectF(), QRectF())
            return
        x, y, w, h = h3rules.cover_crop_box(size.width(), size.height(), *self._canvas)
        self.overlay.set_rects(QRectF(0, 0, size.width(), size.height()), QRectF(x, y, w, h))

    def set_canvas(self, canvas: tuple[int, int]) -> None:
        self._canvas = canvas
        self._update_overlay()
