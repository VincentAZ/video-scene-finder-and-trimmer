"""The two lists: original videos (left) and the clips trimmed from the selected one."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QModelIndex, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QAbstractItemView, QListView, QListWidget, QStyle, QStyledItemDelegate

from . import theme

ID_ROLE = Qt.ItemDataRole.UserRole + 1
TITLE_ROLE = Qt.ItemDataRole.UserRole + 2
META_ROLE = Qt.ItemDataRole.UserRole + 3
STATUS_ROLE = Qt.ItemDataRole.UserRole + 4
TONE_ROLE = Qt.ItemDataRole.UserRole + 5  # "good", "warn", "bad", "busy" or ""
THUMB_ROLE = Qt.ItemDataRole.UserRole + 6  # path of the thumbnail image
PROGRESS_ROLE = Qt.ItemDataRole.UserRole + 7  # 0..1 while a scan is running, else -1
OK_ROLE = Qt.ItemDataRole.UserRole + 8

_TONES = {"good": theme.GOOD, "warn": theme.WARN, "bad": theme.BAD, "busy": theme.ACCENT, "": theme.MUTED}
_pixmaps: dict[tuple[str, int, int], QPixmap] = {}


def cover_pixmap(path: str, width: int, height: int) -> QPixmap | None:
    """Thumbnail scaled and centre-cropped to width x height (cached by path, size and mtime)."""
    if not path:
        return None
    try:
        mtime = int(Path(path).stat().st_mtime)
    except OSError:
        return None
    key = (path, width * 10000 + height, mtime)
    cached = _pixmaps.get(key)
    if cached is not None:
        return cached
    source = QPixmap(path)
    if source.isNull():
        return None
    scaled = source.scaled(
        width * 2, height * 2, Qt.AspectRatioMode.KeepAspectRatioByExpanding, Qt.TransformationMode.SmoothTransformation
    )
    x, y = (scaled.width() - width * 2) // 2, (scaled.height() - height * 2) // 2
    result = scaled.copy(x, y, width * 2, height * 2)
    result.setDevicePixelRatio(2.0)
    if len(_pixmaps) > 4000:
        _pixmaps.clear()
    _pixmaps[key] = result
    return result


def _rounded(painter: QPainter, rect: QRectF, radius: float, pixmap: QPixmap | None, fallback: str) -> None:
    path = QPainterPath()
    path.addRoundedRect(rect, radius, radius)
    painter.save()
    painter.setClipPath(path)
    if pixmap is not None:
        painter.drawPixmap(rect.toRect(), pixmap)
    else:
        painter.fillRect(rect, QColor(fallback))
    painter.restore()


class SourceDelegate(QStyledItemDelegate):
    THUMB = QSize(96, 54)
    HEIGHT = 78

    def sizeHint(self, _option, _index: QModelIndex) -> QSize:  # noqa: N802 - Qt naming
        return QSize(100, self.HEIGHT)

    def paint(self, painter: QPainter, option, index: QModelIndex) -> None:
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(option.rect).adjusted(2, 2, -2, -2)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)
        if selected:
            painter.setBrush(QColor("#243a57"))
            painter.setPen(QPen(QColor(theme.ACCENT), 1))
            painter.drawRoundedRect(rect, 7, 7)
        elif hovered:
            painter.setBrush(QColor(theme.RAISED))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRoundedRect(rect, 7, 7)

        thumb_rect = QRectF(rect.left() + 8, rect.top() + (rect.height() - self.THUMB.height()) / 2,
                            self.THUMB.width(), self.THUMB.height())  # fmt: skip
        pixmap = cover_pixmap(str(index.data(THUMB_ROLE) or ""), self.THUMB.width(), self.THUMB.height())
        _rounded(painter, thumb_rect, 5, pixmap, "#0d0f12")

        left = int(thumb_rect.right()) + 10
        width = int(rect.right()) - left - 8
        title_font = QFont(option.font)
        title_font.setWeight(QFont.Weight.DemiBold)
        small = QFont(option.font)
        small.setPixelSize(12)

        painter.setFont(title_font)
        painter.setPen(QColor(theme.TEXT))
        title = QFontMetrics(title_font).elidedText(str(index.data(TITLE_ROLE) or ""), Qt.TextElideMode.ElideMiddle, width)
        painter.drawText(QRect(left, int(rect.top()) + 9, width, 18), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, title)

        painter.setFont(small)
        metrics = QFontMetrics(small)
        painter.setPen(QColor(theme.MUTED))
        meta = metrics.elidedText(str(index.data(META_ROLE) or ""), Qt.TextElideMode.ElideRight, width)
        painter.drawText(QRect(left, int(rect.top()) + 29, width, 16), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, meta)

        tone = str(index.data(TONE_ROLE) or "")
        painter.setPen(QColor(_TONES.get(tone, theme.MUTED)))
        status = metrics.elidedText(str(index.data(STATUS_ROLE) or ""), Qt.TextElideMode.ElideRight, width)
        painter.drawText(QRect(left, int(rect.top()) + 47, width, 16), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, status)

        progress = index.data(PROGRESS_ROLE)
        if isinstance(progress, float) and progress >= 0:
            bar = QRectF(left, rect.bottom() - 7, width, 3)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(theme.BORDER))
            painter.drawRoundedRect(bar, 1.5, 1.5)
            painter.setBrush(QColor(theme.ACCENT))
            painter.drawRoundedRect(QRectF(bar.left(), bar.top(), bar.width() * min(1.0, progress), bar.height()), 1.5, 1.5)
        painter.restore()


class SourceList(QListWidget):
    filesDropped = Signal(list)

    def __init__(self) -> None:
        super().__init__()
        self.setItemDelegate(SourceDelegate(self))
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setMouseTracking(True)
        self.setUniformItemSizes(True)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setAcceptDrops(True)
        self.setMinimumWidth(200)

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dragMoveEvent(self, event) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:  # noqa: N802
        paths = [url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()]
        if paths:
            event.acceptProposedAction()
            self.filesDropped.emit(paths)


class ClipDelegate(QStyledItemDelegate):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.thumb = QSize(160, 92)

    def set_aspect(self, canvas: tuple[int, int]) -> None:
        width, height = canvas
        if width >= height:
            self.thumb = QSize(160, max(60, round(160 * height / width)))
        else:
            self.thumb = QSize(max(60, round(160 * width / height)), 160)

    def cell(self) -> QSize:
        return QSize(self.thumb.width() + 12, self.thumb.height() + 34)

    def sizeHint(self, _option, _index: QModelIndex) -> QSize:  # noqa: N802
        return self.cell()

    def paint(self, painter: QPainter, option, index: QModelIndex) -> None:
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        cell = QRectF(option.rect).adjusted(2, 2, -2, -2)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)
        if selected:
            painter.setBrush(QColor("#243a57"))
            painter.setPen(QPen(QColor(theme.ACCENT), 1.2))
            painter.drawRoundedRect(cell, 7, 7)
        elif hovered:
            painter.setBrush(QColor(theme.RAISED))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRoundedRect(cell, 7, 7)

        thumb_rect = QRectF(cell.left() + 4, cell.top() + 4, self.thumb.width(), self.thumb.height())
        pixmap = cover_pixmap(str(index.data(THUMB_ROLE) or ""), self.thumb.width(), self.thumb.height())
        _rounded(painter, thumb_rect, 5, pixmap, "#0d0f12")

        ok = bool(index.data(OK_ROLE))
        text_rect = QRect(int(cell.left()) + 6, int(thumb_rect.bottom()) + 4, int(cell.width()) - 12, 20)
        small = QFont(option.font)
        small.setPixelSize(12)
        painter.setFont(small)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(theme.GOOD if ok else theme.BAD))
        painter.drawEllipse(QRectF(text_rect.left(), text_rect.center().y() - 3.5, 7, 7))
        painter.setPen(QColor(theme.TEXT))
        painter.drawText(text_rect.adjusted(13, 0, 0, 0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                         str(index.data(TITLE_ROLE) or ""))  # fmt: skip
        tag = str(index.data(META_ROLE) or "")
        if tag:
            painter.setPen(QColor(theme.FAINT))
            painter.drawText(text_rect, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, tag)
        painter.restore()


class ClipGrid(QListWidget):
    def __init__(self) -> None:
        super().__init__()
        self.delegate = ClipDelegate(self)
        self.setItemDelegate(self.delegate)
        self.setViewMode(QListView.ViewMode.IconMode)
        self.setResizeMode(QListView.ResizeMode.Adjust)
        self.setMovement(QListView.Movement.Static)
        self.setFlow(QListView.Flow.LeftToRight)
        self.setWrapping(True)
        self.setSpacing(4)
        self.setUniformItemSizes(True)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setMouseTracking(True)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.setMinimumHeight(150)
        self.empty_text = ""
        self.set_aspect((1344, 768))

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt naming
        super().paintEvent(event)
        if self.count() == 0 and self.empty_text:
            painter = QPainter(self.viewport())
            painter.setPen(QColor(theme.FAINT))
            painter.drawText(
                self.viewport().rect().adjusted(24, 0, -24, 0),
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                self.empty_text,
            )
            painter.end()

    def set_aspect(self, canvas: tuple[int, int]) -> None:
        self.delegate.set_aspect(canvas)
        self.setGridSize(self.delegate.cell() + QSize(4, 4))
        self.scheduleDelayedItemsLayout()
