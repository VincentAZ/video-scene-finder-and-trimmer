"""The application window: originals on the left, player and trimmed clips in the middle,
the scene search on the right."""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import QEvent, QFile, QSettings, QSize, Qt, QTimer, QUrl
from PySide6.QtGui import (
    QAction,
    QCloseEvent,
    QDesktopServices,
    QGuiApplication,
    QKeySequence,
    QShortcut,
    QStandardItem,
    QStandardItemModel,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .. import APP_NAME, h3rules, media, pipeline, trim
from ..awake import KeepAwake
from ..lmstudio import DEFAULT_MODELS_DIR, DEFAULT_URL, LMStudio, ModelEntry, VisionSession
from ..project import Clip, Project, Source
from . import theme
from .lists import (
    ID_ROLE,
    META_ROLE,
    OK_ROLE,
    PROGRESS_ROLE,
    STATUS_ROLE,
    THUMB_ROLE,
    TITLE_ROLE,
    TONE_ROLE,
    ClipGrid,
    SourceList,
)
from .player import PlayerPanel
from .timeline import ClipMark, Timeline
from .workers import JobWorker, ModelsWorker, ProbeWorker, ScanWorker

DEFAULT_DATASET = str(Path.home() / "Videos" / "minimax-h3-clips")
_VIDEO_FILTER = "Videos (" + " ".join(f"*{ext}" for ext in sorted(media.VIDEO_EXTS)) + ");;All files (*)"


def _panel() -> QFrame:
    frame = QFrame()
    frame.setObjectName("panel")
    return frame


def _label(text: str, name: str = "") -> QLabel:
    label = QLabel(text)
    if name:
        label.setObjectName(name)
    return label


def _restyle(widget: QWidget, name: str) -> None:
    """Switch a widget's stylesheet identity (used for good/warn/bad text colours)."""
    if widget.objectName() != name:
        widget.setObjectName(name)
        widget.style().unpolish(widget)
        widget.style().polish(widget)


class ConnectionDialog(QDialog):
    def __init__(self, parent: QWidget, models_dir: str, url: str) -> None:
        super().__init__(parent)
        self.setWindowTitle("LM Studio")
        self.setMinimumWidth(520)
        self.folder = QLineEdit(models_dir)
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        row = QHBoxLayout()
        row.addWidget(self.folder, 1)
        row.addWidget(browse)
        self.url = QLineEdit(url)
        form = QFormLayout()
        form.addRow("Models folder", row)
        form.addRow("Server address", self.url)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(_label("Vision models from this folder are loaded through LM Studio's local server.", "faint"))
        layout.addWidget(buttons)

    def _browse(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "LM Studio models folder", self.folder.text())
        if chosen:
            self.folder.setText(chosen)


class MainWindow(QMainWindow):
    def __init__(self, dataset_dir: str | None = None) -> None:
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.setAcceptDrops(True)
        self.store = QSettings("scenetrim", "scenetrim")
        geometry = self.store.value("geometry")
        if geometry is None or not self.restoreGeometry(geometry):
            # Size for the largest display; the desktop decides which one the window opens on.
            rooms = [screen.availableGeometry().size() for screen in QGuiApplication.screens()]
            room = max(rooms, key=lambda size: size.width() * size.height(), default=QSize(1600, 1000))
            self.resize(min(1720, room.width() - 60), min(1120, room.height() - 80))
        self.models_dir = str(self.store.value("models_dir", DEFAULT_MODELS_DIR))
        self.server_url = str(self.store.value("server_url", DEFAULT_URL))
        self.project = Project(dataset_dir or str(self.store.value("dataset_dir", DEFAULT_DATASET)))

        self.models: list[ModelEntry] = []
        self.scan: ScanWorker | None = None
        self.scan_queue: list[str] = []
        self.scan_stage: dict[str, tuple[str, float]] = {}
        self._scan_total = 0
        self._scan_done = 0
        self.awake = KeepAwake(APP_NAME)  # no sleep while a search runs with nobody at the desk
        self._applying_output = False
        self.threads: list = []  # keeps short-lived workers alive until they finish
        self.current_source: str = ""
        self._loading = False  # True while widgets are being filled from the project
        self._folder_stamp = 0
        self._caption_file = ""
        self._caption_timer = QTimer(self)
        self._caption_timer.setSingleShot(True)
        self._caption_timer.setInterval(600)
        self._caption_timer.timeout.connect(self._save_caption)

        self._build()
        self._build_menu()
        self._shortcuts()
        self._load_project()
        self.refresh_models()

    # =========================================================================================
    # Construction

    def _build(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 6)
        root.setSpacing(8)

        # Output folder bar
        bar = QHBoxLayout()
        bar.setSpacing(8)
        bar.addWidget(_label("Output folder", "fieldLabel"))
        self.output_edit = QLineEdit()
        self.output_edit.setPlaceholderText("Where the trimmed clips go, e.g. ~/Videos/my-clips")
        self.output_edit.setToolTip(
            "Trimmed clips and their captions are written to this folder; point Unsloth at it.\n"
            "Type or paste any path and press Enter (it is created if it does not exist), or use Browse.\n"
            "Your videos and settings come along to a new folder."
        )
        self.output_edit.returnPressed.connect(self._output_typed)
        self.output_edit.installEventFilter(self)
        bar.addWidget(self.output_edit, 1)
        self.dataset_summary = _label("", "subtle")
        bar.addWidget(self.dataset_summary)
        change = QPushButton("Browse…")
        change.setToolTip("Choose the folder the trimmed clips are written to")
        change.clicked.connect(self.change_dataset)
        open_folder = QPushButton("Open folder")
        open_folder.clicked.connect(self.open_dataset)
        bar.addWidget(change)
        bar.addWidget(open_folder)
        root.addLayout(bar)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(self._build_sources())
        splitter.addWidget(self._build_centre())
        splitter.addWidget(self._build_search())
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([320, 1040, 360])
        root.addWidget(splitter, 1)
        self.statusBar().setSizeGripEnabled(False)
        self.rules = theme.ElidedLabel("")
        self.rules.setObjectName("faint")
        self.rules.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.statusBar().addPermanentWidget(self.rules, 1)

    def _build_sources(self) -> QWidget:
        panel = _panel()
        panel.setMinimumWidth(240)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)
        head = QHBoxLayout()
        head.addWidget(_label("Original videos", "heading"))
        head.addStretch(1)
        self.source_count = _label("", "subtle")
        head.addWidget(self.source_count)
        layout.addLayout(head)
        buttons = QHBoxLayout()
        add_files = QPushButton("  Add videos")
        add_files.setIcon(theme.icon("plus"))
        add_files.clicked.connect(self.add_files)
        add_folder = QPushButton("  Add folder")
        add_folder.setIcon(theme.icon("folder"))
        add_folder.clicked.connect(self.add_folder)
        for button in (add_files, add_folder):
            button.setObjectName("compact")
            button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        buttons.addWidget(add_files)
        buttons.addWidget(add_folder)
        layout.addLayout(buttons)
        self.source_list = SourceList()
        self.source_list.currentItemChanged.connect(self._on_source_changed)
        self.source_list.customContextMenuRequested.connect(self._source_menu)
        self.source_list.filesDropped.connect(self.add_paths)
        layout.addWidget(self.source_list, 1)
        self.source_hint = _label("Add videos or drop them here.\nNothing is changed in the originals.", "faint")
        self.source_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.source_hint.setWordWrap(True)
        layout.addWidget(self.source_hint)
        return panel

    def _build_centre(self) -> QWidget:
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.setChildrenCollapsible(False)

        top = _panel()
        top_layout = QVBoxLayout(top)
        top_layout.setContentsMargins(12, 10, 12, 8)
        top_layout.setSpacing(6)
        self.player = PlayerPanel()
        self.timeline = Timeline()
        top_layout.addWidget(self.player, 1)
        top_layout.addWidget(self.timeline)
        legend = QHBoxLayout()
        legend.setSpacing(14)
        for colour, text in ((theme.SCENE, "matched scene"), (theme.CLIP, "trimmed clip"), ("#3b414d", "shot cut")):
            dot = QLabel()
            dot.setFixedSize(10, 10)
            dot.setStyleSheet(f"background: {colour}; border-radius: 2px;")
            item = QHBoxLayout()
            item.setSpacing(5)
            item.addWidget(dot)
            item.addWidget(_label(text, "faint"))
            legend.addLayout(item)
        self.crop_note = theme.ElidedLabel("")
        self.crop_note.setObjectName("faint")
        self.crop_note.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        legend.addWidget(self.crop_note, 1)
        top_layout.addLayout(legend)
        self.player.positionChanged.connect(self.timeline.set_position)
        self.player.clipFromHere.connect(self.clip_from_here)
        self.player.backToOriginal.connect(self._back_to_original)
        self.timeline.seekRequested.connect(self._seek_original)
        self.timeline.clipActivated.connect(self._select_clip)

        bottom = _panel()
        bottom_layout = QVBoxLayout(bottom)
        bottom_layout.setContentsMargins(12, 10, 12, 10)
        bottom_layout.setSpacing(6)
        head = QHBoxLayout()
        self.clips_title = _label("Trimmed clips", "heading")
        self.clips_subtitle = theme.ElidedLabel("", Qt.TextElideMode.ElideMiddle)
        self.clips_subtitle.setObjectName("subtle")
        head.addWidget(self.clips_title)
        head.addSpacing(8)
        head.addWidget(self.clips_subtitle, 1)
        self.delete_button = QPushButton("  Delete")
        self.delete_button.setObjectName("danger")
        self.delete_button.setIcon(theme.icon("trash"))
        self.delete_button.setToolTip("Move the selected clips (and their captions) to the trash (Del)")
        self.delete_button.clicked.connect(self.delete_selected_clips)
        head.addWidget(self.delete_button)
        bottom_layout.addLayout(head)
        self.clip_grid = ClipGrid()
        self.clip_grid.itemSelectionChanged.connect(self._on_clip_selection)
        self.clip_grid.customContextMenuRequested.connect(self._clip_menu)
        bottom_layout.addWidget(self.clip_grid, 1)

        caption_row = QHBoxLayout()
        caption_row.setSpacing(8)
        caption_side = QVBoxLayout()
        caption_side.setSpacing(2)
        caption_head = QHBoxLayout()
        caption_head.addWidget(_label("Caption", "fieldLabel"))
        self.check_label = theme.ElidedLabel("")
        self.check_label.setObjectName("faint")
        self.check_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        caption_head.addWidget(self.check_label, 1)
        caption_side.addLayout(caption_head)
        self.caption_edit = QPlainTextEdit()
        self.caption_edit.setPlaceholderText("Select a clip to read or edit its caption (saved as a .txt beside the clip)")
        self.caption_edit.setFixedHeight(52)
        self.caption_edit.setTabChangesFocus(True)
        self.caption_edit.textChanged.connect(self._caption_changed)
        caption_side.addWidget(self.caption_edit)
        caption_row.addLayout(caption_side, 1)
        self.ai_caption_button = QPushButton("  AI caption")
        self.ai_caption_button.setIcon(theme.icon("spark"))
        self.ai_caption_button.setToolTip("Let the vision model describe the selected clips and write that as their captions")
        self.ai_caption_button.clicked.connect(self.ai_caption_selected)
        caption_row.addWidget(self.ai_caption_button, 0, Qt.AlignmentFlag.AlignBottom)
        bottom_layout.addLayout(caption_row)

        splitter.addWidget(top)
        splitter.addWidget(bottom)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([600, 400])
        return splitter

    def _build_search(self) -> QWidget:
        panel = _panel()
        panel.setMinimumWidth(288)
        panel.setMaximumWidth(440)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(10, 10, 10, 12)
        layout.setSpacing(6)

        layout.addWidget(_label("Find scenes", "heading"))
        layout.addWidget(_label("Scene description", "fieldLabel"))
        self.description = QPlainTextEdit()
        self.description.setPlaceholderText("What to look for, e.g. people in a park")
        self.description.setFixedHeight(54)
        self.description.setTabChangesFocus(True)
        layout.addWidget(self.description)

        layout.addSpacing(2)
        layout.addWidget(_label("Vision model (LM Studio models folder)", "fieldLabel"))
        model_row = QHBoxLayout()
        model_row.setSpacing(4)
        self.model_combo = QComboBox()
        self.model_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.model_combo.setMinimumContentsLength(18)
        self.model_combo.setMaxVisibleItems(24)
        refresh = QToolButton()
        refresh.setIcon(theme.icon("refresh"))
        refresh.setToolTip("Re-read the models folder")
        refresh.clicked.connect(self.refresh_models)
        model_row.addWidget(self.model_combo, 1)
        model_row.addWidget(refresh)
        layout.addLayout(model_row)
        self.model_status = _label("Reading the models folder…", "faint")
        self.model_status.setWordWrap(True)
        layout.addWidget(self.model_status)

        layout.addSpacing(2)
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(5)
        grid.setColumnStretch(1, 1)

        self.interval = QDoubleSpinBox()
        self.interval.setRange(0.25, 30.0)
        self.interval.setSingleStep(0.25)
        self.interval.setDecimals(2)
        self.interval.setSuffix(" s")
        self.interval.setToolTip("How often a frame is shown to the model. Smaller finds short moments, larger is faster.")
        self.min_confidence = QSpinBox()
        self.min_confidence.setRange(0, 100)
        self.min_confidence.setSingleStep(5)
        self.min_confidence.setSuffix(" %")
        self.min_confidence.setToolTip("A frame counts as a match only when the model is at least this sure.")
        self.max_per_scene = QSpinBox()
        self.max_per_scene.setRange(0, 999)
        self.max_per_scene.setSpecialValueText("All")
        self.max_per_scene.setToolTip(
            "A scene is cut into back-to-back clips, because Unsloth only trains the first 0.92 s of each.\n"
            "Limit how many are kept per scene (spread evenly), or keep all."
        )
        self.gap = QDoubleSpinBox()
        self.gap.setRange(0.0, 60.0)
        self.gap.setSingleStep(0.5)
        self.gap.setDecimals(1)
        self.gap.setSuffix(" s")
        self.gap.setToolTip("Leave this much of the scene unused between one clip and the next.")
        self.aspect = QComboBox()
        for name, _w, _h in h3rules.ASPECT_PRESETS:
            width, height = h3rules.preset_canvas(name)
            self.aspect.addItem(f"{name}  ·  {width}×{height}", name)
        self.aspect.setToolTip(
            "Unsloth crops every clip onto one canvas with a 768 px short edge, taken from the first clip.\n"
            "Clips are written at exactly that size, so what you see is what trains."
        )
        self.silence = QSpinBox()
        self.silence.setRange(-80, -20)
        self.silence.setSuffix(" dB")
        self.silence.setToolTip("Stretches whose sound never rises above this level are skipped.\nUnsloth itself refuses clips below -80 dB.")
        self.caption_mode = QComboBox()
        self.caption_mode.addItem("Scene description", "description")
        self.caption_mode.addItem("AI caption per clip", "ai")
        self.caption_mode.setToolTip("Unsloth needs a caption for every clip; each is saved as a .txt beside its clip.")
        self.caption_prefix = QLineEdit()
        self.caption_prefix.setPlaceholderText("optional")
        self.caption_prefix.setToolTip("Text put in front of every caption.")

        rows = (
            ("Check a frame every", self.interval),
            ("Minimum confidence", self.min_confidence),
            ("Clips per scene", self.max_per_scene),
            ("Gap between clips", self.gap),
            ("Clip shape", self.aspect),
            ("Skip sound below", self.silence),
            ("Captions", self.caption_mode),
            ("Caption prefix", self.caption_prefix),
        )
        for row, (text, widget) in enumerate(rows):
            grid.addWidget(_label(text, "fieldLabel"), row, 0)
            widget.setMinimumWidth(116)
            grid.addWidget(widget, row, 1)
        layout.addLayout(grid)
        self.unload_after = QCheckBox("Unload the model when finished")
        self.unload_after.setToolTip("Frees the GPU memory again once the search is done (only if this app loaded the model).")
        layout.addWidget(self.unload_after)

        layout.addSpacing(4)
        self.find_selected = QPushButton("Find && trim: selected")
        self.find_selected.setObjectName("primary")
        self.find_selected.setMinimumHeight(34)
        self.find_selected.clicked.connect(lambda: self.start_scan(all_sources=False))
        self.find_all = QPushButton("All videos")
        self.find_all.setToolTip(
            "Search every video in the list, one after another, without further questions.\n"
            "You can leave it running: the computer is kept awake, a video that fails is skipped and marked,\n"
            "and if the run is stopped or the app is closed, pressing this again carries on where it was."
        )
        self.find_all.setMinimumHeight(34)
        self.find_all.clicked.connect(lambda: self.start_scan(all_sources=True))
        self.stop_button = QPushButton("Stop")
        self.stop_button.setObjectName("danger")
        self.stop_button.setMinimumHeight(34)
        self.stop_button.clicked.connect(self.stop_scan)
        self.stop_button.hide()
        run_row = QHBoxLayout()
        run_row.setSpacing(6)
        run_row.addWidget(self.find_selected, 2)
        run_row.addWidget(self.find_all, 1)
        run_row.addWidget(self.stop_button, 1)
        layout.addLayout(run_row)

        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(8)
        layout.addWidget(self.progress)
        self.stage_label = _label("", "subtle")
        self.stage_label.setWordWrap(True)
        layout.addWidget(self.stage_label)

        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(3000)
        self.log_view.setMinimumHeight(80)
        self.log_view.setPlaceholderText("Progress appears here.")
        self.log_view.setStyleSheet(f"font-family: monospace; font-size: 11px; color: {theme.MUTED};")
        layout.addWidget(self.log_view, 1)

        self.aspect.activated.connect(self._aspect_picked)
        self.model_combo.activated.connect(self._model_picked)
        self._form_widgets = [
            self.description, self.model_combo, self.interval, self.min_confidence, self.max_per_scene, self.gap,
            self.aspect, self.silence, self.caption_mode, self.caption_prefix, self.unload_after,
        ]  # fmt: skip
        return panel

    def _build_menu(self) -> None:
        menu = self.menuBar()
        file_menu = menu.addMenu("&File")
        self._action(file_menu, "Add videos…", self.add_files, "Ctrl+O")
        self._action(file_menu, "Add folder…", self.add_folder, "Ctrl+Shift+O")
        file_menu.addSeparator()
        self._action(file_menu, "Change output folder…", self.change_dataset)
        self._action(file_menu, "Open output folder", self.open_dataset)
        file_menu.addSeparator()
        self._action(file_menu, "Quit", self.close, "Ctrl+Q")
        clips_menu = menu.addMenu("&Clips")
        self._action(clips_menu, "Clip from the current frame", lambda: self.clip_from_here(self.player.current_time()))
        self._action(clips_menu, "AI caption for selected clips", self.ai_caption_selected)
        self._action(clips_menu, "Delete selected clips", self.delete_selected_clips)
        clips_menu.addSeparator()
        self._action(clips_menu, "Check every clip against Unsloth's rules", self.recheck_all)
        settings_menu = menu.addMenu("&Settings")
        self._action(settings_menu, "LM Studio folder and server…", self.edit_connection)

    def _action(self, menu: QMenu, text: str, slot, shortcut: str = "") -> QAction:
        action = QAction(text, self)
        if shortcut:
            action.setShortcut(QKeySequence(shortcut))
        action.triggered.connect(lambda _checked=False: slot())
        menu.addAction(action)
        return action

    def _shortcuts(self) -> None:
        for key, slot in (
            (Qt.Key.Key_Space, self.player.toggle_play),
            (Qt.Key.Key_Left, lambda: self.player.step(-1)),
            (Qt.Key.Key_Right, lambda: self.player.step(1)),
            (Qt.Key.Key_C, lambda: self.clip_from_here(self.player.current_time())),
            (Qt.Key.Key_Delete, self.delete_selected_clips),
        ):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
            shortcut.activated.connect(slot)

    # =========================================================================================
    # Project <-> widgets

    def _load_project(self) -> None:
        self._loading = True
        settings = self.project.settings
        self.output_edit.setText(theme.short_path(self.project.dataset_dir))
        self.output_edit.setCursorPosition(0)
        self.description.setPlainText(str(settings.get("description") or ""))
        self.interval.setValue(float(settings.get("interval") or 1.0))
        self.min_confidence.setValue(int(settings.get("min_confidence") or 0))
        self.max_per_scene.setValue(int(settings.get("max_per_scene") or 0))
        self.gap.setValue(float(settings.get("gap") or 0.0))
        self.silence.setValue(int(round(float(settings.get("silence_db") or -60))))
        self._set_combo(self.aspect, str(settings.get("aspect") or "16:9"))
        self._set_combo(self.caption_mode, str(settings.get("caption_mode") or "description"))
        self.caption_prefix.setText(str(settings.get("caption_prefix") or ""))
        self.unload_after.setChecked(bool(settings.get("unload_after", True)))
        self._loading = False

        self.current_source = ""
        self.player.clear()
        self.timeline.clear()
        self.clip_grid.clear()
        self.source_list.clear()
        for source in self.project.sources.values():
            self._add_source_item(source)
        self._apply_canvas()
        self._update_counts()
        unprobed = [s.id for s in self.project.sources.values() if s.info is None and not s.error and not s.missing]
        if unprobed:
            self._start_probe(unprobed)
        if self.source_list.count():
            self.source_list.setCurrentRow(0)
        else:
            self._show_clips_for(None)
        self._select_saved_model()
        self._folder_stamp = self._dataset_stamp()

    def _dataset_stamp(self) -> int:
        try:
            return self.project.dataset_dir.stat().st_mtime_ns
        except OSError:
            return 0

    def _sync_with_folder(self) -> None:
        """Pick up clips that were deleted or added in the file manager while the app was open."""
        stamp = self._dataset_stamp()
        if stamp == self._folder_stamp or self.scan is not None:
            return
        self._folder_stamp = stamp
        self._flush_caption()
        before = {clip.file for clip in self.project.clips}
        self.project.reconcile()
        if {clip.file for clip in self.project.clips} == before:
            return
        self._show_clips_for(self.project.sources.get(self.current_source))
        self._refresh_timeline()
        for source_id in self.project.sources:
            self._refresh_source_item(source_id)
        self._update_counts()
        if self.player.mode == "clip":
            self._back_to_original()

    def changeEvent(self, event) -> None:  # noqa: N802 - Qt naming
        super().changeEvent(event)
        if event.type() == QEvent.Type.ActivationChange and self.isActiveWindow() and hasattr(self, "project"):
            self._sync_with_folder()

    @staticmethod
    def _set_combo(combo: QComboBox, data: str) -> None:
        index = combo.findData(data)
        if index >= 0:
            combo.setCurrentIndex(index)

    def _collect_settings(self) -> None:
        """Copy the form into the project's settings."""
        settings = self.project.settings
        settings["description"] = self.description.toPlainText().strip()
        settings["interval"] = float(self.interval.value())
        settings["min_confidence"] = int(self.min_confidence.value())
        settings["max_per_scene"] = int(self.max_per_scene.value())
        settings["gap"] = float(self.gap.value())
        settings["silence_db"] = float(self.silence.value())
        settings["aspect"] = str(self.aspect.currentData())
        settings["caption_mode"] = str(self.caption_mode.currentData())
        settings["caption_prefix"] = self.caption_prefix.text().strip()
        settings["unload_after"] = bool(self.unload_after.isChecked())
        entry = self._chosen_model()
        if entry is not None:
            settings["model"] = entry.rel_path

    def _save_project(self) -> None:
        try:
            self.project.save()
        except OSError as exc:
            self.statusBar().showMessage(f"Could not save the project: {exc}", 8000)

    def _apply_canvas(self) -> None:
        width, height = self.project.canvas
        self.clip_grid.set_aspect((width, height))
        self.player.set_canvas((width, height))
        self.crop_note.setText(f"Dashed frame: the {width}×{height} centre crop that trains")
        self.rules.setText(
            f"Unsloth MiniMax-H3 rules applied to every clip: {h3rules.EXPORT_FRAMES} frames at {h3rules.FPS} fps "
            f"(first {h3rules.TRAIN_FRAMES} train) · {width}×{height} centre crop · sound throughout · "
            "never across a shot cut · .txt caption  "
        )

    def _update_counts(self) -> None:
        total, ok, captioned = self.project.counts()
        self.source_count.setText(str(len(self.project.sources)) if self.project.sources else "")
        self.source_hint.setVisible(not self.project.sources)
        if not total:
            self.dataset_summary.setText("no clips yet")
            _restyle(self.dataset_summary, "subtle")
            return
        parts = [f"{total} clip{'s' if total != 1 else ''}"]
        parts.append("all pass Unsloth's checks" if ok == total else f"{total - ok} fail the checks")
        if captioned != total:
            parts.append(f"{total - captioned} without caption")
        self.dataset_summary.setText(" · ".join(parts))
        _restyle(self.dataset_summary, "good" if ok == total and captioned == total else "warn")

    # =========================================================================================
    # Sources

    def _source_item(self, source_id: str) -> QListWidgetItem | None:
        for row in range(self.source_list.count()):
            item = self.source_list.item(row)
            if item.data(ID_ROLE) == source_id:
                return item
        return None

    def _add_source_item(self, source: Source) -> None:
        item = QListWidgetItem()
        item.setData(ID_ROLE, source.id)
        item.setSizeHint(QSize(100, 78))  # narrower than any viewport, so rows take the list's width
        self.source_list.addItem(item)
        self._refresh_source_item(source.id)

    def _refresh_source_item(self, source_id: str) -> None:
        item = self._source_item(source_id)
        source = self.project.sources.get(source_id)
        if item is None or source is None:
            return
        info = source.info
        item.setData(TITLE_ROLE, source.name)
        item.setData(THUMB_ROLE, str(self.project.source_thumb(source_id)))
        progress = -1.0
        if info is not None:
            meta = f"{pipeline.fmt_time(info.duration)[:-3]} · {info.width}×{info.height} · {info.fps:.3g} fps"
            if not info.has_audio:
                meta += " · no sound"
        else:
            meta = ""
        clips = self.project.clips_of(source_id)
        record = source.scanned
        unfinished = bool(record) and record.get("complete") is False  # stopped, or the app went away
        if source.missing:
            status, tone = "File not found", "bad"
        elif source.error:
            status, tone = f"Cannot be read: {source.error}", "bad"
        elif info is None:
            status, tone = "Reading…", "busy"
        elif source_id in self.scan_stage:
            status, progress = self.scan_stage[source_id]
            tone = "busy"
        elif source_id in self.scan_queue:
            status, tone = "Waiting to be searched", "busy"
        elif info.unusable_reason():
            status, tone = info.unusable_label(), "warn"
        elif record.get("failed"):
            status, tone = str(record.get("note") or "The search failed"), "bad"
        elif clips:
            scenes = len(source.scenes)
            status = f"{len(clips)} clip{'s' if len(clips) != 1 else ''}"
            if unfinished:
                status += " so far · search not finished"
            elif scenes:
                status += f" from {scenes} scene{'s' if scenes != 1 else ''}"
            tone = "warn" if unfinished else "good"
        elif unfinished:
            status, tone = "Search not finished", "warn"
        elif record:
            status, tone = str(record.get("note") or "No matching scene found"), ""
        else:
            status, tone = "Not searched yet", ""
        item.setData(META_ROLE, meta)
        item.setData(STATUS_ROLE, status)
        item.setData(TONE_ROLE, tone)
        item.setData(PROGRESS_ROLE, float(progress))
        detail = info.unusable_reason() if info is not None and info.unusable_reason() else status
        item.setToolTip(f"{source.path}\n{meta}\n{detail}".replace("\n\n", "\n"))

    def add_files(self) -> None:
        start = str(self.store.value("last_video_dir", str(Path.home() / "Videos")))
        paths, _ = QFileDialog.getOpenFileNames(self, "Add videos", start, _VIDEO_FILTER)
        if paths:
            self.store.setValue("last_video_dir", str(Path(paths[0]).parent))
            self.add_paths(paths)

    def add_folder(self) -> None:
        start = str(self.store.value("last_video_dir", str(Path.home() / "Videos")))
        folder = QFileDialog.getExistingDirectory(self, "Add a folder of videos", start)
        if folder:
            self.store.setValue("last_video_dir", folder)
            self.add_paths([folder])

    def add_paths(self, paths: list[str]) -> None:
        files: list[str] = []
        for path in paths:
            if os.path.isdir(path):
                files.extend(media.find_videos(path))
            elif media.is_video_file(path):
                files.append(path)
        dataset = self.project.dataset_dir.resolve()
        new_ids: list[str] = []
        for path in files:
            if Path(path).resolve().parent == dataset:
                continue  # a trimmed clip is not an original
            source, is_new = self.project.add_source(path)
            if is_new:
                self._add_source_item(source)
                new_ids.append(source.id)
        if not new_ids:
            self.statusBar().showMessage("No new videos to add." if files else "No video files found.", 5000)
            return
        self._save_project()
        self._update_counts()
        self._start_probe(new_ids)
        if not self.current_source:
            self.source_list.setCurrentRow(0)
        self.statusBar().showMessage(f"Added {len(new_ids)} video(s).", 5000)

    def _start_probe(self, source_ids: list[str]) -> None:
        worker = ProbeWorker(self.project, source_ids)
        worker.probed.connect(self._on_probed)
        self._keep(worker)
        worker.start()

    def _keep(self, worker) -> None:
        self.threads.append(worker)
        worker.finished.connect(lambda w=worker: self.threads.remove(w) if w in self.threads else None)

    def _on_probed(self, source_id: str) -> None:
        self._refresh_source_item(source_id)
        source = self.project.sources.get(source_id)
        if source is None or source.info is None:
            return
        # The first usable video decides the dataset's shape, until the user picks one.
        if not self.project.settings.get("aspect_chosen") and not self.project.clips and not source.info.unusable_reason():
            usable = [s for s in self.project.sources.values() if s.info and not s.info.unusable_reason()]
            if usable and usable[0].id == source_id:
                preset = h3rules.closest_preset(source.info.width, source.info.height)
                if preset != self.project.settings.get("aspect"):
                    self.project.settings["aspect"] = preset
                    self._set_combo(self.aspect, preset)
                    self._apply_canvas()
        if source_id == self.current_source:
            self._show_source(source_id)

    def _on_source_changed(self, current: QListWidgetItem | None, _previous=None) -> None:
        source_id = current.data(ID_ROLE) if current is not None else ""
        if source_id != self.current_source:
            self._show_source(source_id or "")

    def _show_source(self, source_id: str) -> None:
        self._flush_caption()
        self.current_source = source_id
        source = self.project.sources.get(source_id)
        if source is None:
            self.player.clear()
            self.timeline.clear()
            self._show_clips_for(None)
            return
        self._show_clips_for(source)
        self._refresh_timeline()
        self._show_original(source, None)

    def _show_original(self, source: Source, seek: float | None) -> None:
        info = source.info
        if info is None or source.missing:
            self.player.clear()
            self.player.title.setText(source.name)
            self.player.detail.setText(source.error or ("file not found" if source.missing else "reading…"))
            return
        detail = f"original · {info.width}×{info.height} · {info.fps:.3g} fps"
        self.player.show_original(
            source.path, source.name, detail, info.fps, self.project.canvas, seek,
            clip_enabled=not info.unusable_reason(),
        )  # fmt: skip
        self.timeline.set_selected({item.data(ID_ROLE) for item in self.clip_grid.selectedItems()})

    def _refresh_timeline(self) -> None:
        source = self.project.sources.get(self.current_source)
        if source is None or source.info is None:
            self.timeline.clear()
            return
        marks = [ClipMark(c.file, c.start, c.length, c.ok) for c in self.project.clips_of(source.id)]
        cuts = source.cuts if source.cuts and source.cuts_stamp == source.info.stamp else []
        self.timeline.set_data(source.info.duration, cuts, source.scenes, marks)

    def _source_menu(self, pos) -> None:
        item = self.source_list.itemAt(pos)
        if item is None:
            return
        menu = QMenu(self)
        chosen = [i.data(ID_ROLE) for i in self.source_list.selectedItems()] or [item.data(ID_ROLE)]
        find = menu.addAction("Find && trim in the selected video(s)")
        find.setEnabled(self.scan is None)
        reveal = menu.addAction("Show the file in its folder")
        menu.addSeparator()
        remove = menu.addAction("Remove from the list…")
        remove.setEnabled(self.scan is None)
        picked = menu.exec(self.source_list.viewport().mapToGlobal(pos))
        if picked is find:
            self.start_scan(all_sources=False)
        elif picked is reveal:
            source = self.project.sources.get(item.data(ID_ROLE))
            if source is not None:
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(source.path).parent)))
        elif picked is remove:
            self.remove_sources(chosen)

    def remove_sources(self, source_ids: list[str]) -> None:
        clip_count = sum(len(self.project.clips_of(source_id)) for source_id in source_ids)
        delete_clips = False
        if clip_count:
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Question)
            box.setWindowTitle("Remove videos")
            box.setText(f"Remove {len(source_ids)} video(s) from the list?")
            box.setInformativeText(
                f"{clip_count} clip(s) were trimmed from them. The original files are never touched."
            )
            keep = box.addButton("Keep the clips", QMessageBox.ButtonRole.AcceptRole)
            drop = box.addButton("Delete the clips too", QMessageBox.ButtonRole.DestructiveRole)
            box.addButton(QMessageBox.StandardButton.Cancel)
            box.exec()
            if box.clickedButton() not in (keep, drop):
                return
            delete_clips = box.clickedButton() is drop
        self.player.clear()
        for source_id in source_ids:
            self.project.remove_source(source_id, delete_clips)
            item = self._source_item(source_id)
            if item is not None:
                self.source_list.takeItem(self.source_list.row(item))
        self.current_source = ""
        self._save_project()
        self._update_counts()
        current = self.source_list.currentItem()
        self._show_source(current.data(ID_ROLE) if current is not None else "")

    # =========================================================================================
    # Clips

    def _clip_item(self, file: str) -> QListWidgetItem | None:
        for row in range(self.clip_grid.count()):
            item = self.clip_grid.item(row)
            if item.data(ID_ROLE) == file:
                return item
        return None

    def _fill_clip_item(self, item: QListWidgetItem, clip: Clip) -> None:
        item.setData(ID_ROLE, clip.file)
        item.setData(TITLE_ROLE, pipeline.fmt_time(clip.start))
        item.setData(META_ROLE, "manual" if clip.origin == "manual" else "")
        item.setData(THUMB_ROLE, str(self.project.clip_thumb(clip)))
        item.setData(OK_ROLE, clip.ok)
        item.setToolTip(f"{clip.file}\n{clip.caption}\n{clip.check}")

    def _show_clips_for(self, source: Source | None) -> None:
        self.clip_grid.blockSignals(True)
        self.clip_grid.clear()
        clips = self.project.clips_of(source.id) if source is not None else []
        for clip in clips:
            item = QListWidgetItem()
            self._fill_clip_item(item, clip)
            self.clip_grid.addItem(item)
        self.clip_grid.blockSignals(False)
        self._update_clip_header()
        self._on_clip_selection()

    def _update_clip_header(self) -> None:
        source = self.project.sources.get(self.current_source)
        if source is None:
            self.clips_subtitle.setText("")
            self.clip_grid.empty_text = "Select an original video to see the clips trimmed from it."
            self.clip_grid.viewport().update()
            return
        self.clip_grid.empty_text = (
            "No clips from this video yet.\n\n"
            "Describe a scene and press “Find & trim”, or pause on a frame and press “Clip from here”."
        )
        self.clip_grid.viewport().update()
        count = self.clip_grid.count()
        if count:
            self.clips_subtitle.setText(f"{count} from {source.name}")
        else:
            self.clips_subtitle.setText(f"none yet from {source.name}")

    def _insert_clip(self, clip: Clip, select: bool = False) -> None:
        """Add (or refresh) a clip's card, keeping the grid in time order."""
        if clip.source_id != self.current_source:
            return
        existing = self._clip_item(clip.file)
        if existing is not None:
            self._fill_clip_item(existing, clip)
            item = existing
        else:
            row = 0
            while row < self.clip_grid.count():
                other = self.project.find_clip(self.clip_grid.item(row).data(ID_ROLE))
                if other is not None and other.start > clip.start:
                    break
                row += 1
            item = QListWidgetItem()
            self._fill_clip_item(item, clip)
            self.clip_grid.insertItem(row, item)
        self._update_clip_header()
        if select:
            self.clip_grid.clearSelection()
            item.setSelected(True)
            self.clip_grid.setCurrentItem(item)
            self.clip_grid.scrollToItem(item)

    def _selected_clips(self) -> list[Clip]:
        clips = [self.project.find_clip(item.data(ID_ROLE)) for item in self.clip_grid.selectedItems()]
        return sorted((c for c in clips if c is not None), key=lambda c: c.start)

    def _on_clip_selection(self) -> None:
        self._flush_caption()
        clips = self._selected_clips()
        self.timeline.set_selected({clip.file for clip in clips})
        self.delete_button.setEnabled(bool(clips))
        self.ai_caption_button.setEnabled(bool(clips) and self.scan is None)
        self._loading = True
        if len(clips) == 1:
            clip = clips[0]
            self._caption_file = clip.file
            self.caption_edit.setEnabled(True)
            self.caption_edit.setPlainText(clip.caption)
            verdict = ("Passes Unsloth's checks: " if clip.ok else "Unsloth would refuse it: ") + clip.check
            self.check_label.setText(verdict)
            _restyle(self.check_label, "faint" if clip.ok else "bad")
            path = self.project.clip_path(clip)
            if path.is_file():
                detail = f"trimmed clip · {pipeline.fmt_time(clip.start)} in the original"
                self.player.show_clip(str(path), clip.file, detail, clip.start)
        else:
            self._caption_file = ""
            self.caption_edit.setPlainText("")
            self.caption_edit.setEnabled(False)
            self.check_label.setText(f"{len(clips)} clips selected" if clips else "")
            _restyle(self.check_label, "faint")
        self._loading = False

    def _select_clip(self, file: str) -> None:
        item = self._clip_item(file)
        if item is not None:
            self.clip_grid.clearSelection()
            item.setSelected(True)
            self.clip_grid.setCurrentItem(item)
            self.clip_grid.scrollToItem(item)

    def _back_to_original(self) -> None:
        source = self.project.sources.get(self.current_source)
        if source is None:
            return
        clips = self._selected_clips()
        seek = clips[0].start if clips else None
        self._show_original(source, seek)

    def _seek_original(self, seconds: float) -> None:
        source = self.project.sources.get(self.current_source)
        if source is None:
            return
        if self.player.mode != "original":
            self._show_original(source, seconds)
        else:
            self.player.seek(seconds)

    def _clip_menu(self, pos) -> None:
        item = self.clip_grid.itemAt(pos)
        if item is None:
            return
        menu = QMenu(self)
        show = menu.addAction("Show this moment in the original")
        reveal = menu.addAction("Show the clip file in its folder")
        caption = menu.addAction("AI caption")
        caption.setEnabled(self.scan is None)
        menu.addSeparator()
        delete = menu.addAction("Delete (move to trash)")
        picked = menu.exec(self.clip_grid.viewport().mapToGlobal(pos))
        if picked is show:
            clip = self.project.find_clip(item.data(ID_ROLE))
            source = self.project.sources.get(self.current_source)
            if clip is not None and source is not None:
                self._show_original(source, clip.start)
        elif picked is reveal:
            self.open_dataset()
        elif picked is caption:
            self.ai_caption_selected()
        elif picked is delete:
            self.delete_selected_clips()

    def delete_selected_clips(self) -> None:
        clips = self._selected_clips()
        if not clips:
            return
        if len(clips) > 1:
            answer = QMessageBox.question(
                self, "Delete clips", f"Move {len(clips)} clips and their captions to the trash?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            )  # fmt: skip
            if answer != QMessageBox.StandardButton.Yes:
                return
        self._caption_timer.stop()
        self._caption_file = ""
        first_row = min(self.clip_grid.row(item) for item in self.clip_grid.selectedItems())
        for clip in clips:
            path = self.project.clip_path(clip)
            self.player.release(str(path))
            for target in (path, trim.caption_path(path)):
                if target.exists() and not QFile.moveToTrash(str(target)):
                    try:
                        target.unlink()
                    except OSError:
                        pass
            self.project.delete_clip(clip)
            item = self._clip_item(clip.file)
            if item is not None:
                self.clip_grid.takeItem(self.clip_grid.row(item))
        self._save_project()
        self._after_clips_changed()
        if self.clip_grid.count():
            row = min(first_row, self.clip_grid.count() - 1)
            self.clip_grid.clearSelection()
            self.clip_grid.item(row).setSelected(True)
            self.clip_grid.setCurrentRow(row)
        else:
            self._back_to_original()
        self.statusBar().showMessage(f"Moved {len(clips)} clip(s) to the trash.", 5000)

    def _after_clips_changed(self) -> None:
        self._update_clip_header()
        self._refresh_timeline()
        self._refresh_source_item(self.current_source)
        self._update_counts()

    # ---- captions --------------------------------------------------------------------------

    def _caption_changed(self) -> None:
        if not self._loading and self._caption_file:
            self._caption_timer.start()

    def _flush_caption(self) -> None:
        if self._caption_timer.isActive():
            self._caption_timer.stop()
            self._save_caption()

    def _save_caption(self) -> None:
        clip = self.project.find_clip(self._caption_file) if self._caption_file else None
        if clip is None:
            return
        text = " ".join(self.caption_edit.toPlainText().split())
        if text == clip.caption:
            return
        try:
            self.project.set_caption(clip, text)
        except OSError as exc:
            self.statusBar().showMessage(f"Could not save the caption: {exc}", 8000)
            return
        self._save_project()
        item = self._clip_item(clip.file)
        if item is not None:
            self._fill_clip_item(item, clip)
        self._update_counts()

    def ai_caption_selected(self) -> None:
        clips = self._selected_clips()
        if not clips or self.scan is not None:
            return
        entry = self._chosen_model()
        if entry is None:
            QMessageBox.information(self, "AI caption", "Choose a vision model first.")
            return
        self._flush_caption()
        self._collect_settings()
        project, canvas = self.project, self.project.canvas
        description = str(project.settings["description"])
        prefix = str(project.settings["caption_prefix"])
        unload = bool(project.settings["unload_after"])
        client = LMStudio(self.server_url, self.models_dir)

        def job(worker: JobWorker) -> int:
            session = VisionSession(client, entry, worker.progress.emit)
            session.open()
            done = 0
            try:
                for index, clip in enumerate(clips, 1):
                    worker.cancel.check()
                    worker.progress.emit(f"Captioning clip {index}/{len(clips)}")
                    text = pipeline.ai_caption(session, project.clip_path(clip), canvas, clip.label or description, worker.cancel)
                    if text:
                        project.set_caption(clip, trim.build_caption(prefix, text))
                        done += 1
            finally:
                project.save()
                session.close(unload=unload)
            return done

        worker = JobWorker(job)
        worker.progress.connect(self._log)
        worker.succeeded.connect(lambda done: self._captions_done(f"AI captions written for {done} clip(s)."))
        worker.failed.connect(lambda message: self._captions_done(f"AI caption failed: {message}"))
        self.ai_caption_button.setEnabled(False)
        self._set_scan_buttons(False)
        self._keep(worker)
        worker.start()

    def _captions_done(self, message: str) -> None:
        self._log(message)
        self.statusBar().showMessage(message, 8000)
        self._set_scan_buttons(True)
        source = self.project.sources.get(self.current_source)
        selected = {item.data(ID_ROLE) for item in self.clip_grid.selectedItems()}
        for row in range(self.clip_grid.count()):
            item = self.clip_grid.item(row)
            clip = self.project.find_clip(item.data(ID_ROLE))
            if clip is not None:
                self._fill_clip_item(item, clip)
        if source is not None and len(selected) == 1:
            clip = self.project.find_clip(next(iter(selected)))
            if clip is not None:
                self._loading = True
                self.caption_edit.setPlainText(clip.caption)
                self._loading = False
        self.ai_caption_button.setEnabled(bool(selected))
        self._update_counts()
        self.refresh_models()

    # ---- manual clip and re-check ----------------------------------------------------------

    def clip_from_here(self, seconds: float) -> None:
        source = self.project.sources.get(self.current_source)
        if source is None or source.info is None or self.player.mode != "original":
            return
        reason = source.info.unusable_reason()
        if reason:
            QMessageBox.information(self, "Clip from here", f"No clip can be cut from this video.\n{reason}.")
            return
        self._collect_settings()
        options = pipeline.ScanOptions.from_settings(self.project.settings)
        project = self.project
        worker = JobWorker(lambda _worker: pipeline.manual_clip(project, source, seconds, options))
        worker.succeeded.connect(self._manual_clip_done)
        worker.failed.connect(lambda message: QMessageBox.warning(self, "Clip from here", message))
        self._keep(worker)
        worker.start()
        self.statusBar().showMessage(f"Cutting a clip at {pipeline.fmt_time(seconds)}…", 4000)

    def _manual_clip_done(self, clip: Clip) -> None:
        self._insert_clip(clip, select=True)
        self._after_clips_changed()
        note = "" if clip.caption else " It has no caption yet: type one below."
        self.statusBar().showMessage(f"Clip cut at {pipeline.fmt_time(clip.start)}.{note}", 8000)

    def recheck_all(self) -> None:
        if self.scan is not None or not self.project.clips:
            return
        project = self.project
        clips = list(project.clips)

        def job(worker: JobWorker) -> int:
            for index, clip in enumerate(clips, 1):
                worker.cancel.check()
                pipeline.recheck_clip(project, clip)
                if index % 10 == 0 or index == len(clips):
                    worker.progress.emit(f"Checked {index}/{len(clips)} clips")
            project.save()
            return sum(1 for clip in clips if not clip.ok)

        worker = JobWorker(job)
        worker.progress.connect(lambda text: self.statusBar().showMessage(text))
        worker.succeeded.connect(self._recheck_done)
        worker.failed.connect(lambda message: self.statusBar().showMessage(f"Check failed: {message}", 8000))
        self._keep(worker)
        worker.start()

    def _recheck_done(self, failing: int) -> None:
        source = self.project.sources.get(self.current_source)
        self._show_clips_for(source)
        self._refresh_timeline()
        self._update_counts()
        message = "Every clip passes Unsloth's checks." if not failing else f"{failing} clip(s) would be refused (red dot)."
        self.statusBar().showMessage(message, 10000)

    # =========================================================================================
    # Models

    def refresh_models(self) -> None:
        self.model_status.setText("Reading the models folder…")
        _restyle(self.model_status, "faint")
        worker = ModelsWorker(self.server_url, self.models_dir)
        worker.ready.connect(self._models_ready)
        self._keep(worker)
        worker.start()

    def _models_ready(self, entries: list, server_ok: bool) -> None:
        wanted = self._chosen_model().rel_path if self._chosen_model() else str(self.project.settings.get("model") or "")
        self.models = list(entries)
        model = QStandardItemModel(self.model_combo)
        placeholder = QStandardItem("Choose a vision model…")
        placeholder.setData("", Qt.ItemDataRole.UserRole)
        placeholder.setFlags(Qt.ItemFlag.NoItemFlags)
        model.appendRow(placeholder)
        vision = [entry for entry in self.models if entry.vision]
        blind = [entry for entry in self.models if not entry.vision]
        for entry in vision:
            item = QStandardItem(entry.label() + ("  · loaded" if entry.loaded else ""))
            item.setData(entry.rel_path, Qt.ItemDataRole.UserRole)
            item.setToolTip(f"{entry.rel_path}\n" + ("Indexed by LM Studio" if entry.key else "Not indexed by LM Studio yet"))
            model.appendRow(item)
        if blind:
            header = QStandardItem(f"── cannot see images ({len(blind)}) ──")
            header.setFlags(Qt.ItemFlag.NoItemFlags)
            model.appendRow(header)
            for entry in blind:
                item = QStandardItem(entry.label())
                item.setData(entry.rel_path, Qt.ItemDataRole.UserRole)
                item.setFlags(Qt.ItemFlag.NoItemFlags)
                item.setToolTip("Text-only model: it cannot look at video frames")
                model.appendRow(item)
        self.model_combo.setModel(model)
        self.model_combo.setCurrentIndex(0)
        index = self.model_combo.findData(wanted) if wanted else -1
        if index > 0 and any(entry.rel_path == wanted and entry.vision for entry in self.models):
            self.model_combo.setCurrentIndex(index)

        if not self.models:
            self.model_status.setText(f"No models found in {theme.short_path(self.models_dir)}. Set the folder under Settings.")
            _restyle(self.model_status, "warn")
        elif not server_ok:
            self.model_status.setText(
                f"{len(vision)} vision models found. LM Studio's server is not running; it is started when a search begins."
            )
            _restyle(self.model_status, "warn")
        else:
            self.model_status.setText(f"{len(vision)} vision models in {theme.short_path(self.models_dir)} · LM Studio server running")
            _restyle(self.model_status, "faint")

    def _select_saved_model(self) -> None:
        wanted = str(self.project.settings.get("model") or "")
        index = self.model_combo.findData(wanted) if wanted else -1
        if index > 0:
            self.model_combo.setCurrentIndex(index)

    def _chosen_model(self) -> ModelEntry | None:
        rel_path = self.model_combo.currentData()
        if not rel_path:
            return None
        return next((entry for entry in self.models if entry.rel_path == rel_path and entry.vision), None)

    def _model_picked(self, _index: int) -> None:
        entry = self._chosen_model()
        if entry is not None:
            self.project.settings["model"] = entry.rel_path
            self._save_project()

    def _aspect_picked(self, _index: int) -> None:
        if self._loading:
            return
        chosen = str(self.aspect.currentData())
        current = str(self.project.settings.get("aspect"))
        if chosen == current:
            return
        if self.project.clips:
            width, height = self.project.canvas
            answer = QMessageBox.question(
                self,
                "Change the clip shape",
                f"The {len(self.project.clips)} existing clips were cut at {width}×{height}.\n\n"
                "Unsloth crops every clip onto the shape of the first one, so a dataset should use a single "
                "shape. New clips will use the new shape; the existing ones stay as they are.\n\nChange it anyway?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                self._set_combo(self.aspect, current)
                return
        self.project.settings["aspect"] = chosen
        self.project.settings["aspect_chosen"] = True
        self._apply_canvas()
        self._save_project()

    def edit_connection(self) -> None:
        dialog = ConnectionDialog(self, self.models_dir, self.server_url)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self.models_dir = dialog.folder.text().strip() or DEFAULT_MODELS_DIR
        self.server_url = dialog.url.text().strip() or DEFAULT_URL
        self.store.setValue("models_dir", self.models_dir)
        self.store.setValue("server_url", self.server_url)
        self.refresh_models()

    # =========================================================================================
    # Scanning

    def _set_scan_buttons(self, idle: bool) -> None:
        self.find_selected.setEnabled(idle)
        self.find_all.setEnabled(idle)

    def start_scan(self, all_sources: bool) -> None:
        if self.scan is not None:
            return
        self._flush_caption()
        self._collect_settings()
        description = str(self.project.settings["description"])
        if not description:
            QMessageBox.information(self, "Find scenes", "Describe the scene to look for first, e.g. “people in a park”.")
            self.description.setFocus()
            return
        entry = self._chosen_model()
        if entry is None:
            QMessageBox.information(self, "Find scenes", "Choose a vision model from the LM Studio models folder.")
            self.model_combo.setFocus()
            return
        if all_sources:
            wanted = list(self.project.sources)
        else:
            wanted = [item.data(ID_ROLE) for item in self.source_list.selectedItems()]
            if not wanted and self.current_source:
                wanted = [self.current_source]
        if not wanted:
            QMessageBox.information(self, "Find scenes", "Add a video and select it first.")
            return
        order = list(self.project.sources)
        wanted.sort(key=order.index)
        usable, skipped = [], []
        for source_id in wanted:
            source = self.project.sources[source_id]
            if source.missing or source.info is None or source.info.unusable_reason():
                skipped.append(source)
            else:
                usable.append(source_id)
        if not usable:
            why = skipped[0].info.unusable_reason() if skipped and skipped[0].info else "the file cannot be read"
            QMessageBox.information(self, "Find scenes", f"None of the selected videos can be used.\n{skipped[0].name}: {why}.")
            return

        # A run that was stopped, or cut short by closing the app, carries on where it was.
        key = pipeline.search_key(pipeline.ScanOptions.from_settings(self.project.settings), entry.rel_path, self.project.canvas)
        states = {sid: pipeline.search_state(self.project.sources[sid], key) for sid in usable}
        done = [sid for sid in usable if states[sid] == "done"]
        if all_sources and done and len(done) < len(usable):
            left = len(usable) - len(done)
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Question)
            box.setWindowTitle("Find scenes")
            box.setText(f"{len(done)} of {len(usable)} videos were already searched with these settings.")
            box.setInformativeText(f"Carry on with the {left} that {'is' if left == 1 else 'are'} left, or search every video again?")
            rest_button = box.addButton(f"Continue with the other {left}", QMessageBox.ButtonRole.AcceptRole)
            again_button = box.addButton("Search all again", QMessageBox.ButtonRole.ActionRole)
            box.addButton(QMessageBox.StandardButton.Cancel)
            box.setDefaultButton(rest_button)
            box.exec()
            if box.clickedButton() not in (rest_button, again_button):
                return
            if box.clickedButton() is rest_button:
                usable = [sid for sid in usable if states[sid] != "done"]
        # A video whose search with these settings never finished holds part of this very result:
        # it is done again from the cached answers, without asking.
        redo = {sid for sid in usable if states[sid] == "partial"}

        replace = True
        existing = sum(
            1 for sid in usable if sid not in redo for clip in self.project.clips_of(sid) if clip.origin == "auto"
        )
        if existing:
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Question)
            box.setWindowTitle("Find scenes")
            box.setText(f"{existing} clip(s) were already trimmed from the selected video(s).")
            box.setInformativeText(
                "Replace them with the result of this search, or keep them and add only clips that do not overlap? "
                "Clips you cut by hand are always kept."
            )
            replace_button = box.addButton("Replace", QMessageBox.ButtonRole.DestructiveRole)
            keep_button = box.addButton("Keep and add", QMessageBox.ButtonRole.AcceptRole)
            box.addButton(QMessageBox.StandardButton.Cancel)
            box.exec()
            if box.clickedButton() not in (replace_button, keep_button):
                return
            replace = box.clickedButton() is replace_button
            if replace and self.player.mode == "clip":
                self._back_to_original()

        self._save_project()
        options = pipeline.ScanOptions.from_settings(self.project.settings, replace_existing=replace)
        client = LMStudio(self.server_url, self.models_dir)
        self.scan_queue = list(usable)
        self.scan_stage = {}
        self._scan_total = len(usable)
        self._scan_done = 0
        self.scan = ScanWorker(
            self.project, usable, client, entry, options, bool(self.project.settings["unload_after"]), redo
        )
        self.scan.log.connect(self._log)
        self.scan.stage.connect(self._on_stage)
        self.scan.clipAdded.connect(self._on_clip_added)
        self.scan.sourceChanged.connect(self._on_scan_source_changed)
        self.scan.sourceStarted.connect(self._on_scan_source_started)
        self.scan.sourceFinished.connect(self._on_scan_source_finished)
        self.scan.done.connect(self._on_scan_done)
        for widget in self._form_widgets:
            widget.setEnabled(False)
        self.find_selected.hide()
        self.find_all.hide()
        self.stop_button.show()
        self.stop_button.setEnabled(True)
        self.ai_caption_button.setEnabled(False)
        self.progress.setValue(0)
        self.stage_label.setText("Starting…")
        self._log(f"Searching {len(usable)} video(s). Clips go to {theme.short_path(self.project.dataset_dir)}.")
        left_out = len(done) - sum(1 for sid in usable if states[sid] == "done")
        if left_out:
            self._log(f"{left_out} video(s) already searched with these settings are left as they are.")
        if skipped:
            self._log(f"Skipping {len(skipped)} video(s) that cannot be used (no sound, unreadable or wrong shape).")
        if self.awake.start(f"Searching {len(usable)} video(s) for scenes"):
            self._log("The computer is kept from going to sleep until the search is finished.")
        self.output_edit.setEnabled(False)
        for source_id in usable:
            self._refresh_source_item(source_id)
        self.scan.start()

    def stop_scan(self) -> None:
        if self.scan is not None:
            self.stop_button.setEnabled(False)
            self.stage_label.setText("Stopping…")
            self.scan.stop()

    def _log(self, message: str) -> None:
        self.log_view.appendPlainText(message)

    def _on_scan_source_started(self, source_id: str) -> None:
        if source_id in self.scan_queue:
            self.scan_queue.remove(source_id)
        self.scan_stage[source_id] = ("Starting…", 0.0)
        self._refresh_source_item(source_id)

    def _on_stage(self, source_id: str, text: str, fraction: float) -> None:
        self.scan_stage[source_id] = (text, fraction)
        item = self._source_item(source_id)
        if item is not None:
            item.setData(STATUS_ROLE, text)
            item.setData(TONE_ROLE, "busy")
            item.setData(PROGRESS_ROLE, float(fraction))
        total = max(1, self._scan_total)
        self.progress.setValue(int(1000 * (self._scan_done + fraction) / total))
        source = self.project.sources.get(source_id)
        name = source.name if source is not None else ""
        prefix = f"Video {self._scan_done + 1}/{total} · " if total > 1 else ""
        self.stage_label.setText(f"{prefix}{name}: {text}")

    def _on_scan_source_finished(self, source_id: str, _note: str) -> None:
        self.scan_stage.pop(source_id, None)
        self._scan_done += 1
        self._refresh_source_item(source_id)
        self._update_counts()

    def _on_scan_source_changed(self, source_id: str) -> None:
        if source_id == self.current_source:
            # Old clips may just have been replaced: rebuild the grid from the record.
            listed = {self.clip_grid.item(row).data(ID_ROLE) for row in range(self.clip_grid.count())}
            actual = {clip.file for clip in self.project.clips_of(source_id)}
            if listed != actual:
                self._show_clips_for(self.project.sources.get(source_id))
            self._refresh_timeline()
        if source_id not in self.scan_stage:
            self._refresh_source_item(source_id)
        self._update_counts()

    def _on_clip_added(self, file: str) -> None:
        clip = self.project.find_clip(file)
        if clip is None:
            return
        if clip.source_id == self.current_source:
            self._insert_clip(clip)
            self._refresh_timeline()
        self._update_counts()

    def _on_scan_done(self, summary: str, ok: bool) -> None:
        worker, self.scan = self.scan, None
        if worker is not None:
            worker.wait(5000)
        self.awake.stop()
        self.output_edit.setEnabled(True)
        self.scan_queue = []
        self.scan_stage = {}
        for widget in self._form_widgets:
            widget.setEnabled(True)
        self.stop_button.hide()
        self.find_selected.show()
        self.find_all.show()
        self.progress.setValue(1000 if ok and not summary.startswith("Stopped") else 0)
        self.stage_label.setText(summary)
        self._log(summary)
        if summary.startswith("Stopped"):
            self._log("Start the search again to carry on where it stopped.")
        for source_id in self.project.sources:
            self._refresh_source_item(source_id)
        source = self.project.sources.get(self.current_source)
        if source is not None:
            selected = {item.data(ID_ROLE) for item in self.clip_grid.selectedItems()}
            self._show_clips_for(source)
            for file in selected:
                item = self._clip_item(file)
                if item is not None:
                    item.setSelected(True)
            self._refresh_timeline()
        self._update_counts()
        self.refresh_models()
        if not ok:
            QMessageBox.warning(self, "Find scenes", summary)

    # =========================================================================================
    # Output folder, window events

    def change_dataset(self) -> None:
        if self.scan is not None:
            QMessageBox.information(self, "Output folder", "Stop the running search first.")
            return
        start = self.project.dataset_dir
        while not start.is_dir() and start != start.parent:
            start = start.parent
        folder = QFileDialog.getExistingDirectory(self, "Folder for the trimmed clips", str(start))
        if folder:
            self.set_output_folder(folder)

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt naming
        if watched is getattr(self, "output_edit", None):
            if event.type() == QEvent.Type.FocusOut:
                # Leaving the field for another part of the app applies what was typed. Switching
                # to another window does not: the path may be half typed, to be pasted from there.
                if event.reason() not in (Qt.FocusReason.ActiveWindowFocusReason, Qt.FocusReason.PopupFocusReason):
                    QTimer.singleShot(0, self._output_typed)  # after the focus change has settled
            elif event.type() == QEvent.Type.KeyPress and event.key() == Qt.Key.Key_Escape:
                self._show_output_folder()
        return super().eventFilter(watched, event)

    def _output_typed(self) -> None:
        """Enter was pressed in the output folder field, or the field was left."""
        if self._applying_output:
            return  # a message box of our own took the focus away
        text = self.output_edit.text().strip()
        if not text or text in (theme.short_path(self.project.dataset_dir), str(self.project.dataset_dir)):
            self._show_output_folder()
            return
        self.set_output_folder(text)

    def _show_output_folder(self) -> None:
        self.output_edit.setText(theme.short_path(self.project.dataset_dir))
        self.output_edit.setCursorPosition(0)

    def set_output_folder(self, folder: str) -> bool:
        """Write clips to ``folder`` from now on. A folder without a project of its own starts with
        the videos and settings of the current one; a folder that has one opens it."""
        self._applying_output = True
        try:
            return self._set_output_folder(folder)
        finally:
            self._show_output_folder()
            self._applying_output = False

    def _set_output_folder(self, folder: str) -> bool:
        if self.scan is not None:
            QMessageBox.information(self, "Output folder", "Stop the running search first.")
            return False
        path = Path(folder.strip()).expanduser()
        if not path.is_absolute():
            path = Path.home() / path
        path = Path(os.path.normpath(path))
        if path == Path(os.path.normpath(self.project.dataset_dir)):
            return True
        try:
            path.mkdir(parents=True, exist_ok=True)
            if not os.access(path, os.W_OK | os.X_OK):
                raise PermissionError("the folder cannot be written to")
        except OSError as exc:
            QMessageBox.warning(self, "Output folder", f"{theme.short_path(path)} cannot be used.\n{exc.strerror or exc}")
            return False
        self._flush_caption()
        self._collect_settings()
        old = self.project
        if old.sources or old.clips or old.has_state:
            self._save_project()
        new = Project(path)
        if new.has_state:
            message = (
                f"Opened the project already in {theme.short_path(path)}: "
                f"{len(new.sources)} video(s), {len(new.clips)} clip(s)."
            )
        else:
            new.adopt(old)
            message = f"Clips now go to {theme.short_path(path)}."
            if new.sources:
                message += f" Your {len(new.sources)} video(s) and settings came along."
                try:
                    new.save()
                except OSError as exc:
                    QMessageBox.warning(self, "Output folder", f"{theme.short_path(path)} cannot be used.\n{exc.strerror or exc}")
                    return False
        self.project = new
        self.store.setValue("dataset_dir", str(path))
        self._load_project()
        self.statusBar().showMessage(message, 10000)
        self._log(message)
        return True

    def open_dataset(self) -> None:
        self.project.dataset_dir.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.project.dataset_dir)))

    def dragEnterEvent(self, event) -> None:  # noqa: N802 - Qt naming
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:  # noqa: N802
        paths = [url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()]
        if paths:
            event.acceptProposedAction()
            self.add_paths(paths)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        if self.scan is not None:
            answer = QMessageBox.question(
                self, APP_NAME, "A search is still running. Stop it and quit?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )  # fmt: skip
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.scan.stop()
            self.scan.wait(15000)
        self.awake.stop()
        self._flush_caption()
        self._collect_settings()
        if self.project.sources or self.project.clips or self.project.state_file.exists():
            self._save_project()
        self.store.setValue("dataset_dir", str(self.project.dataset_dir))
        self.store.setValue("geometry", self.saveGeometry())
        self.player.clear()
        for worker in list(self.threads):
            if hasattr(worker, "stop"):
                worker.stop()
            worker.wait(3000)
        event.accept()
