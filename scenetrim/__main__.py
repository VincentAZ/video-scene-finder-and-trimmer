"""Start the app:  python -m scenetrim [dataset-folder]"""

from __future__ import annotations

import os
import signal
import sys


def main() -> int:
    # Qt's FFmpeg backend prints every opened stream to the terminal unless told not to.
    os.environ.setdefault("QT_LOGGING_RULES", "qt.multimedia.ffmpeg*=false")

    from PySide6.QtCore import QTimer
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication, QMessageBox

    from . import APP_NAME, __version__, media
    from .ui import theme
    from .ui.main_window import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName("scenetrim")
    app.setApplicationDisplayName(APP_NAME)
    app.setApplicationVersion(__version__)
    app.setDesktopFileName("scenetrim")  # lets GNOME match the window to the launcher entry
    icon_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "icon.svg")
    if os.path.isfile(icon_path):
        app.setWindowIcon(QIcon(icon_path))
    theme.apply(app)

    try:
        media.tool("ffmpeg")
        media.tool("ffprobe")
    except media.MediaError as exc:
        QMessageBox.critical(None, APP_NAME, str(exc))
        return 1

    dataset = next((arg for arg in sys.argv[1:] if not arg.startswith("-")), None)
    window = MainWindow(dataset)
    window.show()

    # Let Ctrl+C in a terminal close the app cleanly.
    signal.signal(signal.SIGINT, lambda *_: window.close())
    tick = QTimer()
    tick.timeout.connect(lambda: None)
    tick.start(250)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
