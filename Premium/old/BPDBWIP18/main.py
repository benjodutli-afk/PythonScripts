import os
import sys
import logging
import traceback

from PyQt6.QtWidgets import QApplication, QSplashScreen, QMessageBox
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QPixmap, QPainter, QColor, QIcon

from storage import Storage, default_db_path
from app import DataBankApp
from logging_utils import setup_logging


def _show_fatal_dialog(title: str, text: str, details: str = "") -> None:
    try:
        box = QMessageBox()
        box.setIcon(QMessageBox.Icon.Critical)
        box.setWindowTitle(title)
        box.setText(text)
        # Ensure the dialog is visible even if a splash screen is on top
        box.setWindowModality(Qt.WindowModality.ApplicationModal)
        box.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        if details:
            box.setDetailedText(details)
        box.exec()
    except Exception:
        # If even the dialog fails, fall back to stderr
        print(title, file=sys.stderr)
        print(text, file=sys.stderr)
        if details:
            print(details, file=sys.stderr)

def _install_excepthook(logger: logging.Logger) -> None:
    def _hook(exc_type, exc, tb):
        details = "".join(traceback.format_exception(exc_type, exc, tb))
        logger.exception("Unhandled exception", exc_info=(exc_type, exc, tb))
        _show_fatal_dialog("BPDB crashed", "An unexpected error occurred. See details or app.log.", details)
    sys.excepthook = _hook


def main() -> None:
    # Make relative paths predictable (important for shortcuts)
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    # Stable APPDATA directory (icon + logs + stdout/stderr capture)
    base_dir = os.path.join(os.environ.get("APPDATA", ""), "BioprocessDataBank")
    os.makedirs(base_dir, exist_ok=True)

    icon_path = os.path.join(base_dir, "AppIcon.ico")
    splash_path = os.path.join(base_dir, "AppIcon.png")
    stderr_path = os.path.join(base_dir, "stderr.txt")
    stdout_path = os.path.join(base_dir, "stdout.txt")

    # Logging should be set up as early as possible
    setup_logging()
    logger = logging.getLogger(__name__)
    _install_excepthook(logger)

    logger.info("Starting BioprocessDataBank")

    # Capture stdout/stderr for pythonw.exe launches (no console)
    try:
        sys.stderr = open(stderr_path, "a", encoding="utf-8")
        sys.stdout = open(stdout_path, "a", encoding="utf-8")
    except Exception:
        # If this fails we still want the app to start; logging is already configured.
        logger.exception("Failed to redirect stdout/stderr")

    # NOTE: keep the excepthook installed by _install_excepthook so the user
    # sees a dialog *and* we log to app.log. Do not override sys.excepthook here.

    # Qt application must exist BEFORE creating QPixmap/QSplashScreen reliably
    app = QApplication(sys.argv)

    splash = None
    pulse_timer = None

    if os.path.exists(splash_path):
        try:
            # Use QIcon to fetch a high-res pixmap from the .ico (much sharper)
            icon = QIcon(splash_path)
            base_pm = icon.pixmap(512, 512)  # request a large embedded size
            if base_pm.isNull():
                # fallback (shouldn't happen, but safe)
                base_pm = QPixmap(splash_path)

            # Scale down to splash size with SmoothTransformation
            base_pm = base_pm.scaled(
                320, 320,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            )

            # Avoid "always on top" to prevent hiding modal error dialogs.
            splash = QSplashScreen(base_pm)
            splash.show()

            # Pulse animation using a repeating timer; paint on a COPY and setPixmap()
            pulse_timer = QTimer()
            pulse_timer.setInterval(60)  # subtle
            t = {"x": 40}  # mutable state

            def pulse_step():
                nonlocal splash, base_pm
                if splash is None:
                    return

                pm = QPixmap(base_pm)  # copy (critical!)
                p = QPainter(pm)
                p.setRenderHint(QPainter.RenderHint.Antialiasing)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(80, 160, 220, 110))

                # moving subtle bar near the bottom
                bar_w = 90
                x = t["x"]
                y = pm.height() - 28
                p.drawRoundedRect(x, y, bar_w, 8, 4, 4)
                p.end()

                splash.setPixmap(pm)

                # advance + wrap
                x += 10
                if x > pm.width() - 40 - bar_w:
                    x = 40
                t["x"] = x

            pulse_timer.timeout.connect(pulse_step)
            pulse_timer.start()

        except Exception:
            logger.exception("Failed to create splash screen")
            splash = None
            pulse_timer = None


    # Stylesheet (your existing one)
    dark_stylesheet = """
    QWidget {
        background-color: #2b2b2b;
        color: #dcdcdc;
    }
    QPushButton {
        background-color: #3c3f41;
        border: 1px solid #555555;
        border-radius: 4px;
        padding: 5px;
    }
    QPushButton:hover {
        background-color: #4c5052;
    }
    QLineEdit, QTableWidget, QListWidget {
        background-color: #3c3f41;
        color: #dcdcdc;
        border: 1px solid #555555;
    }
    QHeaderView::section {
        background-color: #3c3f41;
        color: #dcdcdc;
        padding: 4px;
        border: 1px solid #555555;
    }
    """
    app.setStyleSheet(dark_stylesheet)

    store = None
    try:
        store = Storage(default_db_path())
        # Hide splash *before* constructing the main window, because the app
        # may display modal dialogs during initialization.
        if pulse_timer is not None:
            try:
                pulse_timer.stop()
            except Exception:
                pass
        if splash is not None:
            try:
                splash.hide()
            except Exception:
                pass

        # Force a Qt repaint so hidden dialogs (if any) don't stay behind the splash.
        try:
            app.processEvents()
        except Exception:
            pass

        window = DataBankApp(store)

        # Also set window icon explicitly (some Windows setups prefer this)
        if os.path.exists(icon_path):
            window.setWindowIcon(QIcon(icon_path))

        window.show()

        # Make sure the main window is actually brought to front.
        try:
            window.raise_()
            window.activateWindow()
        except Exception:
            pass

        # Ensure splash is fully closed once the event loop starts.
        if splash is not None:
            def _close_splash():
                try:
                    splash.finish(window)
                except Exception:
                    try:
                        splash.close()
                    except Exception:
                        pass
            QTimer.singleShot(0, _close_splash)

        exit_code = app.exec()
        sys.exit(exit_code)

    except Exception:
        details = traceback.format_exc()
        logger.exception("Fatal error during startup")
        _show_fatal_dialog("BPDB failed to start", "Startup failed. See details or app.log.", details)
        raise

    finally:
        if store is not None:
            try:
                store.close()
            except Exception:
                logger.exception("Failed to close storage")


if __name__ == "__main__":
    main()