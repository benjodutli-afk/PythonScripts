import sys
from PyQt6.QtWidgets import QApplication

from storage import Storage, default_db_path
from app import DataBankApp

import logging
from logging_utils import setup_logging



def main():
    setup_logging()
    logger = logging.getLogger(__name__)
    logger.info("Starting BioprocessDataBank")

    # Ensure uncaught exceptions are written to logs/app.log (in addition to terminal output)
    def _log_uncaught_exceptions(exctype, value, tb):
        logger.critical("Uncaught exception", exc_info=(exctype, value, tb))

    sys.excepthook = _log_uncaught_exceptions

    app = QApplication(sys.argv)

    light_stylesheet = """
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
    app.setStyleSheet(light_stylesheet)

    store = Storage(default_db_path())
    window = DataBankApp(store)
    window.show()

    exit_code = app.exec()
    store.close()
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
