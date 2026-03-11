from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler

def setup_logging():
    base_dir = os.path.join(
        os.environ.get("APPDATA", ""),
        "BioprocessDataBank"
    )
    log_dir = os.path.join(base_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)

    # Primary log location (stable across working directories)
    appdata_log_path = os.path.join(log_dir, "app.log")

    # Secondary log location next to the project (helpful when debugging)
    local_log_dir = os.path.join(os.getcwd(), "logs")
    try:
        os.makedirs(local_log_dir, exist_ok=True)
    except Exception:
        local_log_dir = None
    local_log_path = os.path.join(local_log_dir, "app.log") if local_log_dir else None

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        "%Y-%m-%d %H:%M:%S",
    )

    def _has_handler_for(path: str) -> bool:
        for h in logger.handlers:
            try:
                if isinstance(h, RotatingFileHandler) and os.path.abspath(getattr(h, "baseFilename", "")) == os.path.abspath(path):
                    return True
            except Exception:
                continue
        return False

    # Add handlers if missing (don't early-return; other modules may have added handlers already)
    if not _has_handler_for(appdata_log_path):
        h1 = RotatingFileHandler(appdata_log_path, maxBytes=2_000_000, backupCount=5, encoding="utf-8")
        h1.setFormatter(formatter)
        logger.addHandler(h1)

    if local_log_path and not _has_handler_for(local_log_path):
        h2 = RotatingFileHandler(local_log_path, maxBytes=2_000_000, backupCount=5, encoding="utf-8")
        h2.setFormatter(formatter)
        logger.addHandler(h2)



def get_logger(name: str) -> logging.Logger:
    """Convenience wrapper to keep logging imports consistent."""

    return logging.getLogger(name)
