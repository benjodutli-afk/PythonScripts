from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path


import os
import logging
from logging.handlers import RotatingFileHandler

def setup_logging():
    base_dir = os.path.join(
        os.environ.get("APPDATA", ""),
        "BioprocessDataBank"
    )
    log_dir = os.path.join(base_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)

    log_path = os.path.join(log_dir, "app.log")

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    if logger.handlers:
        return

    handler = RotatingFileHandler(
        log_path,
        maxBytes=2_000_000,
        backupCount=5,
        encoding="utf-8"
    )

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        "%Y-%m-%d %H:%M:%S"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)



def get_logger(name: str) -> logging.Logger:
    """Convenience wrapper to keep logging imports consistent."""

    return logging.getLogger(name)
