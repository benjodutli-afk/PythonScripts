from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path


def setup_logging(
    *,
    log_dir: str | os.PathLike = "logs",
    level: int = logging.INFO,
    filename: str = "app.log",
    max_bytes: int = 2_000_000,
    backup_count: int = 5,
) -> None:
    """Configure root logging for the application.

    Creates a rotating log file under `log_dir` and also logs to stderr.
    Calling this multiple times is safe (it won't attach duplicate handlers).
    """

    root = logging.getLogger()
    if getattr(root, "_bpb_logging_configured", False):
        return

    root.setLevel(level)

    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    file_path = log_path / filename

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console
    sh = logging.StreamHandler()
    sh.setLevel(level)
    sh.setFormatter(fmt)

    # Rotating file
    fh = RotatingFileHandler(
        file_path,
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8",
    )
    fh.setLevel(level)
    fh.setFormatter(fmt)

    root.addHandler(sh)
    root.addHandler(fh)

    # Mark configured to prevent duplicates.
    root._bpb_logging_configured = True  # type: ignore[attr-defined]


def get_logger(name: str) -> logging.Logger:
    """Convenience wrapper to keep logging imports consistent."""

    return logging.getLogger(name)
