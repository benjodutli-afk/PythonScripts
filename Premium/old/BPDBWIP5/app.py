"""Backward-compatible entry point.

The application was originally implemented in a single large `app.py`.
It has now been split into smaller modules under the `ui/` package.

Keep importing `DataBankApp` from here so existing code continues to work.
"""

from ui import DataBankApp

__all__ = ["DataBankApp"]
