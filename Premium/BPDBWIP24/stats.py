from __future__ import annotations

"""Statistics plugin registry.

This mirrors the architecture used by :mod:`calculations`:

- Plugins live in ``stats_plugins/`` and register themselves at import time.
- The UI (Statistics tab) builds itself from the registry.

Statistics plugins operate on the same long-format dataframe used elsewhere:

    ['Time [h]', 'RunId', 'RunName', 'ExperimentNames', 'Base Variable', 'Value', 'Source']

They typically return one or more result tables and, optionally, a matplotlib
figure for preview.
"""

from dataclasses import dataclass, field
from typing import Any, Callable

import importlib
import pkgutil

import numpy as np
import pandas as pd


# ---------------- Specs ----------------


@dataclass(frozen=True)
class StatsParam:
    key: str
    label: str
    type: str = "float"  # 'float' | 'int' | 'str' | 'bool'
    default: Any = None
    choices: list[str] | None = None
    help: str = ""


@dataclass(frozen=True)
class StatsResult:
    """Standard plugin output.

    - table: main result table for display/export
    - extra_tables: optional additional tables
    - figure: optional matplotlib Figure for preview
    - meta: any extra metadata (strings/numbers)
    """

    table: pd.DataFrame | None = None
    extra_tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    figure: Any = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StatsSpec:
    key: str
    name: str
    description: str
    input_vars: list[str]  # UI labels for required variable pickers (concepts)
    category: str = "Other"
    params: list[StatsParam] = field(default_factory=list)
    apply: Callable[..., StatsResult] | None = None  # (df, run_ids, config) -> StatsResult


STAT_REGISTRY: dict[str, StatsSpec] = {}


def register(spec: StatsSpec) -> StatsSpec:
    if spec.key in STAT_REGISTRY:
        raise KeyError(f"Duplicate statistic key: {spec.key}")
    STAT_REGISTRY[spec.key] = spec
    return spec


# ---------------- Helpers ----------------


def _require_cols(df: pd.DataFrame):
    needed = {"Time [h]", "RunId", "RunName", "ExperimentNames", "Base Variable", "Value", "Source"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Input dataframe is missing required columns: {sorted(missing)}")


def resolve_series_for_run(
    df_run: pd.DataFrame,
    candidates: list[str] | tuple[str, ...],
    *,
    strategy: str = "first_available",
) -> pd.DataFrame:
    """Resolve a variable time-series for one run using candidate names.

    This addresses cross-system nomenclature differences, e.g. DO [%] vs pO2 [%].

    Parameters
    ----------
    df_run:
        Data for a single run (long format).
    candidates:
        Candidate Base Variable names.
    strategy:
        - first_available: pick the first name that exists in this run.

    Returns
    -------
    pd.DataFrame
        Subset with columns at least ['Time [h]', 'Value', 'Base Variable'].
        Empty dataframe if no candidate is present.
    """
    if df_run is None or df_run.empty:
        return pd.DataFrame()

    names = [str(v) for v in (candidates or []) if str(v).strip()]
    if not names:
        return pd.DataFrame()

    if strategy not in {"first_available"}:
        strategy = "first_available"

    for nm in names:
        sub = df_run[df_run["Base Variable"].astype(str) == nm].copy()
        if not sub.empty:
            sub["Time [h]"] = pd.to_numeric(sub["Time [h]"], errors="coerce")
            sub["Value"] = pd.to_numeric(sub["Value"], errors="coerce")
            sub = sub.dropna(subset=["Time [h]", "Value"]).sort_values("Time [h]")
            return sub
    return pd.DataFrame()


def apply_statistic(stat_key: str, df: pd.DataFrame, *, run_ids: list[str], config: dict) -> StatsResult:
    """Apply a registered statistic to one or more runs."""
    if stat_key not in STAT_REGISTRY:
        raise KeyError(f"Unknown statistic key: {stat_key}")
    spec = STAT_REGISTRY[stat_key]
    if spec.apply is None:
        raise ValueError(f"Statistic '{stat_key}' has no apply() implementation")
    _require_cols(df)
    return spec.apply(df, run_ids=run_ids, config=config)


def load_stats_plugins() -> None:
    """Auto-import modules from stats_plugins to populate STAT_REGISTRY."""
    try:
        import stats_plugins
    except Exception:
        return

    for m in pkgutil.iter_modules(stats_plugins.__path__):
        if m.name.startswith("_"):
            continue
        importlib.import_module(f"stats_plugins.{m.name}")


# Load plugins at import time (same pattern as calculations.py)
load_stats_plugins()
