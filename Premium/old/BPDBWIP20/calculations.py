from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Any

import numpy as np
import pandas as pd


def _merge_on_time(series_map: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Merge multiple variable series onto a common time axis.

    Why this is *not* an inner join:
    - Different signals often have different sampling rates and timestamps.
    - An inner join can create sparse/irregular points and apparent "jumps".

    Strategy:
    - Outer-join on the union of time points.
    - Sort by time.
    - Interpolate numeric columns linearly along time.
    - Forward/back-fill any remaining edge NaNs.

    Each input dataframe must have columns: 'Time [h]' and 'Value'.
    Returns a wide dataframe: Time [h], <key1>, <key2>, ...
    """
    items = [(k, v[["Time [h]", "Value"]].rename(columns={"Value": k}).copy()) for k, v in series_map.items()]
    if not items:
        return pd.DataFrame()

    wide = None
    for k, d in items:
        d["Time [h]"] = pd.to_numeric(d["Time [h]"], errors="coerce")
        d[k] = pd.to_numeric(d[k], errors="coerce")
        d = d.dropna(subset=["Time [h]"]).drop_duplicates(subset=["Time [h]"])
        if wide is None:
            wide = d
        else:
            wide = pd.merge(wide, d, on="Time [h]", how="outer")

    if wide is None or wide.empty:
        return pd.DataFrame()

    wide = wide.sort_values("Time [h]")
    # Interpolate each numeric column against time
    idx = wide["Time [h]"]
    for col in [c for c in wide.columns if c != "Time [h]"]:
        s = pd.to_numeric(wide[col], errors="coerce")
        # interpolate along index (time)
        wide[col] = s.interpolate(method="linear", limit_direction="both")
        wide[col] = wide[col].ffill().bfill()
    return wide


def _convert_fraction_like(arr: np.ndarray, mode: str) -> np.ndarray:
    """Convert a fraction-like signal to a fraction (0..1).

    mode:
      - 'Auto' tries to detect percent vs fraction
      - 'Fraction (0-1)'
      - 'Percent (0-100)'
    """
    a = np.array(arr, dtype=float)
    m = (mode or "Auto").strip()
    if m == "Percent (0-100)":
        return a / 100.0
    if m == "Fraction (0-1)":
        return a
    # Auto detect: if typical values > 1.5 it's almost certainly percent
    finite = a[np.isfinite(a)]
    if finite.size and np.nanmedian(finite) > 1.5:
        return a / 100.0
    return a


def _convert_volume_to_L(arr: np.ndarray, unit: str) -> np.ndarray:
    v = np.array(arr, dtype=float)
    u = (unit or "L").strip()
    if u == "mL":
        return v / 1000.0
    return v


@dataclass(frozen=True)
class CalcParam:
    key: str
    label: str
    type: str = "float"   # 'float' | 'int' | 'str' | 'bool'
    default: Any = None
    choices: list[str] | None = None
    help: str = ""


@dataclass(frozen=True)
class CalcSpec:
    key: str
    name: str
    description: str
    input_vars: list[str]           # UI labels for required variable pickers
    category: str = "Other"
    formula: str = ""
    formula_latex: str = ""
    # Optional legend shown next to the formula (human-readable variable definitions)
    formula_legend: list[str] = field(default_factory=list)
    params: list[CalcParam] = field(default_factory=list)
    apply: Callable[..., pd.DataFrame] = None   # (df, run_ids, config) -> derived rows


CALC_REGISTRY: dict[str, CalcSpec] = {}


def register(spec: CalcSpec) -> CalcSpec:
    if spec.key in CALC_REGISTRY:
        raise KeyError(f"Duplicate calculation key: {spec.key}")
    CALC_REGISTRY[spec.key] = spec
    return spec


def _require_cols(df: pd.DataFrame):
    needed = {"Time [h]","RunId","RunName","ExperimentNames","Base Variable","Value","Source"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Input dataframe is missing required columns: {sorted(missing)}")


def _series_for_var(df_run: pd.DataFrame, var_name: str) -> pd.DataFrame:
    sub = df_run[df_run["Base Variable"].astype(str) == str(var_name)].copy()
    if sub.empty:
        return sub
    sub = sub.sort_values("Time [h]")
    # ensure numeric
    sub["Value"] = pd.to_numeric(sub["Value"], errors="coerce")
    sub["Time [h]"] = pd.to_numeric(sub["Time [h]"], errors="coerce")
    sub = sub.dropna(subset=["Time [h]","Value"])
    return sub


def _derived_rows(template_run: pd.DataFrame, time_h: np.ndarray, values: np.ndarray, out_name: str, source: str) -> pd.DataFrame:
    if len(time_h) != len(values):
        raise ValueError("Internal error: time/value length mismatch")
    if len(time_h) == 0:
        return pd.DataFrame(columns=["Time [h]","RunId","RunName","ExperimentNames","Base Variable","Value","Source"])

    rid = template_run["RunId"].iloc[0]
    rname = template_run["RunName"].iloc[0]
    exp = template_run["ExperimentNames"].iloc[0]
    return pd.DataFrame({
        "Time [h]": time_h,
        "RunId": rid,
        "RunName": rname,
        "ExperimentNames": exp,
        "Base Variable": out_name,
        "Value": values,
        "Source": source,
    })


def _asof_match(
    target_times_h: np.ndarray,
    series: pd.DataFrame,
    *,
    value_col: str = "Value",
    tolerance_h: float | None = None,
    direction: str = "nearest",
) -> np.ndarray:
    """Match a time series onto target timestamps using merge_asof.

    Parameters
    ----------
    target_times_h:
        Times (hours) at which to fetch values.
    series:
        Dataframe with at least ['Time [h]', value_col].
    tolerance_h:
        Max time mismatch in hours. If None, no tolerance is applied.

    Returns
    -------
    np.ndarray
        Matched values (float), NaN where no match within tolerance.
    """
    if series is None or series.empty or target_times_h is None or len(target_times_h) == 0:
        return np.array([], dtype=float)

    s = series[["Time [h]", value_col]].copy()
    s["Time [h]"] = pd.to_numeric(s["Time [h]"], errors="coerce")
    s[value_col] = pd.to_numeric(s[value_col], errors="coerce")
    s = s.dropna(subset=["Time [h]", value_col]).sort_values("Time [h]")
    if s.empty:
        return np.full(len(target_times_h), np.nan, dtype=float)

    tgt = pd.DataFrame({"Time [h]": pd.to_numeric(pd.Series(target_times_h), errors="coerce")}).dropna()
    # Preserve original order
    tgt["__i"] = np.arange(len(tgt))
    tgt = tgt.sort_values("Time [h]")

    merged = pd.merge_asof(
        tgt,
        s.rename(columns={value_col: "__v"}),
        on="Time [h]",
        direction=direction,
        tolerance=tolerance_h,
    )

    merged = merged.sort_values("__i")
    out = merged["__v"].to_numpy(dtype=float)
    # Re-expand to original target length if there were NaN times
    if len(out) != len(target_times_h):
        full = np.full(len(target_times_h), np.nan, dtype=float)
        # indices kept in tgt correspond to non-NaN times
        full[tgt.sort_values("__i")["__i"].to_numpy(dtype=int)] = out
        return full
    return out


def apply_calculation(calc_key: str, df: pd.DataFrame, *, run_ids: list[str], config: dict) -> pd.DataFrame:
    """Apply a registered calculation to one or more runs.

    The returned dataframe is in the same long format as the measurements table.
    """
    if calc_key not in CALC_REGISTRY:
        raise KeyError(f"Unknown calculation: {calc_key}")
    _require_cols(df)

    spec = CALC_REGISTRY[calc_key]
    out = spec.apply(df, run_ids=run_ids, config=config)
    if out is None:
        return pd.DataFrame(columns=["Time [h]","RunId","RunName","ExperimentNames","Base Variable","Value","Source"])
    _require_cols(out)
    return out


# ---------------- Built-in calculations ----------------

def load_calculation_plugins() -> None:
    """Import calculation plugin modules from the `calc_plugins` package.

    Each module should call `register(CalcSpec(...))` at import time.
    Files can be added without touching core code.
    """
    import importlib
    import pkgutil

    try:
        import calc_plugins  # type: ignore
    except Exception:
        # No plugins folder present (older installations)
        return

    for m in pkgutil.iter_modules(calc_plugins.__path__):
        name = m.name
        if name.startswith("_"):
            continue
        importlib.import_module(f"calc_plugins.{name}")

# Load plugins at import time
load_calculation_plugins()