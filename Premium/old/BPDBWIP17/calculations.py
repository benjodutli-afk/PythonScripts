from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CalcParam:
    key: str
    label: str
    type: str = "float"   # 'float' | 'int' | 'str' | 'bool'
    default: Any = None
    help: str = ""


@dataclass(frozen=True)
class CalcSpec:
    key: str
    name: str
    description: str
    input_vars: list[str]           # UI labels for required variable pickers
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

def _calc_derivative(df: pd.DataFrame, *, run_ids: list[str], config: dict) -> pd.DataFrame:
    var = str(config.get("var_1", "")).strip()
    if not var:
        raise ValueError("Please choose an input variable.")
    out_name = str(config.get("output_name") or f"d({var})/dt").strip()
    min_dt = float(config.get("min_dt", 0.0) or 0.0)

    rows = []
    for rid in run_ids:
        df_run = df[df["RunId"] == rid]
        sub = _series_for_var(df_run, var)
        if sub.shape[0] < 2:
            continue
        t = sub["Time [h]"].to_numpy(dtype=float)
        y = sub["Value"].to_numpy(dtype=float)
        dt = np.diff(t)
        dy = np.diff(y)

        with np.errstate(divide="ignore", invalid="ignore"):
            rate = np.where(dt != 0, dy / dt, np.nan)

        t_mid = t[1:]  # align to right point
        if min_dt > 0:
            rate = np.where(dt >= min_dt, rate, np.nan)

        rows.append(_derived_rows(df_run, t_mid, rate, out_name, source=f"calc:{CALC_REGISTRY['derivative'].name}"))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["Time [h]","RunId","RunName","ExperimentNames","Base Variable","Value","Source"])


def _calc_moving_average(df: pd.DataFrame, *, run_ids: list[str], config: dict) -> pd.DataFrame:
    var = str(config.get("var_1", "")).strip()
    if not var:
        raise ValueError("Please choose an input variable.")
    window = int(config.get("window_points", 5) or 5)
    if window < 2:
        raise ValueError("Window (points) must be >= 2.")
    out_name = str(config.get("output_name") or f"{var} (MA{window})").strip()

    rows = []
    for rid in run_ids:
        df_run = df[df["RunId"] == rid]
        sub = _series_for_var(df_run, var)
        if sub.shape[0] < window:
            continue
        y = sub["Value"].to_numpy(dtype=float)
        t = sub["Time [h]"].to_numpy(dtype=float)

        s = pd.Series(y).rolling(window=window, min_periods=window).mean().to_numpy()
        rows.append(_derived_rows(df_run, t, s, out_name, source=f"calc:{CALC_REGISTRY['moving_average'].name}"))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["Time [h]","RunId","RunName","ExperimentNames","Base Variable","Value","Source"])


def _calc_specific_growth_rate(df: pd.DataFrame, *, run_ids: list[str], config: dict) -> pd.DataFrame:
    xvar = str(config.get("var_1", "")).strip()
    if not xvar:
        raise ValueError("Please choose a biomass variable.")
    window = int(config.get("window_points", 3) or 3)
    if window < 2:
        raise ValueError("Window (points) must be >= 2.")
    out_name = str(config.get("output_name") or "mu [1/h]").strip()
    eps = float(config.get("eps", 1e-9) or 1e-9)

    rows = []
    for rid in run_ids:
        df_run = df[df["RunId"] == rid]
        sub = _series_for_var(df_run, xvar)
        if sub.shape[0] < 2:
            continue
        t = sub["Time [h]"].to_numpy(dtype=float)
        x = sub["Value"].to_numpy(dtype=float)

        x = np.where(x > eps, x, np.nan)
        lnx = np.log(x)

        dt = np.diff(t)
        dln = np.diff(lnx)
        with np.errstate(divide="ignore", invalid="ignore"):
            mu = np.where(dt != 0, dln / dt, np.nan)

        # Smooth the mu series (optional)
        if len(mu) >= window:
            mu = pd.Series(mu).rolling(window=window, min_periods=window).mean().to_numpy()
        t_mid = t[1:]
        rows.append(_derived_rows(df_run, t_mid, mu, out_name, source=f"calc:{CALC_REGISTRY['specific_growth_rate'].name}"))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["Time [h]","RunId","RunName","ExperimentNames","Base Variable","Value","Source"])


register(CalcSpec(
    key="derivative",
    name="Derivative (rate)",
    description="Compute the point-wise rate dY/dt for a selected variable.",
    input_vars=["Input variable"],
    params=[CalcParam("min_dt","Min Δt [h] (optional)","float",0.0,"Ignore points where time step is smaller than this.")],
    apply=_calc_derivative,
))

register(CalcSpec(
    key="moving_average",
    name="Moving average",
    description="Rolling mean smoothing over N points.",
    input_vars=["Input variable"],
    params=[CalcParam("window_points","Window (points)","int",5,"Number of points in the rolling window.")],
    apply=_calc_moving_average,
))

register(CalcSpec(
    key="specific_growth_rate",
    name="Specific growth rate μ",
    description="Compute μ = d(ln X)/dt from a biomass variable X.",
    input_vars=["Biomass variable (X)"],
    params=[
        CalcParam("window_points","Smoothing window (points)","int",3,"Rolling mean window for μ."),
        CalcParam("eps","Min X (avoid log(0))","float",1e-9,"Values <= eps are treated as missing."),
    ],
    apply=_calc_specific_growth_rate,
))
