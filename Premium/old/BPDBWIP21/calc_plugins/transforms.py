from __future__ import annotations

from calculations import CalcSpec, CalcParam, register
from calculations import _series_for_var, _derived_rows
import numpy as np
import pandas as pd

"""
Auto-registered calculation plugins.

This module is discovered automatically at startup.
"""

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

        rows.append(_derived_rows(df_run, t_mid, rate, out_name, source=f"calc:{out_name}"))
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
        rows.append(_derived_rows(df_run, t, s, out_name, source=f"calc:{out_name}"))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["Time [h]","RunId","RunName","ExperimentNames","Base Variable","Value","Source"])


register(CalcSpec(category="Transforms", 
    key="derivative",
    name="Derivative (rate)",
    description="Compute the point-wise rate dY/dt for a selected variable.",
    input_vars=["Input variable"],
    formula="",
    formula_latex="\\begin{aligned}\n\\frac{dY}{dt} &\\approx \\frac{Y_i-Y_{i-1}}{t_i-t_{i-1}}\n\\end{aligned}",
    formula_legend=[('Y', 'Selected variable'), ('t', 'Time')],
    params=[
        CalcParam(
            "min_dt",
            "Min Δt [h] (optional)",
            "float",
            0.0,
            help="Ignore points where time step is smaller than this.",
        )
    ],
    apply=_calc_derivative,
))

register(CalcSpec(category="Transforms", 
    key="moving_average",
    name="Moving average",
    description="Rolling mean smoothing over N points.",
    input_vars=["Input variable"],
    formula="",
    formula_latex="\\begin{aligned}\nMA_i &= \\frac{1}{N}\\sum_{k=i-N+1}^{i} Y_k\n\\end{aligned}",
    formula_legend=[('MA', 'Moving average'), ('N', 'Window size (points)'), ('Y', 'Selected variable')],
    params=[
        CalcParam(
            "window_points",
            "Window (points)",
            "int",
            5,
            help="Number of points in the rolling window.",
        )
    ],
    apply=_calc_moving_average,
))
