from __future__ import annotations

from calculations import CalcSpec, CalcParam, register
from calculations import _series_for_var, _derived_rows, _asof_match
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

        _ptxt = f"min_dt={min_dt:g} h" if (min_dt and float(min_dt) > 0) else ""
        _src = "calc:Derivative (rate)" + (f" ({_ptxt})" if _ptxt else "")
        rows.append(_derived_rows(df_run, t_mid, rate, out_name, source=_src))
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
        _src = f"calc:Moving average (window={window} pts)"
        rows.append(_derived_rows(df_run, t, s, out_name, source=_src))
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


def _calc_calibrate_signal(df: pd.DataFrame, *, run_ids: list[str], config: dict) -> pd.DataFrame:
    """Calibrate one signal against another (universal regression calibration).

    Example: online Absorbance -> offline OD.

    Strategy (per run):
    1) Sample the signal (X) at the reference timestamps (Y) using merge_asof.
    2) Fit a regression model Y = f(X).
    3) Apply f(X) to the full signal series to create a calibrated signal.
    """
    x_var = str(config.get("var_1", "") or "").strip()
    y_var = str(config.get("var_2", "") or "").strip()
    if not x_var or not y_var:
        raise ValueError("Please choose both a signal (to calibrate) and a reference variable.")

    model = str(config.get("model", "Linear") or "Linear").strip()
    direction = str(config.get("match_direction", "nearest") or "nearest").strip().lower()
    tolerance_h = config.get("match_tolerance_h", 0.5)
    tolerance_h = None if tolerance_h in (None, "", 0, 0.0) else float(tolerance_h)
    min_pairs = int(config.get("min_pairs", 3) or 3)

    default_out = str(config.get("output_name") or f"{x_var} calibrated to {y_var}").strip()

    def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Coefficient of determination.

        Returns NaN if the variance of y_true is 0.
        """
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)
        m = np.isfinite(y_true) & np.isfinite(y_pred)
        if int(m.sum()) < 2:
            return float("nan")
        yt = y_true[m]
        yp = y_pred[m]
        ss_res = float(np.nansum((yt - yp) ** 2))
        ss_tot = float(np.nansum((yt - float(np.nanmean(yt))) ** 2))
        if ss_tot == 0:
            return float("nan")
        return 1.0 - (ss_res / ss_tot)

    def _fit(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, str, float]:
        """Return (coeffs, human_readable, r_squared)."""
        if model == "Linear (through origin)":
            denom = np.nansum(x * x)
            if denom == 0:
                raise ValueError("Cannot fit through-origin model: all X values are zero.")
            a = np.nansum(x * y) / denom
            y_pred = a * x
            return np.array([a, 0.0], dtype=float), f"y={a:.4g}·x", _r2(y, y_pred)
        if model == "Quadratic":
            c2, c1, c0 = np.polyfit(x, y, deg=2)
            y_pred = c2 * x * x + c1 * x + c0
            return np.array([c2, c1, c0], dtype=float), f"y={c2:.4g}·x² + {c1:.4g}·x + {c0:.4g}", _r2(y, y_pred)

        # Default: Linear
        c1, c0 = np.polyfit(x, y, deg=1)
        y_pred = c1 * x + c0
        return np.array([c1, c0], dtype=float), f"y={c1:.4g}·x + {c0:.4g}", _r2(y, y_pred)

    def _apply_model(coeffs: np.ndarray, x: np.ndarray) -> np.ndarray:
        if model == "Quadratic":
            return coeffs[0] * x * x + coeffs[1] * x + coeffs[2]
        # linear forms stored as [a,b]
        return coeffs[0] * x + coeffs[1]

    rows = []
    for rid in run_ids:
        df_run = df[df["RunId"] == rid]
        x_series = _series_for_var(df_run, x_var)
        y_series = _series_for_var(df_run, y_var)
        if x_series.empty or y_series.empty:
            continue

        # Build calibration pairs by sampling X at Y timestamps
        y_t = y_series["Time [h]"].to_numpy(dtype=float)
        x_at_y = _asof_match(y_t, x_series, tolerance_h=tolerance_h, direction=direction)
        y_vals = y_series["Value"].to_numpy(dtype=float)

        mask = np.isfinite(x_at_y) & np.isfinite(y_vals)
        if int(mask.sum()) < min_pairs:
            # Not enough overlap to fit a calibration
            continue

        x_fit = x_at_y[mask]
        y_fit = y_vals[mask]

        try:
            coeffs, human, r2 = _fit(x_fit, y_fit)
        except Exception:
            continue

        # Apply to the full X signal timeline
        x_t_full = x_series["Time [h]"].to_numpy(dtype=float)
        x_full = x_series["Value"].to_numpy(dtype=float)
        y_cal = _apply_model(coeffs, x_full)

        out_name = default_out
        r2_txt = "" if not np.isfinite(r2) else f"; R²={r2:.4f}"
        # Source should point to the calculation dropdown name (CalcSpec.name), not the output variable.
        src = f"calc:Calibrate signal using reference ({human}{r2_txt}; ref={y_var})"
        rows.append(_derived_rows(df_run, x_t_full, y_cal, out_name, source=src))

    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["Time [h]","RunId","RunName","ExperimentNames","Base Variable","Value","Source"])


register(CalcSpec(
    category="Calibration",
    key="calibrate_signal",
    name="Calibrate signal using reference",
    description=(
        "Fit a regression between a signal and a reference variable and apply it to the full signal. "
        "Typical use: calibrate online Absorbance to offline OD."
    ),
    input_vars=["Signal to calibrate (X)", "Reference variable (Y)"],
    formula_latex="\\begin{aligned}\nY &= f(X)\\\\\n\\hat{Y}(t) &= f(X(t))\n\\end{aligned}",
    formula_legend=[("X", "Signal to calibrate (e.g., online probe)"), ("Y", "Reference (e.g., offline measurement)")],
    params=[
        CalcParam(
            "model",
            "Model",
            "str",
            "Linear",
            choices=["Linear", "Linear (through origin)", "Quadratic"],
            help="Regression model used for calibration (Y as a function of X).",
        ),
        CalcParam(
            "match_tolerance_h",
            "Match tolerance [h]",
            "float",
            0.5,
            help="Max allowed time mismatch when sampling X at Y timestamps. Use 0 to disable tolerance.",
        ),
        CalcParam(
            "match_direction",
            "Match direction",
            "str",
            "nearest",
            choices=["nearest", "backward", "forward"],
            help="How to match X values to Y timestamps.",
        ),
        CalcParam(
            "min_pairs",
            "Minimum overlap points",
            "int",
            3,
            help="Minimum number of matched points required to fit the calibration.",
        ),
    ],
    apply=_calc_calibrate_signal,
))
