from __future__ import annotations

from calculations import CalcSpec, CalcParam, register
from calculations import _series_for_var, _derived_rows, _asof_match
import numpy as np
import pandas as pd

"""
Auto-registered calculation plugins.

This module is discovered automatically at startup.
"""

def _calc_specific_growth_rate_batch(df: pd.DataFrame, *, run_ids: list[str], config: dict) -> pd.DataFrame:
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
        rows.append(_derived_rows(df_run, t_mid, mu, out_name, source="calc:Specific growth rate μ (batch)"))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["Time [h]","RunId","RunName","ExperimentNames","Base Variable","Value","Source"])


def _calc_specific_growth_rate_fedbatch(df: pd.DataFrame, *, run_ids: list[str], config: dict) -> pd.DataFrame:
    """Fed-batch specific growth rate that accounts for volume changes.

    Using biomass concentration X and culture volume V:
        mu = d ln(X·V) / dt = d ln X / dt + d ln V / dt
    """
    xvar = str(config.get("var_1", "")).strip()
    vvar = str(config.get("var_2", "")).strip()
    if not xvar:
        raise ValueError("Please choose a biomass variable.")
    if not vvar:
        raise ValueError("Please choose a volume variable.")

    window = int(config.get("window_points", 3) or 3)
    if window < 2:
        raise ValueError("Window (points) must be >= 2.")

    vol_units = str(config.get("vol_units", "L") or "L")
    if vol_units not in {"L", "mL"}:
        raise ValueError("Volume units must be 'L' or 'mL'.")

    max_gap = config.get("max_time_gap_h", None)
    max_gap = None if max_gap in (None, "", "None") else float(max_gap)

    out_name = str(config.get("output_name") or "mu [1/h]").strip()
    eps = float(config.get("eps", 1e-9) or 1e-9)

    rows: list[pd.DataFrame] = []
    for rid in run_ids:
        df_run = df[df["RunId"] == rid]
        xs = _series_for_var(df_run, xvar)
        vs = _series_for_var(df_run, vvar)
        if xs.shape[0] < 2 or vs.shape[0] < 1:
            continue

        t = xs["Time [h]"].to_numpy(dtype=float)
        x = xs["Value"].to_numpy(dtype=float)
        v = _asof_match(
            t,
            vs[["Time [h]", "Value"]].rename(columns={"Time [h]": "Time [h]", "Value": "Value"}),
            tolerance_h=max_gap,
            direction="nearest",
        )

        # Unit handling
        if vol_units == "mL":
            v = v / 1000.0

        # biomass amount ~ X*V
        amount = x * v
        amount = np.where(amount > eps, amount, np.nan)
        ln_amount = np.log(amount)

        dt = np.diff(t)
        dln = np.diff(ln_amount)
        with np.errstate(divide="ignore", invalid="ignore"):
            mu = np.where(dt != 0, dln / dt, np.nan)

        if len(mu) >= window:
            mu = pd.Series(mu).rolling(window=window, min_periods=window).mean().to_numpy()

        t_mid = t[1:]
        rows.append(_derived_rows(df_run, t_mid, mu, out_name, source="calc:Specific growth rate μ (fed-batch; dilution-corrected)"))

    return (
        pd.concat(rows, ignore_index=True)
        if rows
        else pd.DataFrame(columns=["Time [h]", "RunId", "RunName", "ExperimentNames", "Base Variable", "Value", "Source"])
    )


def _calc_specific_growth_rate_switch_continuous(df: pd.DataFrame, *, run_ids: list[str], config: dict) -> pd.DataFrame:
    """Specific growth rate for batch/fed-batch followed by a continuous phase.

    Motivation:
      - During the batch/fed-batch phase, volume changes dilute the culture, so use biomass amount (X·V).
      - During the continuous phase, the online volume signal may be unreliable; use chemostat relation instead.

    Behavior:
      - For times < t_switch_h:  μ = d ln(X·V)/dt
      - For times ≥ t_switch_h:  μ = d ln(X)/dt + D

    Inputs:
      var_1: biomass concentration X
      var_2: culture volume V (used before switch)
      var_3: feed rate Fin (optional; used to compute D after switch if enabled)
    """
    xvar = str(config.get("var_1", "")).strip()
    vvar = str(config.get("var_2", "")).strip()
    finvar = str(config.get("var_3", "")).strip()
    if not xvar or not vvar:
        raise ValueError("Please choose a biomass variable X and a volume variable V.")

    t_switch = float(config.get("t_switch_h", 0.0) or 0.0)

    d_mode = str(config.get("d_mode", "constant") or "constant").strip()
    if d_mode not in {"constant", "from_feed"}:
        d_mode = "constant"

    D_const = float(config.get("d_const", 0.0) or 0.0)
    v_cont_L = float(config.get("v_cont_L", 0.0) or 0.0)
    fin_units = str(config.get("fin_units", "L/h") or "L/h")
    if fin_units not in {"L/h", "mL/h"}:
        fin_units = "L/h"

    # Validate D settings
    if d_mode == "constant":
        if D_const <= 0:
            raise ValueError("Please provide a positive constant dilution rate D for the continuous phase.")
    else:
        if not finvar:
            raise ValueError("D mode 'from feed rate' requires selecting a feed rate variable Fin.")
        if v_cont_L <= 0:
            raise ValueError("D mode 'from feed rate' requires a positive constant continuous volume V_cont [L].")

    window = int(config.get("window_points", 3) or 3)
    if window < 2:
        raise ValueError("Window (points) must be >= 2.")

    vol_units = str(config.get("vol_units", "L") or "L")
    if vol_units not in {"L", "mL"}:
        raise ValueError("Volume units must be 'L' or 'mL'.")

    max_gap = config.get("max_time_gap_h", None)
    max_gap = None if max_gap in (None, "", "None") else float(max_gap)

    min_dt_h = float(config.get("min_dt_h", 0.0) or 0.0)

    out_name = str(config.get("output_name") or "mu [1/h]").strip()
    eps = float(config.get("eps", 1e-9) or 1e-9)

    rows: list[pd.DataFrame] = []
    for rid in run_ids:
        df_run = df[df["RunId"] == rid]
        xs = _series_for_var(df_run, xvar)
        vs = _series_for_var(df_run, vvar)
        if xs.shape[0] < 2 or vs.shape[0] < 1:
            continue

        t = xs["Time [h]"].to_numpy(dtype=float)
        x = xs["Value"].to_numpy(dtype=float)

        # Match V to X timestamps (only needed for the pre-switch part)
        v = _asof_match(
            t,
            vs[["Time [h]", "Value"]].rename(columns={"Time [h]": "Time [h]", "Value": "Value"}),
            tolerance_h=max_gap,
            direction="nearest",
        )
        if vol_units == "mL":
            v = v / 1000.0

        mu_times: list[float] = []
        mu_vals: list[float] = []

        # --- Before switch: μ = d ln(X·V) / dt ---
        pre_idx = np.where(np.isfinite(t) & np.isfinite(x) & np.isfinite(v) & (v > 0) & (t < t_switch))[0]
        for j in range(1, len(pre_idx)):
            i0, i1 = int(pre_idx[j - 1]), int(pre_idx[j])
            dt = float(t[i1] - t[i0])
            if not np.isfinite(dt) or dt <= 0:
                continue
            if min_dt_h > 0 and dt < min_dt_h:
                continue

            a0 = float(x[i0] * v[i0])
            a1 = float(x[i1] * v[i1])
            if not (np.isfinite(a0) and np.isfinite(a1)):
                continue
            if a0 <= eps or a1 <= eps:
                continue

            mu_times.append(float(t[i1]))
            mu_vals.append(float((np.log(a1) - np.log(a0)) / dt))

        # Prepare D(t) in the continuous phase
        fin = None
        if d_mode == "from_feed":
            fins = _series_for_var(df_run, finvar)
            if fins.empty:
                continue
            fin = fins.sort_values("Time [h]")

        # --- After switch: μ = d ln(X) / dt + D ---
        post_idx = np.where(np.isfinite(t) & np.isfinite(x) & (t >= t_switch))[0]
        for j in range(1, len(post_idx)):
            i0, i1 = int(post_idx[j - 1]), int(post_idx[j])
            dt = float(t[i1] - t[i0])
            if not np.isfinite(dt) or dt <= 0:
                continue
            if min_dt_h > 0 and dt < min_dt_h:
                continue

            x0 = float(x[i0])
            x1 = float(x[i1])
            if not (np.isfinite(x0) and np.isfinite(x1)):
                continue
            if x0 <= eps or x1 <= eps:
                continue

            # Determine D for this point
            if d_mode == "constant":
                D_here = D_const
            else:
                # Use nearest feed-rate sample to the interval end time
                t_here = float(t[i1])
                # asof match Fin
                fin_val = _asof_match(
                    np.asarray([t_here], dtype=float),
                    fin[["Time [h]", "Value"]].rename(columns={"Time [h]": "Time [h]", "Value": "Value"}),
                    tolerance_h=max_gap,
                    direction="nearest",
                )[0]
                if not np.isfinite(fin_val):
                    continue
                fin_Lph = float(fin_val) / 1000.0 if fin_units == "mL/h" else float(fin_val)
                D_here = fin_Lph / float(v_cont_L)

            mu_times.append(float(t[i1]))
            mu_vals.append(float((np.log(x1) - np.log(x0)) / dt + D_here))

        if not mu_times:
            continue

        # Sort by time then optionally smooth (rolling mean over computed points)
        order = np.argsort(np.asarray(mu_times, dtype=float))
        t_out = np.asarray(mu_times, dtype=float)[order]
        mu_out = np.asarray(mu_vals, dtype=float)[order]
        if len(mu_out) >= window:
            mu_out = pd.Series(mu_out).rolling(window=window, min_periods=window).mean().to_numpy()

        rows.append(_derived_rows(df_run, t_out, mu_out, out_name, source="calc:Specific growth rate μ (fed-batch → continuous; switch time)"))

    return (
        pd.concat(rows, ignore_index=True)
        if rows
        else pd.DataFrame(columns=["Time [h]", "RunId", "RunName", "ExperimentNames", "Base Variable", "Value", "Source"])
    )


register(CalcSpec(
    category="Growth",
    key="specific_growth_rate",
    name="Specific growth rate μ (batch)",
    description="Batch: μ = d(ln X)/dt, computed from point-to-point slopes (optionally smoothed).",
    input_vars=["Biomass variable"],
    formula="",
    formula_latex="\\begin{aligned}\n\\mu &= \\frac{d\\ln X}{dt}\\approx\\frac{\\ln X_i-\\ln X_{i-1}}{t_i-t_{i-1}}\n\\end{aligned}",
    formula_legend=[("μ", "Specific growth rate"), ("X", "Biomass concentration")],
    params=[
        CalcParam(
            "window_points",
            "Window (points)",
            "int",
            3,
            help="Number of points for rolling mean smoothing of the slope.",
        ),
        CalcParam(
            "eps",
            "Epsilon",
            "float",
            1e-9,
            help="Small value to avoid log(0).",
        ),
    ],
    apply=_calc_specific_growth_rate_batch,
))


register(CalcSpec(
    category="Growth",
    key="specific_growth_rate_fedbatch",
    name="Specific growth rate μ (fed-batch; dilution-corrected)",
    description="Fed-batch: μ = d ln(X·V)/dt (accounts for culture dilution due to volume increase).",
    input_vars=["Biomass variable X", "Volume variable V"],
    formula="",
    formula_latex="\\begin{aligned}\n\\mu &= \\frac{d\\ln(XV)}{dt}\\;=\\;\\frac{d\\ln X}{dt}+\\frac{d\\ln V}{dt}\\\\\n&\\approx\\frac{\\ln(X_iV_i)-\\ln(X_{i-1}V_{i-1})}{t_i-t_{i-1}}\n\\end{aligned}",
    formula_legend=[("μ", "Specific growth rate"), ("X", "Biomass concentration"), ("V", "Culture volume")],
    params=[
        CalcParam("vol_units", "Volume units", "choice", "L", ["L", "mL"], "Unit of the selected volume signal."),
        CalcParam(
            "window_points",
            "Window (points)",
            "int",
            3,
            help="Number of points for rolling mean smoothing of the slope.",
        ),
        CalcParam("max_time_gap_h", "Max time mismatch [h] (optional)", "float", None, None, "Maximum allowed mismatch when matching V to X timestamps. Leave empty to always match nearest."),
        CalcParam(
            "eps",
            "Epsilon",
            "float",
            1e-9,
            help="Small value to avoid log(0).",
        ),
    ],
    apply=_calc_specific_growth_rate_fedbatch,
))


 
register(CalcSpec(
    category="Growth",
    key="specific_growth_rate_switch_continuous",
    name="Specific growth rate μ (fed-batch → continuous; switch time)",
    description="Before switch: μ = d ln(X·V)/dt (dilution-corrected). After switch: μ = d(ln X)/dt + D (D constant or computed from feed rate/volume).",
    input_vars=["Biomass variable X", "Volume variable V (used before switch)", "Feed rate Fin (optional, post-switch)"],
    formula="",
    formula_latex="\\begin{aligned}\n\\mathrm{Before\ switch: }\\;\\mu &= \\frac{d\\ln(XV)}{dt}\\approx\\frac{\\ln(X_iV_i)-\\ln(X_{i-1}V_{i-1})}{t_i-t_{i-1}}\\\\\n\\mathrm{After\ switch: }\\;\\mu &= \\frac{d\\ln X}{dt} + D\\approx\\frac{\\ln X_i-\\ln X_{i-1}}{t_i-t_{i-1}} + D\n\\end{aligned}",
    formula_legend=[("μ", "Specific growth rate"), ("X", "Biomass concentration"), ("V", "Culture volume (pre-switch)"), ("D", "Dilution rate (post-switch)"), ("F_{in}", "Feed rate (post-switch, optional)")],
    params=[
        CalcParam("t_switch_h", "Switch to continuous at time [h]", "float", 0.0, None, "Time when the process entered continuous mode. For times < switch: fed-batch formula. For times ≥ switch: chemostat formula."),
        CalcParam("d_mode", "Dilution rate mode", "choice", "constant", ["constant", "from_feed"], "Post-switch: use a constant D or compute D(t)=Fin(t)/Vcont."),
        CalcParam("d_const", "Dilution rate D [1/h] (if constant)", "float", 0.0, None, "Post-switch constant dilution rate."),
        CalcParam("v_cont_L", "Continuous volume Vcont [L] (if D from feed)", "float", 0.0, None, "Post-switch constant volume used for D(t)=Fin/Vcont."),
        CalcParam("fin_units", "Feed-rate units", "choice", "L/h", ["L/h", "mL/h"], "Units of Fin if D is computed from feed."),
        CalcParam("vol_units", "Volume units", "choice", "L", ["L", "mL"], "Unit of the selected volume signal (before the switch)."),
        CalcParam("max_time_gap_h", "Max time mismatch [h] (optional)", "float", None, None, "Maximum allowed mismatch when matching V to X timestamps (pre-switch). Leave empty to always match nearest."),
        CalcParam("min_dt_h", "Min Δt [h] (optional)", "float", 0.0, None, "Optional: ignore point pairs closer than this to avoid noisy slopes."),
        CalcParam(
            "window_points",
            "Window (points)",
            "int",
            3,
            help="Number of points for rolling mean smoothing of the computed μ values.",
        ),
        CalcParam(
            "eps",
            "Epsilon",
            "float",
            1e-9,
            help="Small value used to avoid log(0) and instability for very small values.",
        ),
    ],
    apply=_calc_specific_growth_rate_switch_continuous,
))
