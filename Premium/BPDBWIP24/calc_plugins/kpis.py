from __future__ import annotations

"""KPI calculations (yields, cumulative totals, productivity).

These are commonly used bioprocess metrics that build on existing variables.
All calculations return a *time series* in the same long format as the input.
"""

from calculations import (
    CalcSpec,
    CalcParam,
    register,
    _derived_rows,
    _series_for_var,
    _merge_on_time,
    _convert_volume_to_L,
)

import numpy as np
import pandas as pd


def _ensure_choice(val: str, choices: set[str], default: str) -> str:
    v = (val or "").strip()
    return v if v in choices else default


def _c_per_scale_to_per_L(c_per: str) -> float:
    # Concentrations may be given per mL in some datasets.
    # To convert to per L, multiply by 1000.
    return 1000.0 if _ensure_choice(c_per, {"per L", "per mL"}, "per L") == "per mL" else 1.0


def _x_per_scale_to_per_L(x_per: str) -> float:
    # Biomass may be given per mL in some datasets.
    return 1000.0 if _ensure_choice(x_per, {"per L", "per mL"}, "per L") == "per mL" else 1.0


def _parse_optional_float(val, default=None):
    try:
        if val in (None, ""):
            return default
        return float(val)
    except Exception:
        return default


def _effective_volume_L(t: np.ndarray, vL: np.ndarray, *, t_switch_h: float | None, v_cont_L: float | None) -> np.ndarray:
    """Return an effective volume trace.

    If a switch time and a constant continuous volume are provided, use the measured
    volume before the switch and the constant volume after the switch. This helps when
    V is unreliable during continuous operation.
    """
    if t_switch_h is None or v_cont_L is None or not np.isfinite(v_cont_L) or v_cont_L <= 0:
        return vL
    out = vL.copy()
    out[np.isfinite(t) & (t >= t_switch_h)] = float(v_cont_L)
    return out


def _yield_cumulative(
    wide: pd.DataFrame,
    *,
    num_col: str,
    den_col: str,
    den_sign: float,
    eps: float,
) -> np.ndarray:
    """Cumulative yield from first finite point.

    y(t) = (num(t) - num(t0)) / (den_sign * (den(t) - den(t0)))

    Use den_sign = -1 for yields on *consumed* substrate (ΔS negative).
    Use den_sign = +1 for yields on biomass (ΔX positive).
    """
    num = pd.to_numeric(wide[num_col], errors="coerce").to_numpy(dtype=float)
    den = pd.to_numeric(wide[den_col], errors="coerce").to_numpy(dtype=float)

    # Find first index where both are finite
    ok = np.isfinite(num) & np.isfinite(den)
    if not np.any(ok):
        return np.full(len(wide), np.nan, dtype=float)
    i0 = int(np.argmax(ok))
    num0 = num[i0]
    den0 = den[i0]

    dnum = num - num0
    dden = den - den0
    with np.errstate(divide="ignore", invalid="ignore"):
        y = np.where(np.abs(dden) > eps, dnum / (den_sign * dden), np.nan)
    # Before start -> NaN
    y[: i0 + 1] = np.nan
    return y


def _apply_yield(
    df: pd.DataFrame,
    *,
    run_ids: list[str],
    config: dict,
    kind: str,
) -> pd.DataFrame:
    """Generic yield calculation.

    kind: one of 'Yxs', 'Yps', 'Ypx'
    """
    v1 = str(config.get("var_1", "")).strip()  # numerator variable
    v2 = str(config.get("var_2", "")).strip()  # denominator variable
    if not v1 or not v2:
        raise ValueError("Please choose both variables.")

    out_name_default = {"Yxs": "Y_X/S", "Yps": "Y_P/S", "Ypx": "Y_P/X"}.get(kind, "Y")
    out_name = str(config.get("output_name") or out_name_default).strip()

    eps = config.get("eps", 1e-9)
    try:
        eps = float(eps)
    except Exception:
        eps = 1e-9

    rows: list[pd.DataFrame] = []
    for rid in run_ids:
        df_run = df[df["RunId"] == rid]
        s1 = _series_for_var(df_run, v1)
        s2 = _series_for_var(df_run, v2)
        if s1.empty or s2.empty:
            continue

        wide = _merge_on_time({"a": s1, "b": s2})
        if wide.empty:
            continue

        # For yields, we interpolate onto a common timeline.
        den_sign = -1.0 if kind in {"Yxs", "Yps"} else 1.0
        y = _yield_cumulative(wide, num_col="a", den_col="b", den_sign=den_sign, eps=eps)
        t = wide["Time [h]"].to_numpy(dtype=float)
        rows.append(_derived_rows(df_run, t, y, out_name, source=f"calc:{out_name_default}"))

    return (
        pd.concat(rows, ignore_index=True)
        if rows
        else pd.DataFrame(columns=["Time [h]", "RunId", "RunName", "ExperimentNames", "Base Variable", "Value", "Source"])
    )


def _apply_amount_in_reactor(df: pd.DataFrame, *, run_ids: list[str], config: dict) -> pd.DataFrame:
    """Amount in reactor: n(t) = C(t) * V(t).

    - C is concentration (per L or per mL)
    - V is volume (L or mL)
    Output is an *amount* in the same mass units as C times volume units.
    """
    c_var = str(config.get("var_1", "")).strip()
    v_var = str(config.get("var_2", "")).strip()
    if not c_var or not v_var:
        raise ValueError("Please choose concentration (C) and volume (V) variables.")

    out_name = str(config.get("output_name") or "Amount").strip()
    c_per = _ensure_choice(str(config.get("c_per") or "per L"), {"per L", "per mL"}, "per L")
    vol_units = _ensure_choice(str(config.get("vol_units") or "L"), {"L", "mL"}, "L")

    c_scale = _c_per_scale_to_per_L(c_per)

    rows: list[pd.DataFrame] = []
    for rid in run_ids:
        df_run = df[df["RunId"] == rid]
        s_c = _series_for_var(df_run, c_var)
        s_v = _series_for_var(df_run, v_var)
        if s_c.empty or s_v.empty:
            continue
        wide = _merge_on_time({"c": s_c, "v": s_v})
        if wide.empty:
            continue
        t = wide["Time [h]"].to_numpy(dtype=float)
        c = pd.to_numeric(wide["c"], errors="coerce").to_numpy(dtype=float) * c_scale
        v = pd.to_numeric(wide["v"], errors="coerce").to_numpy(dtype=float)
        vL = _convert_volume_to_L(v, vol_units)
        n = c * vL
        rows.append(_derived_rows(df_run, t, n, out_name, source="calc:Amount"))

    return (
        pd.concat(rows, ignore_index=True)
        if rows
        else pd.DataFrame(columns=["Time [h]", "RunId", "RunName", "ExperimentNames", "Base Variable", "Value", "Source"])
    )


def _apply_cumulative_from_specific_rate(df: pd.DataFrame, *, run_ids: list[str], config: dict) -> pd.DataFrame:
    """Cumulative produced/consumed amount from a specific rate.

    If q is a specific rate (per biomass per time), then:
        dn/dt = q * (X * V)
    and
        n(t) = \int q X V dt
    """
    q_var = str(config.get("var_1", "")).strip()
    x_var = str(config.get("var_2", "")).strip()
    v_var = str(config.get("var_3", "")).strip()
    if not q_var or not x_var or not v_var:
        raise ValueError("Please choose specific rate (q), biomass (X) and volume (V) variables.")

    out_name = str(config.get("output_name") or "Cumulative").strip()
    biomass_per = _ensure_choice(str(config.get("biomass_per") or "per L"), {"per L", "per mL"}, "per L")
    vol_units = _ensure_choice(str(config.get("vol_units") or "L"), {"L", "mL"}, "L")
    # Optional continuous-phase handling (helps if V is unreliable during continuous).
    t_switch_h = _parse_optional_float(config.get("t_switch_h"), default=None)
    v_cont_L = _parse_optional_float(config.get("v_cont_L"), default=None)

    x_scale = _x_per_scale_to_per_L(biomass_per)

    rows: list[pd.DataFrame] = []
    for rid in run_ids:
        df_run = df[df["RunId"] == rid]
        s_q = _series_for_var(df_run, q_var)
        s_x = _series_for_var(df_run, x_var)
        s_v = _series_for_var(df_run, v_var)
        if s_q.empty or s_x.empty or s_v.empty:
            continue

        wide = _merge_on_time({"q": s_q, "x": s_x, "v": s_v})
        if wide.empty:
            continue
        t = wide["Time [h]"].to_numpy(dtype=float)
        q = pd.to_numeric(wide["q"], errors="coerce").to_numpy(dtype=float)
        x = pd.to_numeric(wide["x"], errors="coerce").to_numpy(dtype=float) * x_scale
        v = pd.to_numeric(wide["v"], errors="coerce").to_numpy(dtype=float)
        vL = _convert_volume_to_L(v, vol_units)
        vL_eff = _effective_volume_L(t, vL, t_switch_h=t_switch_h, v_cont_L=v_cont_L)

        # dn/dt
        r = q * x * vL_eff

        # cumulative integral (trapezoidal) from first point
        n = np.full_like(r, np.nan, dtype=float)
        ok = np.isfinite(t) & np.isfinite(r)
        if np.sum(ok) >= 2:
            tt = t[ok]
            rr = r[ok]
            # cumulative trapezoid
            cum = np.zeros_like(rr)
            for i in range(1, len(rr)):
                dt = tt[i] - tt[i - 1]
                cum[i] = cum[i - 1] + 0.5 * (rr[i] + rr[i - 1]) * dt
            n[ok] = cum

        rows.append(_derived_rows(df_run, t, n, out_name, source="calc:Cumulative"))

    return (
        pd.concat(rows, ignore_index=True)
        if rows
        else pd.DataFrame(columns=["Time [h]", "RunId", "RunName", "ExperimentNames", "Base Variable", "Value", "Source"])
    )


def _apply_productivity_volumetric(df: pd.DataFrame, *, run_ids: list[str], config: dict) -> pd.DataFrame:
    """Average volumetric productivity from a concentration time series.

    Prod_vol(t) = (P(t) - P(t0)) / (t - t0)
    """
    p_var = str(config.get("var_1", "")).strip()
    if not p_var:
        raise ValueError("Please choose the product concentration variable (P).")

    out_name = str(config.get("output_name") or "Prod_vol").strip()
    t0_h = config.get("t0_h", None)
    try:
        t0_h = None if t0_h in (None, "") else float(t0_h)
    except Exception:
        t0_h = None

    rows: list[pd.DataFrame] = []
    for rid in run_ids:
        df_run = df[df["RunId"] == rid]
        s_p = _series_for_var(df_run, p_var)
        if s_p.empty:
            continue
        s_p = s_p.sort_values("Time [h]")
        t = pd.to_numeric(s_p["Time [h]"], errors="coerce").to_numpy(dtype=float)
        p = pd.to_numeric(s_p["Value"], errors="coerce").to_numpy(dtype=float)
        ok = np.isfinite(t) & np.isfinite(p)
        if np.sum(ok) < 2:
            continue
        t = t[ok]
        p = p[ok]

        if t0_h is None:
            t0 = t[0]
            p0 = p[0]
        else:
            # use the first point at/after t0 as baseline
            idx = np.where(t >= t0_h)[0]
            if idx.size == 0:
                continue
            i0 = int(idx[0])
            t0 = t[i0]
            p0 = p[i0]

        prod = np.full_like(t, np.nan, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            dt = t - t0
            prod = np.where(dt > 0, (p - p0) / dt, np.nan)

        rows.append(_derived_rows(df_run, t, prod, out_name, source="calc:Prod_vol"))

    return (
        pd.concat(rows, ignore_index=True)
        if rows
        else pd.DataFrame(columns=["Time [h]", "RunId", "RunName", "ExperimentNames", "Base Variable", "Value", "Source"])
    )


def _apply_productivity_specific(df: pd.DataFrame, *, run_ids: list[str], config: dict) -> pd.DataFrame:
    """Average specific productivity (biomass-time normalized).

    q_avg(t) = (n_P(t) - n_P(t0)) / \int_{t0}^{t} (X V) dt
    with n_P = P V.
    """
    p_var = str(config.get("var_1", "")).strip()
    x_var = str(config.get("var_2", "")).strip()
    v_var = str(config.get("var_3", "")).strip()
    if not p_var or not x_var or not v_var:
        raise ValueError("Please choose product (P), biomass (X), and volume (V) variables.")

    out_name = str(config.get("output_name") or "Prod_spec").strip()
    biomass_per = _ensure_choice(str(config.get("biomass_per") or "per L"), {"per L", "per mL"}, "per L")
    c_per = _ensure_choice(str(config.get("c_per") or "per L"), {"per L", "per mL"}, "per L")
    vol_units = _ensure_choice(str(config.get("vol_units") or "L"), {"L", "mL"}, "L")
    t0_h = _parse_optional_float(config.get("t0_h"), default=None)
    # Optional continuous-phase handling
    t_switch_h = _parse_optional_float(config.get("t_switch_h"), default=None)
    v_cont_L = _parse_optional_float(config.get("v_cont_L"), default=None)

    x_scale = _x_per_scale_to_per_L(biomass_per)
    p_scale = _c_per_scale_to_per_L(c_per)

    rows: list[pd.DataFrame] = []
    for rid in run_ids:
        df_run = df[df["RunId"] == rid]
        s_p = _series_for_var(df_run, p_var)
        s_x = _series_for_var(df_run, x_var)
        s_v = _series_for_var(df_run, v_var)
        if s_p.empty or s_x.empty or s_v.empty:
            continue

        wide = _merge_on_time({"p": s_p, "x": s_x, "v": s_v})
        if wide.empty:
            continue
        t = wide["Time [h]"].to_numpy(dtype=float)
        p = pd.to_numeric(wide["p"], errors="coerce").to_numpy(dtype=float) * p_scale
        x = pd.to_numeric(wide["x"], errors="coerce").to_numpy(dtype=float) * x_scale
        v = pd.to_numeric(wide["v"], errors="coerce").to_numpy(dtype=float)
        vL = _convert_volume_to_L(v, vol_units)
        vL = _effective_volume_L(t, vL, t_switch_h=t_switch_h, v_cont_L=v_cont_L)

        nP = p * vL
        XV = x * vL

        ok = np.isfinite(t) & np.isfinite(nP) & np.isfinite(XV)
        qavg = np.full_like(t, np.nan, dtype=float)
        if np.sum(ok) < 2:
            rows.append(_derived_rows(df_run, t, qavg, out_name, source="calc:Prod_spec"))
            continue

        tt = t[ok]
        nP_ok = nP[ok]
        XV_ok = XV[ok]

        # baseline index
        if t0_h is None:
            i0 = 0
        else:
            idx = np.where(tt >= t0_h)[0]
            if idx.size == 0:
                rows.append(_derived_rows(df_run, t, qavg, out_name, source="calc:Prod_spec"))
                continue
            i0 = int(idx[0])

        nP0 = nP_ok[i0]

        # cumulative integral of XV from i0
        cumXV = np.full_like(tt, np.nan, dtype=float)
        cum = 0.0
        cumXV[i0] = 0.0
        for i in range(i0 + 1, len(tt)):
            dt = tt[i] - tt[i - 1]
            cum += 0.5 * (XV_ok[i] + XV_ok[i - 1]) * dt
            cumXV[i] = cum

        with np.errstate(divide="ignore", invalid="ignore"):
            qavg_ok = np.where(cumXV > 0, (nP_ok - nP0) / cumXV, np.nan)
        # map back
        qavg[ok] = qavg_ok
        # before baseline -> NaN
        qavg[ok][: i0 + 1] = np.nan

        rows.append(_derived_rows(df_run, t, qavg, out_name, source="calc:Prod_spec"))

    return (
        pd.concat(rows, ignore_index=True)
        if rows
        else pd.DataFrame(columns=["Time [h]", "RunId", "RunName", "ExperimentNames", "Base Variable", "Value", "Source"])
    )


def _apply_yield_from_specific_rates(df: pd.DataFrame, *, run_ids: list[str], config: dict, kind: str) -> pd.DataFrame:
    """Mode-agnostic yields from specific rates (fed-batch / continuous compatible).

    Uses cumulative generated/consumed amounts computed from specific rates:
        n_num(t) = \int q_num X V dt
        n_den(t) = \int q_den X V dt
    and then:
        Y(t) = n_num(t) / (sign * n_den(t))

    kind:
      - 'Yps' : qP / (-qS)
      - 'Yxs' : μ / (-qS)   (numerator uses μ as specific biomass formation rate)
      - 'Ypx' : qP / (μ)    (denominator uses μ)
    """
    if kind not in {"Yps", "Yxs", "Ypx"}:
        raise ValueError("Invalid yield kind")

    # Inputs
    v1 = str(config.get("var_1", "")).strip()  # qP or μ
    v2 = str(config.get("var_2", "")).strip()  # qS or μ
    x_var = str(config.get("var_3", "")).strip()
    v_var = str(config.get("var_4", "")).strip()
    if not v1 or not v2 or not x_var or not v_var:
        raise ValueError("Please choose the required variables.")

    out_default = {"Yps": "Y_P/S", "Yxs": "Y_X/S", "Ypx": "Y_P/X"}[kind]
    out_name = str(config.get("output_name") or out_default).strip()

    biomass_per = _ensure_choice(str(config.get("biomass_per") or "per L"), {"per L", "per mL"}, "per L")
    vol_units = _ensure_choice(str(config.get("vol_units") or "L"), {"L", "mL"}, "L")
    t0_h = _parse_optional_float(config.get("t0_h"), default=None)
    t_switch_h = _parse_optional_float(config.get("t_switch_h"), default=None)
    v_cont_L = _parse_optional_float(config.get("v_cont_L"), default=None)
    eps = _parse_optional_float(config.get("eps"), default=1e-9)

    x_scale = _x_per_scale_to_per_L(biomass_per)

    # Denominator sign convention
    # For Yps and Yxs the denominator is consumption (qS negative), so we use -(...) in denominator.
    den_sign = -1.0 if kind in {"Yps", "Yxs"} else 1.0

    rows: list[pd.DataFrame] = []
    for rid in run_ids:
        df_run = df[df["RunId"] == rid]
        s_num = _series_for_var(df_run, v1)
        s_den = _series_for_var(df_run, v2)
        s_x = _series_for_var(df_run, x_var)
        s_v = _series_for_var(df_run, v_var)
        if s_num.empty or s_den.empty or s_x.empty or s_v.empty:
            continue

        wide = _merge_on_time({"num": s_num, "den": s_den, "x": s_x, "v": s_v})
        if wide.empty:
            continue

        t = wide["Time [h]"].to_numpy(dtype=float)
        q_num = pd.to_numeric(wide["num"], errors="coerce").to_numpy(dtype=float)
        q_den = pd.to_numeric(wide["den"], errors="coerce").to_numpy(dtype=float)
        x = pd.to_numeric(wide["x"], errors="coerce").to_numpy(dtype=float) * x_scale
        v = pd.to_numeric(wide["v"], errors="coerce").to_numpy(dtype=float)
        vL = _convert_volume_to_L(v, vol_units)
        vL = _effective_volume_L(t, vL, t_switch_h=t_switch_h, v_cont_L=v_cont_L)

        # Choose baseline index
        ok = np.isfinite(t) & np.isfinite(q_num) & np.isfinite(q_den) & np.isfinite(x) & np.isfinite(vL)
        y = np.full_like(t, np.nan, dtype=float)
        if np.sum(ok) < 3:
            rows.append(_derived_rows(df_run, t, y, out_name, source=f"calc:{out_default}"))
            continue

        tt = t[ok]
        num_r = q_num[ok] * x[ok] * vL[ok]
        den_r = q_den[ok] * x[ok] * vL[ok]

        if t0_h is None:
            i0 = 0
        else:
            idx = np.where(tt >= t0_h)[0]
            if idx.size == 0:
                rows.append(_derived_rows(df_run, t, y, out_name, source=f"calc:{out_default}"))
                continue
            i0 = int(idx[0])

        # cumulative integrals from i0
        cum_num = np.full_like(tt, np.nan, dtype=float)
        cum_den = np.full_like(tt, np.nan, dtype=float)
        cum_num[i0] = 0.0
        cum_den[i0] = 0.0
        cnum = 0.0
        cden = 0.0
        for i in range(i0 + 1, len(tt)):
            dt = tt[i] - tt[i - 1]
            cnum += 0.5 * (num_r[i] + num_r[i - 1]) * dt
            cden += 0.5 * (den_r[i] + den_r[i - 1]) * dt
            cum_num[i] = cnum
            cum_den[i] = cden

        with np.errstate(divide="ignore", invalid="ignore"):
            yy = np.where(np.abs(cum_den) > float(eps), cum_num / (den_sign * cum_den), np.nan)
        # map back
        y_ok = yy
        y[ok] = y_ok
        # before baseline -> NaN
        y[ok][: i0 + 1] = np.nan

        rows.append(_derived_rows(df_run, t, y, out_name, source=f"calc:{out_default}"))

    return (
        pd.concat(rows, ignore_index=True)
        if rows
        else pd.DataFrame(columns=["Time [h]", "RunId", "RunName", "ExperimentNames", "Base Variable", "Value", "Source"])
    )


def _apply_productivity_from_specific_rate(
    df: pd.DataFrame,
    *,
    run_ids: list[str],
    config: dict,
    kind: str,
) -> pd.DataFrame:
    """Productivity based on a specific production rate qP.

    - Volumetric:  Prod_vol(t) = nP_gen(t) / (t-t0) / V_ref
    - Specific:    qP_avg(t)   = nP_gen(t) / \int XV dt

    where nP_gen(t) = \int qP X V dt.
    """
    if kind not in {"vol", "spec"}:
        raise ValueError("Invalid productivity kind")

    q_var = str(config.get("var_1", "")).strip()
    x_var = str(config.get("var_2", "")).strip()
    v_var = str(config.get("var_3", "")).strip()
    if not q_var or not x_var or not v_var:
        raise ValueError("Please choose qP, X and V variables.")

    out_default = "Prod_vol" if kind == "vol" else "qP_avg"
    out_name = str(config.get("output_name") or out_default).strip()

    biomass_per = _ensure_choice(str(config.get("biomass_per") or "per L"), {"per L", "per mL"}, "per L")
    vol_units = _ensure_choice(str(config.get("vol_units") or "L"), {"L", "mL"}, "L")
    t0_h = _parse_optional_float(config.get("t0_h"), default=None)
    t_switch_h = _parse_optional_float(config.get("t_switch_h"), default=None)
    v_cont_L = _parse_optional_float(config.get("v_cont_L"), default=None)

    v_ref_mode = _ensure_choice(
        str(config.get("v_ref_mode") or "current"),
        {"current", "initial", "constant"},
        "current",
    )
    v_ref_L = _parse_optional_float(config.get("v_ref_L"), default=None)

    x_scale = _x_per_scale_to_per_L(biomass_per)

    rows: list[pd.DataFrame] = []
    for rid in run_ids:
        df_run = df[df["RunId"] == rid]
        s_q = _series_for_var(df_run, q_var)
        s_x = _series_for_var(df_run, x_var)
        s_v = _series_for_var(df_run, v_var)
        if s_q.empty or s_x.empty or s_v.empty:
            continue
        wide = _merge_on_time({"q": s_q, "x": s_x, "v": s_v})
        if wide.empty:
            continue

        t = wide["Time [h]"].to_numpy(dtype=float)
        q = pd.to_numeric(wide["q"], errors="coerce").to_numpy(dtype=float)
        x = pd.to_numeric(wide["x"], errors="coerce").to_numpy(dtype=float) * x_scale
        v = pd.to_numeric(wide["v"], errors="coerce").to_numpy(dtype=float)
        vL = _convert_volume_to_L(v, vol_units)
        vL = _effective_volume_L(t, vL, t_switch_h=t_switch_h, v_cont_L=v_cont_L)

        ok = np.isfinite(t) & np.isfinite(q) & np.isfinite(x) & np.isfinite(vL)
        out = np.full_like(t, np.nan, dtype=float)
        if np.sum(ok) < 3:
            rows.append(_derived_rows(df_run, t, out, out_name, source=f"calc:{out_default}"))
            continue

        tt = t[ok]
        XV = x[ok] * vL[ok]
        r = q[ok] * XV  # dn/dt

        # baseline index
        if t0_h is None:
            i0 = 0
        else:
            idx = np.where(tt >= t0_h)[0]
            if idx.size == 0:
                rows.append(_derived_rows(df_run, t, out, out_name, source=f"calc:{out_default}"))
                continue
            i0 = int(idx[0])

        # cumulative product generated from i0
        cumP = np.full_like(tt, np.nan, dtype=float)
        cumXV = np.full_like(tt, np.nan, dtype=float)
        cumP[i0] = 0.0
        cumXV[i0] = 0.0
        cP = 0.0
        cXV = 0.0
        for i in range(i0 + 1, len(tt)):
            dt = tt[i] - tt[i - 1]
            cP += 0.5 * (r[i] + r[i - 1]) * dt
            cXV += 0.5 * (XV[i] + XV[i - 1]) * dt
            cumP[i] = cP
            cumXV[i] = cXV

        if kind == "spec":
            with np.errstate(divide="ignore", invalid="ignore"):
                out_ok = np.where(cumXV > 0, cumP / cumXV, np.nan)
        else:
            # volumetric productivity
            dt = tt - tt[i0]
            if v_ref_mode == "initial":
                vref = float(vL[ok][i0])
            elif v_ref_mode == "constant" and v_ref_L is not None and np.isfinite(v_ref_L) and v_ref_L > 0:
                vref = float(v_ref_L)
            else:
                vref = None  # use current volume
            with np.errstate(divide="ignore", invalid="ignore"):
                if vref is None:
                    out_ok = np.where((dt > 0) & (vL[ok] > 0), cumP / dt / vL[ok], np.nan)
                else:
                    out_ok = np.where((dt > 0) & (vref > 0), cumP / dt / vref, np.nan)

        out[ok] = out_ok
        out[ok][: i0 + 1] = np.nan

        rows.append(_derived_rows(df_run, t, out, out_name, source=f"calc:{out_default}"))

    return (
        pd.concat(rows, ignore_index=True)
        if rows
        else pd.DataFrame(columns=["Time [h]", "RunId", "RunName", "ExperimentNames", "Base Variable", "Value", "Source"])
    )


# ---------------- Register CalcSpecs ----------------



# ---------------------------------------------------------------------
# Consolidated KPI calculations (Option A): fewer entries, mode selectable
# ---------------------------------------------------------------------

def _apply_kpi_yield(df: pd.DataFrame, *, run_ids: list[str], config: dict) -> pd.DataFrame:
    """Unified yield coefficient calculation.

    Parameters
    ----------
    method:
        - 'Concentration-based (batch)' : uses concentration deltas (no volume correction)
        - 'From specific rates (fed-batch/conti)' : uses integrals of specific rates (mode-agnostic)
    yield_type:
        - 'Yx/s', 'Yp/s', 'Yp/x'
    """
    method = str(config.get("method", "From specific rates (fed-batch/conti)")).strip()
    ytype = str(config.get("yield_type", "Yp/s")).strip()

    if ytype not in {"Yx/s", "Yp/s", "Yp/x"}:
        raise ValueError("Invalid yield_type")

    if method.startswith("Concentration"):
        # concentration-based: uses X, S, P (var_1, var_2, var_3)
        x_var = str(config.get("var_1", "")).strip()
        s_var = str(config.get("var_2", "")).strip()
        p_var = str(config.get("var_3", "")).strip()

        cfg = dict(config)
        if ytype == "Yx/s":
            cfg["var_1"], cfg["var_2"] = x_var, s_var
            return _apply_yield(df, run_ids=run_ids, config=cfg, kind="Yxs")
        if ytype == "Yp/s":
            cfg["var_1"], cfg["var_2"] = p_var, s_var
            return _apply_yield(df, run_ids=run_ids, config=cfg, kind="Yps")
        # Yp/x
        cfg["var_1"], cfg["var_2"] = p_var, x_var
        return _apply_yield(df, run_ids=run_ids, config=cfg, kind="Ypx")

    # rate-based: uses qS (var_4), qP (var_5), mu (var_6), X (var_1), V (var_7)
    x_var = str(config.get("var_1", "")).strip()
    qs_var = str(config.get("var_4", "")).strip()
    qp_var = str(config.get("var_5", "")).strip()
    mu_var = str(config.get("var_6", "")).strip()
    v_var = str(config.get("var_7", "")).strip()

    cfg = dict(config)
    cfg["var_3"] = x_var
    cfg["var_4"] = v_var

    if ytype == "Yp/s":
        cfg["var_1"], cfg["var_2"] = qp_var, qs_var
        return _apply_yield_from_specific_rates(df, run_ids=run_ids, config=cfg, kind="Yps")
    if ytype == "Yx/s":
        cfg["var_1"], cfg["var_2"] = mu_var, qs_var
        return _apply_yield_from_specific_rates(df, run_ids=run_ids, config=cfg, kind="Yxs")
    # Yp/x
    cfg["var_1"], cfg["var_2"] = qp_var, mu_var
    return _apply_yield_from_specific_rates(df, run_ids=run_ids, config=cfg, kind="Ypx")


def _apply_kpi_cumulative(df: pd.DataFrame, *, run_ids: list[str], config: dict) -> pd.DataFrame:
    """Unified cumulative KPI.

    kind:
        - 'Amount in reactor (C·V)' : n = C * V
        - 'Cumulative generated (∫ q·X·V dt)' : n_gen = ∫ q X V dt (supports constant volume after switch)
    """
    kind = str(config.get("kind", "Amount in reactor (C·V)")).strip()
    if kind.startswith("Amount"):
        # uses C (var_1) and V (var_4)
        cfg = dict(config)
        cfg["var_1"] = str(config.get("var_1", "")).strip()
        cfg["var_2"] = str(config.get("var_4", "")).strip()
        # _apply_amount_in_reactor expects var_1=C, var_2=V
        return _apply_amount_in_reactor(df, run_ids=run_ids, config=cfg)

    # generated from q (var_2), X (var_3), V (var_4)
    cfg = dict(config)
    cfg["var_1"] = str(config.get("var_2", "")).strip()  # q
    cfg["var_2"] = str(config.get("var_3", "")).strip()  # X
    cfg["var_3"] = str(config.get("var_4", "")).strip()  # V
    return _apply_cumulative_from_specific_rate(df, run_ids=run_ids, config=cfg)


def _apply_kpi_productivity(df: pd.DataFrame, *, run_ids: list[str], config: dict) -> pd.DataFrame:
    """Unified productivity KPI.

    prod_type: 'Volumetric' | 'Specific'
    method:
        - 'From concentration (batch)' : uses P concentration (var_1)
        - 'From qP integral (fed-batch/conti)' : uses qP (var_2) integrated with X (var_3) and V (var_4)
    """
    prod_type = str(config.get("prod_type", "Volumetric")).strip()
    method = str(config.get("method", "From qP integral (fed-batch/conti)")).strip()

    if method.startswith("From concentration"):
        if prod_type.startswith("Volumetric"):
            return _apply_productivity_volumetric(df, run_ids=run_ids, config=config)
        return _apply_productivity_specific(df, run_ids=run_ids, config=config)

    cfg = dict(config)
    cfg["var_1"] = str(config.get("var_2", "")).strip()  # qP
    cfg["var_2"] = str(config.get("var_3", "")).strip()  # X
    cfg["var_3"] = str(config.get("var_4", "")).strip()  # V
    kind = "vol" if prod_type.startswith("Volumetric") else "spec"
    return _apply_productivity_from_specific_rate(df, run_ids=run_ids, config=cfg, kind=kind)


register(
    CalcSpec(
        key="kpi_yield",
        name="Yield coefficient (select type / mode)",
        description="Compute yield coefficients. Use concentration-based mode for batch; use specific-rate mode for fed-batch/continuous (recommended).",
        input_vars=[
            "Biomass concentration X",
            "Substrate concentration S (batch mode)",
            "Product concentration P (batch mode)",
            "Specific substrate rate qS (rate mode)",
            "Specific product rate qP (rate mode)",
            "Specific growth rate μ (rate mode)",
            "Volume V (rate mode)",
        ],
        category="KPIs",
        formula_latex=r"""\mathrm{Concentration-based\ (batch):}\\
Y_{X/S}(t)=\frac{X(t)-X(t_0)}{-(S(t)-S(t_0))}\\
Y_{P/S}(t)=\frac{P(t)-P(t_0)}{-(S(t)-S(t_0))}\\
Y_{P/X}(t)=\frac{P(t)-P(t_0)}{X(t)-X(t_0)}\\
\mathrm{From\ specific\ rates\ (fed-batch/conti):}\\
Y_{P/S}(t)=\frac{\int q_P\,X\,V\,dt}{\int -q_S\,X\,V\,dt}\\
Y_{X/S}(t)=\frac{\int \mu\,X\,V\,dt}{\int -q_S\,X\,V\,dt}\\
Y_{P/X}(t)=\frac{\int q_P\,X\,V\,dt}{\int \mu\,X\,V\,dt}""",
        formula_legend=[
            "Y  Yield coefficient",
            "X  Biomass concentration",
            "S  Substrate concentration",
            "P  Product concentration",
            "qS Specific substrate consumption rate",
            "qP Specific product formation rate",
            "μ  Specific growth rate",
            "V  Culture volume (optionally constant post-switch)",
        ],
        params=[
            CalcParam("yield_type", "Yield type", type="choice", default="Yp/s", choices=["Yx/s", "Yp/s", "Yp/x"]),
            CalcParam("method", "Method", type="choice", default="From specific rates (fed-batch/conti)", choices=["From specific rates (fed-batch/conti)", "Concentration-based (batch)"]),
            CalcParam("biomass_per", "X is given", type="str", default="per L", choices=["per L", "per mL"]),
            CalcParam("vol_units", "Volume units", type="str", default="L", choices=["L", "mL"]),
            CalcParam("t0_h", "Baseline time t0 [h] (optional)", type="float", default=None, help="If empty, uses first point."),
            CalcParam("t_switch_h", "Switch to continuous at time [h] (optional)", type="float", default=None, help="If set together with V_cont_L, uses constant volume after switch."),
            CalcParam("v_cont_L", "Continuous volume V [L] (optional)", type="float", default=None, help="Constant volume used after switch."),
            CalcParam("eps", "Epsilon (min value)", type="float", default=1e-9, help="Numerical safeguard for log/division; values <= eps are treated as invalid."),
        ],
        apply=_apply_kpi_yield,
    )
)

register(
    CalcSpec(
        key="kpi_cumulative",
        name="Cumulative KPI (amount or generated)",
        description="Compute either amount in reactor (C·V) or cumulative generated/consumed amount from a specific rate (∫ q·X·V dt).",
        input_vars=[
            "Concentration C (for C·V)",
            "Specific rate q (for ∫ q·X·V dt)",
            "Biomass concentration X (for ∫ q·X·V dt)",
            "Volume V",
        ],
        category="KPIs",
        formula_latex=r"""\mathrm{Amount\ in\ reactor:}\quad n(t)=C(t)\,V(t)\\
\mathrm{Cumulative\ generated/consumed:}\quad n_{gen}(t)=\int_{t_0}^{t} q(\tau)\,X(\tau)\,V(\tau)\,d\tau""",
        formula_legend=[
            "n      Amount in reactor",
            "n_gen  Cumulative generated/consumed amount",
            "C      Concentration",
            "q      Specific rate (production + / consumption -)",
            "X      Biomass concentration",
            "V      Culture volume (optionally constant post-switch)",
        ],
        params=[
            CalcParam("kind", "Cumulative kind", type="choice", default="Amount in reactor (C·V)", choices=["Amount in reactor (C·V)", "Cumulative generated (∫ q·X·V dt)"]),
            CalcParam("c_per", "C is given", type="str", default="per L", choices=["per L", "per mL"]),
            CalcParam("biomass_per", "X is given", type="str", default="per L", choices=["per L", "per mL"]),
            CalcParam("vol_units", "Volume units", type="str", default="L", choices=["L", "mL"]),
            CalcParam("t0_h", "Baseline time t0 [h] (optional)", type="float", default=None, help="If empty, uses first point."),
            CalcParam("t_switch_h", "Switch to continuous at time [h] (optional)", type="float", default=None, help="If set together with V_cont_L, uses constant volume after switch."),
            CalcParam("v_cont_L", "Continuous volume V [L] (optional)", type="float", default=None, help="Constant volume used after switch."),
        ],
        apply=_apply_kpi_cumulative,
    )
)

register(
    CalcSpec(
        key="kpi_productivity",
        name="Productivity (select type / mode)",
        description="Compute volumetric or specific productivity. Use qP-integral mode for fed-batch/continuous (recommended).",
        input_vars=[
            "Product concentration P (batch mode)",
            "Specific production rate qP (rate mode)",
            "Biomass concentration X (rate mode)",
            "Volume V (rate mode)",
        ],
        category="KPIs",
        formula_latex=r"""\mathrm{From\ concentration\ (batch):}\\
\mathrm{Prod}_{vol}(t)=\frac{P(t)-P(t_0)}{t-t_0}\\
\mathrm{From\ q_P\ integral\ (fed-batch/conti):}\\
n_{P,gen}(t)=\int q_P\,X\,V\,dt\\
\mathrm{Prod}_{vol}(t)=\frac{n_{P,gen}(t)}{(t-t_0)\,V_{ref}}\\
q_{P,avg}(t)=\frac{n_{P,gen}(t)}{\int X\,V\,dt}""",
        formula_legend=[
            "Prod_vol  Volumetric productivity",
            "qP,avg    Average specific productivity",
            "P         Product concentration",
            "qP        Specific product formation rate",
            "X         Biomass concentration",
            "V         Culture volume (optionally constant post-switch)",
            "Vref      Reference volume for volumetric productivity",
        ],
        params=[
            CalcParam("prod_type", "Productivity type", type="choice", default="Volumetric", choices=["Volumetric", "Specific"]),
            CalcParam("method", "Method", type="choice", default="From qP integral (fed-batch/conti)", choices=["From qP integral (fed-batch/conti)", "From concentration (batch)"]),
            CalcParam("c_per", "P is given", type="str", default="per L", choices=["per L", "per mL"]),
            CalcParam("biomass_per", "X is given", type="str", default="per L", choices=["per L", "per mL"]),
            CalcParam("vol_units", "Volume units", type="str", default="L", choices=["L", "mL"]),
            CalcParam("t0_h", "Baseline time t0 [h] (optional)", type="float", default=None, help="If empty, uses first point."),
            CalcParam("vref_mode", "Reference volume Vref", type="choice", default="current", choices=["current", "initial", "constant"]),
            CalcParam("vref_L", "Constant Vref [L] (if selected)", type="float", default=None),
            CalcParam("t_switch_h", "Switch to continuous at time [h] (optional)", type="float", default=None, help="If set together with V_cont_L, uses constant volume after switch."),
            CalcParam("v_cont_L", "Continuous volume V [L] (optional)", type="float", default=None, help="Constant volume used after switch."),
        ],
        apply=_apply_kpi_productivity,
    )
)
