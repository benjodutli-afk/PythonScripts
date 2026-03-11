from __future__ import annotations

# Specific rates / RQ calculations — plugin version
# Metadata restored to match the legacy (pre-plugin) Calculation tab.

from calculations import (
    CalcSpec,
    CalcParam,
    register,
    _derived_rows,
    _require_cols,
    _series_for_var,
    _asof_match,
)
import numpy as np
import pandas as pd

def _calc_specific_rate_volumetric_over_biomass(
    df: pd.DataFrame,
    *,
    run_ids: list[str],
    config: dict,
    kind: str,
    default_name: str,
) -> pd.DataFrame:
    """Compute a specific rate from a *volumetric* rate and biomass concentration.

    Assumptions (as discussed):
      - The input rate variable is already volumetric (e.g. mmol/L/h). This applies to both OUR and CER.
      - The biomass variable is a concentration (e.g. g/L).

    Therefore (after ensuring both are on the same "per volume" basis):
      q(t) = rate(t) / x(t)

    Important alignment behavior:
      - The result is evaluated **only at biomass timestamps**.
      - For each biomass point, the nearest rate value is used (merge_asof).
      - You can set a maximum allowed time mismatch; if exceeded, the point becomes NaN.
    """

    rate_var = str(config.get("var_1", "")).strip()
    biomass_var = str(config.get("var_2", "")).strip()

    if not rate_var:
        raise ValueError("Please choose the input rate variable.")
    if not biomass_var:
        raise ValueError("Please choose the biomass variable (X).")

    out_name = str(config.get("output_name") or default_name).strip()

    # Map to the calculation dropdown names (CalcSpec.name)
    _dropdown_name = {
        "qO2": "qO2 (specific O2 uptake)",
        "qCO2": "qCO2 (specific CO2 production)",
    }.get(kind, kind)

    # If biomass is provided per mL (e.g., cells/mL or g/mL) while rates are per L,
    # convert biomass to per L so units become "per biomass" correctly.
    biomass_basis = str(config.get("biomass_per", "per L")).strip()
    if biomass_basis not in {"per L", "per mL"}:
        biomass_basis = "per L"
    biomass_scale = 1000.0 if biomass_basis == "per mL" else 1.0

    max_gap_h = config.get("max_time_gap_h", None)
    try:
        max_gap_h = None if max_gap_h in (None, "", False) else float(max_gap_h)
    except Exception:
        max_gap_h = None

    # Build a concise parameter summary (only non-default / decision-relevant items)
    _param_bits: list[str] = []
    if biomass_basis == "per mL":
        _param_bits.append("biomass=per mL")
    if max_gap_h is not None:
        _param_bits.append(f"max_gap={max_gap_h:g} h")
    _param_txt = "; ".join(_param_bits)
    _src = f"calc:{_dropdown_name}" + (f" ({_param_txt})" if _param_txt else "")

    rows = []
    for rid in run_ids:
        df_run = df[df["RunId"] == rid]
        s_rate = _series_for_var(df_run, rate_var)
        s_x = _series_for_var(df_run, biomass_var)
        if s_rate.empty or s_x.empty:
            continue

        # Align rate to biomass timestamps (do NOT interpolate biomass).
        x_df = s_x[["Time [h]", "Value"]].rename(columns={"Value": "x"}).copy()
        r_df = s_rate[["Time [h]", "Value"]].rename(columns={"Value": "rate"}).copy()
        x_df["Time [h]"] = pd.to_numeric(x_df["Time [h]"], errors="coerce")
        r_df["Time [h]"] = pd.to_numeric(r_df["Time [h]"], errors="coerce")
        x_df["x"] = pd.to_numeric(x_df["x"], errors="coerce")
        r_df["rate"] = pd.to_numeric(r_df["rate"], errors="coerce")
        x_df = x_df.dropna(subset=["Time [h]", "x"]).sort_values("Time [h]")
        r_df = r_df.dropna(subset=["Time [h]", "rate"]).sort_values("Time [h]")

        if x_df.empty or r_df.empty:
            continue

        merged = pd.merge_asof(
            x_df,
            r_df,
            on="Time [h]",
            direction="nearest",
            tolerance=max_gap_h,
        )

        t = merged["Time [h]"].to_numpy(dtype=float)
        x = merged["x"].to_numpy(dtype=float) * biomass_scale
        rate = merged["rate"].to_numpy(dtype=float)

        with np.errstate(divide="ignore", invalid="ignore"):
            q = np.where(x > 0, rate / x, np.nan)

        rows.append(_derived_rows(df_run, t, q, out_name, source=_src))

    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["Time [h]", "RunId", "RunName", "ExperimentNames", "Base Variable", "Value", "Source"]
    )

def _calc_qo2(df: pd.DataFrame, *, run_ids: list[str], config: dict) -> pd.DataFrame:
    return _calc_specific_rate_volumetric_over_biomass(df, run_ids=run_ids, config=config, kind="qO2", default_name="qO2")

def _calc_qco2(df: pd.DataFrame, *, run_ids: list[str], config: dict) -> pd.DataFrame:
    return _calc_specific_rate_volumetric_over_biomass(df, run_ids=run_ids, config=config, kind="qCO2", default_name="qCO2")

def _calc_rq(df: pd.DataFrame, *, run_ids: list[str], config: dict) -> pd.DataFrame:
    cer_var = str(config.get("var_1", "")).strip()
    our_var = str(config.get("var_2", "")).strip()
    if not cer_var or not our_var:
        raise ValueError("Please choose CER and OUR variables.")

    out_name = str(config.get("output_name") or "RQ").strip()

    max_gap_h = config.get("max_time_gap_h", None)
    try:
        max_gap_h = None if max_gap_h in (None, "", False) else float(max_gap_h)
    except Exception:
        max_gap_h = None

    # Avoid extreme RQ values caused by division by (near) zero OUR.
    # The threshold is in the same units as OUR (typically mmol/L/h).
    min_our = config.get("min_our", 0.0)
    try:
        min_our = float(min_our)
    except Exception:
        min_our = 0.0

    rows = []
    for rid in run_ids:
        df_run = df[df["RunId"] == rid]
        s_cer = _series_for_var(df_run, cer_var)
        s_our = _series_for_var(df_run, our_var)
        if s_cer.empty or s_our.empty:
            continue

        # Evaluate RQ at CER timestamps, matching the nearest OUR (no interpolation across gaps).
        cer_df = s_cer[["Time [h]", "Value"]].rename(columns={"Value": "cer"}).copy()
        our_df = s_our[["Time [h]", "Value"]].rename(columns={"Value": "our"}).copy()
        cer_df["Time [h]"] = pd.to_numeric(cer_df["Time [h]"], errors="coerce")
        our_df["Time [h]"] = pd.to_numeric(our_df["Time [h]"], errors="coerce")
        cer_df["cer"] = pd.to_numeric(cer_df["cer"], errors="coerce")
        our_df["our"] = pd.to_numeric(our_df["our"], errors="coerce")
        cer_df = cer_df.dropna(subset=["Time [h]", "cer"]).sort_values("Time [h]")
        our_df = our_df.dropna(subset=["Time [h]", "our"]).sort_values("Time [h]")
        if cer_df.empty or our_df.empty:
            continue

        merged = pd.merge_asof(
            cer_df,
            our_df,
            on="Time [h]",
            direction="nearest",
            tolerance=max_gap_h,
        )

        t = merged["Time [h]"].to_numpy(dtype=float)
        cer = merged["cer"].to_numpy(dtype=float)
        our = merged["our"].to_numpy(dtype=float)

        with np.errstate(divide="ignore", invalid="ignore"):
            rq = np.where(our > min_our, cer / our, np.nan)

        # Source uses the dropdown name; include only key settings.
        _bits: list[str] = []
        if max_gap_h is not None:
            _bits.append(f"max_gap={max_gap_h:g} h")
        if min_our and float(min_our) > 0:
            _bits.append(f"min_OUR={float(min_our):g}")
        _ptxt = "; ".join(_bits)
        _src = "calc:RQ (respiratory quotient)" + (f" ({_ptxt})" if _ptxt else "")
        rows.append(_derived_rows(df_run, t, rq, out_name, source=_src))

    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["Time [h]", "RunId", "RunName", "ExperimentNames", "Base Variable", "Value", "Source"]
    )


# ---------------- Dilution-/volume-aware specific rates (qP, qMetabolites) ----------------

def _calc_specific_rate_fedbatch(df: pd.DataFrame, *, run_ids: list[str], config: dict) -> pd.DataFrame:
    """Specific consumption/production rate for batch & fed-batch.

    Assumes concentration measurements (C) and biomass as concentration (X).
    Corrects for changing volume by using amounts (C·V) internally.

    Inputs:
      var_1: concentration variable C
      var_2: biomass concentration X
      var_3: culture volume V
    """
    c_var = str(config.get("var_1", "")).strip()
    x_var = str(config.get("var_2", "")).strip()
    v_var = str(config.get("var_3", "")).strip()
    if not c_var or not x_var or not v_var:
        raise ValueError("Please choose concentration (C), biomass (X) and volume (V) variables.")

    out_name = str(config.get("output_name") or "q").strip()
    c_per = str(config.get("c_per") or "per L").strip()
    cin = float(config.get("c_in", 0.0) or 0.0)
    biomass_per = str(config.get("biomass_per") or "per L").strip()
    vol_units = str(config.get("vol_units") or "L").strip()

    # Ignore near-duplicate timestamps to avoid slope spikes
    min_dt_h = config.get("min_dt_h")
    try:
        min_dt_h = 0.0 if min_dt_h in (None, "", False) else float(min_dt_h)
    except Exception:
        min_dt_h = 0.0

    # When matching X/V to C timestamps, optionally enforce a max mismatch
    max_gap_h = config.get("max_time_gap_h")
    try:
        max_gap_h = None if max_gap_h in (None, "", False) else float(max_gap_h)
    except Exception:
        max_gap_h = None

    # Source uses the calculation dropdown name; include key user-provided parameters.
    _bits: list[str] = []
    if cin and float(cin) != 0.0:
        _bits.append(f"C_in={float(cin):g}")
    if c_per == "per mL":
        _bits.append("C=per mL")
    if biomass_per == "per mL":
        _bits.append("X=per mL")
    if vol_units == "mL":
        _bits.append("V=mL")
    if min_dt_h and float(min_dt_h) > 0:
        _bits.append(f"min_dt={float(min_dt_h):g} h")
    if max_gap_h is not None:
        _bits.append(f"max_gap={float(max_gap_h):g} h")
    _ptxt = "; ".join(_bits)
    _src = "calc:Specific consumption/production rate (fed-batch)" + (f" ({_ptxt})" if _ptxt else "")

    rows = []
    for rid in run_ids:
        df_run = df[df["RunId"] == rid]

        s_c = _series_for_var(df_run, c_var)
        s_x = _series_for_var(df_run, x_var)
        s_v = _series_for_var(df_run, v_var)
        if s_c.empty or s_x.empty or s_v.empty:
            continue

        # Work on concentration timestamps (C is usually the sparse signal)
        t = s_c["Time [h]"].to_numpy(dtype=float)
        c = s_c["Value"].to_numpy(dtype=float)
        if len(t) < 2:
            continue

        # Match biomass and volume to concentration timestamps.
        # (Fed-batch variant does not use a feed-rate variable; see the continuous variant.)
        x = _asof_match(t, s_x, tolerance_h=max_gap_h)
        v = _asof_match(t, s_v, tolerance_h=max_gap_h)

        # unit conversions
        if c_per == "per mL":
            c = c * 1000.0
            cin = cin * 1000.0
        if biomass_per == "per mL":
            x = x * 1000.0
        if vol_units == "mL":
            v = v / 1000.0  # mL -> L

        # Compute slopes on amounts A = C·V and volume V
        a = c * v
        dt = np.diff(t)
        if min_dt_h > 0:
            valid = dt >= min_dt_h
        else:
            valid = np.ones_like(dt, dtype=bool)

        # Guard against zero/negative dt
        valid &= np.isfinite(dt) & (dt > 0)

        if not np.any(valid):
            continue

        dadt = (a[1:] - a[:-1]) / dt
        dvdt = (v[1:] - v[:-1]) / dt

        xv_avg = 0.5 * ((x[1:] * v[1:]) + (x[:-1] * v[:-1]))

        with np.errstate(divide="ignore", invalid="ignore"):
            q = (dadt - cin * dvdt) / xv_avg

        t_out = t[1:][valid]
        q_out = q[valid]

        # drop invalid points (nan/inf)
        m = np.isfinite(t_out) & np.isfinite(q_out)
        t_out = t_out[m]
        q_out = q_out[m]

        if len(t_out) == 0:
            continue

        rows.append(_derived_rows(df_run, t_out, q_out, out_name, source=_src))

    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["Time [h]", "RunId", "RunName", "ExperimentNames", "Base Variable", "Value", "Source"]
    )
def _calc_specific_rate_continuous(df: pd.DataFrame, *, run_ids: list[str], config: dict) -> pd.DataFrame:
    """Specific consumption/production rate for processes that switch into continuous mode.

    Behavior:
      - Before the user-defined switch time: fed-batch mass-balance (uses V(t)).
      - After the switch time: continuous/chemostat balance with constant D and constant V.

    Inputs:
      var_1: concentration variable C
      var_2: biomass concentration X
      var_3: culture volume V (used before the switch)
      var_4: feed rate Fin (optional; used to compute D after switch if enabled)
    """
    c_var = str(config.get("var_1", "")).strip()
    x_var = str(config.get("var_2", "")).strip()
    v_var = str(config.get("var_3", "")).strip()
    fin_var = str(config.get("var_4", "")).strip()
    if not c_var or not x_var or not v_var:
        raise ValueError("Please choose concentration (C), biomass (X) and volume (V) variables.")

    out_name = str(config.get("output_name") or "q").strip()
    c_per = str(config.get("c_per") or "per L").strip()
    cin = float(config.get("c_in", 0.0) or 0.0)
    biomass_per = str(config.get("biomass_per") or "per L").strip()
    vol_units = str(config.get("vol_units") or "L").strip()
    max_gap_h = config.get("max_time_gap_h")
    max_gap_h = float(max_gap_h) if max_gap_h is not None else None

    t_switch = float(config.get("t_switch_h", 0.0) or 0.0)
    d_mode = str(config.get("d_mode", "constant") or "constant").strip()
    if d_mode not in {"constant", "from_feed"}:
        d_mode = "constant"
    D = float(config.get("d_const", 0.0) or 0.0)
    v_cont = float(config.get("v_cont_L", 0.0) or 0.0)
    fin_units = str(config.get("fin_units", "L/h") or "L/h").strip()
    if fin_units not in {"L/h", "mL/h"}:
        fin_units = "L/h"
    if v_cont <= 0:
        raise ValueError("Please provide the constant culture volume V (L) for the continuous phase.")
    if d_mode == "constant":
        if D <= 0:
            raise ValueError("Please provide a positive constant dilution rate D for the continuous phase.")
    else:
        if not fin_var:
            raise ValueError("D mode 'from feed' requires selecting a feed rate variable Fin.")
    if v_cont <= 0:
        raise ValueError("Please provide the constant culture volume V (L) for the continuous phase.")

    # Source uses the calculation dropdown name; include key user-provided parameters.
    _bits: list[str] = []
    if cin and float(cin) != 0.0:
        _bits.append(f"C_in={float(cin):g}")
    if c_per == "per mL":
        _bits.append("C=per mL")
    if biomass_per == "per mL":
        _bits.append("X=per mL")
    if vol_units == "mL":
        _bits.append("V=mL")
    if t_switch and float(t_switch) != 0.0:
        _bits.append(f"switch={float(t_switch):g} h")
    if d_mode == "constant":
        _bits.append(f"D={float(D_const):g} 1/h")
    else:
        _bits.append(f"D=Fin/Vcont (Vcont={float(v_cont):g} L)")
    if max_gap_h is not None:
        _bits.append(f"max_gap={float(max_gap_h):g} h")
    _ptxt = "; ".join(_bits)
    _src = "calc:Specific consumption/production rate (continuous)" + (f" ({_ptxt})" if _ptxt else "")

    rows = []
    for rid in run_ids:
        df_run = df[df["RunId"] == rid]

        s_c = _series_for_var(df_run, c_var)
        s_x = _series_for_var(df_run, x_var)
        s_v = _series_for_var(df_run, v_var)
        s_fin = _series_for_var(df_run, fin_var) if (d_mode == "from_feed" and fin_var) else pd.DataFrame()
        if s_c.empty or s_x.empty or s_v.empty:
            continue

        t = s_c["Time [h]"].to_numpy(dtype=float)
        c = s_c["Value"].to_numpy(dtype=float)
        if len(t) < 2:
            continue

        x = _asof_match(t, s_x, tolerance_h=max_gap_h)
        v = _asof_match(t, s_v, tolerance_h=max_gap_h)
        fin = None
        if d_mode == "from_feed" and not s_fin.empty:
            fin = _asof_match(t, s_fin, tolerance_h=max_gap_h)
            # Convert feed units to L/h for D=Fin/Vcont
            if fin_units == "mL/h":
                fin = fin / 1000.0

        # unit conversions
        if c_per == "per mL":
            c = c * 1000.0
            cin = cin * 1000.0
        if biomass_per == "per mL":
            x = x * 1000.0
        if vol_units == "mL":
            v = v / 1000.0

        min_dt_h = float(config.get("min_dt_h", 0.0) or 0.0)

        # Compute only on valid sample pairs to avoid spikes from tiny Δt and cross-switch pairing
        valid_x = np.isfinite(t) & np.isfinite(c) & np.isfinite(x) & (x > 0)
        pre_mask = valid_x & np.isfinite(v) & (v > 0) & (t < t_switch)
        post_mask = valid_x & (t >= t_switch)

        q_times = []
        q_vals = []

        # --- Before switch: fed-batch balance on amounts (C·V) ---
        idx_pre = np.where(pre_mask)[0]
        for j in range(1, len(idx_pre)):
            i0, i1 = int(idx_pre[j - 1]), int(idx_pre[j])
            dt = float(t[i1] - t[i0])
            if not np.isfinite(dt) or dt <= 0:
                continue
            if min_dt_h > 0 and dt < min_dt_h:
                continue

            c0, c1 = float(c[i0]), float(c[i1])
            x0, x1 = float(x[i0]), float(x[i1])
            v0, v1 = float(v[i0]), float(v[i1])
            if v0 <= 0 or v1 <= 0:
                continue
            A0, A1 = c0 * v0, c1 * v1
            dAdt = (A1 - A0) / dt
            dVdt = (v1 - v0) / dt
            dAdt_corr = dAdt - cin * dVdt
            XVbar = 0.5 * (x0 * v0 + x1 * v1)
            if not np.isfinite(XVbar) or XVbar <= 0:
                continue

            q_times.append(float(t[i1]))
            q_vals.append(float(dAdt_corr / XVbar))

        # Pre-load feed rate series (post-switch) if needed
        fin_df = None
        if d_mode == "from_feed":
            if s_fin.empty:
                continue
            fin_df = s_fin.sort_values("Time [h]")

        # --- After switch: continuous/chemostat balance ---
        idx_post = np.where(post_mask)[0]
        for j in range(1, len(idx_post)):
            i0, i1 = int(idx_post[j - 1]), int(idx_post[j])
            dt = float(t[i1] - t[i0])
            if not np.isfinite(dt) or dt <= 0:
                continue
            if min_dt_h > 0 and dt < min_dt_h:
                continue

            c0, c1 = float(c[i0]), float(c[i1])
            x0, x1 = float(x[i0]), float(x[i1])
            Cbar = 0.5 * (c0 + c1)
            Xbar = 0.5 * (x0 + x1)
            if not np.isfinite(Xbar) or Xbar <= 0:
                continue

            dCdt = (c1 - c0) / dt

            if d_mode == "constant":
                D_here = D
            else:
                t_here = float(t[i1])
                fin_val = _asof_match(np.asarray([t_here], dtype=float), fin_df, tolerance_h=max_gap_h)[0]
                if not np.isfinite(fin_val):
                    continue
                fin_Lph = float(fin_val) / 1000.0 if fin_units == "mL/h" else float(fin_val)
                D_here = fin_Lph / float(v_cont)

            num = dCdt + D_here * (Cbar - cin)
            q_times.append(float(t[i1]))
            q_vals.append(float(num / Xbar))

        if q_times:
            rows.append(_derived_rows(df_run, np.asarray(q_times, dtype=float), np.asarray(q_vals, dtype=float), out_name, source=_src))

    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["Time [h]", "RunId", "RunName", "ExperimentNames", "Base Variable", "Value", "Source"]
    )

def _calc_specific_rate_continuous(df: pd.DataFrame, *, run_ids: list[str], config: dict) -> pd.DataFrame:
    """Specific consumption/production rate for processes that switch into continuous mode.

    Behavior:
      - Before the user-defined switch time: fed-batch mass-balance (uses V(t)).
      - After the switch time: continuous/chemostat balance with constant D and constant V.

    Inputs:
      var_1: concentration variable C
      var_2: biomass concentration X
      var_3: culture volume V (used before the switch; ignored afterwards)
    """
    c_var = str(config.get("var_1", "")).strip()
    x_var = str(config.get("var_2", "")).strip()
    v_var = str(config.get("var_3", "")).strip()
    fin_var = str(config.get("var_4", "")).strip()
    if not c_var or not x_var or not v_var:
        raise ValueError("Please choose concentration (C), biomass (X) and volume (V) variables.")

    out_name = str(config.get("output_name") or "q").strip()
    c_per = str(config.get("c_per") or "per L").strip()
    cin = float(config.get("c_in", 0.0) or 0.0)
    biomass_per = str(config.get("biomass_per") or "per L").strip()
    vol_units = str(config.get("vol_units") or "L").strip()
    max_gap_h = config.get("max_time_gap_h")
    max_gap_h = float(max_gap_h) if max_gap_h is not None else None

    t_switch = float(config.get("t_switch_h", 0.0) or 0.0)
    d_mode = str(config.get("d_mode", "constant") or "constant").strip()
    if d_mode not in {"constant", "from_feed"}:
        d_mode = "constant"
    D_const = float(config.get("d_const", 0.0) or 0.0)
    v_cont = float(config.get("v_cont_L", 0.0) or 0.0)
    fin_units = str(config.get("fin_units", "L/h") or "L/h").strip()
    if fin_units not in {"L/h", "mL/h"}:
        fin_units = "L/h"

    if d_mode == "constant":
        if D_const <= 0:
            raise ValueError("Please provide a positive dilution rate D for the continuous phase.")
    else:
        if not fin_var:
            raise ValueError("D mode 'from feed rate' requires selecting a feed rate variable Fin.")
        if v_cont <= 0:
            raise ValueError("D mode 'from feed rate' requires a positive constant continuous volume V_cont [L].")

    # Source uses the calculation dropdown name; include key user-provided parameters.
    _bits: list[str] = []
    if cin and float(cin) != 0.0:
        _bits.append(f"C_in={float(cin):g}")
    if c_per == "per mL":
        _bits.append("C=per mL")
    if biomass_per == "per mL":
        _bits.append("X=per mL")
    if vol_units == "mL":
        _bits.append("V=mL")
    if t_switch and float(t_switch) != 0.0:
        _bits.append(f"switch={float(t_switch):g} h")
    if d_mode == "constant":
        _bits.append(f"D={float(D_const):g} 1/h")
    else:
        _bits.append(f"D=Fin/Vcont (Vcont={float(v_cont):g} L)")
        if fin_units != "L/h":
            _bits.append(f"Fin={fin_units}")
    if max_gap_h is not None:
        _bits.append(f"max_gap={float(max_gap_h):g} h")
    _ptxt = "; ".join(_bits)
    _src = "calc:Specific consumption/production rate (continuous)" + (f" ({_ptxt})" if _ptxt else "")

    rows = []
    for rid in run_ids:
        df_run = df[df["RunId"] == rid]

        s_c = _series_for_var(df_run, c_var)
        s_x = _series_for_var(df_run, x_var)
        s_v = _series_for_var(df_run, v_var)
        s_fin = _series_for_var(df_run, fin_var) if (d_mode == "from_feed" and fin_var) else pd.DataFrame()
        if s_c.empty or s_x.empty or s_v.empty:
            continue

        t = s_c["Time [h]"].to_numpy(dtype=float)
        c = s_c["Value"].to_numpy(dtype=float)
        if len(t) < 2:
            continue

        x = _asof_match(t, s_x, tolerance_h=max_gap_h)
        v = _asof_match(t, s_v, tolerance_h=max_gap_h)

        fin = None
        if d_mode == "from_feed":
            if s_fin.empty:
                continue
            fin = _asof_match(t, s_fin, tolerance_h=max_gap_h)
            if fin_units == "mL/h":
                fin = fin / 1000.0
            elif fin_units != "L/h":
                raise ValueError("Unsupported feed-rate units. Use L/h or mL/h.")

        # unit conversions
        if c_per == "per mL":
            c = c * 1000.0
            cin = cin * 1000.0
        if biomass_per == "per mL":
            x = x * 1000.0
        if vol_units == "mL":
            v = v / 1000.0

        min_dt_h = float(config.get("min_dt_h", 0.0) or 0.0)

        # Compute only on valid sample pairs to avoid spikes from tiny Δt and cross-switch pairing
        valid_x = np.isfinite(t) & np.isfinite(c) & np.isfinite(x) & (x > 0)
        pre_mask = valid_x & np.isfinite(v) & (v > 0) & (t < t_switch)
        post_mask = valid_x & (t >= t_switch)

        q_times = []
        q_vals = []

        # --- Before switch: fed-batch balance on amounts (C·V) ---
        idx_pre = np.where(pre_mask)[0]
        for j in range(1, len(idx_pre)):
            i0, i1 = int(idx_pre[j - 1]), int(idx_pre[j])
            dt = float(t[i1] - t[i0])
            if not np.isfinite(dt) or dt <= 0:
                continue
            if min_dt_h > 0 and dt < min_dt_h:
                continue

            c0, c1 = float(c[i0]), float(c[i1])
            x0, x1 = float(x[i0]), float(x[i1])
            v0, v1 = float(v[i0]), float(v[i1])
            if v0 <= 0 or v1 <= 0:
                continue
            A0, A1 = c0 * v0, c1 * v1
            dAdt = (A1 - A0) / dt
            dVdt = (v1 - v0) / dt
            dAdt_corr = dAdt - cin * dVdt
            XVbar = 0.5 * (x0 * v0 + x1 * v1)
            if not np.isfinite(XVbar) or XVbar <= 0:
                continue

            q_times.append(float(t[i1]))
            q_vals.append(float(dAdt_corr / XVbar))

        # --- After switch: continuous/chemostat balance (D constant) ---
        idx_post = np.where(post_mask)[0]
        for j in range(1, len(idx_post)):
            i0, i1 = int(idx_post[j - 1]), int(idx_post[j])
            dt = float(t[i1] - t[i0])
            if not np.isfinite(dt) or dt <= 0:
                continue
            if min_dt_h > 0 and dt < min_dt_h:
                continue

            c0, c1 = float(c[i0]), float(c[i1])
            x0, x1 = float(x[i0]), float(x[i1])
            Cbar = 0.5 * (c0 + c1)
            Xbar = 0.5 * (x0 + x1)
            if not np.isfinite(Xbar) or Xbar <= 0:
                continue

            dCdt = (c1 - c0) / dt

            if d_mode == "constant":
                D_here = D_const
            else:
                fin_here = float(fin[i1]) if fin is not None else np.nan
                if not np.isfinite(fin_here):
                    continue
                D_here = fin_here / float(v_cont)

            num = dCdt + D_here * (Cbar - cin)
            q_times.append(float(t[i1]))
            q_vals.append(float(num / Xbar))

        if q_times:
            rows.append(_derived_rows(df_run, np.asarray(q_times, dtype=float), np.asarray(q_vals, dtype=float), out_name, source=_src))

    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["Time [h]", "RunId", "RunName", "ExperimentNames", "Base Variable", "Value", "Source"]
    )

# Register legacy-compatible specs
register(CalcSpec(
    category='Specific rates',
    key='qo2',
    name='qO2 (specific O2 uptake)',
    description='Compute qO2 from an existing OUR (oxygen uptake rate) and biomass concentration.',
    input_vars=['Rate variable (OUR, mmol/L/h)', 'Biomass variable (x, g/L)'],
    formula='',
    formula_latex='\\begin{aligned}\nq_{O_2}(t) &= \\frac{OUR}{x}\n\\end{aligned}',
    formula_legend=[('$q_{O_2}(t)$', 'Specific O₂ uptake rate'), ('OUR', 'Oxygen uptake rate'), ('x', 'Biomass concentration')],
    params=[
        CalcParam('biomass_per', 'Biomass basis', 'choice', 'per L', ['per L', 'per mL'], 'If biomass is provided per mL (e.g., cells/mL), it will be converted to per L so units match mmol/L/h.'),
        CalcParam('max_time_gap_h', 'Max time mismatch [h] (optional)', 'float', None, None, 'Only match a rate point if it is within this time distance of the biomass point. Leave empty to always match nearest.'),
    ],
    apply=_calc_qo2,
))

register(CalcSpec(
    category='Specific rates',
    key='qco2',
    name='qCO2 (specific CO2 production)',
    description='Compute qCO2 from an existing CER (carbon dioxide evolution rate) and biomass concentration.',
    input_vars=['Rate variable (CER, mmol/L/h)', 'Biomass variable (x, g/L)'],
    formula='',
    formula_latex='\\begin{aligned}\nq_{CO_2}(t) &= \\frac{CER}{x}\n\\end{aligned}',
    formula_legend=[('$q_{CO_2}(t)$', 'Specific CO₂ production rate'), ('CER', 'Carbon dioxide evolution rate'), ('x', 'Biomass concentration')],
    params=[
        CalcParam('biomass_per', 'Biomass basis', 'choice', 'per L', ['per L', 'per mL'], 'If biomass is provided per mL (e.g., cells/mL), it will be converted to per L so units match mmol/L/h.'),
        CalcParam('max_time_gap_h', 'Max time mismatch [h] (optional)', 'float', None, None, 'Only match a rate point if it is within this time distance of the biomass point. Leave empty to always match nearest.'),
    ],
    apply=_calc_qco2,
))

register(CalcSpec(
    category='Specific rates',
    key='rq',
    name='RQ (respiratory quotient)',
    description='Compute RQ = CER / OUR from existing variables.',
    input_vars=['CER variable', 'OUR variable'],
    formula='',
    formula_latex='\\begin{aligned}\nRQ &= \\frac{CER}{OUR}\n\\end{aligned}',
    formula_legend=[('RQ', 'Respiratory quotient'), ('CER', 'Carbon dioxide evolution rate'), ('OUR', 'Oxygen uptake rate')],
    params=[
        CalcParam('max_time_gap_h', 'Max time mismatch [h] (optional)', 'float', 0.5, None, "Only match an OUR point if it is within this time distance of the CER point. Use 'No limit' to always match nearest."),
        CalcParam('min_our', 'Min OUR (optional)', 'float', 0.0, None, 'OUR values <= this threshold are treated as invalid (RQ becomes NaN). Useful to avoid spikes when OUR is near zero.'),
    ],
    apply=_calc_rq,
))

register(CalcSpec(
    category='Specific rates',
    key='specific_rate_fedbatch',
    name='Specific consumption/production rate (fed-batch)',
    description='Specific rate for batch/fed-batch using Δ(C·V)/Δt (accounts for volume changes; supports C_in in feed).',
    input_vars=['Concentration variable C (e.g., Product, Glucose)', 'Biomass variable X (e.g., VCC, OD, DW)', 'Volume variable V'],
    formula='',
    formula_latex='\\begin{aligned}\nq(t_i) &= \\frac{\\frac{\\Delta(C V)}{\\Delta t} - C_{in}\\,\\frac{\\Delta V}{\\Delta t}}{\\overline{X V}}\\\\\n\\end{aligned}',
    formula_legend=[('q(t)', 'Specific rate (positive = production, negative = consumption)'), ('C', 'Compound concentration'), ('X', 'Biomass concentration'), ('V', 'Culture volume'), ('C_{in}', 'Compound concentration in feed')],
    params=[
        CalcParam('c_per', 'Concentration basis', 'choice', 'per L', ['per L', 'per mL'], 'If compound concentration C is provided per mL (e.g., mg/mL), it will be converted to per L internally (×1000).'),
        CalcParam('c_in', 'C_in in feed [same units as C]', 'float', 0.0, None, 'Fed-batch: subtracts feed contribution Cin·dV/dt (assuming feed drives dV/dt). Set to 0 if compound is not present in the feed.'),
        CalcParam('biomass_per', 'Biomass basis', 'choice', 'per L', ['per L', 'per mL'], 'If biomass is provided per mL (e.g., cells/mL), it will be converted to per L so units match typical C in per L units.'),
        CalcParam('vol_units', 'Volume units', 'choice', 'L', ['L', 'mL'], 'Unit of the selected volume signal.'),
        CalcParam('min_dt_h', 'Minimum Δt [h] (optional)', 'float', 0.5, None, 'Intervals with a smaller time difference than this are ignored to avoid slope spikes from near-duplicate timestamps. Set to 0 to disable.'),
        CalcParam('max_time_gap_h', 'Max time mismatch [h] (optional)', 'float', None, None, 'Maximum allowed mismatch when matching X/V to concentration sample times. Leave empty to always match nearest.'),
    ],
    apply=_calc_specific_rate_fedbatch,
))

register(CalcSpec(
    category='Specific rates',
    key='specific_rate_continuous',
    name='Specific consumption/production rate (continuous)',
    description='Specific rate for batch/fed-batch followed by a continuous phase after a user-defined switch time (D and V constant).',
    input_vars=['Concentration variable C (e.g., Product, Glucose)', 'Biomass variable X (e.g., VCC, OD, DW)', 'Volume variable V (used before switch)', 'Feed rate Fin (optional, post-switch)'],
    formula='',
    formula_latex='\\begin{aligned}\n\\mathrm{Before\ switch: }\\; q(t_i) &= \\frac{\\frac{\\Delta(C V)}{\\Delta t} - C_{in}\\,\\frac{\\Delta V}{\\Delta t}}{\\overline{X V}}\\\\\n\\mathrm{After\ switch: }\\; q(t_i) &= \\frac{\\frac{\\Delta C}{\\Delta t} + D\\,(\\overline{C} - C_{in})}{\\overline{X}}\\quad (D, V\\;\\mathrm{constant})\n\\end{aligned}',
    formula_legend=[('q(t)', 'Specific rate (positive = production, negative = consumption)'), ('C', 'Compound concentration'), ('X', 'Biomass concentration'), ('V', 'Culture volume'), ('D', 'Dilution rate'), ('C_{in}', 'Compound concentration in feed')],
    params=[
        CalcParam('c_per', 'Concentration basis', 'choice', 'per L', ['per L', 'per mL'], 'If compound concentration C is provided per mL (e.g., mg/mL), it will be converted to per L internally (×1000).'),
        CalcParam('t_switch_h', 'Switch to continuous at time [h]', 'float', 0.0, None, 'Time when the process entered continuous mode. For times < switch: fed-batch formula. For times ≥ switch: continuous formula.'),
        CalcParam('d_mode', 'Dilution rate mode', 'choice', 'constant', ['constant', 'from_feed'], 'Post-switch: use a constant D or compute D(t)=Fin(t)/Vcont.'),
        CalcParam('d_const', 'Dilution rate D [1/h] (if constant)', 'float', 0.0, None, 'Constant dilution rate used after the switch.'),
        CalcParam('v_cont_L', 'Continuous volume Vcont [L] (if D from feed)', 'float', 0.0, None, 'Constant volume used for D(t)=Fin/Vcont (assumes Fin≈Fout).'),
        CalcParam('fin_units', 'Feed-rate units', 'choice', 'L/h', ['L/h', 'mL/h'], 'Units of Fin if D is computed from feed.'),
        CalcParam('c_in', 'C_in in feed [same units as C]', 'float', 0.0, None, 'Continuous: used in D·(C − C_in). Fed-batch (before switch): subtracts Cin·dV/dt.'),
        CalcParam('biomass_per', 'Biomass basis', 'choice', 'per L', ['per L', 'per mL'], 'If biomass is provided per mL (e.g., cells/mL), it will be converted to per L so units match typical C in per L units.'),
        CalcParam('vol_units', 'Volume units', 'choice', 'L', ['L', 'mL'], 'Unit of the selected volume signal (before the switch).'),
        CalcParam('min_dt_h', 'Minimum Δt [h] (optional)', 'float', 0.5, None, 'Intervals with a smaller time difference than this are ignored to avoid slope spikes from near-duplicate timestamps. Set to 0 to disable.'),
        CalcParam('max_time_gap_h', 'Max time mismatch [h] (optional)', 'float', None, None, 'Maximum allowed mismatch when matching X/V to concentration sample times. Leave empty to always match nearest.'),
    ],
    apply=_calc_specific_rate_continuous,
))