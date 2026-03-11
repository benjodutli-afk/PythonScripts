from __future__ import annotations

from calculations import CalcSpec, CalcParam, register
from calculations import _series_for_var, _derived_rows, _asof_match
import numpy as np
import pandas as pd

"""
Auto-registered calculation plugins.

This module is discovered automatically at startup.
"""

def _asof_match_str(
    target_times_h: np.ndarray,
    series: pd.DataFrame,
    *,
    value_col: str = "Value",
    tolerance_h: float | None = None,
    direction: str = "nearest",
) -> np.ndarray:
    """As-of match for string/categorical signals (e.g., Phase)."""
    if series is None or series.empty or target_times_h is None or len(target_times_h) == 0:
        return np.array([], dtype=object)

    s = series[["Time [h]", value_col]].copy()
    s["Time [h]"] = pd.to_numeric(s["Time [h]"], errors="coerce")
    s[value_col] = s[value_col].astype(str)
    s = s.dropna(subset=["Time [h]"]).sort_values("Time [h]")
    if s.empty:
        return np.array(["" for _ in range(len(target_times_h))], dtype=object)

    tgt = pd.DataFrame({"Time [h]": pd.to_numeric(pd.Series(target_times_h), errors="coerce")}).dropna()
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
    out = merged["__v"].fillna("").astype(str).to_numpy(dtype=object)
    if len(out) != len(target_times_h):
        full = np.array(["" for _ in range(len(target_times_h))], dtype=object)
        full[tgt.sort_values("__i")["__i"].to_numpy(dtype=int)] = out
        return full
    return out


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

        rows.append(_derived_rows(df_run, t, q, out_name, source=f"calc:{kind}"))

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

        rows.append(_derived_rows(df_run, t, rq, out_name, source="calc:RQ"))

    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["Time [h]", "RunId", "RunName", "ExperimentNames", "Base Variable", "Value", "Source"]
    )


# ---------------- Dilution-/volume-aware specific rates (qP, qMetabolites) ----------------


register(CalcSpec(category="Off-gas", 
    key="qo2",
    name="qO2 (specific OUR)",
    description="Specific oxygen uptake rate: qO2 = OUR / X (OUR assumed volumetric).",
    input_vars=["OUR", "Biomass X"],
    params=[
        CalcParam("x_basis","Biomass basis","choice","per_L",choices=["per_L","per_mL"],help="If biomass is per mL, it will be converted to per L."),
        CalcParam("max_time_gap_h","Max time mismatch [h] (optional)","float",None,"Only match OUR to biomass within this time gap."),
        CalcParam("output_name","Output name","text","qO2","Name for the resulting variable."),
    ],
    apply=_calc_qo2,
))

register(CalcSpec(category="Off-gas", 
    key="qco2",
    name="qCO2 (specific CER)",
    description="Specific CO2 evolution rate: qCO2 = CER / X (CER assumed volumetric).",
    input_vars=["CER", "Biomass X"],
    params=[
        CalcParam("x_basis","Biomass basis","choice","per_L",choices=["per_L","per_mL"],help="If biomass is per mL, it will be converted to per L."),
        CalcParam("max_time_gap_h","Max time mismatch [h] (optional)","float",None,"Only match CER to biomass within this time gap."),
        CalcParam("output_name","Output name","text","qCO2","Name for the resulting variable."),
    ],
    apply=_calc_qco2,
))

register(CalcSpec(category="Off-gas", 
    key="rq",
    name="RQ (CER/OUR)",
    description="Respiratory quotient: RQ = CER / OUR.",
    input_vars=["CER", "OUR"],
    params=[
        CalcParam("max_time_gap_h","Max time mismatch [h] (optional)","float",None,"Only match CER and OUR within this time gap."),
        CalcParam("min_our","Min OUR (optional)","float",0.0,"If OUR is <= this value, output NaN to avoid spikes."),
        CalcParam("output_name","Output name","text","RQ","Name for the resulting variable."),
    ],
    apply=_calc_rq,
))
