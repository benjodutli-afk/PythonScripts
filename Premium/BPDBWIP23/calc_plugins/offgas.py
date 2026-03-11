from __future__ import annotations

# Off-gas calculations (OUR/CER) — modular plugin version
# Metadata (names, params, formula + legend) restored to match the pre-plugin GUI version.

from calculations import (
    CalcSpec,
    CalcParam,
    register,
    _merge_on_time,
    _convert_fraction_like,
    _convert_volume_to_L,
    _derived_rows,
    _require_cols,
    _series_for_var,
)
import numpy as np
import pandas as pd


def _offgas_common(df_run: pd.DataFrame, config: dict):
    """Prepare merged offgas dataframe and inlet composition settings."""
    flow_var = str(config.get("var_1", "")).strip()
    o2_out_var = str(config.get("var_2", "")).strip()
    co2_out_var = str(config.get("var_3", "")).strip()

    if not flow_var or not o2_out_var or not co2_out_var:
        raise ValueError("Please choose Gas flow, O2_out, and CO2_out variables.")

    volume_var = str(config.get("var_4", "")).strip()
    air_flow_var = str(config.get("var_5", "")).strip()
    o2_flow_var = str(config.get("var_6", "")).strip()
    air_flow_units = str(config.get("air_flow_units", config.get("flow_units", "L/min"))).strip()
    o2_flow_units = str(config.get("o2_flow_units", config.get("flow_units", "L/min"))).strip()

    # Pull time series
    s_flow = _series_for_var(df_run, flow_var)
    s_o2o = _series_for_var(df_run, o2_out_var)
    s_co2o = _series_for_var(df_run, co2_out_var)

    series = {
        "flow": s_flow,
        "o2_out": s_o2o,
        "co2_out": s_co2o,
    }
    if volume_var:
        series["vol"] = _series_for_var(df_run, volume_var)
    if air_flow_var:
        series["air_flow"] = _series_for_var(df_run, air_flow_var)
    if o2_flow_var:
        series["o2_flow"] = _series_for_var(df_run, o2_flow_var)

    wide = _merge_on_time(series)
    if wide.empty:
        return wide, None

    inlet_mode = str(config.get("inlet_mode", "Assume air")).strip()

    # Constants
    air_o2 = float(config.get("air_o2", 0.2095) or 0.2095)
    air_co2 = float(config.get("air_co2", 0.0004) or 0.0004)

    # Determine inlet composition time series
    if inlet_mode == "Assume air":
        y_o2_in = np.full(len(wide), air_o2, dtype=float)
        y_co2_in = np.full(len(wide), air_co2, dtype=float)

    elif inlet_mode == "Air + O2 addition (flows)":
        if "air_flow" not in wide.columns or "o2_flow" not in wide.columns:
            raise ValueError("Inlet mode 'Air + O2 addition (flows)' requires Air flow and O2 flow variables.")
        air_f = pd.to_numeric(wide["air_flow"], errors="coerce").to_numpy(dtype=float)
        o2_f = pd.to_numeric(wide["o2_flow"], errors="coerce").to_numpy(dtype=float)
        # Convert optional inlet component flows to L/min if they are provided in mL/min.
        if air_flow_units == "mL/min":
            air_f = air_f / 1000.0
        if o2_flow_units == "mL/min":
            o2_f = o2_f / 1000.0
        tot = air_f + o2_f
        with np.errstate(divide="ignore", invalid="ignore"):
            y_o2_in = (air_f * air_o2 + o2_f * 1.0) / tot
            y_co2_in = (air_f * air_co2 + o2_f * 0.0) / tot

    else:
        raise ValueError(f"Unknown inlet mode: {inlet_mode}")

    y_n2_in = 1.0 - y_o2_in - y_co2_in
    return wide, {"y_o2_in": y_o2_in, "y_co2_in": y_co2_in, "y_n2_in": y_n2_in}


def _calc_offgas_rate(df: pd.DataFrame, *, run_ids: list[str], config: dict, kind: str, out_name: str) -> pd.DataFrame:
    """Compute OUR or CER from off-gas using an N2-balance to infer outlet molar flow.

    Notes/assumptions:
    - Water vapor is neglected (common simplified approach). If your analyzer reports "dry" fractions, this is fine.
    - Gas flows are treated as volumetric at a fixed molar volume (configurable).

    Enhancement:
    - During O2 enrichment (O2 flow > 0) in inlet mixing mode, N2 becomes a small "remainder" and the N2-balance
      becomes ill-conditioned and overly sensitive to small analyzer biases/noise.
      In that case we switch to a robust approximation: F_out ≈ F_in.
    """
    flow_units = str(config.get("flow_units", "L/min")).strip()
    vol_units = str(config.get("vol_units", "L")).strip()
    o2_units = str(config.get("o2_units", "Percent (0-100)")).strip()
    co2_units = str(config.get("co2_units", "Percent (0-100)")).strip()

    molar_vol = float(config.get("molar_volume_L_per_mol", 22.414) or 22.414)
    want_per_L_h = bool(config.get("per_volume_L_h", True))

    rows = []
    for rid in run_ids:
        df_run = df[df["RunId"] == rid]
        wide, inlet = _offgas_common(df_run, config)
        if wide is None or wide.empty or inlet is None:
            continue

        t = pd.to_numeric(wide["Time [h]"], errors="coerce").to_numpy(dtype=float)

        flow = pd.to_numeric(wide["flow"], errors="coerce").to_numpy(dtype=float)
        if flow_units == "mL/min":
            flow = flow / 1000.0
        elif flow_units != "L/min":
            raise ValueError("Unsupported flow units. Use L/min or mL/min.")

        y_o2_out = _convert_fraction_like(
            pd.to_numeric(wide["o2_out"], errors="coerce").to_numpy(dtype=float), o2_units
        )
        y_co2_out = _convert_fraction_like(
            pd.to_numeric(wide["co2_out"], errors="coerce").to_numpy(dtype=float), co2_units
        )

        y_n2_out = 1.0 - y_o2_out - y_co2_out

        # Inlet total molar flow
        F_in = flow / molar_vol  # mol/min

        # Inlet fractions (fractions 0..1)
        y_o2_in = np.array(inlet["y_o2_in"], dtype=float)
        y_co2_in = np.array(inlet["y_co2_in"], dtype=float)
        y_n2_in = 1.0 - y_o2_in - y_co2_in

        # --- Two methods ---
        # 1) Classic N2-balance:
        #    F_out/F_in = yN2,in / yN2,out
        # 2) Robust enrichment mode (Fin ≈ Fout), used when O2 flow > 0 in inlet mixing mode.

        inlet_mode = str(config.get("inlet_mode", "Assume air")).strip()
        o2_flow_units = str(config.get("o2_flow_units", config.get("flow_units", "L/min"))).strip()
        if inlet_mode == "Air + O2 addition (flows)" and "o2_flow" in wide.columns:
            o2_f = pd.to_numeric(wide["o2_flow"], errors="coerce").to_numpy(dtype=float)
            if o2_flow_units == "mL/min":
                o2_f = o2_f / 1000.0
            elif o2_flow_units != "L/min":
                raise ValueError("Unsupported O2 flow units. Use L/min or mL/min.")
            use_robust = o2_f > 0.0
        else:
            use_robust = np.zeros_like(F_in, dtype=bool)

        with np.errstate(divide="ignore", invalid="ignore"):
            Fout_over_Fin = (y_n2_in / y_n2_out)

        if kind.upper() == "OUR":
            rate_n2 = F_in * (y_o2_in - Fout_over_Fin * y_o2_out)
            rate_robust = F_in * (y_o2_in - y_o2_out)  # assumes F_out ≈ F_in
        else:  # CER
            rate_n2 = F_in * (Fout_over_Fin * y_co2_out - y_co2_in)
            rate_robust = F_in * (y_co2_out - y_co2_in)  # assumes F_out ≈ F_in

        rate_mol_min = np.where(use_robust, rate_robust, rate_n2)

        # Normalize to mmol/L/h if requested
        values = rate_mol_min.copy()
        if want_per_L_h:
            if "vol" not in wide.columns:
                raise ValueError("To output mmol/L/h, please provide a volume variable (optional input 4).")
            V = _convert_volume_to_L(pd.to_numeric(wide["vol"], errors="coerce").to_numpy(dtype=float), vol_units)
            with np.errstate(divide="ignore", invalid="ignore"):
                values = (values / V) * 1000.0 * 60.0  # mol/min -> mmol/L/h
        else:
            # mol/min -> mmol/h
            values = values * 1000.0 * 60.0

        inlet_mode = str(config.get("inlet_mode", "Assume air")).strip()
        # Keep parameters concise but informative (e.g., inlet specification)
        _p = f"inlet={inlet_mode}" if inlet_mode else ""
        src = f"calc:{'OUR (off-gas)' if kind.upper()=='OUR' else 'CER (off-gas)'}" + (f" ({_p})" if _p else "")
        rows.append(_derived_rows(df_run, t, values, out_name, source=src))

    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["Time [h]", "RunId", "Name", "Value", "Source"]
    )


def _calc_offgas_our(df: pd.DataFrame, *, run_ids: list[str], config: dict) -> pd.DataFrame:
    out_name = str(config.get("output_name") or "OUR").strip()
    return _calc_offgas_rate(df, run_ids=run_ids, config=config, kind="OUR", out_name=out_name)


def _calc_offgas_cer(df: pd.DataFrame, *, run_ids: list[str], config: dict) -> pd.DataFrame:
    out_name = str(config.get("output_name") or "CER").strip()
    return _calc_offgas_rate(df, run_ids=run_ids, config=config, kind="CER", out_name=out_name)

def _calc_offgas_co2_expected_rq1(df: pd.DataFrame, *, run_ids: list[str], config: dict) -> pd.DataFrame:
    """
    Sanity check: expected CO2_out if gas-phase RQ were 1, using robust identity:
        yCO2_out_expected = yCO2_in + (yO2_in - yO2_out)

    Useful to detect CO2 scaling/basis issues or CO2 retention in liquid.
    """
    o2_units = str(config.get("o2_units", "Percent (0-100)")).strip()
    co2_units = str(config.get("co2_units", "Percent (0-100)")).strip()

    out_units = str(config.get("out_units", "Percent (0-100)")).strip()
    out_name = str(config.get("output_name") or "CO2 expected (RQ=1)").strip()

    rows = []
    for rid in run_ids:
        df_run = df[df["RunId"] == rid]
        wide, inlet = _offgas_common(df_run, config)
        if wide is None or wide.empty or inlet is None:
            continue

        t = pd.to_numeric(wide["Time [h]"], errors="coerce").to_numpy(dtype=float)

        y_o2_out = _convert_fraction_like(
            pd.to_numeric(wide["o2_out"], errors="coerce").to_numpy(dtype=float), o2_units
        )

        # inlet fractions 0..1
        y_o2_in = np.array(inlet["y_o2_in"], dtype=float)
        y_co2_in = np.array(inlet["y_co2_in"], dtype=float)

        # expected CO2_out (fraction 0..1) for RQ=1
        y_co2_exp = y_co2_in + (y_o2_in - y_o2_out)

        # clip to sensible bounds (avoid plotting nonsense negatives >1)
        y_co2_exp = np.clip(y_co2_exp, 0.0, 1.0)

        # convert to requested output units
        if out_units == "Fraction (0-1)":
            values = y_co2_exp
        elif out_units == "Percent (0-100)":
            values = y_co2_exp * 100.0
        else:
            raise ValueError(f"Unsupported output units: {out_units}")

        src = "calc:CO2 expected (RQ=1)"
        rows.append(_derived_rows(df_run, t, values, out_name, source=src))

    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["Time [h]", "RunId", "Name", "Value", "Source"]
    )



# Register specs (kept identical to the legacy UI naming/params)
register(
    CalcSpec(
        category="Off-gas",
        key="our_offgas",
        name="OUR (off-gas)",
        description="Compute Oxygen Uptake Rate from off-gas. Uses N₂-balance for air-only; switches to robust Fin≈Fout when O₂ flow > 0 (O₂ enrichment).",
        input_vars=[
            "Total gas flow",
            "O2_out fraction",
            "CO2_out fraction",
            "(optional) Volume [L]",
            "(optional) Air flow",
            "(optional) O2 flow",
        ],
        formula="Off-gas: N₂-balance (air-only) with robust Fin≈Fout during O₂ enrichment.",
        formula_latex="\\begin{aligned}\n"
        "y_{N_2} &= 1 - y_{O_2} - y_{CO_2}\\\\\n"
        "F_{out} &= F_{in}\\,\\frac{y_{N_2,in}}{y_{N_2,out}}\\\\\n"
        "OUR &= \\frac{F_{in}}{V_M}\\left(y_{O_2,in} - \\frac{y_{N_2,in}}{y_{N_2,out}}\\,y_{O_2,out}\\right)\n"
        "\\end{aligned}",
        formula_legend=[
            ("y_{O_2,out}", "O₂_out fraction"),
            ("y_{CO_2,out}", "CO₂_out fraction"),
            ("F_{in}", "Total gas flow"),
            ("y_{O_2,in}", "Inlet O₂ fraction (air or computed from Air flow + O₂ flow)"),
            ("y_{CO_2,in}", "Inlet CO₂ fraction (air)"),
            ("y_{N_2,⋅}", "$1 − y_{O_2,⋅} − y_{CO_2,⋅}$"),
            ("F_{out}", "Inferred outlet molar flow (via N₂ balance)"),
            ("V_M", "Molar volume [L/mol] (e.g. 22.414 at STP)"),
        ],
        params=[
            CalcParam(
                "inlet_mode",
                "Inlet specification",
                "choice",
                "Assume air",
                ["Assume air", "Air + O2 addition (flows)"],
                "How to determine inlet gas composition. Robust mode is used automatically when O2 flow > 0.",
            ),
            CalcParam(
                "o2_units",
                "O2 signal units",
                "choice",
                "Percent (0-100)",
                ["Fraction (0-1)", "Percent (0-100)"],
                "Applies to O2_out.",
            ),
            CalcParam(
                "co2_units",
                "CO2 signal units",
                "choice",
                "Percent (0-100)",
                ["Fraction (0-1)", "Percent (0-100)"],
                "Applies to CO2_out.",
            ),
            CalcParam("flow_units", "Flow units", "choice", "L/min", ["L/min", "mL/min"], ""),
            CalcParam(
                "air_flow_units",
                "Air flow units",
                "choice",
                "L/min",
                ["L/min", "mL/min"],
                "Units for optional Air flow input (only used for inlet mixing mode).",
            ),
            CalcParam(
                "o2_flow_units",
                "O2 flow units",
                "choice",
                "L/min",
                ["L/min", "mL/min"],
                "Units for optional O2 flow input (only used for inlet mixing mode).",
            ),
            CalcParam("vol_units", "Volume units", "choice", "L", ["L", "mL"], "Only used if you output mmol/L/h."),
            CalcParam("molar_volume_L_per_mol", "Molar volume [L/mol]", "float", 22.414, None, "Use 22.414 for STP, ~24.465 for 25°C."),
            CalcParam("per_volume_L_h", "Output mmol/L/h (needs volume)", "bool", True, None, ""),
            CalcParam("air_o2", "Air O2 fraction", "float", 0.2095, None, ""),
            CalcParam("air_co2", "Air CO2 fraction", "float", 0.0004, None, ""),
        ],
        apply=_calc_offgas_our,
    )
)

register(
    CalcSpec(
        category="Off-gas",
        key="cer_offgas",
        name="CER (off-gas)",
        description="Compute CO₂ Evolution Rate from off-gas. Uses N₂-balance for air-only; switches to robust Fin≈Fout when O₂ flow > 0 (O₂ enrichment).",
        input_vars=[
            "Total gas flow",
            "O2_out fraction",
            "CO2_out fraction",
            "(optional) Volume [L]",
            "(optional) Air flow",
            "(optional) O2 flow",
        ],
        formula="Off-gas: N₂-balance (air-only) with robust Fin≈Fout during O₂ enrichment.",
        formula_latex="\\begin{aligned}\n"
        "y_{N_2} &= 1 - y_{O_2} - y_{CO_2}\\\\\n"
        "F_{out} &= F_{in}\\,\\frac{y_{N_2,in}}{y_{N_2,out}}\\\\\n"
        "CER &= \\frac{F_{in}}{V_M}\\left(\\frac{y_{N_2,in}}{y_{N_2,out}}\\,y_{CO_2,out} - y_{CO_2,in}\\right)\n"
        "\\end{aligned}",
        formula_legend=[
            ("y_{CO_2,out}", "CO₂_out fraction"),
            ("y_{O_2,out}", "O₂_out fraction"),
            ("F_{in}", "Total gas flow"),
            ("y_{CO_2,in}", "Inlet CO₂ fraction (air)"),
            ("y_{N_2,⋅}", "$1 − y_{O_2,⋅} − y_{CO_2,⋅}$"),
            ("F_{out}", "Inferred outlet molar flow (via N₂ balance)"),
            ("V_M", "Molar volume [L/mol]"),
        ],
        params=[
            CalcParam(
                "inlet_mode",
                "Inlet specification",
                "choice",
                "Assume air",
                ["Assume air", "Air + O2 addition (flows)"],
                "How to determine inlet gas composition. Robust mode is used automatically when O2 flow > 0.",
            ),
            CalcParam(
                "o2_units",
                "O2 signal units",
                "choice",
                "Percent (0-100)",
                ["Fraction (0-1)", "Percent (0-100)"],
                "Applies to O2_out.",
            ),
            CalcParam(
                "co2_units",
                "CO2 signal units",
                "choice",
                "Percent (0-100)",
                ["Fraction (0-1)", "Percent (0-100)"],
                "Applies to CO2_out.",
            ),
            CalcParam("flow_units", "Flow units", "choice", "L/min", ["L/min", "mL/min"], ""),
            CalcParam(
                "air_flow_units",
                "Air flow units",
                "choice",
                "L/min",
                ["L/min", "mL/min"],
                "Units for optional Air flow input (only used for inlet mixing mode).",
            ),
            CalcParam(
                "o2_flow_units",
                "O2 flow units",
                "choice",
                "L/min",
                ["L/min", "mL/min"],
                "Units for optional O2 flow input (only used for inlet mixing mode).",
            ),
            CalcParam("vol_units", "Volume units", "choice", "L", ["L", "mL"], "Only used if you output per-volume units."),
            CalcParam("molar_volume_L_per_mol", "Molar volume [L/mol]", "float", 22.414, None, "Use 22.414 for STP, ~24.465 for 25°C."),
            CalcParam("per_volume_L_h", "Output mmol/L/h (needs volume)", "bool", True, None, ""),
            CalcParam("air_o2", "Air O2 fraction", "float", 0.2095, None, ""),
            CalcParam("air_co2", "Air CO2 fraction", "float", 0.0004, None, ""),
        ],
        apply=_calc_offgas_cer,
    )
)

register(
    CalcSpec(
        category="Off-gas",
        key="co2_expected_rq1",
        name="CO2 expected (RQ=1)",
        description=(
            "Sanity check curve: expected off-gas CO2 if gas-phase RQ were 1. "
            "Computed as CO2_in + (O2_in - O2_out). "
            "If this is far above measured CO2_out, either CO2 is retained/neutralized in liquid "
            "or the CO2 signal scale/basis is wrong."
        ),
        input_vars=[
            "Total gas flow",          # not used, but kept so the variable mapping UI stays consistent
            "O2_out fraction",
            "CO2_out fraction",        # not used in formula, but keeps consistent mapping
            "(optional) Volume [L]",   # not used
            "(optional) Air flow",
            "(optional) O2 flow",
        ],
        formula="CO2_expected = CO2_in + (O2_in - O2_out)  (robust identity for RQ=1)",
        params=[
            CalcParam(
                "inlet_mode",
                "Inlet specification",
                "choice",
                "Assume air",
                ["Assume air", "Air + O2 addition (flows)"],
                "How to determine inlet gas composition.",
            ),
            CalcParam(
                "o2_units",
                "O2 signal units",
                "choice",
                "Percent (0-100)",
                ["Fraction (0-1)", "Percent (0-100)"],
                "Applies to O2_out.",
            ),
            CalcParam(
                "co2_units",
                "CO2 signal units",
                "choice",
                "Percent (0-100)",
                ["Fraction (0-1)", "Percent (0-100)"],
                "Only used for consistency with other off-gas calcs.",
            ),
            CalcParam(
                "air_flow_units",
                "Air flow units",
                "choice",
                "L/min",
                ["L/min", "mL/min"],
                "Units for optional Air flow input (only used for inlet mixing mode).",
            ),
            CalcParam(
                "o2_flow_units",
                "O2 flow units",
                "choice",
                "L/min",
                ["L/min", "mL/min"],
                "Units for optional O2 flow input (only used for inlet mixing mode).",
            ),
            CalcParam(
                "out_units",
                "Output units",
                "choice",
                "Percent (0-100)",
                ["Fraction (0-1)", "Percent (0-100)"],
                "How to report the expected CO2 curve (for easy comparison to measured CO2%).",
            ),
            CalcParam("air_o2", "Air O2 fraction", "float", 0.2095, None, ""),
            CalcParam("air_co2", "Air CO2 fraction", "float", 0.0004, None, ""),
        ],
        apply=_calc_offgas_co2_expected_rq1,
    )
)

