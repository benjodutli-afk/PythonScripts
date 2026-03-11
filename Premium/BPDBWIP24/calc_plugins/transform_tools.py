from __future__ import annotations

from calculations import CalcSpec, CalcParam, register
from calculations import _series_for_var, _derived_rows
import numpy as np
import pandas as pd

"""
Drop-in calculation plugin: unit conversions + math transforms.

Place this file in:
  BPDBWIP18/calc_plugins/transform_tools.py

It will be discovered and registered automatically at startup.
"""


def _empty_result() -> pd.DataFrame:
    return pd.DataFrame(
        columns=["Time [h]", "RunId", "RunName", "ExperimentNames", "Base Variable", "Value", "Source"]
    )


# -----------------------------
# Unit conversions
# -----------------------------
def _calc_unit_convert(df: pd.DataFrame, *, run_ids: list[str], config: dict) -> pd.DataFrame:
    var = str(config.get("var_1", "")).strip()
    if not var:
        raise ValueError("Please choose an input variable.")

    mode = str(config.get("conversion", "")).strip()
    if not mode:
        raise ValueError("Please choose a conversion type.")

    out_name = str(config.get("output_name") or f"{var} ({mode})").strip()

    molar_mass = float(config.get("molar_mass_g_per_mol", 0.0) or 0.0)   # g/mol
    density = float(config.get("density_g_per_ml", 0.0) or 0.0)          # g/mL

    rows: list[pd.DataFrame] = []

    for rid in run_ids:
        df_run = df[df["RunId"] == rid]
        sub = _series_for_var(df_run, var)
        if sub.empty:
            continue

        t = sub["Time [h]"].to_numpy(dtype=float)
        x = sub["Value"].to_numpy(dtype=float)

        if mode == "mL → L":
            y = x / 1000.0

        elif mode == "L → mL":
            y = x * 1000.0

        elif mode == "mg → g":
            y = x / 1000.0

        elif mode == "g → mg":
            y = x * 1000.0

        elif mode == "mg/L → g/L":
            y = x / 1000.0

        elif mode == "g/L → mg/L":
            y = x * 1000.0

        elif mode == "mmol/L → g/L":
            if molar_mass <= 0:
                raise ValueError("For 'mmol/L → g/L', please provide a positive molar mass [g/mol].")
            # mmol/L * (mol/1000 mmol) * (g/mol) = g/L
            y = x * (molar_mass / 1000.0)

        elif mode == "g/L → mmol/L":
            if molar_mass <= 0:
                raise ValueError("For 'g/L → mmol/L', please provide a positive molar mass [g/mol].")
            # g/L * (mol/g) * (1000 mmol/mol) = mmol/L
            y = x * (1000.0 / molar_mass)

        elif mode == "% → fraction":
            y = x / 100.0

        elif mode == "fraction → %":
            y = x * 100.0

        elif mode == "g → mL":
            if density <= 0:
                raise ValueError("For 'g → mL', please provide a positive density [g/mL].")
            y = x / density

        elif mode == "mL → g":
            if density <= 0:
                raise ValueError("For 'mL → g', please provide a positive density [g/mL].")
            y = x * density

        else:
            raise ValueError(f"Unknown conversion: {mode}")

        _bits: list[str] = [mode]
        if mode in {"mmol/L → g/L", "g/L → mmol/L"} and molar_mass > 0:
            _bits.append(f"MM={molar_mass:g} g/mol")
        if mode in {"g → mL", "mL → g"} and density > 0:
            _bits.append(f"ρ={density:g} g/mL")
        _src = "calc:Unit conversion" + (f" ({'; '.join(_bits)})" if _bits else "")
        rows.append(_derived_rows(df_run, t, y, out_name, source=_src))

    return pd.concat(rows, ignore_index=True) if rows else _empty_result()


register(
    CalcSpec(
        category="Transforms",
        key="unit_convert",
        name="Unit conversion",
        description="Convert a selected variable using simple unit conversions (optionally with molar mass or density).",
        input_vars=["Input variable"],
        formula_latex="",
        formula_legend=[("x", "Input signal"), ("y", "Converted signal")],
        params=[
            CalcParam(
                "conversion",
                "Conversion",
                "str",
                "mL → L",
                choices=[
                    "mL → L",
                    "L → mL",
                    "mg → g",
                    "g → mg",
                    "mg/L → g/L",
                    "g/L → mg/L",
                    "mmol/L → g/L",
                    "g/L → mmol/L",
                    "% → fraction",
                    "fraction → %",
                    "g → mL",
                    "mL → g",
                ],
                help="Choose the conversion direction/type.",
            ),
            CalcParam(
                "molar_mass_g_per_mol",
                "Molar mass [g/mol] (for mmol/L ↔ g/L)",
                "float",
                0.0,
                help="Required for mmol/L ↔ g/L conversions.",
            ),
            CalcParam(
                "density_g_per_ml",
                "Density [g/mL] (for g ↔ mL)",
                "float",
                0.0,
                help="Required for g ↔ mL conversions.",
            ),
            CalcParam(
                "output_name",
                "Output variable name",
                "str",
                "",
                help="Optional: override the default output name.",
            ),
        ],
        apply=_calc_unit_convert,
    )
)


# -----------------------------
# Math transforms
# -----------------------------
def _calc_math_transform(df: pd.DataFrame, *, run_ids: list[str], config: dict) -> pd.DataFrame:
    var = str(config.get("var_1", "")).strip()
    if not var:
        raise ValueError("Please choose an input variable.")

    mode = str(config.get("transform", "")).strip()
    if not mode:
        raise ValueError("Please choose a transform.")

    shift = float(config.get("shift", 0.0) or 0.0)
    out_name = str(config.get("output_name") or f"{mode}({var})").strip()

    rows: list[pd.DataFrame] = []
    for rid in run_ids:
        df_run = df[df["RunId"] == rid]
        sub = _series_for_var(df_run, var)
        if sub.empty:
            continue

        t = sub["Time [h]"].to_numpy(dtype=float)
        x = sub["Value"].to_numpy(dtype=float)

        if mode in {"log10", "ln", "neglog10"}:
            z = x
        else:
            z = x + shift  # shifted variants

        # invalid domain (<=0) -> NaN
        if mode == "log10":
            y = np.where(z > 0, np.log10(z), np.nan)
        elif mode == "ln":
            y = np.where(z > 0, np.log(z), np.nan)
        elif mode == "neglog10":
            y = np.where(z > 0, -np.log10(z), np.nan)
        elif mode == "log10(x+shift)":
            y = np.where(z > 0, np.log10(z), np.nan)
        elif mode == "ln(x+shift)":
            y = np.where(z > 0, np.log(z), np.nan)
        else:
            raise ValueError(f"Unknown transform: {mode}")

        _bits = [f"mode={mode}"]
        if mode in {"log10(x+shift)", "ln(x+shift)"}:
            _bits.append(f"shift={shift:g}")
        _src = "calc:Math transform (log/ln)" + (f" ({'; '.join(_bits)})" if _bits else "")
        rows.append(_derived_rows(df_run, t, y, out_name, source=_src))

    return pd.concat(rows, ignore_index=True) if rows else _empty_result()


register(
    CalcSpec(
        category="Transforms",
        key="math_transform",
        name="Math transform (log/ln)",
        description="Apply log10, ln, -log10, or shifted log/ln (values ≤ 0 become NaN).",
        input_vars=["Input variable"],
        formula_latex="",
        formula_legend=[("x", "Input signal"), ("y", "Transformed signal")],
        params=[
            CalcParam(
                "transform",
                "Transform",
                "str",
                "log10",
                choices=["log10", "ln", "neglog10", "log10(x+shift)", "ln(x+shift)"],
                help="Choose the mathematical transform.",
            ),
            CalcParam(
                "shift",
                "Shift (only for x+shift)",
                "float",
                0.0,
                help="Only used for log10(x+shift) and ln(x+shift).",
            ),
            CalcParam(
                "output_name",
                "Output variable name",
                "str",
                "",
                help="Optional: override the default output name.",
            ),
        ],
        apply=_calc_math_transform,
    )
)
