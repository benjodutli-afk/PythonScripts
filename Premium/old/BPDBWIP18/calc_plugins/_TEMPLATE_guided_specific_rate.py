"""
# Calc Plugin Template (Guided)

## Goal
This file is a *copy-paste template* for creating new calculation plugins with minimal coding experience.

It registers **one calculation** into the app's Calculation Tab.

---

## What you need to edit (in order)
1) PLUGIN BASICS:
   - key
   - name
   - description
   - category

2) INPUT VARIABLES:
   - input_vars (labels shown in UI)
   - your code must read config["var_1"], config["var_2"], ...

3) PARAMETERS (optional):
   - params list (numbers, dropdowns, text fields)
   - your code reads config["param_name"]

4) THE ACTUAL CALCULATION:
   - inside `apply(...)`
   - loop over run_ids
   - create derived rows via `_derived_rows(...)`

---

## Data model (important)
The app stores data in a "long" table with these main columns:

- Time [h]              numeric
- RunId                 string
- RunName               string
- Base Variable          string    (e.g., "CER", "X", "OUR")
- Value                 numeric
- Source                string     (e.g., "online", "offline", "calc:...")

The helper `_series_for_var(df_run, varname)` returns only the rows of one variable
for one run, already sorted by time.

---

## Formatting tip (prevents the legend bug you reported)
The UI already wraps variable symbols in `$...$`.
So in `formula_legend`, DO NOT include outer `$` yourself.

✅ good:  "q_{CO_2}(t)"
❌ bad:   "$q_{CO_2}(t)$"

---

## Example plugin
We implement a "specific rate":

    q(t) = rate(t) / X(t)

Example:
- rate(t): CER or OUR
- X(t): biomass concentration

This is a good template because it has:
- two inputs
- division by potentially small numbers
- optional smoothing
- safe handling of invalid values
"""

from __future__ import annotations

from calculations import CalcSpec, CalcParam, register
from calculations import _series_for_var, _derived_rows

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# 1) Helper: empty result
#    (Return this when there is nothing to calculate.)
# ---------------------------------------------------------------------
def _empty_result() -> pd.DataFrame:
    return pd.DataFrame(
        columns=["Time [h]", "RunId", "RunName", "ExperimentNames", "Base Variable", "Value", "Source"]
    )


# ---------------------------------------------------------------------
# 2) The "apply" function
#    This is where the calculation actually happens.
#
#    Signature must be:
#       apply(df, *, run_ids, config) -> DataFrame
#
#    - df: the full databank table
#    - run_ids: which runs the user selected
#    - config: contains chosen input variables and parameter values
# ---------------------------------------------------------------------
def _apply_specific_rate(df: pd.DataFrame, *, run_ids: list[str], config: dict) -> pd.DataFrame:
    # -----------------------------
    # (A) Read inputs from UI
    # -----------------------------
    # The UI provides selected input variables as:
    #   config["var_1"], config["var_2"], ...
    rate_var = str(config.get("var_1", "")).strip()
    x_var = str(config.get("var_2", "")).strip()

    if not rate_var:
        raise ValueError("Please choose the RATE variable (e.g., CER/OUR).")
    if not x_var:
        raise ValueError("Please choose the BIOMASS variable (e.g., X).")

    # -----------------------------
    # (B) Read optional parameters
    # -----------------------------
    # These are defined below in CalcSpec.params
    min_x = float(config.get("min_x", 0.0) or 0.0)  # avoid division by too small values
    smooth_window = int(config.get("smooth_window", 1) or 1)  # moving average window (>=1)
    clip_negatives = bool(config.get("clip_negatives", False))

    # Output name shown as "Base Variable" of the derived rows
    # If user leaves it empty, generate a reasonable default.
    out_name = str(config.get("output_name") or f"q({rate_var}/{x_var})").strip()

    # -----------------------------
    # (C) Per-run calculation
    # -----------------------------
    all_rows: list[pd.DataFrame] = []

    for rid in run_ids:
        df_run = df[df["RunId"] == rid]

        # Extract the time series for each input variable
        s_rate = _series_for_var(df_run, rate_var)
        s_x = _series_for_var(df_run, x_var)

        if s_rate.empty or s_x.empty:
            # If one is missing in this run, skip (do not crash entire calc)
            continue

        # -----------------------------
        # (D) Align data on time
        # -----------------------------
        # Important: rate and X may not have identical sampling times.
        # We do a time merge (nearest match) so the division is meaningful.
        # This is "advanced" but makes the plugin robust.
        a = s_rate[["Time [h]", "Value"]].rename(columns={"Value": "rate"})
        b = s_x[["Time [h]", "Value"]].rename(columns={"Value": "x"})

        # Ensure sorted for merge_asof
        a = a.sort_values("Time [h]")
        b = b.sort_values("Time [h]")

        # Nearest time matching (tolerance can be added if you want)
        merged = pd.merge_asof(a, b, on="Time [h]", direction="nearest")

        t = merged["Time [h]"].to_numpy(dtype=float)
        rate = merged["rate"].to_numpy(dtype=float)
        x = merged["x"].to_numpy(dtype=float)

        # -----------------------------
        # (E) Safety: invalid values
        # -----------------------------
        # Avoid division by zero or tiny biomass values
        valid = np.isfinite(rate) & np.isfinite(x)
        if min_x > 0:
            valid &= (x >= min_x)
        else:
            valid &= (x != 0)

        y = np.full_like(rate, np.nan, dtype=float)
        y[valid] = rate[valid] / x[valid]

        # Optional: smoothing (moving average)
        if smooth_window and smooth_window > 1:
            # Simple centered moving average ignoring NaNs
            y_series = pd.Series(y)
            y = y_series.rolling(window=smooth_window, center=True, min_periods=1).mean().to_numpy()

        # Optional: clip negatives
        if clip_negatives:
            y = np.where(np.isfinite(y), np.maximum(y, 0.0), y)

        # -----------------------------
        # (F) Emit derived rows in app format
        # -----------------------------
        all_rows.append(_derived_rows(df_run, t, y, out_name, source=f"calc:{out_name}"))

    return pd.concat(all_rows, ignore_index=True) if all_rows else _empty_result()


# ---------------------------------------------------------------------
# 3) Register this calculation with the app
#    This part defines how it appears in the UI.
# ---------------------------------------------------------------------
register(
    CalcSpec(
        # Category shown in the Calculation Tab
        category="Guided Templates",

        # Unique identifier (must be unique across all plugins)
        key="template_specific_rate_guided",

        # Display name
        name="Template: Specific rate (guided)",

        # Help text
        description=(
            "Guided example: q(t) = rate(t) / X(t). "
            "Includes time alignment, safety checks, and optional smoothing."
        ),

        # Labels shown near the variable selectors
        input_vars=[
            "Rate variable (e.g., CER/OUR)",
            "Biomass variable (e.g., X)",
        ],

        # Optional formula LaTeX (used elsewhere in UI if supported)
        # Keep it simple and WITHOUT outer $ if your UI wraps it.
        formula_latex=r"q(t) = \frac{\mathrm{rate}(t)}{X(t)}",

        # Legend for the Variables box.
        # IMPORTANT: no outer $...$ here!
        formula_legend=[
            ("q(t)", "Specific rate"),
            ("rate(t)", "Input rate variable (e.g., CER/OUR)"),
            ("X(t)", "Biomass concentration"),
        ],

        # Parameters that appear in the UI for this calc
        params=[
            CalcParam(
                "min_x",
                "Minimum X (avoid div by small X)",
                "float",
                0.0,
                help="If >0, values with X < min_x become NaN.",
            ),
            CalcParam(
                "smooth_window",
                "Smoothing window (moving average)",
                "int",
                1,
                help="Set to 1 to disable smoothing. Larger values smooth more.",
            ),
            CalcParam(
                "clip_negatives",
                "Clip negatives to 0",
                "bool",
                False,
                help="If enabled, negative values are set to 0.",
            ),
            CalcParam(
                "output_name",
                "Output variable name",
                "str",
                "",
                help="Optional: name of the derived variable saved to the databank.",
            ),
        ],

        # Function that executes the calculation
        apply=_apply_specific_rate,
    )
)

"""
# How to adapt this template to your own formula

## Example: yield Y = P / S
- var_1 = Product concentration P
- var_2 = Substrate concentration S
- replace the math in section (E)
- adjust formula_latex + formula_legend

## Example: growth rate µ = (1/X) dX/dt
- var_1 = X
- compute derivative dX/dt (e.g., np.gradient)
- divide by X with min_x safety
- optional smoothing is already available

---

# Checklist before shipping a plugin
- [ ] key is unique
- [ ] category is correct
- [ ] formula_legend symbols do NOT include outer `$`
- [ ] handles missing variables (skip run rather than crash)
- [ ] avoids division by zero / log of nonpositive numbers
- [ ] output_name is sensible
"""
