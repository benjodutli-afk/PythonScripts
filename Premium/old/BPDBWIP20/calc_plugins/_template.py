"""Calculation plugin template.

1) Copy this file, rename it (e.g. my_calc.py), keep it in this folder.
2) Fill in a unique key, name, inputs, params, and implement/apply a function.
3) Restart the app; it will appear in the Calculation tab.

Notes:
- Keep computation pure (no UI code).
- Input data arrives as the standard long-form dataframe used throughout BPDB:
  columns: Time [h], RunId, RunName, ExperimentNames, Base Variable, Value, Source
"""

from __future__ import annotations

from calculations import CalcSpec, CalcParam, register, _series_for_var, _derived_rows
import numpy as np
import pandas as pd


def _calc_my_calc(df: pd.DataFrame, *, run_ids: list[str], config: dict) -> pd.DataFrame:
    # Example: derivative-like calculation
    var_name = str(config.get("var0") or "").strip()
    if not var_name:
        raise ValueError("Please choose the input variable.")
    out_name = str(config.get("output_name") or "MyCalc").strip()

    rows = []
    for rid in run_ids:
        df_run = df[df["RunId"] == rid]
        s = _series_for_var(df_run, var_name)
        if s.empty:
            continue
        t = pd.to_numeric(s["Time [h]"], errors="coerce").to_numpy(float)
        y = pd.to_numeric(s["Value"], errors="coerce").to_numpy(float)
        dy = np.gradient(y, t)
        rows.append(_derived_rows(df_run, t, dy, out_name, source="calc:MyCalc"))

    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["Time [h]","RunId","RunName","ExperimentNames","Base Variable","Value","Source"]
    )


register(CalcSpec(category="My category", 
    key="my_calc",
    name="My calculation",
    description="Describe what it does.",
    input_vars=["Input variable"],
    params=[
        CalcParam("example_param","Example param","float",1.0,"Optional parameter."),
    ],
    apply=_calc_my_calc,
))
