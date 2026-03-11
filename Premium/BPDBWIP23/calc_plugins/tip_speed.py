from __future__ import annotations

import numpy as np
import pandas as pd

from calculations import CalcSpec, CalcParam, register, _series_for_var, _derived_rows


def _diameter_to_m(value: float, unit: str) -> float:
    u = (unit or "m").strip()
    if u == "mm":
        return float(value) / 1000.0
    if u == "cm":
        return float(value) / 100.0
    return float(value)


def _calc_tip_speed(df: pd.DataFrame, *, run_ids: list[str], config: dict) -> pd.DataFrame:
    """Compute impeller tip speed v_tip [m/s] from rotational speed and impeller diameter.

    v_tip = pi * D * N
    where:
      - D is impeller diameter [mm]
      - N is rotational speed [1/s] (rev/s)
    If the selected speed variable is in RPM, we use N = RPM/60.
    """
    # Input variables are passed as var_1, var_2, ... by the calculation UI.
    rpm_var = str(config.get("var_1") or "").strip()
    if not rpm_var:
        raise ValueError("Please choose the impeller speed variable (e.g. RPM).")

    out_name = str(config.get("output_name") or "Tip speed [m/s]").strip()

    d_val = config.get("impeller_diameter")
    if d_val is None or str(d_val).strip() == "":
        raise ValueError("Please enter the impeller diameter.")
    try:
        d_val_f = float(d_val)
    except Exception:
        raise ValueError("Impeller diameter must be a number.")
    if not np.isfinite(d_val_f) or d_val_f <= 0:
        raise ValueError("Impeller diameter must be > 0.")

    d_unit = str(config.get("diameter_unit") or "mm").strip()
    D = _diameter_to_m(d_val_f, d_unit)

    rpm_unit = str(config.get("speed_unit") or "RPM").strip()
    # Many datasets store RPM without an explicit unit; default assumes RPM.
    rpm_is_rpm = rpm_unit.upper() in {"RPM", "1/MIN", "MIN^-1", "MIN-1"}

    rows = []
    for rid in run_ids:
        df_run = df[df["RunId"] == rid]
        s = _series_for_var(df_run, rpm_var)
        if s.empty:
            continue

        t = pd.to_numeric(s["Time [h]"], errors="coerce").to_numpy(float)
        rpm = pd.to_numeric(s["Value"], errors="coerce").to_numpy(float)

        # Convert to rev/s
        N = rpm / 60.0 if rpm_is_rpm else rpm

        v = np.pi * D * N
        rows.append(
            _derived_rows(
                df_run,
                t,
                v,
                out_name,
                source=f"calc:TipSpeed (v=π·D·N; D={D:.4g} m; unit={rpm_unit})",
            )
        )

    return (
        pd.concat(rows, ignore_index=True)
        if rows
        else pd.DataFrame(columns=["Time [h]", "RunId", "RunName", "ExperimentNames", "Base Variable", "Value", "Source"])
    )


register(
    CalcSpec(
        category="Transforms",
        key="tip_speed",
        name="Tip speed",
        description="Compute impeller tip speed from impeller diameter and rotational speed.",
        input_vars=["Impeller speed variable"],
        # Provide LaTeX so the formula is rendered as an image (more reliable across themes).
        formula="v_tip = π · D · N",
        formula_latex=r"v_{tip} = \pi \cdot D \cdot N",
        # Use (symbol, description) tuples for nicer legend formatting.
        formula_legend=[
            ("D", "impeller diameter [mm]"),
            ("N", "rotational speed [rpm]/[1/s]"),
           ],
        params=[
            CalcParam("impeller_diameter", "Impeller diameter", "float", 0.05, help="Enter the impeller diameter."),
            CalcParam("diameter_unit", "Diameter unit", "str", "mm", choices=["m", "cm", "mm"], help="Unit for the impeller diameter."),
            CalcParam("speed_unit", "Speed unit", "str", "RPM", choices=["RPM", "1/s"], help="Select RPM if your variable is in revolutions per minute."),
        ],
        apply=_calc_tip_speed,
    )
)
