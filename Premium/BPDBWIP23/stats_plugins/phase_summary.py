from __future__ import annotations

import numpy as np
import pandas as pd

from stats import StatsSpec, StatsParam, StatsResult, register, resolve_series_for_run


def _apply(df: pd.DataFrame, *, run_ids: list[str], config: dict) -> StatsResult:
    candidates = config.get("var_1", []) or []
    if isinstance(candidates, str):
        candidates = [candidates]

    strategy = str(config.get("resolve_strategy", "first_available") or "first_available")
    tmin = pd.to_numeric(config.get("tmin_h", None), errors="coerce")
    tmax = pd.to_numeric(config.get("tmax_h", None), errors="coerce")
    calc_auc = bool(config.get("auc", True))
    calc_slope = bool(config.get("max_slope", True))

    rows = []
    for rid in run_ids:
        df_run = df[df["RunId"].astype(str) == str(rid)]
        if df_run.empty:
            continue

        rname = ""
        try:
            rname = str(df_run["RunName"].dropna().iloc[0])
        except Exception:
            rname = ""

        series = resolve_series_for_run(df_run, candidates, strategy=strategy)
        chosen = ""
        if not series.empty:
            chosen = str(series["Base Variable"].iloc[0])

        if series.empty:
            rows.append({"RunId": str(rid), "RunName": rname, "Resolved variable": "(missing)"})
            continue

        s = series[["Time [h]", "Value"]].copy()
        if pd.notna(tmin):
            s = s[s["Time [h]"] >= float(tmin)]
        if pd.notna(tmax):
            s = s[s["Time [h]"] <= float(tmax)]

        s = s.dropna(subset=["Time [h]", "Value"]).sort_values("Time [h]")
        t = pd.to_numeric(s["Time [h]"], errors="coerce").to_numpy(dtype=float)
        y = pd.to_numeric(s["Value"], errors="coerce").to_numpy(dtype=float)

        if t.size == 0:
            rows.append({"RunId": str(rid), "RunName": rname, "Resolved variable": chosen})
            continue

        rec = {
            "RunId": str(rid),
            "RunName": rname,
            "Resolved variable": chosen,
            "n_points": int(np.isfinite(y).sum()),
            "t_min_h": float(np.nanmin(t)),
            "t_max_h": float(np.nanmax(t)),
            "mean": float(np.nanmean(y)),
            "median": float(np.nanmedian(y)),
            "std": float(np.nanstd(y, ddof=1)) if np.isfinite(y).sum() > 1 else 0.0,
            "min": float(np.nanmin(y)),
            "max": float(np.nanmax(y)),
        }

        if calc_auc:
            # trapezoidal AUC along time axis
            rec["auc"] = float(np.trapz(y, t)) if t.size > 1 else 0.0

        if calc_slope:
            if t.size > 2:
                dt = np.diff(t)
                dy = np.diff(y)
                with np.errstate(divide="ignore", invalid="ignore"):
                    slope = dy / dt
                # exclude crazy dt=0
                slope = slope[np.isfinite(slope)]
                rec["max_slope"] = float(np.nanmax(slope)) if slope.size else 0.0
                rec["min_slope"] = float(np.nanmin(slope)) if slope.size else 0.0
            else:
                rec["max_slope"] = 0.0
                rec["min_slope"] = 0.0

        rows.append(rec)

    return StatsResult(table=pd.DataFrame(rows), meta={"candidates": list(candidates)})


register(
    StatsSpec(
        key="phase_summary",
        name="Window summary (mean/median/AUC/slopes)",
        description=(
            "Computes descriptive summary statistics for a chosen measurement per run over a specified time window. "
            "This is the building block for run-to-run comparisons and hypothesis tests."
        ),
        category="Summaries",
        input_vars=["Measurement (choose one or more variable names)"],
        params=[
            StatsParam(
                key="resolve_strategy",
                label="Resolve strategy",
                type="str",
                default="first_available",
                choices=["first_available"],
            ),
            StatsParam(key="tmin_h", label="Window start [h] (optional)", type="float", default=None),
            StatsParam(key="tmax_h", label="Window end [h] (optional)", type="float", default=None),
            StatsParam(key="auc", label="Compute AUC", type="bool", default=True),
            StatsParam(key="max_slope", label="Compute slopes", type="bool", default=True),
        ],
        apply=_apply,
    )
)
