from __future__ import annotations

import pandas as pd

from stats import StatsSpec, StatsParam, StatsResult, register, resolve_series_for_run


def _apply(df: pd.DataFrame, *, run_ids: list[str], config: dict) -> StatsResult:
    role_candidates = config.get("var_1", []) or []
    # Ensure list
    if isinstance(role_candidates, str):
        role_candidates = [role_candidates]

    strategy = str(config.get("resolve_strategy", "first_available") or "first_available")
    grid_min = pd.to_numeric(config.get("grid_min_h", None), errors="coerce")
    grid_max = pd.to_numeric(config.get("grid_max_h", None), errors="coerce")

    rows = []
    for rid in run_ids:
        df_run = df[df["RunId"].astype(str) == str(rid)]
        if df_run.empty:
            continue

        # Identify run label
        rname = ""
        try:
            rname = str(df_run["RunName"].dropna().iloc[0])
        except Exception:
            rname = ""

        series = resolve_series_for_run(df_run, role_candidates, strategy=strategy)
        chosen = ""
        if not series.empty:
            chosen = str(series["Base Variable"].iloc[0])

        if series.empty:
            rows.append({
                "RunId": str(rid),
                "RunName": rname,
                "Resolved variable": "(missing)",
                "n_points": 0,
                "t_min_h": pd.NA,
                "t_max_h": pd.NA,
                "median_dt_h": pd.NA,
                "n_gaps": pd.NA,
                "longest_gap_h": pd.NA,
            })
            continue

        s = series[["Time [h]", "Value"]].copy()
        if pd.notna(grid_min):
            s = s[s["Time [h]"] >= float(grid_min)]
        if pd.notna(grid_max):
            s = s[s["Time [h]"] <= float(grid_max)]

        s = s.sort_values("Time [h]").dropna(subset=["Time [h]", "Value"])
        t = pd.to_numeric(s["Time [h]"], errors="coerce").dropna().to_numpy(dtype=float)
        if t.size < 2:
            rows.append({
                "RunId": str(rid),
                "RunName": rname,
                "Resolved variable": chosen,
                "n_points": int(t.size),
                "t_min_h": float(t.min()) if t.size else pd.NA,
                "t_max_h": float(t.max()) if t.size else pd.NA,
                "median_dt_h": pd.NA,
                "n_gaps": pd.NA,
                "longest_gap_h": pd.NA,
            })
            continue

        dt = pd.Series(t).diff().dropna()
        med = float(dt.median()) if not dt.empty else pd.NA
        # Define a "gap" as dt > 3x median dt (robust)
        if dt.empty or med is pd.NA or med == 0:
            n_gaps = pd.NA
            longest_gap = pd.NA
        else:
            gaps = dt[dt > 3.0 * med]
            n_gaps = int(gaps.size)
            longest_gap = float(gaps.max()) if not gaps.empty else 0.0

        rows.append({
            "RunId": str(rid),
            "RunName": rname,
            "Resolved variable": chosen,
            "n_points": int(t.size),
            "t_min_h": float(t.min()),
            "t_max_h": float(t.max()),
            "median_dt_h": med,
            "n_gaps": n_gaps,
            "longest_gap_h": longest_gap,
        })

    out = pd.DataFrame(rows)
    return StatsResult(table=out, meta={"candidates": list(role_candidates)})


register(
    StatsSpec(
        key="missingness",
        name="Missingness & sampling diagnostics",
        description=(
            "Reports point count, time coverage and sampling/gap diagnostics per run for a chosen measurement. "
            "Useful to detect irregular sampling or missing signals before comparisons."
        ),
        category="Diagnostics",
        input_vars=["Measurement alias candidates (same signal)"] ,
        params=[
            StatsParam(
                key="resolve_strategy",
                label="Resolve strategy",
                type="str",
                default="first_available",
                choices=["first_available"],
                help="How to pick a variable name per run when multiple candidates are provided.",
            ),
            StatsParam(
                key="grid_min_h",
                label="Limit to min time [h] (optional)",
                type="float",
                default=None,
            ),
            StatsParam(
                key="grid_max_h",
                label="Limit to max time [h] (optional)",
                type="float",
                default=None,
            ),
        ],
        apply=_apply,
    )
)
