from __future__ import annotations

"""Multivariate correlation across resolved measurement roles.

This plugin is alias-set aware: users select *roles* (alias set names), and for
each run the plugin resolves the best matching variable name present in that run.

Output:
- Default: pooled correlation matrix (all aligned samples across runs)
- Option: per-run long-form correlations
"""

from typing import Dict, List

import numpy as np
import pandas as pd

from stats import StatsParam, StatsResult, StatsSpec, register, resolve_series_for_run


def _apply(df: pd.DataFrame, *, run_ids: list[str], config: dict) -> StatsResult:
    alias_sets: Dict[str, List[str]] = config.get("_alias_sets", {}) or {}
    roles: List[str] = config.get("roles", []) or []
    roles = [str(r).strip() for r in roles if str(r).strip()]
    roles = list(dict.fromkeys(roles))

    if len(roles) < 2:
        return StatsResult(table=pd.DataFrame({"Error": ["Please select at least two roles."]}))

    method = str(config.get("method", "pearson") or "pearson").strip().lower()
    if method not in {"pearson", "spearman"}:
        method = "pearson"

    strategy = str(config.get("resolve_strategy", "first_available") or "first_available")
    min_t = pd.to_numeric(config.get("grid_min_h", None), errors="coerce")
    max_t = pd.to_numeric(config.get("grid_max_h", None), errors="coerce")
    dt_h = pd.to_numeric(config.get("dt_h", None), errors="coerce")
    per_run = bool(config.get("per_run", False))

    pooled_rows = []  # rows of aligned values across runs
    per_run_rows = []

    for rid in run_ids:
        df_run = df[df["RunId"].astype(str) == str(rid)]
        if df_run.empty:
            continue

        # run label
        try:
            rname = str(df_run["RunName"].dropna().iloc[0])
        except Exception:
            rname = ""

        # Resolve each role -> series
        series_map: Dict[str, pd.DataFrame] = {}
        chosen_vars: Dict[str, str] = {}
        for role in roles:
            candidates = alias_sets.get(role, [])
            s = resolve_series_for_run(df_run, candidates, strategy=strategy)
            if not s.empty:
                chosen_vars[role] = str(s["Base Variable"].iloc[0])
            else:
                chosen_vars[role] = "(missing)"
            # Apply optional time window
            if not s.empty:
                if pd.notna(min_t):
                    s = s[s["Time [h]"] >= float(min_t)]
                if pd.notna(max_t):
                    s = s[s["Time [h]"] <= float(max_t)]
            series_map[role] = s[["Time [h]", "Value"]].copy() if not s.empty else pd.DataFrame()

        # Require all roles present for this run
        if any(series_map[r].empty for r in roles):
            continue

        # Determine overlap window for this run
        tmins = [float(series_map[r]["Time [h]"].min()) for r in roles]
        tmaxs = [float(series_map[r]["Time [h]"].max()) for r in roles]
        t0 = max(tmins)
        t1 = min(tmaxs)
        if not np.isfinite(t0) or not np.isfinite(t1) or t1 <= t0:
            continue

        # Determine resampling dt
        if pd.isna(dt_h) or float(dt_h) <= 0:
            # robust default: median dt of the first role
            t = np.asarray(series_map[roles[0]]["Time [h]"], dtype=float)
            d = np.diff(np.sort(t))
            d = d[np.isfinite(d) & (d > 0)]
            use_dt = float(np.median(d)) if d.size else (t1 - t0) / 100.0
            if use_dt <= 0:
                use_dt = (t1 - t0) / 100.0
        else:
            use_dt = float(dt_h)

        grid = np.arange(t0, t1 + 1e-12, use_dt)
        if grid.size < 3:
            continue

        # Build aligned wide matrix
        wide = pd.DataFrame({"Time [h]": grid})
        for role in roles:
            s = series_map[role].sort_values("Time [h]")
            tt = np.asarray(s["Time [h]"], dtype=float)
            vv = np.asarray(s["Value"], dtype=float)
            # interpolate
            vv_i = np.interp(grid, tt, vv)
            wide[role] = vv_i

        # Collect pooled
        tmp = wide.drop(columns=["Time [h]"]).copy()
        tmp["RunId"] = str(rid)
        tmp["RunName"] = rname
        pooled_rows.append(tmp)

        if per_run:
            corr = wide.drop(columns=["Time [h]"]).corr(method=method)
            for i, a in enumerate(roles):
                for b in roles[i + 1 :]:
                    per_run_rows.append(
                        {
                            "RunId": str(rid),
                            "RunName": rname,
                            "A": a,
                            "B": b,
                            "corr": float(corr.loc[a, b]),
                            "A_var": chosen_vars.get(a, ""),
                            "B_var": chosen_vars.get(b, ""),
                        }
                    )

    if not pooled_rows:
        return StatsResult(
            table=pd.DataFrame(
                {
                    "Error": [
                        "No runs had all selected roles available with overlapping time ranges. "
                        "Tip: add more synonyms to your alias sets, or widen the time window."
                    ]
                }
            )
        )

    pooled = pd.concat(pooled_rows, ignore_index=True)
    pooled_values = pooled[roles].copy()
    corr = pooled_values.corr(method=method)
    corr.insert(0, "Role", corr.index)
    corr.reset_index(drop=True, inplace=True)

    extra = {}
    if per_run and per_run_rows:
        extra["Per-run correlations"] = pd.DataFrame(per_run_rows)

    return StatsResult(
        table=corr,
        extra_tables=extra,
        meta={
            "roles": roles,
            "method": method,
            "n_samples": int(len(pooled_values)),
            "n_runs_used": int(pooled["RunId"].nunique()) if "RunId" in pooled.columns else 0,
        },
    )


register(
    StatsSpec(
        key="corr_matrix",
        name="Correlation (multivariate)",
        description=(
            "Computes a correlation matrix across selected measurement roles (alias sets). "
            "For each run, roles are resolved to the best matching variable name, then signals are "
            "interpolated to a common grid over their overlapping time range. The default output is "
            "a pooled correlation matrix across all runs."
        ),
        category="Multivariate",
        input_vars=[],
        params=[
            StatsParam(
                key="roles",
                label="Roles (select 2+ alias sets)",
                type="alias_set_multi",
                default=[],
                help="Select two or more alias sets (roles) to correlate.",
            ),
            StatsParam(
                key="method",
                label="Correlation method",
                type="str",
                default="pearson",
                choices=["pearson", "spearman"],
            ),
            StatsParam(
                key="resolve_strategy",
                label="Resolve strategy",
                type="str",
                default="first_available",
                choices=["first_available"],
            ),
            StatsParam(
                key="dt_h",
                label="Resample step dt [h] (optional)",
                type="float",
                default=None,
                help="If unset, dt is inferred from the median sampling interval of the first role.",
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
            StatsParam(
                key="per_run",
                label="Also compute per-run correlations",
                type="bool",
                default=False,
                help="Adds a second table with pairwise correlations per run.",
            ),
        ],
        apply=_apply,
    )
)
