from __future__ import annotations

"""PCA across runs using alias-set aware feature vectors.

This PCA implementation is intentionally pragmatic for bioprocess work:

1) User selects *roles* (alias sets) such as 'Dissolved oxygen', 'CER', 'pH'.
2) For each run, each role is resolved to the best matching variable present.
3) A feature vector per run is computed (mean + std by default) over an optional time window.
4) Features are z-scored and PCA is computed via SVD (numpy only).

Outputs:
- Main table: run scores (PC1..PCk)
- Extra table: feature loadings
"""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from stats import StatsParam, StatsResult, StatsSpec, register, resolve_series_for_run


def _zscore(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = np.nanmean(X, axis=0)
    sd = np.nanstd(X, axis=0, ddof=1)
    sd[~np.isfinite(sd) | (sd == 0)] = 1.0
    Xz = (X - mu) / sd
    return Xz, mu, sd


def _pca_svd(X: np.ndarray, n_components: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (scores, components, explained_variance_ratio)."""
    # X is assumed centered/scaled
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    comps = Vt[:n_components, :]  # (k, p)
    scores = X @ comps.T  # (n, k)

    # explained variance ratio
    n = max(2, X.shape[0])
    ev = (s ** 2) / (n - 1)
    total = float(np.sum(ev)) if np.isfinite(np.sum(ev)) else 0.0
    if total <= 0:
        evr = np.zeros_like(ev)
    else:
        evr = ev / total
    evr = evr[:n_components]
    return scores, comps, evr


def _apply(df: pd.DataFrame, *, run_ids: list[str], config: dict) -> StatsResult:
    alias_sets: Dict[str, List[str]] = config.get("_alias_sets", {}) or {}
    roles: List[str] = config.get("roles", []) or []
    roles = [str(r).strip() for r in roles if str(r).strip()]
    roles = list(dict.fromkeys(roles))
    if len(roles) < 2:
        return StatsResult(table=pd.DataFrame({"Error": ["Please select at least two roles."]}))

    n_components = int(config.get("n_components", 2) or 2)
    n_components = max(1, min(n_components, 10))

    strategy = str(config.get("resolve_strategy", "first_available") or "first_available")
    min_t = pd.to_numeric(config.get("grid_min_h", None), errors="coerce")
    max_t = pd.to_numeric(config.get("grid_max_h", None), errors="coerce")

    missing_policy = str(config.get("missing_policy", "drop_runs") or "drop_runs")
    if missing_policy not in {"drop_runs", "impute_mean"}:
        missing_policy = "drop_runs"

    include_auc = bool(config.get("include_auc", False))

    feature_names: List[str] = []
    for role in roles:
        feature_names.append(f"{role}__mean")
        feature_names.append(f"{role}__std")
        if include_auc:
            feature_names.append(f"{role}__auc")

    rows = []
    chosen_vars: Dict[str, Dict[str, str]] = {}

    for rid in run_ids:
        df_run = df[df["RunId"].astype(str) == str(rid)]
        if df_run.empty:
            continue
        try:
            rname = str(df_run["RunName"].dropna().iloc[0])
        except Exception:
            rname = ""

        feats: List[float] = []
        chosen_vars[str(rid)] = {}
        ok = True
        for role in roles:
            candidates = alias_sets.get(role, [])
            s = resolve_series_for_run(df_run, candidates, strategy=strategy)
            if not s.empty:
                chosen_vars[str(rid)][role] = str(s["Base Variable"].iloc[0])
            else:
                chosen_vars[str(rid)][role] = "(missing)"

            if s.empty:
                ok = False
                # fill with NaNs; policy handled later
                feats.extend([np.nan, np.nan] + ([np.nan] if include_auc else []))
                continue

            if pd.notna(min_t):
                s = s[s["Time [h]"] >= float(min_t)]
            if pd.notna(max_t):
                s = s[s["Time [h]"] <= float(max_t)]

            s = s[["Time [h]", "Value"]].dropna().sort_values("Time [h]")
            v = pd.to_numeric(s["Value"], errors="coerce").dropna().to_numpy(dtype=float)
            t = pd.to_numeric(s["Time [h]"], errors="coerce").dropna().to_numpy(dtype=float)
            if v.size == 0:
                ok = False
                feats.extend([np.nan, np.nan] + ([np.nan] if include_auc else []))
                continue

            feats.append(float(np.nanmean(v)))
            feats.append(float(np.nanstd(v, ddof=1)) if v.size > 1 else 0.0)
            if include_auc:
                if t.size > 1:
                    feats.append(float(np.trapz(v, t)))
                else:
                    feats.append(0.0)

        rows.append({"RunId": str(rid), "RunName": rname, **{fn: feats[i] for i, fn in enumerate(feature_names)}})

    feat_df = pd.DataFrame(rows)
    if feat_df.empty:
        return StatsResult(table=pd.DataFrame({"Error": ["No data available for PCA."]}))

    X = feat_df[feature_names].to_numpy(dtype=float)

    if missing_policy == "drop_runs":
        good = np.isfinite(X).all(axis=1)
        feat_df = feat_df.loc[good].reset_index(drop=True)
        X = X[good]
    else:
        # impute column means
        col_means = np.nanmean(X, axis=0)
        inds = np.where(~np.isfinite(X))
        X[inds] = np.take(col_means, inds[1])

    if X.shape[0] < 2:
        return StatsResult(table=pd.DataFrame({"Error": ["Need at least two usable runs for PCA."]}))

    # standardize features
    Xz, mu, sd = _zscore(X)

    k = min(n_components, Xz.shape[1], Xz.shape[0])
    scores, comps, evr = _pca_svd(Xz, k)

    score_cols = [f"PC{i+1}" for i in range(k)]
    score_df = feat_df[["RunId", "RunName"]].copy()
    for i, c in enumerate(score_cols):
        score_df[c] = scores[:, i]

    # Add explained variance row at top as a convenience
    evr_row = {"RunId": "", "RunName": "Explained variance"}
    for i, c in enumerate(score_cols):
        evr_row[c] = float(evr[i])
    score_df = pd.concat([pd.DataFrame([evr_row]), score_df], ignore_index=True)

    # Loadings
    load_df = pd.DataFrame({"Feature": feature_names})
    for i, c in enumerate(score_cols):
        load_df[c] = comps[i, :]

    meta = {
        "roles": roles,
        "features": feature_names,
        "n_runs_used": int(feat_df.shape[0]),
        "missing_policy": missing_policy,
        "include_auc": include_auc,
    }

    return StatsResult(table=score_df, extra_tables={"Loadings": load_df, "Features": feat_df}, meta=meta)


register(
    StatsSpec(
        key="pca_runs",
        name="PCA across runs (feature-based)",
        description=(
            "Performs PCA across runs using feature vectors computed from selected roles (alias sets). "
            "For each role and run, the signal is resolved to the best matching variable name, then simple "
            "features (mean, std, optional AUC) are computed over an optional time window. Features are z-scored "
            "and PCA is computed via SVD. This avoids requiring strict time alignment and keeps outputs compact."
        ),
        category="Multivariate",
        input_vars=[],
        params=[
            StatsParam(
                key="roles",
                label="Roles (select 2+ alias sets)",
                type="alias_set_multi",
                default=[],
                help="Select two or more alias sets (roles) to include in the PCA.",
            ),
            StatsParam(
                key="n_components",
                label="Number of principal components",
                type="int",
                default=2,
            ),
            StatsParam(
                key="include_auc",
                label="Include AUC feature (per role)",
                type="bool",
                default=False,
            ),
            StatsParam(
                key="resolve_strategy",
                label="Resolve strategy",
                type="str",
                default="first_available",
                choices=["first_available"],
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
                key="missing_policy",
                label="Missing data handling",
                type="str",
                default="drop_runs",
                choices=["drop_runs", "impute_mean"],
                help="If some roles are missing in a run: drop the run, or impute missing features with column means.",
            ),
        ],
        apply=_apply,
    )
)
