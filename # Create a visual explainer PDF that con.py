#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
qP Visualization — Point-wise vs IVCC (real data) + Weights page

Loads a merged CSV (output from your first tool), lets you pick a process,
phase parameters, and the metric (VCC or OD), and exports a PDF that illustrates:

• Fed-batch (point-wise): ΔP on Cp·V and single trapezoid under X·V for [t1, t2]
• Fed-batch (IVCC): ΔP from phase start and sum of trapezoids under X·V
• Chemostat (point-wise): ΔCp + D·∫Cp dt and trapezoid of X over [t1, t2]
• Chemostat (IVCC): sum of trapezoids for X and Cp
• NEW: “Weights & point-wise qP” page for fed-batch and chemostat showing:
  - Interval weights (normalized AUC shares)
  - Point-wise qP per interval
  - Weighted average line (= IVCC value)

Install:
    pip install pyqt6 pandas numpy matplotlib
Run:
    python qp_visual_explainer_real.py
"""

from __future__ import annotations

import sys
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QFileDialog, QMessageBox,
    QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QLineEdit, QGroupBox,
    QFormLayout, QComboBox, QDoubleSpinBox
)

# -------------------- Defaults --------------------
DEFAULT_VAR_MAP: Dict[str, List[str]] = {
    "Cp":  [" - Fab [mg/L]"],          # offline product concentration
    "X":   [" - Amphasys [cells/mL]"], # offline VCC
    "OD":  [" - OD [-]"],              # offline OD
    "V":   [" - Volume [mL]"],         # online volume
}

FG_SCALE = 1_000_000_000_000.0  # mg -> fg (for VCC display units)

# -------------------- Data I/O --------------------
def read_tidy_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=None, engine="python")
    required = {"Time [h]", "Process", "Variable", "Value"}
    if not required.issubset(df.columns):
        raise ValueError(f"{path.name}: missing columns, found {list(df.columns)}")
    df = df.copy()
    df["Time [h]"] = pd.to_numeric(df["Time [h]"], errors="coerce")
    df["Value"]    = pd.to_numeric(df["Value"],    errors="coerce")
    df = df.dropna(subset=["Time [h]"]).sort_values(["Process", "Time [h]"]).reset_index(drop=True)
    if "Source" not in df.columns:
        df["Source"] = "unknown"
    return df

def split_by_process(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    return {p: sub.copy().reset_index(drop=True) for p, sub in df.groupby("Process", sort=False)}

def _match_first(df_proc: pd.DataFrame, patterns: List[str]) -> Optional[str]:
    uniq = df_proc["Variable"].dropna().astype(str).unique()
    low  = [u.lower() for u in uniq]
    for pat in patterns:
        pl = pat.lower().strip()
        if not pl:
            continue
        for i, v in enumerate(low):
            if pl in v:
                return uniq[i]
    return None

def pick_series(dfp: pd.DataFrame, var_map: Dict[str, List[str]], key: str, prefer: Optional[str] = None):
    """Return (label, series DataFrame with Time, Value, Source)."""
    label = _match_first(dfp, var_map.get(key, []))
    if label is None:
        return None, None
    sub = dfp[dfp["Variable"] == label][["Time [h]", "Value", "Source"]].copy()
    if prefer in {"online", "offline"} and set(sub["Source"].unique()) == {"online", "offline"}:
        pick = sub[sub["Source"] == prefer]
        if not pick.empty:
            sub = pick
    sub = sub.sort_values("Time [h]").drop_duplicates("Time [h]", keep="last")
    return label, sub

# -------------------- Volume handling --------------------
def compute_v_used(sV_online: pd.DataFrame, t_switch: float, v_ss_mL: float) -> pd.DataFrame:
    """Return online volume series with V pinned to V_ss after it is reached post-switch."""
    V = sV_online[["Time [h]", "Value"]].rename(columns={"Value": "V_mL"}).sort_values("Time [h]")
    if v_ss_mL and v_ss_mL > 0:
        after = V[V["Time [h]"] >= t_switch]
        if not after.empty:
            reach_idx = after[after["V_mL"] <= v_ss_mL].index.min()
            if pd.notna(reach_idx):
                t_reach = V.loc[reach_idx, "Time [h]"]
                V["V_mL"] = np.where(V["Time [h]"] >= t_reach, v_ss_mL, V["V_mL"])
    return V.rename(columns={"V_mL": "V_used_mL"})[["Time [h]", "V_used_mL"]]

def map_volume_at_or_before(times: pd.Series, V_used: pd.DataFrame, tol_h: float) -> pd.DataFrame:
    """Map each time to the latest online volume at or before it (within tolerance)."""
    V = V_used.sort_values("Time [h]")
    joined = pd.merge_asof(times.to_frame(name="Time [h]"), V, on="Time [h]", direction="backward")
    age = times - joined["Time [h]"]
    if tol_h and tol_h > 0:
        joined.loc[age > tol_h, "V_used_mL"] = np.nan
    return joined.rename(columns={"Time [h]": "V_time [h]"})[["V_used_mL", "V_time [h]"]]

# -------------------- Pair builder --------------------
def build_valid_offline_pairs(
    sCp_off: pd.DataFrame,
    sX_off:  pd.DataFrame,
    sV_on:   Optional[pd.DataFrame],
    t_switch: float,
    match_tol_h: float,
    v_ss_mL: float,
    x_to_per_L: float,
    deadband_h: float,
    phase: str  # "fed" or "chemo"
) -> List[Tuple[float, float, float, float, float, float, Optional[float], Optional[float]]]:
    """
    Returns list of tuples: (t1, t2, C1, C2, X1_metric, X2_metric, V1_L, V2_L)

    • fed-batch: X_metric = X_L * V_L (XV), and V1_L/V2_L are provided
    • chemostat: X_metric = X_L, and V1_L/V2_L are None
    """
    Cp = sCp_off[["Time [h]", "Value"]].rename(columns={"Value": "Cp"}).sort_values("Time [h]")
    X  = sX_off [[ "Time [h]", "Value"]].rename(columns={"Value": "X" }).sort_values("Time [h]")

    off = pd.merge(Cp, X, on="Time [h]", how="inner")
    off = off[(off["Cp"] > 0) & (off["X"] > 0)].copy().sort_values("Time [h]")
    if off.empty:
        return []

    if phase == "fed":
        if sV_on is None or sV_on.empty:
            return []
        V_used = compute_v_used(sV_on, t_switch, v_ss_mL)
        V_map  = map_volume_at_or_before(off["Time [h]"], V_used, match_tol_h)
        off = pd.concat([off.reset_index(drop=True), V_map.reset_index(drop=True)], axis=1)
        off["V_L"] = off["V_used_mL"] / 1000.0
        off["X_L"] = off["X"] * x_to_per_L
        off["XV"]  = off["X_L"] * off["V_L"]
        off = off[np.isfinite(off["XV"]) & (off["XV"] > 0)].copy()
    else:
        off["X_L"] = off["X"] * x_to_per_L

    if off.empty:
        return []

    left  = t_switch - (deadband_h or 0.0)
    right = t_switch + (deadband_h or 0.0)
    mask = off["Time [h]"] < left if phase == "fed" else off["Time [h]"] >= right
    off = off[mask].copy()
    if len(off) < 2:
        return []

    pairs: List[Tuple[float, float, float, float, float, float, Optional[float], Optional[float]]] = []
    prev = None
    for _, r in off.iterrows():
        t2 = float(r["Time [h]"]); C2 = float(r["Cp"])
        if phase == "fed":
            X2m = float(r["XV"]);  V2 = float(r["V_L"]) if np.isfinite(r.get("V_L", np.nan)) else None
        else:
            X2m = float(r["X_L"]); V2 = None
        if prev is None:
            prev = (t2, C2, X2m, V2); continue
        t1, C1, X1m, V1 = prev
        if t2 <= t1:
            prev = (t2, C2, X2m, V2); continue
        pairs.append((t1, t2, C1, C2, X1m, X2m, V1, V2))
        prev = (t2, C2, X2m, V2)
    return pairs

# -------------------- Interval stats (weights & qP_i) --------------------
def interval_stats(pairs, D: float, metric: str, phase: str):
    """
    For each interval i, compute mid-time, area piece A_i, numerator piece num_i,
    and point-wise qP_i = num_i / A_i.
    Returns dict with arrays: t_mid, A, w (normalized A_i), qp, and wavg.
    """
    t_mid, A, num, qp = [], [], [], []
    for (t1, t2, C1, C2, X1m, X2m, V1, V2) in pairs:
        dt = t2 - t1
        if dt <= 0:
            continue
        # area piece A_i is the denominator's trapezoid contribution
        Ai = 0.5 * (X1m + X2m) * dt
        if phase == "fed":
            if V1 is None or V2 is None:
                continue
            num_i = (C2 * V2) - (C1 * V1)
        else:  # chemo
            num_i = (C2 - C1) + D * 0.5 * (C1 + C2) * dt
        if Ai <= 0:
            continue
        t_mid.append(0.5 * (t1 + t2))
        A.append(Ai); num.append(num_i); qp.append(num_i / Ai)

    A = np.array(A, float)
    qp = np.array(qp, float)
    if A.size == 0 or A.sum() == 0:
        return dict(t_mid=[], A=[], w=[], qp=[], wavg=np.nan)

    w = A / A.sum()
    wavg = float(np.sum(w * qp))
    return dict(t_mid=t_mid, A=A, w=w, qp=qp, wavg=wavg)

# -------------------- Export visuals --------------------
def export_pdf_visuals(
    dfp: pd.DataFrame,
    process: str,
    var_map: Dict[str, List[str]],
    metric: str,           # "VCC" or "OD"
    t_switch: float,
    v_ss_mL: float,
    D: float,
    match_tol_h: float,
    deadband_h: float,
    out_pdf: Path
):
    # Pull series
    _, sCp_off = pick_series(dfp, var_map, "Cp", prefer="offline")
    _, sV_on   = pick_series(dfp, var_map, "V",  prefer="online")
    if metric == "VCC":
        _, sX_off = pick_series(dfp, var_map, "X", prefer="offline")
        x_to_per_L = 1000.0  # cells/mL -> cells/L
    else:
        _, sX_off = pick_series(dfp, var_map, "OD", prefer="offline")
        x_to_per_L = 1.0

    if sCp_off is None or sX_off is None:
        raise ValueError("Missing Cp or the chosen biomass metric in this merged file.")

    # Build pairs
    fed_pairs   = build_valid_offline_pairs(sCp_off, sX_off, sV_on, t_switch, match_tol_h, v_ss_mL, x_to_per_L, deadband_h, "fed")
    chemo_pairs = build_valid_offline_pairs(sCp_off, sX_off, sV_on, t_switch, match_tol_h, v_ss_mL, x_to_per_L, deadband_h, "chemo")

    # Context series
    Cp = sCp_off[["Time [h]", "Value"]].rename(columns={"Value": "Cp"}).drop_duplicates("Time [h]").sort_values("Time [h]")
    if metric == "VCC":
        X = sX_off[["Time [h]", "Value"]].rename(columns={"Value": "X"}).drop_duplicates("Time [h]").sort_values("Time [h]")
        X["X_L"] = X["X"] * 1000.0
    else:
        X = sX_off[["Time [h]", "Value"]].rename(columns={"Value": "X_L"}).drop_duplicates("Time [h]").sort_values("Time [h]")

    # Volume for mapping (fed visuals)
    Vlab, sV = pick_series(dfp, var_map, "V", prefer="online")

    with PdfPages(out_pdf) as pdf:
        # Cover
        fig = plt.figure(figsize=(8.27, 11.69)); ax = fig.add_axes([0,0,1,1]); ax.axis('off')
        ax.text(0.06, 0.95, f"qP Visualization — Point-wise vs IVCC\nProcess: {process}   Metric: {metric}",
                fontsize=18, weight='bold', va='top')
        ax.text(0.06, 0.88,
                "This document shows: point-wise qP (last two samples) vs IVCC-based qP (areas under curves).\n"
                "The Weights page reveals why the cumulative IVCC often matches the last point-wise value.",
                fontsize=12, va='top')
        ax.text(0.06, 0.70,
                f"Parameters:\n"
                f"  t_switch = {t_switch} h   deadband ±{deadband_h} h\n"
                f"  V_ss = {v_ss_mL} mL      D = {D} 1/h    Volume match tol = {match_tol_h} h\n"
                f"  Cp pattern: {', '.join(var_map['Cp'])}\n"
                f"  X/OD pattern: {', '.join(var_map['X'] if metric=='VCC' else var_map['OD'])}\n"
                f"  V pattern: {', '.join(var_map['V'])}\n",
                fontsize=11, va='top')
        pdf.savefig(fig); plt.close(fig)

        # ---------- Fed-batch visuals ----------
        if fed_pairs and sV is not None and not sV.empty:
            fed_times = [p[0] for p in fed_pairs] + [fed_pairs[-1][1]]
            fed_min, fed_max = min(fed_times), max(fed_times)
            V_used = compute_v_used(sV, t_switch, v_ss_mL)

            # Point-wise fed (Cp·V and X·V)
            Cp_fed = Cp[Cp["Time [h]"].between(fed_min, fed_max, inclusive="both")]
            Vmap = map_volume_at_or_before(Cp_fed["Time [h]"], V_used, match_tol_h)
            Cp_fed = pd.concat([Cp_fed.reset_index(drop=True), Vmap.reset_index(drop=True)], axis=1)
            Cp_fed["V_L"] = Cp_fed["V_used_mL"] / 1000.0
            Cp_fed["P"]   = Cp_fed["Cp"] * Cp_fed["V_L"]

            t1, t2, C1, C2, X1m, X2m, V1, V2 = fed_pairs[-1]
            P1, P2 = C1 * V1, C2 * V2

            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.27, 8.2), sharex=False)
            ax1.plot(Cp_fed["Time [h]"], Cp_fed["P"], marker='o')
            ax1.plot([t1, t2], [P1, P2], marker='o', linewidth=3)
            ax1.set_title("Fed-batch (Point-wise): numerator uses ΔP over [t₁, t₂]")
            ax1.set_ylabel("Cp·V [mg]"); ax1.grid(True, linestyle=':')

            Xoff = sX_off[["Time [h]", "Value"]].rename(columns={"Value": "X"}).copy()
            Xoff["X_L"] = Xoff["X"] * (1000.0 if metric == "VCC" else 1.0)
            Vmap2 = map_volume_at_or_before(Xoff["Time [h]"], V_used, match_tol_h)
            Xoff = pd.concat([Xoff.reset_index(drop=True), Vmap2.reset_index(drop=True)], axis=1)
            Xoff["V_L"] = Xoff["V_used_mL"] / 1000.0
            Xoff["XV"]  = Xoff["X_L"] * Xoff["V_L"]
            Xfed = Xoff[Xoff["Time [h]"].between(fed_min, fed_max, inclusive="both")].dropna(subset=["XV"])

            ax2.plot(Xfed["Time [h]"], Xfed["XV"], marker='o')
            ax2.fill_between([t1, t2], [X1m, X2m], alpha=0.3)
            ax2.set_title("Fed-batch (Point-wise): denominator is trapezoid of X·V over [t₁, t₂]")
            ax2.set_xlabel("Time [h]"); ax2.set_ylabel("X·V [cells]" if metric=="VCC" else "OD·V [OD·L]"); ax2.grid(True, linestyle=':')
            pdf.savefig(fig); plt.close(fig)

            # IVCC fed (sum of trapezoids & ΔP from phase start)
            fig, (ax3, ax4) = plt.subplots(2, 1, figsize=(8.27, 8.2), sharex=False)
            ax3.plot(Xfed["Time [h]"], Xfed["XV"], marker='o')
            for (a, b, _, _, x1, x2, _, _) in fed_pairs:
                ax3.fill_between([a, b], [x1, x2], alpha=0.25)
            ax3.set_title("Fed-batch (IVCC): denominator is ∑ trapezoids of X·V")
            ax3.set_ylabel("X·V"); ax3.grid(True, linestyle=':')

            a0, ak = fed_pairs[0][0], fed_pairs[-1][1]
            C0, V0 = fed_pairs[0][2], fed_pairs[0][6]
            Ck, Vk = fed_pairs[-1][3], fed_pairs[-1][7]
            ax4.plot(Cp_fed["Time [h]"], Cp_fed["P"], marker='o')
            ax4.plot([a0, ak], [C0*V0, Ck*Vk], marker='o', linewidth=3)
            ax4.set_title("Fed-batch (IVCC): numerator is ΔP from phase start to tₖ")
            ax4.set_ylabel("Cp·V [mg]"); ax4.set_xlabel("Time [h]"); ax4.grid(True, linestyle=':')
            pdf.savefig(fig); plt.close(fig)

            # Weights & point-wise qP (fed)
            fed_stat = interval_stats(fed_pairs, D, metric, "fed")
            if len(fed_stat["w"]) > 0:
                fig, (axW, axQ) = plt.subplots(2, 1, figsize=(8.27, 8.2), sharex=True)
                idx = np.arange(len(fed_stat["w"]))
                axW.bar(idx, fed_stat["w"])
                axW.set_title("Fed-batch — Interval weights $w_i$ (AUC share)")
                axW.set_ylabel("weight"); axW.set_xticks(idx); axW.set_xticklabels([f"i{i+1}" for i in idx])
                axW.grid(True, axis='y', linestyle=':')

                qp_vals = fed_stat["qp"].copy()
                if metric == "VCC":
                    qp_vals = qp_vals * FG_SCALE  # fg/(cell·h) for display
                axQ.plot(idx, qp_vals, marker='o', linestyle='-')
                axQ.axhline(fed_stat["wavg"] * (FG_SCALE if metric == "VCC" else 1.0),
                            color='k', linestyle='--', label="weighted average (IVCC)")
                axQ.set_title("Fed-batch — Point-wise $q_{P,i}$ and weighted average = IVCC")
                axQ.set_xlabel("interval")
                axQ.set_ylabel("qP [fg/(cell·h)]" if metric == "VCC" else "qP [mg/(OD·L·h)]")
                axQ.legend(); axQ.grid(True, linestyle=':')
                pdf.savefig(fig); plt.close(fig)

        # ---------- Chemostat visuals ----------
        if chemo_pairs:
            # Point-wise over first chemo interval
            (t1, t2, C1, C2, X1L, X2L, _, _) = chemo_pairs[0]
            Cp_che = Cp[Cp["Time [h]"].between(t1, t2, inclusive="both")]
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.27, 8.2), sharex=False)
            ax1.plot(Cp["Time [h]"], Cp["Cp"], marker='o')
            ax1.plot(Cp_che["Time [h]"], Cp_che["Cp"], marker='o', linewidth=3)
            if len(Cp_che) >= 2:
                ax1.fill_between(Cp_che["Time [h]"], Cp_che["Cp"], alpha=0.3)
            ax1.set_title("Chemostat (Point-wise): numerator uses ΔC_p/Δt + D·(mean C_p)")
            ax1.set_ylabel("C_p [mg/L]"); ax1.grid(True, linestyle=':')

            Xche = X[X["Time [h]"].between(t1, t2, inclusive="both")]
            ax2.plot(X["Time [h]"], X["X_L"], marker='o')
            ax2.plot(Xche["Time [h]"], Xche["X_L"], marker='o', linewidth=3)
            if len(Xche) >= 2:
                ax2.fill_between(Xche["Time [h]"], Xche["X_L"], alpha=0.25)
            ax2.set_title("Chemostat (Point-wise): denominator is trapezoid of X over [t₁, t₂]")
            ax2.set_xlabel("Time [h]"); ax2.set_ylabel("X [cells/L]" if metric=="VCC" else "OD [-]"); ax2.grid(True, linestyle=':')
            pdf.savefig(fig); plt.close(fig)

            # IVCC chemo (sum of trapezoids)
            t_list = sorted(set([p[0] for p in chemo_pairs] + [chemo_pairs[-1][1]]))
            fig, (ax3, ax4) = plt.subplots(2, 1, figsize=(8.27, 8.2), sharex=False)
            ax3.plot(X["Time [h]"], X["X_L"], marker='o')
            for (a, b, _, _, x1, x2, _, _) in chemo_pairs:
                ax3.fill_between([a, b], [x1, x2], alpha=0.25)
            ax3.set_title("Chemostat (IVCC): denominator is ∑ trapezoids of X")
            ax3.set_ylabel("X [cells/L]" if metric=="VCC" else "OD [-]"); ax3.grid(True, linestyle=':')

            ax4.plot(Cp["Time [h]"], Cp["Cp"], marker='o')
            for (a, b, c1, c2, _, _, _, _) in chemo_pairs:
                ax4.fill_between([a, b], [c1, c2], alpha=0.25)
            ax4.set_title("Chemostat (IVCC): numerator uses ΔC_p + D·∫C_p dt")
            ax4.set_xlabel("Time [h]"); ax4.set_ylabel("C_p [mg/L]"); ax4.grid(True, linestyle=':')
            pdf.savefig(fig); plt.close(fig)

            # Weights & point-wise qP (chemo)
            chem_stat = interval_stats(chemo_pairs, D, metric, "chemo")
            if len(chem_stat["w"]) > 0:
                fig, (axW, axQ) = plt.subplots(2, 1, figsize=(8.27, 8.2), sharex=True)
                idx = np.arange(len(chem_stat["w"]))
                axW.bar(idx, chem_stat["w"])
                axW.set_title("Chemostat — Interval weights $w_i$ (AUC share)")
                axW.set_ylabel("weight"); axW.set_xticks(idx); axW.set_xticklabels([f"i{i+1}" for i in idx])
                axW.grid(True, axis='y', linestyle=':')

                qp_vals = chem_stat["qp"].copy()
                if metric == "VCC":
                    qp_vals = qp_vals * FG_SCALE
                axQ.plot(idx, qp_vals, marker='o', linestyle='-')
                axQ.axhline(chem_stat["wavg"] * (FG_SCALE if metric == "VCC" else 1.0),
                            color='k', linestyle='--', label="weighted average (IVCC)")
                axQ.set_title("Chemostat — Point-wise $q_{P,i}$ and weighted average = IVCC")
                axQ.set_xlabel("interval")
                axQ.set_ylabel("qP [fg/(cell·h)]" if metric == "VCC" else "qP [mg/(OD·h)]")
                axQ.legend(); axQ.grid(True, linestyle=':')
                pdf.savefig(fig); plt.close(fig)

# -------------------- GUI --------------------
class Visualizer(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("qP Visual Explainer — Real Data")
        self.resize(900, 520)

        self.df_all: Optional[pd.DataFrame] = None
        self.processes: List[str] = []

        # Top bar
        self.btn_load = QPushButton("Load merged CSV…")
        self.btn_load.clicked.connect(self.load_csv)
        self.proc_combo = QComboBox()

        # Variable matching
        self.cp_edit = QLineEdit(";".join(DEFAULT_VAR_MAP["Cp"]))
        self.x_edit  = QLineEdit(";".join(DEFAULT_VAR_MAP["X"]))
        self.od_edit = QLineEdit(";".join(DEFAULT_VAR_MAP["OD"]))
        self.v_edit  = QLineEdit(";".join(DEFAULT_VAR_MAP["V"]))
        pat_form = QFormLayout()
        pat_form.addRow("C_p patterns:", self.cp_edit)
        pat_form.addRow("VCC patterns:", self.x_edit)
        pat_form.addRow("OD patterns:", self.od_edit)
        pat_form.addRow("Volume patterns:", self.v_edit)
        pat_group = QGroupBox("Variable matching (case-insensitive; separate multiple with ;)"); pat_group.setLayout(pat_form)

        # Parameters
        self.metric_combo = QComboBox(); self.metric_combo.addItems(["VCC", "OD"])
        self.t_switch = QDoubleSpinBox(); self.t_switch.setRange(0, 1e6); self.t_switch.setDecimals(3); self.t_switch.setSingleStep(0.5)
        self.v_ss     = QDoubleSpinBox(); self.v_ss.setRange(0, 1e9); self.v_ss.setDecimals(1); self.v_ss.setSingleStep(10.0)
        self.D        = QDoubleSpinBox(); self.D.setRange(0, 10.0); self.D.setDecimals(5); self.D.setSingleStep(0.001)
        self.tol      = QDoubleSpinBox(); self.tol.setRange(0, 48.0); self.tol.setDecimals(3); self.tol.setSingleStep(0.1); self.tol.setValue(0.5)
        self.deadband = QDoubleSpinBox(); self.deadband.setRange(0, 24.0); self.deadband.setDecimals(3); self.deadband.setSingleStep(0.5); self.deadband.setValue(2.0)
        parm_form = QFormLayout()
        parm_form.addRow("Metric:", self.metric_combo)
        parm_form.addRow("t_switch [h]:", self.t_switch)
        parm_form.addRow("V_ss [mL]:", self.v_ss)
        parm_form.addRow("D [1/h]:", self.D)
        parm_form.addRow("Volume match tol [h]:", self.tol)
        parm_form.addRow("Switch deadband [h]:", self.deadband)
        parm_group = QGroupBox("Phase parameters"); parm_group.setLayout(parm_form)

        # Export button
        self.btn_export = QPushButton("Export PDF…")
        self.btn_export.clicked.connect(self.export_pdf)

        # Layout
        top = QHBoxLayout()
        top.addWidget(self.btn_load)
        top.addWidget(QLabel("Process:"))
        top.addWidget(self.proc_combo)
        top.addStretch(1)

        main = QVBoxLayout()
        main.addLayout(top)
        main.addWidget(pat_group)
        main.addWidget(parm_group)
        main.addWidget(self.btn_export)

        cw = QWidget(); cw.setLayout(main); self.setCentralWidget(cw)

    def load_csv(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select merged CSV", "", "CSV files (*.csv);;All files (*)")
        if not path:
            return
        try:
            df = read_tidy_csv(Path(path))
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e)); return
        self.df_all = df
        self.processes = list(df["Process"].dropna().astype(str).unique())
        self.proc_combo.clear(); self.proc_combo.addItems(self.processes)

    def parse_patterns(self) -> Dict[str, List[str]]:
        def split(s: str) -> List[str]:
            return [x.strip() for x in s.split(";") if x.strip()]
        return {"Cp": split(self.cp_edit.text()),
                "X":  split(self.x_edit.text()),
                "OD": split(self.od_edit.text()),
                "V":  split(self.v_edit.text())}

    def export_pdf(self):
        if self.df_all is None or not self.processes:
            QMessageBox.warning(self, "Missing data", "Please load a merged CSV first.")
            return
        proc = self.proc_combo.currentText()
        dfp  = self.df_all[self.df_all["Process"] == proc].copy()
        var_map = self.parse_patterns()
        metric  = self.metric_combo.currentText()
        params  = dict(
            process=proc, var_map=var_map, metric=metric,
            t_switch=float(self.t_switch.value()), v_ss_mL=float(self.v_ss.value()),
            D=float(self.D.value()), match_tol_h=float(self.tol.value()),
            deadband_h=float(self.deadband.value()),
        )
        out_dir = QFileDialog.getExistingDirectory(self, "Select output folder")
        if not out_dir:
            return
        out_pdf = Path(out_dir) / f"qP_visual_explainer_{sanitize(proc)}_{metric}.pdf"
        try:
            export_pdf_visuals(dfp=dfp, out_pdf=out_pdf, **params)
            QMessageBox.information(self, "Done", f"Saved: {out_pdf}")
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))

def sanitize(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)

# -------------------- Main --------------------
def main():
    app = QApplication(sys.argv)
    w = Visualizer()
    w.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
