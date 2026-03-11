#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
qP IVCC Tool (PyQt6) — Post-processing script

Purpose
-------
Load the per-process **__merged.csv** files produced by the first tool and compute
**IVCC-based average specific productivity** (cumulative, trapezoidal) for both
VCC and OD metrics, separately in fed-batch and chemostat phases.

Key outputs (written back into new per-process files):
  • "<Process> - qP_IVCC [fg/(cell*h)]"   (Source = offline)
  • "<Process> - qP_IOD [µg/(OD*h)]"      (Source = offline)   # <-- now µg

Nothing is modified in your original files; this script writes
"<process>__merged_ivcc.csv" to the output folder.

What it computes
----------------
Let Cp = product concentration [mg/L], X = biomass (VCC in cells/mL or OD unitless),
V = volume [L], D = dilution rate [1/h], and Δt in hours. Trapezoidal sums use only
valid OFFLINE samples (Cp>0 and X>0) and (for fed-batch) volume mapped from ONLINE
as the latest value at or before each OFFLINE time; pairs that straddle t_switch or
lie within the deadband are skipped.

Fed-batch (t2 < t_switch − deadband):
  ΔP = Cp2·V2 − Cp1·V1
  IVCC_fed += ½[(X1·V1) + (X2·V2)]·Δt
  cumulative average: qP_fed_IVCC = (ΣΔP) / (ΣIVCC_fed)

Chemostat (t2 ≥ t_switch + deadband, Cp,in=0):
  A_X  += ½(X1 + X2)·Δt
  A_Cp += ½(Cp1 + Cp2)·Δt
  ΔCp = Cp2 − Cp0_phase
  cumulative average: qP_chemo_IVCC = (ΔCp + D·A_Cp) / A_X

Scaling & units
---------------
• For VCC: convert X from cells/mL → cells/L (×1000). qP scaled mg→fg (×1e12):
  **fg/(cell*h)**.
• For OD: qP scaled mg→µg (×1000): **µg/(OD*h)**.   # <-- updated
"""
from __future__ import annotations

import sys
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QFileDialog, QMessageBox,
    QVBoxLayout, QHBoxLayout, QPushButton, QListWidget,
    QLabel, QLineEdit, QGroupBox, QFormLayout, QPlainTextEdit,
    QDoubleSpinBox, QGridLayout
)

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

# -------------------------- Settings ---------------------------------------

DEFAULT_VAR_MAP: Dict[str, List[str]] = {
    "Cp":  [" - Fab [mg/L]"],              # product concentration
    "X":   [" - Amphasys [cells/mL]"],     # viable cell concentration (VCC)
    "OD":  [" - OD [-]"],                  # optical density (dimensionless)
    "V":   [" - Volume [mL]"],             # working volume (online)
}

SCALE_MG_TO_FG = 1_000_000_000_000.0  # 1 mg = 1e12 fg
SCALE_MG_TO_UG = 1_000.0              # 1 mg = 1e3 µg

# -------------------------- I/O helpers ------------------------------------

def read_tidy_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=None, engine="python")
    required = {"Time [h]", "Process", "Variable", "Value"}
    if not required.issubset(df.columns):
        raise ValueError(f"{path.name}: missing columns; found {list(df.columns)}")
    df = df.copy()
    df["Time [h]"] = pd.to_numeric(df["Time [h]"], errors="coerce")
    df["Value"]   = pd.to_numeric(df["Value"],   errors="coerce")
    df = df.dropna(subset=["Time [h]"]).sort_values(["Process", "Time [h]"]).reset_index(drop=True)
    if "Source" not in df.columns:
        df["Source"] = "unknown"
    return df

def split_by_process(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    return {p: sub.copy().reset_index(drop=True) for p, sub in df.groupby("Process", sort=False)}

# -------------------------- Variable selection -----------------------------

def _match_first(df_proc: pd.DataFrame, patterns: List[str]) -> Optional[str]:
    if not patterns:
        return None
    uniq = df_proc["Variable"].dropna().astype(str).unique()
    low = [u.lower() for u in uniq]
    for pat in patterns:
        pl = pat.lower().strip()
        if not pl:
            continue
        for i, v in enumerate(low):
            if pl in v:
                return uniq[i]
    return None

def pick_series(dfp: pd.DataFrame, var_map: Dict[str, List[str]], key: str, prefer_source: Optional[str] = None):
    label = _match_first(dfp, var_map.get(key, []))
    if label is None:
        return None, None
    sub = dfp[dfp["Variable"] == label][["Time [h]", "Value", "Source"]].copy()
    if prefer_source in {"online", "offline"} and set(sub["Source"].unique()) == {"online", "offline"}:
        pick = sub[sub["Source"] == prefer_source]
        if not pick.empty:
            sub = pick
    sub = sub.sort_values("Time [h]").drop_duplicates("Time [h]", keep="last")
    return label, sub

# -------------------------- Volume mapping ---------------------------------

def compute_v_used(sV_online: pd.DataFrame, t_switch: float, v_ss_mL: float) -> pd.DataFrame:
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
    V = V_used.sort_values("Time [h]")
    joined = pd.merge_asof(times.to_frame(name="Time [h]"), V, on="Time [h]", direction="backward")
    dt = times - joined["Time [h]"]
    if tol_h and tol_h > 0:
        joined.loc[dt > tol_h, "V_used_mL"] = np.nan
    return joined.rename(columns={"Time [h]": "V_time [h]"})[["V_used_mL", "V_time [h]"]]

# -------------------------- Core IVCC logic --------------------------------

def build_valid_offline_pairs(
    sCp_off: pd.DataFrame,
    sX_off: pd.DataFrame,
    sV_on: Optional[pd.DataFrame],
    t_switch: float,
    match_tol_h: float,
    v_ss_mL: float,
    x_to_per_L: float,
    deadband_h: float,
    phase: str
):
    """Return list of consecutive valid pairs for a given phase.
    Each tuple: (t1, t2, C1, C2, X1_metric, X2_metric, V1_L, V2_L)
      - For fed-batch: X_metric are XV (= X_L * V_L) and V1_L/V2_L are provided.
      - For chemostat: X_metric are X_L, and V1_L/V2_L are None.
    """
    Cp = sCp_off[["Time [h]", "Value"]].rename(columns={"Value": "Cp"}).sort_values("Time [h]")
    X  = sX_off [["Time [h]", "Value"]].rename(columns={"Value": "X"}).sort_values("Time [h]")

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
        off["V_L"] = off["V_used_mL"]/1000.0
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

    pairs = []
    prev = None
    for _, r in off.iterrows():
        t2 = float(r["Time [h]"]); C2 = float(r["Cp"])
        if phase == "fed":
            X2_metric = float(r["XV"]);  V2_L = float(r["V_L"]) if np.isfinite(r.get("V_L", np.nan)) else None
        else:
            X2_metric = float(r["X_L"]); V2_L = None
        if prev is None:
            prev = (t2, C2, X2_metric, V2_L); continue
        t1, C1, X1_metric, V1_L = prev
        if t2 <= t1:
            prev = (t2, C2, X2_metric, V2_L); continue
        pairs.append((t1, t2, C1, C2, X1_metric, X2_metric, V1_L, V2_L))
        prev = (t2, C2, X2_metric, V2_L)
    return pairs

def cumulative_ivcc_fed(pairs, metric: str, scale_mg_to_fg: bool) -> pd.DataFrame:
    if not pairs:
        return pd.DataFrame(columns=["Time [h]", "Value"])
    # VCC -> fg; OD -> µg
    if metric == "VCC":
        scale = SCALE_MG_TO_FG if scale_mg_to_fg else 1.0
    else:  # "OD"
        scale = SCALE_MG_TO_UG
    times, values = [], []
    sum_area_IV = 0.0
    sum_dP = 0.0
    for (t1, t2, C1, C2, X1_metric, X2_metric, V1_L, V2_L) in pairs:
        dt = t2 - t1
        if dt <= 0 or V1_L is None or V2_L is None:
            continue
        sum_area_IV += 0.5 * (X1_metric + X2_metric) * dt
        sum_dP      += (C2 * V2_L) - (C1 * V1_L)
        if sum_area_IV > 0:
            qP = (sum_dP / sum_area_IV) * scale
            times.append(t2); values.append(qP)
    return pd.DataFrame({"Time [h]": times, "Value": values})

def cumulative_ivcc_chemo(pairs, D: float, metric: str, scale_mg_to_fg: bool) -> pd.DataFrame:
    if not pairs:
        return pd.DataFrame(columns=["Time [h]", "Value"])
    # VCC -> fg; OD -> µg
    if metric == "VCC":
        scale = SCALE_MG_TO_FG if scale_mg_to_fg else 1.0
    else:  # "OD"
        scale = SCALE_MG_TO_UG
    times, values = [], []
    Cp0 = pairs[0][2]
    A_X = 0.0; A_Cp = 0.0
    for (t1, t2, C1, C2, X1L, X2L, _V1, _V2) in pairs:
        dt = t2 - t1
        if dt <= 0: continue
        A_X  += 0.5 * (X1L + X2L) * dt
        A_Cp += 0.5 * (C1 + C2) * dt
        qP = ((C2 - Cp0) + D * A_Cp) / A_X
        values.append(qP * scale); times.append(t2)
    return pd.DataFrame({"Time [h]": times, "Value": values})

# -------------------------- Pipeline ---------------------------------------

def run_pipeline(
    merged_paths: List[Path],
    outdir: Path,
    var_map: Dict[str, List[str]],
    proc_params: Optional[Dict[str, Tuple[float, float, float, float, float]]] = None,
):
    outdir.mkdir(parents=True, exist_ok=True)
    all_df = pd.concat([read_tidy_csv(p) for p in merged_paths], ignore_index=True)
    per_proc = split_by_process(all_df)

    reports: List[str] = []
    plot_data: Dict[str, pd.DataFrame] = {}

    for proc, dfp in per_proc.items():
        _, sCp_off = pick_series(dfp, var_map, "Cp", prefer_source="offline")
        _, sV_on   = pick_series(dfp, var_map, "V",  prefer_source="online")
        _, sX_off  = pick_series(dfp, var_map, "X",  prefer_source="offline")
        _, sOD_off = pick_series(dfp, var_map, "OD", prefer_source="offline")

        if sCp_off is None or (sX_off is None and sOD_off is None):
            reports.append(f"[WARN] {proc}: missing Cp or both X series; skipped.")
            continue

        t_switch = 0.0; v_ss = 0.0; D = 0.0; tol = 0.5; deadb = 2.0
        if proc_params and proc in proc_params:
            t_switch, v_ss, D, tol, deadb = proc_params[proc]

        # VCC series
        vcc_fed_pairs = build_valid_offline_pairs(sCp_off, sX_off, sV_on, t_switch, tol, v_ss, 1000.0, deadb, phase="fed")
        vcc_che_pairs = build_valid_offline_pairs(sCp_off, sX_off, sV_on, t_switch, tol, v_ss, 1000.0, deadb, phase="chemo")
        vcc_fed_ivcc  = cumulative_ivcc_fed(vcc_fed_pairs, metric="VCC", scale_mg_to_fg=True)
        vcc_che_ivcc  = cumulative_ivcc_chemo(vcc_che_pairs, D, metric="VCC", scale_mg_to_fg=True)

        # OD series
        od_fed_pairs  = build_valid_offline_pairs(sCp_off, sOD_off, sV_on, t_switch, tol, v_ss, 1.0,    deadb, phase="fed")
        od_che_pairs  = build_valid_offline_pairs(sCp_off, sOD_off, sV_on, t_switch, tol, v_ss, 1.0,    deadb, phase="chemo")
        od_fed_ivcc   = cumulative_ivcc_fed(od_fed_pairs,  metric="OD",  scale_mg_to_fg=False)  # now µg
        od_che_ivcc   = cumulative_ivcc_chemo(od_che_pairs, D, metric="OD", scale_mg_to_fg=False)

        # Append to tidy frame with UPDATED variable names/units
        out_df = dfp.copy()
        if not vcc_fed_ivcc.empty:
            vcc_fed_ivcc = vcc_fed_ivcc.assign(Process=proc,
                                               Variable=f"{proc} - qP_IVCC [fg/(cell*h)]",
                                               Source="offline")
            out_df = pd.concat([out_df, vcc_fed_ivcc[["Time [h]", "Process", "Variable", "Value", "Source"]]], ignore_index=True)
        if not vcc_che_ivcc.empty:
            vcc_che_ivcc = vcc_che_ivcc.assign(Process=proc,
                                               Variable=f"{proc} - qP_IVCC [fg/(cell*h)]",
                                               Source="offline")
            out_df = pd.concat([out_df, vcc_che_ivcc[["Time [h]", "Process", "Variable", "Value", "Source"]]], ignore_index=True)
        if not od_fed_ivcc.empty:
            od_fed_ivcc = od_fed_ivcc.assign(Process=proc,
                                             Variable=f"{proc} - qP_IOD [µg/(OD*h)]",
                                             Source="offline")
            out_df = pd.concat([out_df, od_fed_ivcc[["Time [h]", "Process", "Variable", "Value", "Source"]]], ignore_index=True)
        if not od_che_ivcc.empty:
            od_che_ivcc = od_che_ivcc.assign(Process=proc,
                                             Variable=f"{proc} - qP_IOD [µg/(OD*h)]",
                                             Source="offline")
            out_df = pd.concat([out_df, od_che_ivcc[["Time [h]", "Process", "Variable", "Value", "Source"]]], ignore_index=True)

        # Save per-process file
        out_path = outdir / f"{sanitize(proc)}__merged_ivcc.csv"
        out_df.to_csv(out_path, index=False)
        reports.append(f"[OK] {proc}: wrote {out_path.name}")

        # Preview dataframe (columns qP_IVCC, qP_IOD)
        plot_df = pd.DataFrame()
        if not vcc_fed_ivcc.empty:
            plot_df = vcc_fed_ivcc.rename(columns={"Value": "qP_IVCC"})
        if not vcc_che_ivcc.empty:
            add = vcc_che_ivcc.rename(columns={"Value": "qP_IVCC"})
            plot_df = pd.concat([plot_df, add], ignore_index=True) if not plot_df.empty else add
        if not od_fed_ivcc.empty:
            add = od_fed_ivcc.rename(columns={"Value": "qP_IOD"})
            plot_df = pd.merge(plot_df, add, on="Time [h]", how="outer") if not plot_df.empty else add
        if not od_che_ivcc.empty:
            add = od_che_ivcc.rename(columns={"Value": "qP_IOD"})
            plot_df = pd.merge(plot_df, add, on="Time [h]", how="outer") if not plot_df.empty else add
        if not plot_df.empty:
            plot_data[proc] = plot_df.sort_values("Time [h]")

    return reports, plot_data

def sanitize(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)

# ------------------------------ GUI ----------------------------------------

class IVCCGui(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("qP IVCC Tool – Post-processing")
        self.resize(1200, 860)

        self.merged_list = QListWidget()
        self.log = QPlainTextEdit(); self.log.setReadOnly(True)

        self.out_dir_edit = QLineEdit(); self.out_dir_edit.setPlaceholderText("Choose output folder…")
        out_browse = QPushButton("Browse…"); out_browse.clicked.connect(self.pick_outdir)

        add_merged = QPushButton("Add __merged.csv file(s)…"); add_merged.clicked.connect(self.add_files)
        rem_merged = QPushButton("Remove selected"); rem_merged.clicked.connect(self.remove_selected)

        self.cp_edit = QLineEdit(";".join(DEFAULT_VAR_MAP["Cp"]))
        self.x_edit  = QLineEdit(";".join(DEFAULT_VAR_MAP["X"]))
        self.od_edit = QLineEdit(";".join(DEFAULT_VAR_MAP["OD"]))
        self.v_edit  = QLineEdit(";".join(DEFAULT_VAR_MAP["V"]))

        pat_form = QFormLayout()
        pat_form.addRow("C_p patterns:", self.cp_edit)
        pat_form.addRow("X patterns:",   self.x_edit)
        pat_form.addRow("OD patterns:",  self.od_edit)
        pat_form.addRow("V patterns:",   self.v_edit)
        pat_group = QGroupBox("Variable matching (case-insensitive substrings; use ; to separate)")
        pat_group.setLayout(pat_form)

        self.proc_params_group = QGroupBox("Per-process parameters: t_switch [h], V_ss [mL], D [1/h], match tol [h], switch deadband [h]")
        self.proc_grid = QGridLayout(); self.proc_params_group.setLayout(self.proc_grid)
        self.proc_widgets: Dict[str, Tuple[QDoubleSpinBox, QDoubleSpinBox, QDoubleSpinBox, QDoubleSpinBox, QDoubleSpinBox]] = {}

        scan_btn = QPushButton("Scan processes from selected files"); scan_btn.clicked.connect(self.on_scan)

        run_btn = QPushButton("Run: Compute IVCC qP"); run_btn.clicked.connect(self.on_run)
        self.run_btn = run_btn

        self.fig = Figure(figsize=(8.8, 3.2))
        self.canvas = FigureCanvas(self.fig)

        files_layout = QHBoxLayout()
        list_box = QGroupBox("Merged files (__merged.csv)")
        v = QVBoxLayout(); v.addWidget(self.merged_list)
        h = QHBoxLayout(); h.addWidget(add_merged); h.addWidget(rem_merged)
        v.addLayout(h); list_box.setLayout(v)
        files_layout.addWidget(list_box)

        out_layout = QHBoxLayout(); out_layout.addWidget(QLabel("Output folder:")); out_layout.addWidget(self.out_dir_edit); out_layout.addWidget(out_browse)

        main = QVBoxLayout()
        main.addLayout(files_layout)
        main.addLayout(out_layout)
        main.addWidget(pat_group)
        main.addWidget(scan_btn)
        main.addWidget(self.proc_params_group)
        main.addWidget(run_btn)
        main.addWidget(QLabel("IVCC qP preview:"))
        main.addWidget(self.canvas)
        main.addWidget(QLabel("Log:"))
        main.addWidget(self.log)

        cw = QWidget(); cw.setLayout(main); self.setCentralWidget(cw)

    # -------------- UI helpers --------------
    def add_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Select merged CSV files", "", "CSV files (*.csv);;All files (*)")
        for p in paths:
            if p:
                self.merged_list.addItem(p)

    def remove_selected(self):
        for item in self.merged_list.selectedItems():
            self.merged_list.takeItem(self.merged_list.row(item))

    def pick_outdir(self):
        d = QFileDialog.getExistingDirectory(self, "Select output folder")
        if d:
            self.out_dir_edit.setText(d)

    def parse_patterns(self) -> Dict[str, List[str]]:
        def split(s: str) -> List[str]:
            return [x.strip() for x in s.split(";") if x.strip()]
        return {"Cp": split(self.cp_edit.text()),
                "X":  split(self.x_edit.text()),
                "OD": split(self.od_edit.text()),
                "V":  split(self.v_edit.text())}

    def on_scan(self):
        try:
            merged_paths = [Path(self.merged_list.item(i).text()) for i in range(self.merged_list.count())]
            if not merged_paths:
                raise ValueError("Please add at least one merged CSV file.")
            all_df = pd.concat([read_tidy_csv(p) for p in merged_paths], ignore_index=True)
            procs = list(all_df["Process"].dropna().astype(str).unique())

            for i in reversed(range(self.proc_grid.count())):
                w = self.proc_grid.itemAt(i).widget()
                if w: w.deleteLater()
            self.proc_widgets.clear()

            self.proc_grid.addWidget(QLabel("Process"), 0, 0)
            self.proc_grid.addWidget(QLabel("t_switch [h]"), 0, 1)
            self.proc_grid.addWidget(QLabel("V_ss [mL]"), 0, 2)
            self.proc_grid.addWidget(QLabel("D [1/h]"), 0, 3)
            self.proc_grid.addWidget(QLabel("match tol [h]"), 0, 4)
            self.proc_grid.addWidget(QLabel("switch deadband [h]"), 0, 5)

            for r, proc in enumerate(procs, start=1):
                self.proc_grid.addWidget(QLabel(proc), r, 0)
                tspin = QDoubleSpinBox(); tspin.setRange(0.0, 1e6); tspin.setDecimals(3); tspin.setSingleStep(0.5)
                vspin = QDoubleSpinBox(); vspin.setRange(0.0, 1e9); vspin.setDecimals(1); vspin.setSingleStep(10.0)
                dspin = QDoubleSpinBox(); dspin.setRange(0.0, 10.0); dspin.setDecimals(5); dspin.setSingleStep(0.001)
                tolsp = QDoubleSpinBox(); tolsp.setRange(0.0, 48.0); tolsp.setDecimals(3); tolsp.setSingleStep(0.1); tolsp.setValue(0.5)
                deadb = QDoubleSpinBox(); deadb.setRange(0.0, 24.0); deadb.setDecimals(3); deadb.setSingleStep(0.5); deadb.setValue(2.0)
                self.proc_grid.addWidget(tspin, r, 1)
                self.proc_grid.addWidget(vspin, r, 2)
                self.proc_grid.addWidget(dspin, r, 3)
                self.proc_grid.addWidget(tolsp, r, 4)
                self.proc_grid.addWidget(deadb, r, 5)
                self.proc_widgets[proc] = (tspin, vspin, dspin, tolsp, deadb)

            self.log.appendPlainText(f"Scanned processes: {', '.join(procs)}")
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))

    def read_proc_params(self) -> Dict[str, Tuple[float, float, float, float, float]]:
        params = {}
        for proc, (tspin, vspin, dspin, tolsp, deadb) in self.proc_widgets.items():
            params[proc] = (float(tspin.value()), float(vspin.value()), float(dspin.value()), float(tolsp.value()), float(deadb.value()))
        return params

    def on_run(self):
        try:
            merged_paths = [Path(self.merged_list.item(i).text()) for i in range(self.merged_list.count())]
            outdir = Path(self.out_dir_edit.text()) if self.out_dir_edit.text() else None
            if not merged_paths: raise ValueError("Please add at least one merged CSV file.")
            if not outdir: raise ValueError("Please choose an output folder.")

            var_map = self.parse_patterns()
            proc_params = self.read_proc_params() if self.proc_widgets else None

            self.run_btn.setEnabled(False)
            self.log.clear(); self.log.appendPlainText("Running…\n")

            reports, plot_data = run_pipeline(merged_paths, outdir, var_map, proc_params)
            for line in reports:
                self.log.appendPlainText(line)

            # Update preview plot (dual y)
            self.fig.clear(); ax1 = self.fig.add_subplot(111); ax2 = ax1.twinx()
            handles = []; labels = []
            for proc, df in plot_data.items():
                if 'qP_IVCC' in df.columns:
                    h1, = ax1.plot(df["Time [h]"], df['qP_IVCC'], marker='o', linestyle='-', label=f"{proc} qP_IVCC")
                    handles.append(h1); labels.append(h1.get_label())
                if 'qP_IOD' in df.columns:
                    h2, = ax2.plot(df["Time [h]"], df['qP_IOD'], marker='x', linestyle='--', label=f"{proc} qP_IOD")
                    handles.append(h2); labels.append(h2.get_label())
            ax1.set_xlabel("Time [h]")
            ax1.set_ylabel("qP_IVCC [fg/(cell*h)]")
            ax2.set_ylabel("qP_IOD [µg/(OD*h)]")   # <-- updated
            ax1.grid(True, which='both', linestyle=':')
            if handles:
                ax1.legend(handles, labels, loc='best')
            self.canvas.draw()

            self.log.appendPlainText("\nDone.")
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))
            self.log.appendPlainText(f"ERROR: {e}")
        finally:
            self.run_btn.setEnabled(True)

def main():
    app = QApplication(sys.argv)
    win = IVCCGui()
    win.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
