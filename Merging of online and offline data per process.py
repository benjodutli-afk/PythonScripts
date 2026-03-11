#!/usr/bin/env python3
"""
qP Tool (PyQt6)

• Merges ONLINE/OFFLINE tidy CSVs per Process (adds a Source column)
• Per-process parameters: t_switch (to continuous), V_ss (steady-state volume),
  D (dilution), match tolerance for volume mapping, and a switch deadband.
• Computes qP **only at OFFLINE sample times** using consecutive OFFLINE pairs
  where **both Cp and X exist and are > 0**. Missing values are skipped; the
  next valid sample pairs with the last previous valid one.
• Pairs that straddle the switch (t1 < t_switch ≤ t2) or lie within the
  switch deadband are skipped.

Formulas (C_p,in = 0):
  Fed-batch  (t2 < t_switch):
      qP ≈ [(C2·V2 − C1·V1)/Δt] / [ ½ (x1·V1 + x2·V2) ]
  Chemostat (t2 ≥ t_switch):
      qP ≈ [ (C2 − C1)/Δt + ½·D·(C1 + C2) ] / [ ½ (x1 + x2) ]

• Fed-batch volumes come from the **latest ONLINE volume at or before each
  offline time** (no look-ahead).
• From t_switch onward, volume used in calculations is **forcibly set to V_ss**
  (mL) for all later timestamps (we ignore online volume after the switch).
• NEW: The exported per-process merged CSV also **overwrites** the ONLINE
  volume values at/after t_switch with V_ss so the file matches the math.

• Writes qP back into each per-process merged CSV as new Variables:
    “[Process] - qP_VCC [fg/cell/h]”  (Amphasys as X, scaled by 1e12)
    “[Process] - qP_OD”               (OD as X, mg/(OD·h))
  with `Source="offline"` at the later time t2.

Input (tidy/long):
    Time [h], Process, Variable, Value
"""
from __future__ import annotations

import sys
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QFileDialog, QMessageBox,
    QVBoxLayout, QHBoxLayout, QPushButton, QListWidget,
    QLabel, QLineEdit, QGroupBox, QFormLayout, QPlainTextEdit,
    QDoubleSpinBox, QGridLayout
)
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

# -------------------------- Defaults & helpers ------------------------------

DEFAULT_VAR_MAP: Dict[str, List[str]] = {
    "Cp":  [" - Fab [mg/L]"],
    "X":   [" - Amphasys [cells/mL]"],
    "V":   [" - Volume [mL]"],
    "OD":  [" - OD [-]"],
}

SCALE_TO_FG_PER_CELL_PER_H = 1_000_000_000_000.0  # 1e12

def read_tidy_csv(path: Path, source_label: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep=None, engine="python")
    required = {"Time [h]", "Process", "Variable", "Value"}
    if not required.issubset(df.columns):
        raise ValueError(f"{path.name}: missing columns; found {list(df.columns)}")
    df = df.copy()
    df["Source"]   = source_label
    df["Time [h]"] = pd.to_numeric(df["Time [h]"], errors="coerce")
    df["Value"]    = pd.to_numeric(df["Value"],    errors="coerce")
    df = df.dropna(subset=["Time [h]"])\
           .sort_values(["Process", "Time [h]"])\
           .reset_index(drop=True)
    return df

def merge_online_offline(online_paths: List[Path], offline_paths: List[Path]) -> pd.DataFrame:
    parts = [read_tidy_csv(p, "online") for p in online_paths]
    parts += [read_tidy_csv(p, "offline") for p in offline_paths]
    if not parts:
        raise ValueError("No input files provided.")
    return pd.concat(parts, ignore_index=True)

def split_by_process(merged: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    return {proc: sub.copy().reset_index(drop=True)
            for proc, sub in merged.groupby("Process", sort=False)}

def _match_first(df_proc: pd.DataFrame, patterns: List[str]) -> Optional[str]:
    if not patterns:
        return None
    uniq = df_proc["Variable"].dropna().astype(str).unique()
    low  = [u.lower() for u in uniq]
    for pat in patterns:
        p = pat.lower().strip()
        if not p: continue
        for i, v in enumerate(low):
            if p in v:
                return uniq[i]
    return None

def pick_series(dfp: pd.DataFrame, var_map: Dict[str, List[str]], key: str,
                prefer_source: Optional[str] = None) -> Tuple[Optional[str], Optional[pd.DataFrame]]:
    label = _match_first(dfp, var_map.get(key, []))
    if label is None:
        return None, None
    sub = dfp[dfp["Variable"] == label][["Time [h]", "Value", "Source"]].copy()
    if prefer_source in {"online","offline"} and set(sub["Source"].unique()) == {"online","offline"}:
        choice = sub[sub["Source"] == prefer_source]
        if not choice.empty:
            sub = choice
    sub = sub.sort_values("Time [h]").drop_duplicates("Time [h]", keep="last")
    return label, sub

def sanitize(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)

# ---------------------------- Volume handling -------------------------------

def compute_v_used(sV_online: pd.DataFrame, t_switch: float, v_ss_mL: float) -> pd.DataFrame:
    """
    Build a volume series for calculation:
      • before t_switch: use the online value,
      • at/after t_switch: FORCE volume to V_ss (overwrite).
    """
    V = sV_online[["Time [h]", "Value"]].rename(columns={"Value": "V_mL"}).sort_values("Time [h]")
    if v_ss_mL and v_ss_mL > 0:
        V["V_used_mL"] = np.where(V["Time [h]"] >= t_switch, v_ss_mL, V["V_mL"])
    else:
        V["V_used_mL"] = V["V_mL"]
    return V[["Time [h]", "V_used_mL"]]

def map_volume_at_or_before(times: pd.Series, V_used: pd.DataFrame, tol_h: float) -> pd.DataFrame:
    """Latest known (possibly overwritten) volume at or before each time; NaN if older than tol_h."""
    V = V_used.sort_values("Time [h]").copy()
    joined = pd.merge_asof(times.to_frame(name="Time [h]"), V, on="Time [h]", direction="backward")
    age = times - joined["Time [h]"]
    if tol_h and tol_h > 0:
        joined.loc[age > tol_h, "V_used_mL"] = np.nan
    joined = joined.rename(columns={"Time [h]": "V_time [h]"})
    return joined[["V_used_mL", "V_time [h]"]]

# ------------------------------ qP calculator --------------------------------

def compute_qp_from_offline(
    sCp_off: pd.DataFrame,
    sX_off: pd.DataFrame,
    sV_online: Optional[pd.DataFrame],
    t_switch: float,
    v_ss_mL: float,
    D_const: float,
    match_tol_h: float,
    x_to_per_L_factor: float,
    scale_factor: float,
    switch_deadband_h: float = 0.0,
) -> pd.DataFrame:
    """Return rows for qP at the *later* time t2: columns Time [h], Value, Source='offline'."""
    Cp = sCp_off[["Time [h]","Value"]].rename(columns={"Value":"Cp"}).sort_values("Time [h]")
    X  = sX_off [[ "Time [h]","Value"]].rename(columns={"Value":"X"}).sort_values("Time [h]")

    # only times where Cp>0 and X>0 (zeros treated as missing)
    off = pd.merge(Cp, X, on="Time [h]", how="inner")
    off = off[(off["Cp"] > 0) & (off["X"] > 0)].sort_values("Time [h]").reset_index(drop=True)
    if off.empty:
        return pd.DataFrame(columns=["Time [h]","Value","Source"])

    # volumes for fed-batch (built with hard pin to V_ss from t_switch)
    if sV_online is not None:
        V_used = compute_v_used(sV_online, t_switch, v_ss_mL)
        V_map  = map_volume_at_or_before(off["Time [h]"], V_used, match_tol_h)
        off = pd.concat([off, V_map], axis=1)

    out = []
    prev = None  # (t1, C1, X1, V1mL)

    for _, r in off.iterrows():
        t2 = float(r["Time [h]"]); C2 = float(r["Cp"]); X2 = float(r["X"]); V2mL = float(r.get("V_used_mL", np.nan))
        if prev is None:
            prev = (t2, C2, X2, V2mL);  continue

        t1, C1, X1, V1mL = prev
        dt = t2 - t1
        if not (dt > 0):
            prev = (t2, C2, X2, V2mL);  continue

        # skip straddling or near the switch
        if (t1 < t_switch) and (t2 >= t_switch):
            prev = None;  continue
        if switch_deadband_h and (abs(t1 - t_switch) <= switch_deadband_h or abs(t2 - t_switch) <= switch_deadband_h):
            prev = None;  continue

        phase_chemostat = (t2 >= t_switch)
        X1_L = X1 * x_to_per_L_factor
        X2_L = X2 * x_to_per_L_factor

        if not phase_chemostat:
            # fed-batch requires volumes
            if np.isnan(V1mL) or np.isnan(V2mL):
                prev = (t2, C2, X2, V2mL);  continue
            V1_L = V1mL / 1000.0
            V2_L = V2mL / 1000.0
            den = 0.5 * (X1_L*V1_L + X2_L*V2_L)
            if not (den > 0):
                prev = (t2, C2, X2, V2mL);  continue
            num = (C2*V2_L - C1*V1_L) / dt
            qp_mg_per_cell_h = num / den
        else:
            if not (D_const and D_const > 0):
                prev = (t2, C2, X2, V2mL);  continue
            Xavg = 0.5*(X1_L + X2_L)
            if not (Xavg > 0):
                prev = (t2, C2, X2, V2mL);  continue
            dCp_dt  = (C2 - C1) / dt
            dilution= 0.5 * D_const * (C1 + C2)
            qp_mg_per_cell_h = (dCp_dt + dilution) / Xavg

        qp_val = qp_mg_per_cell_h * scale_factor
        if np.isfinite(qp_val):
            out.append({"Time [h]": t2, "Value": qp_val, "Source": "offline"})
        prev = (t2, C2, X2, V2mL)

    return pd.DataFrame(out)

# ------------------------------ Pipeline & GUI ------------------------------

def run_pipeline(
    online_paths: List[Path],
    offline_paths: List[Path],
    outdir: Path,
    var_map: Dict[str, List[str]],
    proc_params: Optional[Dict[str, Tuple[float, float, float, float, float]]] = None,
) -> Tuple[List[str], Dict[str, pd.DataFrame]]:
    outdir.mkdir(parents=True, exist_ok=True)
    merged_all = merge_online_offline(online_paths, offline_paths)
    per_proc   = split_by_process(merged_all)

    reports: List[str] = []
    qp_for_plot: Dict[str, pd.DataFrame] = {}

    for proc, dfp in per_proc.items():
        # pick series (need the volume LABEL for overwrite)
        _, sCp_off = pick_series(dfp, var_map, "Cp", prefer_source="offline")
        vol_label, sV_on = pick_series(dfp, var_map, "V",  prefer_source="online")

        # VCC (Amphasys)
        _, sX_off_vcc = pick_series(dfp, var_map, "X",  prefer_source="offline")
        # OD (explicit pattern, offline)
        _, sOD_off    = pick_series(dfp, var_map, "OD", prefer_source="offline")

        if sCp_off is None or (sX_off_vcc is None and sOD_off is None):
            merged_path = outdir / f"{sanitize(proc)}__merged.csv"
            dfp.to_csv(merged_path, index=False)
            reports.append(f"[WARN] {proc}: missing Cp or both X-series; wrote merged only.")
            continue

        t_switch = 0.0; v_ss = 0.0; D = 0.0; tol = 0.5; deadb = 2.0
        if proc_params and proc in proc_params:
            t_switch, v_ss, D, tol, deadb = proc_params[proc]

        dfp_out = dfp.copy()
        plot_parts = []

        # qP_VCC
        if sX_off_vcc is not None:
            qp_vcc = compute_qp_from_offline(
                sCp_off, sX_off_vcc, sV_on, t_switch, v_ss, D, tol,
                x_to_per_L_factor=1000.0,  # cells/mL → cells/L
                scale_factor=SCALE_TO_FG_PER_CELL_PER_H,  # → fg/cell/h
                switch_deadband_h=deadb,
            )
            if not qp_vcc.empty:
                qp_vcc = qp_vcc.assign(Process=proc, Variable=f"{proc} - qP_VCC [fg/cell/h]")
                dfp_out = pd.concat([dfp_out, qp_vcc[["Time [h]","Process","Variable","Value","Source"]]], ignore_index=True)
                plot_parts.append(qp_vcc[["Time [h]","Value"]].rename(columns={"Value":"qP_VCC"}))

        # qP_OD
        if sOD_off is not None:
            qp_od = compute_qp_from_offline(
                sCp_off, sOD_off, sV_on, t_switch, v_ss, D, tol,
                x_to_per_L_factor=1.0,    # OD is dimensionless
                scale_factor=1.0,         # keep mg/(OD·h)
                switch_deadband_h=deadb,
            )
            if not qp_od.empty:
                qp_od = qp_od.assign(Process=proc, Variable=f"{proc} - qP_OD")
                dfp_out = pd.concat([dfp_out, qp_od[["Time [h]","Process","Variable","Value","Source"]]], ignore_index=True)
                df_plot = qp_od[["Time [h]","Value"]].rename(columns={"Value":"qP_OD"})
                if plot_parts:
                    plot_parts[0] = pd.merge(plot_parts[0], df_plot, on="Time [h]", how="outer")
                else:
                    plot_parts.append(df_plot)

        # ---- NEW: overwrite volume values in the export from t_switch onward ----
        if vol_label and (v_ss is not None) and (v_ss > 0):
            mask = (dfp_out["Variable"] == vol_label) & (dfp_out["Source"] == "online") & (dfp_out["Time [h]"] >= t_switch)
            dfp_out.loc[mask, "Value"] = float(v_ss)

        # Save
        merged_path = outdir / f"{sanitize(proc)}__merged.csv"
        dfp_out.to_csv(merged_path, index=False)

        # Plot data
        if plot_parts:
            qp_for_plot[proc] = plot_parts[0].sort_values("Time [h]")

        n_vcc = 0 if (sX_off_vcc is None) else len(qp_vcc) if 'qp_vcc' in locals() else 0
        n_od  = 0 if (sOD_off    is None) else len(qp_od)  if 'qp_od'  in locals() else 0
        reports.append(f"[OK] {proc}: wrote {merged_path.name} (qP_VCC rows: {n_vcc}, qP_OD rows: {n_od}).")

    return reports, qp_for_plot

# ----------------------------------- GUI ------------------------------------

class QPGui(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("qP Tool – Merge & Compute (Fed-batch + Chemostat)")
        self.resize(1250, 880)

        self.online_list = QListWidget()
        self.offline_list = QListWidget()
        self.log = QPlainTextEdit(); self.log.setReadOnly(True)

        # Output dir
        self.out_dir_edit = QLineEdit(); self.out_dir_edit.setPlaceholderText("Choose output folder…")
        out_browse = QPushButton("Browse…"); out_browse.clicked.connect(self.pick_outdir)

        # File pickers
        add_online = QPushButton("Add ONLINE file(s)…"); add_online.clicked.connect(lambda: self.add_files(self.online_list))
        rem_online = QPushButton("Remove selected");     rem_online.clicked.connect(lambda: self.remove_selected(self.online_list))
        add_offline= QPushButton("Add OFFLINE file(s)…");add_offline.clicked.connect(lambda: self.add_files(self.offline_list))
        rem_offline= QPushButton("Remove selected");     rem_offline.clicked.connect(lambda: self.remove_selected(self.offline_list))

        # Pattern editors
        self.cp_edit = QLineEdit(";".join(DEFAULT_VAR_MAP["Cp"]))
        self.x_edit  = QLineEdit(";".join(DEFAULT_VAR_MAP["X"]))
        self.v_edit  = QLineEdit(";".join(DEFAULT_VAR_MAP["V"]))
        self.od_edit = QLineEdit(";".join(DEFAULT_VAR_MAP["OD"]))

        pat_form = QFormLayout()
        pat_form.addRow("C_p patterns:", self.cp_edit)
        pat_form.addRow("X patterns:",   self.x_edit)
        pat_form.addRow("V patterns:",   self.v_edit)
        pat_form.addRow("OD patterns:",  self.od_edit)
        pat_group = QGroupBox("Variable matching (case-insensitive substrings; use ; to separate)")
        pat_group.setLayout(pat_form)

        # Per-process parameters panel
        self.proc_params_group = QGroupBox("Per-process parameters: t_switch [h], V_ss [mL], D [1/h], match tol [h], switch deadband [h]")
        self.proc_grid = QGridLayout(); self.proc_params_group.setLayout(self.proc_grid)
        self.proc_widgets: Dict[str, Tuple[QDoubleSpinBox, QDoubleSpinBox, QDoubleSpinBox, QDoubleSpinBox, QDoubleSpinBox]] = {}

        scan_btn = QPushButton("Scan processes from selected files"); scan_btn.clicked.connect(self.on_scan)

        # Run
        run_btn = QPushButton("Run: Merge & Compute qP"); run_btn.clicked.connect(self.on_run)
        self.run_btn = run_btn

        # Plot
        self.fig = Figure(figsize=(9, 3.2))
        self.canvas = FigureCanvas(self.fig)

        # Layouts
        files_layout = QHBoxLayout()
        files_layout.addWidget(self.make_list_group("ONLINE files", self.online_list, add_online, rem_online))
        files_layout.addWidget(self.make_list_group("OFFLINE files", self.offline_list, add_offline, rem_offline))

        out_layout = QHBoxLayout(); out_layout.addWidget(QLabel("Output folder:")); out_layout.addWidget(self.out_dir_edit); out_layout.addWidget(out_browse)

        main = QVBoxLayout()
        main.addLayout(files_layout)
        main.addLayout(out_layout)
        main.addWidget(pat_group)
        main.addWidget(scan_btn)
        main.addWidget(self.proc_params_group)
        main.addWidget(run_btn)
        main.addWidget(QLabel("qP over time (VCC left axis, OD right axis):"))
        main.addWidget(self.canvas)
        main.addWidget(QLabel("Log:"))
        main.addWidget(self.log)

        cw = QWidget(); cw.setLayout(main); self.setCentralWidget(cw)

    def make_list_group(self, title: str, lw: QListWidget, add_btn: QPushButton, rem_btn: QPushButton) -> QGroupBox:
        box = QGroupBox(title)
        v = QVBoxLayout(); v.addWidget(lw)
        h = QHBoxLayout(); h.addWidget(add_btn); h.addWidget(rem_btn)
        v.addLayout(h); box.setLayout(v)
        return box

    def add_files(self, target_list: QListWidget):
        paths, _ = QFileDialog.getOpenFileNames(self, "Select CSV files", "", "CSV files (*.csv);;All files (*)")
        for p in paths:
            if p: target_list.addItem(p)

    def remove_selected(self, lw: QListWidget):
        for item in lw.selectedItems():
            lw.takeItem(lw.row(item))

    def pick_outdir(self):
        d = QFileDialog.getExistingDirectory(self, "Select output folder")
        if d: self.out_dir_edit.setText(d)

    def parse_patterns(self) -> Dict[str, List[str]]:
        def split(s: str) -> List[str]:
            return [x.strip() for x in s.split(";") if x.strip()]
        return {
            "Cp": split(self.cp_edit.text()),
            "X":  split(self.x_edit.text()),
            "V":  split(self.v_edit.text()),
            "OD": split(self.od_edit.text()),
        }

    def on_scan(self):
        try:
            online = [Path(self.online_list.item(i).text()) for i in range(self.online_list.count())]
            offline= [Path(self.offline_list.item(i).text()) for i in range(self.offline_list.count())]
            if not online or not offline:
                raise ValueError("Please add at least one ONLINE and one OFFLINE file before scanning.")
            merged = merge_online_offline(online, offline)
            procs = list(merged["Process"].dropna().astype(str).unique())

            # clear grid
            for i in reversed(range(self.proc_grid.count())):
                w = self.proc_grid.itemAt(i).widget()
                if w: w.deleteLater()
            self.proc_widgets.clear()

            # header
            self.proc_grid.addWidget(QLabel("Process"), 0, 0)
            self.proc_grid.addWidget(QLabel("t_switch [h]"), 0, 1)
            self.proc_grid.addWidget(QLabel("V_ss [mL]"),    0, 2)
            self.proc_grid.addWidget(QLabel("D [1/h]"),      0, 3)
            self.proc_grid.addWidget(QLabel("match tol [h]"),0, 4)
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
            params[proc] = (float(tspin.value()), float(vspin.value()),
                            float(dspin.value()), float(tolsp.value()),
                            float(deadb.value()))
        return params

    def on_run(self):
        try:
            online = [Path(self.online_list.item(i).text())  for i in range(self.online_list.count())]
            offline= [Path(self.offline_list.item(i).text()) for i in range(self.offline_list.count())]
            outdir  = Path(self.out_dir_edit.text()) if self.out_dir_edit.text() else None
            if not online:  raise ValueError("Please add at least one ONLINE file.")
            if not offline: raise ValueError("Please add at least one OFFLINE file.")
            if not outdir:  raise ValueError("Please choose an output folder.")

            var_map = self.parse_patterns()
            proc_params = self.read_proc_params() if self.proc_widgets else None

            self.run_btn.setEnabled(False)
            self.log.clear(); self.log.appendPlainText("Running...\n")

            reports, qp_plot = run_pipeline(online, offline, outdir, var_map, proc_params)
            for line in reports: self.log.appendPlainText(line)

            # update plot (dual y-axes)
            self.fig.clear(); ax1 = self.fig.add_subplot(111); ax2 = ax1.twinx()
            handles=[]; labels=[]
            for proc, df in qp_plot.items():
                if "qP_VCC" in df.columns:
                    h1, = ax1.plot(df["Time [h]"], df["qP_VCC"], marker="o", linestyle="-", label=f"{proc} qP_VCC")
                    handles.append(h1); labels.append(h1.get_label())
                if "qP_OD" in df.columns:
                    h2, = ax2.plot(df["Time [h]"], df["qP_OD"],  marker="x", linestyle="--", label=f"{proc} qP_OD")
                    handles.append(h2); labels.append(h2.get_label())
            ax1.set_xlabel("Time [h]"); ax1.set_ylabel("qP_VCC [fg/cell/h]"); ax2.set_ylabel("qP_OD [mg/(OD·h)]")
            ax1.grid(True, which="both", linestyle=":")
            if handles: ax1.legend(handles, labels, loc="best")
            self.canvas.draw()

            self.log.appendPlainText("\nDone.")
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))
            self.log.appendPlainText(f"ERROR: {e}")
        finally:
            self.run_btn.setEnabled(True)

# ---------------------------------- main ------------------------------------

def main():
    app = QApplication(sys.argv)
    win = QPGui()
    win.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
