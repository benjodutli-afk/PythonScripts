#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Product mass (mg & g) from merged CSV — GUI

What it does
------------
For each selected merged CSV (may contain multiple processes):
  • finds the offline product titer series (default pattern: " - Fab [mg/L]"),
  • finds the volume series (prefers 'online' if available; default pattern: " - Volume [mL]"),
  • maps the latest volume at-or-before each titer time (merge_asof, backward),
  • computes: Product [mg] = titer [mg/L] * volume [L];  Product [g] = mg / 1000,
  • appends both tidy series to the data and writes "<process>__merged_product.csv".

Notes
-----
• Points are skipped if the matched volume is older than the tolerance window.
• Output rows use Source = "offline" (aligned to offline titer timestamps).
"""

from __future__ import annotations
import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QFileDialog, QMessageBox,
    QVBoxLayout, QHBoxLayout, QPushButton, QListWidget, QLabel, QLineEdit,
    QGroupBox, QFormLayout, QPlainTextEdit, QComboBox, QDoubleSpinBox
)

# ---------------- defaults ----------------
DEFAULT_CP_PATTERN  = " - Fab [mg/L]"
DEFAULT_VOL_PATTERN = " - Volume [mL]"

# ---------------- helpers -----------------
def read_tidy_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=None, engine="python")
    need = {"Time [h]", "Process", "Variable", "Value"}
    if not need.issubset(df.columns):
        raise ValueError(f"{path.name}: missing columns; found {list(df.columns)}")
    df = df.copy()
    df["Time [h]"] = pd.to_numeric(df["Time [h]"], errors="coerce")
    df["Value"]    = pd.to_numeric(df["Value"],    errors="coerce")
    df = df.dropna(subset=["Time [h]"]).sort_values(["Process", "Time [h]"]).reset_index(drop=True)
    if "Source" not in df.columns:
        df["Source"] = "unknown"
    return df

def sanitize(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(s))

def split_by_process(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    return {p: sub.copy().reset_index(drop=True) for p, sub in df.groupby("Process", sort=False)}

def pick_series(dfp: pd.DataFrame, pattern: str, prefer_source: Optional[str] = None) -> Optional[pd.DataFrame]:
    """Pick first Variable containing 'pattern' (case-insensitive). Returns tidy [Time, Value, Source]."""
    pat = pattern.lower().strip()
    if not pat:
        return None
    uniq = dfp["Variable"].dropna().astype(str).unique()
    match = None
    for u in uniq:
        if pat in u.lower():
            match = u
            break
    if match is None:
        return None
    sub = dfp[dfp["Variable"] == match][["Time [h]", "Value", "Source"]].copy()
    # prefer requested source if both exist
    if prefer_source in {"online", "offline"} and set(sub["Source"].unique()) == {"online", "offline"}:
        pref = sub[sub["Source"] == prefer_source]
        if not pref.empty:
            sub = pref
    sub = sub.sort_values("Time [h]").drop_duplicates("Time [h]", keep="last")
    return sub

def map_volume_to_titer_times(sCp: pd.DataFrame, sV: pd.DataFrame, tol_h: float) -> pd.DataFrame:
    """Map latest volume at-or-before each Cp time; drop if older than tol_h."""
    V  = sV.rename(columns={"Value": "V_mL"}).sort_values("Time [h]")
    Cp = sCp.rename(columns={"Value": "Cp_mg_per_L"}).sort_values("Time [h]")
    joined = pd.merge_asof(Cp, V[["Time [h]", "V_mL", "Source"]].rename(columns={"Source": "V_Source"}),
                           on="Time [h]", direction="backward")
    # Age check (how far behind the volume timestamp is)
    age = Cp["Time [h]"] - joined["Time [h]"]
    if tol_h and tol_h > 0:
        joined.loc[age > tol_h, ["V_mL", "V_Source"]] = np.nan
    # Compute
    joined["V_L"] = joined["V_mL"] / 1000.0
    joined["Product_mg"] = joined["Cp_mg_per_L"] * joined["V_L"]
    joined["Product_g"]  = joined["Product_mg"] / 1000.0
    joined = joined.dropna(subset=["V_L"])
    return joined[["Time [h]", "Cp_mg_per_L", "V_L", "Product_mg", "Product_g", "V_Source"]]

def append_product_rows(dfp: pd.DataFrame, proc: str, mapped: pd.DataFrame) -> pd.DataFrame:
    mg = mapped[["Time [h]", "Product_mg"]].rename(columns={"Product_mg": "Value"})
    g  = mapped[["Time [h]", "Product_g"]].rename(columns={"Product_g": "Value"})
    mg["Process"]  = proc; mg["Variable"] = f"{proc} - Product [mg]"; mg["Source"] = "offline"
    g["Process"]   = proc; g["Variable"]  = f"{proc} - Product [g]" ; g["Source"]  = "offline"
    add_rows = pd.concat([mg, g], ignore_index=True)[["Time [h]", "Process", "Variable", "Value", "Source"]]
    return pd.concat([dfp, add_rows], ignore_index=True).sort_values(["Time [h]", "Process"]).reset_index(drop=True)

# ---------------- GUI ---------------------
class ProductGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Product mass from merged CSV")
        self.resize(900, 600)

        # File list
        self.lst = QListWidget()
        btn_add = QPushButton("Add merged CSV…"); btn_add.clicked.connect(self.add_files)
        btn_del = QPushButton("Remove selected"); btn_del.clicked.connect(self.remove_selected)

        # Output folder
        self.out_edit = QLineEdit(); self.out_edit.setPlaceholderText("Choose output folder…")
        btn_out = QPushButton("Browse…"); btn_out.clicked.connect(self.pick_outdir)

        # Patterns & options
        self.cp_edit  = QLineEdit(DEFAULT_CP_PATTERN)
        self.vol_edit = QLineEdit(DEFAULT_VOL_PATTERN)

        self.prefer_combo = QComboBox(); self.prefer_combo.addItems(["online", "offline"])
        self.tol_spin = QDoubleSpinBox(); self.tol_spin.setRange(0.0, 72.0); self.tol_spin.setDecimals(3); self.tol_spin.setSingleStep(0.1); self.tol_spin.setValue(0.5)

        form = QFormLayout()
        form.addRow("C_p (titer) pattern:", self.cp_edit)
        form.addRow("Volume pattern:", self.vol_edit)
        form.addRow("Prefer volume source:", self.prefer_combo)
        form.addRow("Match tolerance [h]:", self.tol_spin)
        grp = QGroupBox("Matching options"); grp.setLayout(form)

        # Run
        btn_run = QPushButton("Run"); btn_run.clicked.connect(self.on_run)
        self.btn_run = btn_run

        # Log
        self.log = QPlainTextEdit(); self.log.setReadOnly(True)

        # Layouts
        files_box = QGroupBox("Merged files")
        files_v = QVBoxLayout()
        files_v.addWidget(self.lst)
        btns_h = QHBoxLayout(); btns_h.addWidget(btn_add); btns_h.addWidget(btn_del)
        files_v.addLayout(btns_h)
        files_box.setLayout(files_v)

        out_h = QHBoxLayout(); out_h.addWidget(QLabel("Output folder:")); out_h.addWidget(self.out_edit); out_h.addWidget(btn_out)

        main = QVBoxLayout()
        main.addWidget(files_box)
        main.addLayout(out_h)
        main.addWidget(grp)
        main.addWidget(btn_run)
        main.addWidget(QLabel("Log:"))
        main.addWidget(self.log)

        cw = QWidget(); cw.setLayout(main); self.setCentralWidget(cw)

    # --- UI handlers ---
    def add_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Select merged CSV file(s)", "", "CSV files (*.csv);;All files (*)")
        for p in paths:
            if p:
                self.lst.addItem(p)

    def remove_selected(self):
        for item in self.lst.selectedItems():
            self.lst.takeItem(self.lst.row(item))

    def pick_outdir(self):
        d = QFileDialog.getExistingDirectory(self, "Select output folder")
        if d:
            self.out_edit.setText(d)

    def on_run(self):
        try:
            if self.lst.count() == 0:
                raise ValueError("Please add at least one merged CSV.")
            if not self.out_edit.text():
                raise ValueError("Please choose an output folder.")

            outdir = Path(self.out_edit.text()); outdir.mkdir(parents=True, exist_ok=True)
            cp_pat  = self.cp_edit.text().strip()
            vol_pat = self.vol_edit.text().strip()
            prefer  = self.prefer_combo.currentText()
            tol     = float(self.tol_spin.value())

            self.btn_run.setEnabled(False)
            self.log.clear(); self.log.appendPlainText("Running…\n")

            # Read and combine selected files
            frames = [read_tidy_csv(Path(self.lst.item(i).text())) for i in range(self.lst.count())]
            all_df = pd.concat(frames, ignore_index=True)
            per_proc = split_by_process(all_df)

            for proc, dfp in per_proc.items():
                sCp = pick_series(dfp, cp_pat,  prefer_source="offline")
                sV  = pick_series(dfp, vol_pat, prefer_source=prefer)
                if sCp is None or sCp.empty:
                    self.log.appendPlainText(f"[WARN] {proc}: titer series not found — skipped.")
                    continue
                if sV is None or sV.empty:
                    self.log.appendPlainText(f"[WARN] {proc}: volume series not found — skipped.")
                    continue

                mapped = map_volume_to_titer_times(sCp, sV, tol_h=tol)
                if mapped.empty:
                    self.log.appendPlainText(f"[WARN] {proc}: no valid Cp–V matches within tolerance — skipped.")
                    continue

                out_df = append_product_rows(dfp, proc, mapped)
                out_path = outdir / f"{sanitize(proc)}__merged_product.csv"
                out_df.to_csv(out_path, index=False)
                n_pts = mapped.shape[0]
                self.log.appendPlainText(f"[OK] {proc}: wrote {out_path.name}  (points: {n_pts})")

            self.log.appendPlainText("\nDone.")
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))
            self.log.appendPlainText(f"ERROR: {e}")
        finally:
            self.btn_run.setEnabled(True)

# -------- main --------
def main():
    app = QApplication([])
    w = ProductGUI()
    w.show()
    app.exec()

if __name__ == "__main__":
    main()
