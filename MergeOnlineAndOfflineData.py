#!/usr/bin/env python3
"""
Merge Tool (PyQt6)

Purpose:
  • Quickly merge multiple ONLINE and OFFLINE tidy CSVs into per‑process files —
    **no calculations** (no qP, no volume overwrites).
  • Adds a `Source` column ("online"/"offline"), keeps rows as‑is, and sorts by
    Process and Time [h].
  • Writes one file per Process (`<Process>__merged.csv`) — no combined file.

Input format (tidy/long; auto‑detects delimiter, works with semicolons):
    Time [h], Process, Variable, Value

Output:
  • CSVs are written with **semicolon (;)** as delimiter for consistency with
    your datasets.

"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QFileDialog, QMessageBox,
    QVBoxLayout, QHBoxLayout, QPushButton, QListWidget,
    QLabel, QLineEdit, QGroupBox, QPlainTextEdit
)

# -------------------------- Helpers ------------------------------

REQUIRED_COLS = {"Time [h]", "Process", "Variable", "Value"}


def sanitize(name: str) -> str:
    """Make a string filesystem‑friendly."""
    import re
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def read_tidy_csv(path: Path, source_label: str) -> pd.DataFrame:
    """Read a tidy CSV, add Source, coerce numeric types, and sort."""
    # Try auto‑sniff first; fall back to semicolon which your files commonly use.
    try:
        df = pd.read_csv(path, sep=None, engine="python")
    except Exception:
        df = pd.read_csv(path, sep=";", engine="python")

    if not REQUIRED_COLS.issubset(df.columns):
        # One more attempt with semicolon if sniffing produced a single wide column.
        if ";" not in getattr(df, "_source", ""):
            try:
                df = pd.read_csv(path, sep=";", engine="python")
            except Exception:
                pass

    if not REQUIRED_COLS.issubset(df.columns):
        raise ValueError(f"{path.name}: missing required columns; found {list(df.columns)}")

    df = df.copy()
    df["Source"] = source_label
    # Ensure numeric types where expected (non‑numeric coerced to NaN, then dropped for Time)
    df["Time [h]"] = pd.to_numeric(df["Time [h]"], errors="coerce")
    df["Value"] = pd.to_numeric(df["Value"], errors="coerce")

    df = (
        df.dropna(subset=["Time [h]"])
          .sort_values(["Process", "Time [h]"])
          .reset_index(drop=True)
    )
    return df


def merge_online_offline(online_paths: List[Path], offline_paths: List[Path]) -> pd.DataFrame:
    parts: List[pd.DataFrame] = []
    if online_paths:
        parts.extend(read_tidy_csv(p, "online") for p in online_paths)
    if offline_paths:
        parts.extend(read_tidy_csv(p, "offline") for p in offline_paths)
    if not parts:
        raise ValueError("No input files provided.")
    merged = pd.concat(parts, ignore_index=True)
    return merged


def split_by_process(merged: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    return {proc: sub.copy().reset_index(drop=True)
            for proc, sub in merged.groupby("Process", sort=False)}


# ------------------------------ Pipeline ------------------------------

def run_pipeline(online_paths: List[Path], offline_paths: List[Path], outdir: Path) -> List[str]:
    outdir.mkdir(parents=True, exist_ok=True)
    merged_all = merge_online_offline(online_paths, offline_paths)

    # Write per‑process files only (no combined ALL__merged.csv)
    per_proc = split_by_process(merged_all)

    reports: List[str] = []
    for proc, dfp in per_proc.items():
        fname = f"{sanitize(str(proc))}__merged.csv"
        ppath = outdir / fname
        dfp.to_csv(ppath, index=False, sep=";")
        n_online = (dfp["Source"] == "online").sum()
        n_offline = (dfp["Source"] == "offline").sum()
        reports.append(
            f"[OK] {proc}: wrote {fname}  (rows: {len(dfp)}, online: {n_online}, offline: {n_offline})"
        )

    return reports


# ------------------------------ GUI ------------------------------

class MergeGui(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Merge Tool – ONLINE + OFFLINE (no calculations)")
        self.resize(1000, 640)

        # Widgets
        self.online_list = QListWidget()
        self.offline_list = QListWidget()
        self.log = QPlainTextEdit(); self.log.setReadOnly(True)

        self.out_dir_edit = QLineEdit(); self.out_dir_edit.setPlaceholderText("Choose output folder…")
        out_browse = QPushButton("Browse…"); out_browse.clicked.connect(self.pick_outdir)

        add_online = QPushButton("Add ONLINE file(s)…"); add_online.clicked.connect(lambda: self.add_files(self.online_list))
        rem_online = QPushButton("Remove selected");     rem_online.clicked.connect(lambda: self.remove_selected(self.online_list))
        add_offline= QPushButton("Add OFFLINE file(s)…");add_offline.clicked.connect(lambda: self.add_files(self.offline_list))
        rem_offline= QPushButton("Remove selected");     rem_offline.clicked.connect(lambda: self.remove_selected(self.offline_list))

        run_btn = QPushButton("Run: Merge only"); run_btn.clicked.connect(self.on_run)
        self.run_btn = run_btn

        # Layouts
        files_layout = QHBoxLayout()
        files_layout.addWidget(self.make_list_group("ONLINE files", self.online_list, add_online, rem_online))
        files_layout.addWidget(self.make_list_group("OFFLINE files", self.offline_list, add_offline, rem_offline))

        out_layout = QHBoxLayout(); out_layout.addWidget(QLabel("Output folder:")); out_layout.addWidget(self.out_dir_edit); out_layout.addWidget(out_browse)

        main = QVBoxLayout()
        main.addLayout(files_layout)
        main.addLayout(out_layout)
        main.addWidget(run_btn)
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
            if p:
                target_list.addItem(p)

    def remove_selected(self, lw: QListWidget):
        for item in lw.selectedItems():
            lw.takeItem(lw.row(item))

    def pick_outdir(self):
        d = QFileDialog.getExistingDirectory(self, "Select output folder")
        if d:
            self.out_dir_edit.setText(d)

    def on_run(self):
        try:
            online = [Path(self.online_list.item(i).text())  for i in range(self.online_list.count())]
            offline= [Path(self.offline_list.item(i).text()) for i in range(self.offline_list.count())]
            outdir  = Path(self.out_dir_edit.text()) if self.out_dir_edit.text() else None

            if not online:
                raise ValueError("Please add at least one ONLINE file.")
            if not offline:
                raise ValueError("Please add at least one OFFLINE file.")
            if not outdir:
                raise ValueError("Please choose an output folder.")

            self.run_btn.setEnabled(False)
            self.log.clear(); self.log.appendPlainText("Running merge…\n")

            reports = run_pipeline(online, offline, outdir)
            for line in reports:
                self.log.appendPlainText(line)

            self.log.appendPlainText("\nDone.")
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))
            self.log.appendPlainText(f"ERROR: {e}")
        finally:
            self.run_btn.setEnabled(True)


# ---------------------------------- main ------------------------------------

def main():
    app = QApplication(sys.argv)
    win = MergeGui()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
