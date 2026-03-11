#!/usr/bin/env python3
"""
Ecolog Temperature Plotter (PyQt6)

Fixes based on your feedback:
- Robust custom parser (no pandas CSV quirks) for dd.mm.yyyy + HH:MM:SS, handles trailing tabs and blanks
- Plot uses a true chronological **timestamp** for x-scaling (date+time merged correctly)
- **X-axis shows DATE ticks** (major = each day), while data is scaled over time
- Optional **Fit Y to data**; manual limits default to 24–28 °C for resolution near 26 °C
- Clear status bar diagnostics (rows parsed, value ranges), to verify Sensor 2 is read

Run: python ecolog_plot_gui.py [optional_path_to_file]
"""
from __future__ import annotations
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("QtAgg")  # PyQt6-compatible backend
import matplotlib.pyplot as plt
from matplotlib.dates import DayLocator, HourLocator, DateFormatter, AutoDateLocator, AutoDateFormatter
from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg as FigureCanvas,
    NavigationToolbar2QT as NavigationToolbar,
)

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QFileDialog, QVBoxLayout, QHBoxLayout,
    QLabel, QLineEdit, QPushButton, QDoubleSpinBox, QCheckBox, QMessageBox,
    QSizePolicy, QStatusBar
)

# ---------- Data loading (robust, no surprises) ----------

def _strip_quotes(s: str) -> str:
    return s.strip().strip('"').strip()


def _to_float(s: Optional[str]) -> float | None:
    if s is None:
        return None
    s = s.strip()
    if not s:
        return None
    s = s.replace(",", ".")  # just in case
    try:
        return float(s)
    except ValueError:
        return None


def find_data_start(path: Path) -> int:
    with open(path, "r", encoding="latin-1", errors="ignore") as f:
        for i, line in enumerate(f):
            if line.strip().upper().startswith("@HEADER ENDS"):
                return i + 1
    return 0


def load_data(path: Path) -> pd.DataFrame:
    """Parse the Ecolog text file manually to avoid delimiter/quote edge cases.

    Returns a DataFrame with columns: Date, Time, Sensor1, Sensor2, timestamp
    """
    if not Path(path).exists():
        raise FileNotFoundError(f"File not found: {path}")

    start = find_data_start(path)

    dates: List[str] = []
    times: List[str] = []
    s1_vals: List[Optional[float]] = []
    s2_vals: List[Optional[float]] = []

    with open(path, "r", encoding="latin-1", errors="ignore") as f:
        for li, line in enumerate(f):
            if li < start:
                continue
            raw = line.rstrip("")
            if not raw:
                continue
            parts = raw.split("	")
            # Drop trailing empty fields caused by a terminal tab
            while parts and parts[-1] == "":
                parts.pop()
            if len(parts) < 2:
                continue
            d = _strip_quotes(parts[0])
            t = _strip_quotes(parts[1])
            s1 = _to_float(parts[2]) if len(parts) > 2 else None
            s2 = _to_float(parts[3]) if len(parts) > 3 else None
            dates.append(d)
            times.append(t)
            s1_vals.append(s1)
            s2_vals.append(s2)

    if not dates:
        raise ValueError("No data rows found after '@HEADER ENDS'.")

    df = pd.DataFrame({
        "Date": dates,
        "Time": times,
        "Sensor1": s1_vals,
        "Sensor2": s2_vals,
    })

    # Parse timestamp strictly as dd.mm.yyyy HH:MM:SS
    ts = pd.to_datetime(
        df["Date"] + " " + df["Time"],
        format="%d.%m.%Y %H:%M:%S",
        errors="coerce",
    )
    df["timestamp"] = ts

    # Keep rows with a valid timestamp and at least one sensor value
    df = df[df["timestamp"].notna() & df[["Sensor1", "Sensor2"]].notna().any(axis=1)].copy()
    df.sort_values("timestamp", inplace=True)
    df.reset_index(drop=True, inplace=True)

    if df.empty:
        raise ValueError("Parsed file, but no usable rows with timestamp + sensor values were found.")

    return df


# ---------- GUI ----------

class MainWindow(QMainWindow):
    def __init__(self, initial_path: Path | None = None):
        super().__init__()
        self.setWindowTitle("Ecolog Temperature Plotter")
        self.resize(1100, 700)
        self._build_ui()
        if initial_path:
            self.file_edit.setText(str(initial_path))
            self.plot()

    def _build_ui(self):
        cw = QWidget(self)
        self.setCentralWidget(cw)
        layout = QVBoxLayout(cw)

        # Row: file selection
        row1 = QHBoxLayout()
        row1.addWidget(QLabel("File:"))
        self.file_edit = QLineEdit(); self.file_edit.setPlaceholderText("Select an Ecolog .txt file… (drag & drop works)")
        row1.addWidget(self.file_edit, 1)
        browse_btn = QPushButton("Browse…"); browse_btn.clicked.connect(self.browse)
        row1.addWidget(browse_btn)
        layout.addLayout(row1)

        # Row: controls
        row2 = QHBoxLayout()
        row2.addWidget(QLabel("Y min (°C):"))
        self.ymin = QDoubleSpinBox(); self.ymin.setRange(-1000, 1000); self.ymin.setDecimals(2); self.ymin.setSingleStep(0.1); self.ymin.setValue(24.0)
        row2.addWidget(self.ymin)
        row2.addWidget(QLabel("Y max (°C):"))
        self.ymax = QDoubleSpinBox(); self.ymax.setRange(-1000, 1000); self.ymax.setDecimals(2); self.ymax.setSingleStep(0.1); self.ymax.setValue(28.0)
        row2.addWidget(self.ymax)
        self.cb_autoy = QCheckBox("Fit Y to data"); row2.addWidget(self.cb_autoy)
        self.cb_s1 = QCheckBox("Sensor 1"); self.cb_s1.setChecked(True); row2.addWidget(self.cb_s1)
        self.cb_s2 = QCheckBox("Sensor 2"); self.cb_s2.setChecked(True); row2.addWidget(self.cb_s2)
        plot_btn = QPushButton("Plot"); plot_btn.clicked.connect(self.plot); row2.addWidget(plot_btn)
        save_btn = QPushButton("Save PNG…"); save_btn.clicked.connect(self.save_png); row2.addWidget(save_btn)
        row2.addStretch(1)
        layout.addLayout(row2)

        # Matplotlib canvas + toolbar
        self.fig, self.ax = plt.subplots(figsize=(9.5, 5.5))
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.toolbar = NavigationToolbar(self.canvas, self)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas, 1)

        # Status bar
        self.setStatusBar(QStatusBar())

        # Drag & drop on the whole window
        self.setAcceptDrops(True)

    # ----- Drag & Drop -----
    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dropEvent(self, event):
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                p = Path(url.toLocalFile())
                if p.suffix.lower() in {".txt", ".tsv", ".csv"}:
                    self.file_edit.setText(str(p))
                    self.plot()
                    break
        else:
            super().dropEvent(event)

    # ----- Actions -----
    def browse(self):
        start_dir = str(Path(self.file_edit.text()).parent) if self.file_edit.text() else str(Path.home())
        path, _ = QFileDialog.getOpenFileName(self, "Select Ecolog file", start_dir,
                                             "Text files (*.txt *.tsv *.csv);;All files (*.*)")
        if path:
            self.file_edit.setText(path)

    def _apply_ylim(self, data_min: float | None, data_max: float | None):
        if self.cb_autoy.isChecked() and data_min is not None and data_max is not None:
            if np.isfinite(data_min) and np.isfinite(data_max):
                if data_min == data_max:
                    lo, hi = data_min - 0.5, data_max + 0.5
                else:
                    pad = 0.05 * (data_max - data_min)
                    lo, hi = data_min - pad, data_max + pad
                self.ax.set_ylim(lo, hi)
                return
        # Manual limits
        ymin, ymax = float(self.ymin.value()), float(self.ymax.value())
        if ymin >= ymax:
            self.statusBar().showMessage("Invalid Y limits: Y min must be less than Y max.", 6000)
        else:
            self.ax.set_ylim(ymin, ymax)

    def plot(self):
        path_text = self.file_edit.text().strip()
        if not path_text:
            QMessageBox.information(self, "No file", "Please select a data file first.")
            return
        path = Path(path_text)
        try:
            df = load_data(path)
        except Exception as e:
            QMessageBox.critical(self, "Load error", f"Could not load file:{e}")
            return

        # Prepare plot
        self.ax.clear()
        plotted_vals = []

        # Plot Sensor 1 and Sensor 2 over real timestamp
        if self.cb_s1.isChecked() and df["Sensor1"].notna().any():
            l1, = self.ax.plot(df["timestamp"], df["Sensor1"], label="Sensor 1", linewidth=1.6)
            plotted_vals.append(df["Sensor1"].to_numpy(dtype=float))
        if self.cb_s2.isChecked() and df["Sensor2"].notna().any():
            l2, = self.ax.plot(df["timestamp"], df["Sensor2"], label="Sensor 2", linewidth=1.6, linestyle="--")
            plotted_vals.append(df["Sensor2"].to_numpy(dtype=float))

        if not plotted_vals:
            QMessageBox.warning(self, "No data to plot", "Both sensors are disabled or contain no numeric values.")
            return

        # X-axis: major ticks = day (show date), minor ticks = hour
        try:
            # If the span is short, AutoDateLocator does a nice job. Otherwise force day/hour.
            span = (df["timestamp"].max() - df["timestamp"].min()).total_seconds()
            if span <= 3 * 24 * 3600:  # <= 3 days
                locator = AutoDateLocator()
                self.ax.xaxis.set_major_locator(locator)
                self.ax.xaxis.set_major_formatter(AutoDateFormatter(locator))
            else:
                self.ax.xaxis.set_major_locator(DayLocator())
                self.ax.xaxis.set_major_formatter(DateFormatter("%d.%m.%Y"))
                self.ax.xaxis.set_minor_locator(HourLocator(interval=6))
        except Exception:
            # Fallback
            locator = AutoDateLocator()
            self.ax.xaxis.set_major_locator(locator)
            self.ax.xaxis.set_major_formatter(AutoDateFormatter(locator))

        self.ax.set_xlabel("Date / Time")
        self.ax.set_ylabel("Temperature (°C)")
        self.ax.grid(True, which="both", linestyle=":", alpha=0.7)
        self.ax.legend()

        # Y-limits
        all_vals = np.concatenate([v[np.isfinite(v)] for v in plotted_vals])
        dmin = float(np.min(all_vals)) if all_vals.size else None
        dmax = float(np.max(all_vals)) if all_vals.size else None
        self._apply_ylim(dmin, dmax)

        # Diagnostics to status bar
        s1_count = int(df["Sensor1"].notna().sum())
        s2_count = int(df["Sensor2"].notna().sum())
        s1_min = np.nanmin(df["Sensor1"]) if s1_count else np.nan
        s1_max = np.nanmax(df["Sensor1"]) if s1_count else np.nan
        s2_min = np.nanmin(df["Sensor2"]) if s2_count else np.nan
        s2_max = np.nanmax(df["Sensor2"]) if s2_count else np.nan
        self.statusBar().showMessage(
            f"Rows: {len(df)} | S1: {s1_count} pts (min {s1_min:.2f}, max {s1_max:.2f}) | "
            f"S2: {s2_count} pts (min {s2_min:.2f}, max {s2_max:.2f})",
            8000,
        )

        self.fig.autofmt_xdate()
        self.fig.tight_layout()
        self.canvas.draw_idle()

    def save_png(self):
        if not self.fig:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save plot as PNG", str(Path.home() / "plot.png"),
                                              "PNG image (*.png)")
        if path:
            try:
                self.fig.savefig(path, dpi=150)
            except Exception as e:
                QMessageBox.critical(self, "Save error", f"Could not save image:{e}")


def main():
    app = QApplication(sys.argv)
    initial = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    win = MainWindow(initial)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()