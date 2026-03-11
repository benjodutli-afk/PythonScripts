import sys
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QLineEdit,
    QPushButton, QFileDialog, QHBoxLayout, QVBoxLayout, QMessageBox
)
import csv

# Utility to detect delimiter and read CSV-like files
def sniff_sep(path):
    with open(path, 'r', encoding='latin-1', errors='ignore') as f:
        sample = f.read(5000)
    dialect = csv.Sniffer().sniff(sample, delimiters=[',',';','\t'])
    return dialect.delimiter

# Load online probe data: read measure table and extract culture_time_h and turbidity_AU
def load_online_data(path):
    sep = sniff_sep(path)
    with open(path, 'r', encoding='latin-1', errors='ignore') as f:
        lines = f.readlines()
    idx = next((i for i, L in enumerate(lines) if L.strip().startswith('[[MEASURE]]')), None)
    if idx is None:
        raise ValueError(f"Could not find [[MEASURE]] in {path}")
    df = pd.read_csv(
        path,
        skiprows=idx+1,
        sep=sep,
        engine='python',
        encoding='latin-1',
        on_bad_lines='skip'
    )
    if 'Culture Time' not in df.columns or 'TCD(AU)' not in df.columns:
        raise ValueError(f"Online file missing 'Culture Time' or 'TCD(AU)'; columns: {df.columns.tolist()}")
    col = df['Culture Time']
    numeric = pd.to_numeric(col, errors='coerce')
    if numeric.notna().any():
        df['culture_time_h'] = numeric
    else:
        df['culture_time_h'] = pd.to_timedelta(col, errors='coerce').dt.total_seconds() / 3600
    df = df[df['culture_time_h'].notna() & (df['culture_time_h'] >= 0)].copy()
    df = df.rename(columns={'TCD(AU)': 'turbidity_AU'})
    return df[['culture_time_h', 'turbidity_AU']]

# Load offline manual data: expect 'Time [h]' or 'Culture Time', and 'OD [-]' or 'OD'
def load_offline_data(path):
    sep = sniff_sep(path)
    df = pd.read_csv(path, sep=sep, engine='python', encoding='latin-1', on_bad_lines='skip')
    if 'Time [h]' in df.columns:
        df['culture_time_h'] = pd.to_numeric(df['Time [h]'], errors='coerce')
    elif 'Culture Time' in df.columns:
        df['culture_time_h'] = pd.to_timedelta(df['Culture Time'], errors='coerce').dt.total_seconds() / 3600
    else:
        raise ValueError(f"Offline missing time col; columns: {df.columns.tolist()}")
    if 'OD [-]' in df.columns:
        df['OD'] = pd.to_numeric(df['OD [-]'], errors='coerce')
    elif 'OD' in df.columns:
        df['OD'] = pd.to_numeric(df['OD'], errors='coerce')
    else:
        raise ValueError(f"Offline missing OD col; columns: {df.columns.tolist()}")
    df = df.dropna(subset=['culture_time_h','OD'])
    return df[['culture_time_h','OD']]

# Calibration: nearest-neighbor matching, compute R², fit linear, apply, retain full resolution
def calibrate(online_df, offline_df, tol_h=None):
    on = online_df.dropna(subset=['culture_time_h','turbidity_AU']).sort_values('culture_time_h').reset_index(drop=True)
    off = offline_df.dropna(subset=['culture_time_h','OD']).sort_values('culture_time_h').reset_index(drop=True)
    matched = []
    for _, row in off.iterrows():
        t = row['culture_time_h']
        diffs = (on['culture_time_h'] - t).abs()
        i_min = diffs.idxmin()
        turb = on.at[i_min, 'turbidity_AU']
        matched.append({'culture_time_h': t, 'turbidity_AU': turb, 'OD': row['OD']})
    merged = pd.DataFrame(matched)
    if merged.empty:
        raise ValueError("No calibration points matched.")
    merged['turbidity_signal'] = merged['turbidity_AU']
    X = merged[['turbidity_signal']].values
    y = merged['OD'].values
    model = LinearRegression().fit(X, y)
    slope, intercept = model.coef_[0], model.intercept_
    r2 = model.score(X, y)
    on['OD_calibrated'] = on['turbidity_AU'] * slope + intercept
    hourly = on.groupby(on['culture_time_h'].round().astype(int)).first().reset_index(drop=True)
    return slope, intercept, r2, merged, on, hourly

class CalibApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Turbidity → OD Calibrator')
        self.resize(600, 350)
        self.results = None
        self._build_ui()

    def _build_ui(self):
        self.online_edit = QLineEdit(); btn_online = QPushButton('Browse'); btn_online.clicked.connect(self._browse_online)
        self.offline_edit = QLineEdit(); btn_offline = QPushButton('Browse'); btn_offline.clicked.connect(self._browse_offline)
        self.process_edit = QLineEdit()
        self.tol_edit = QLineEdit('0.1')
        btn_calib = QPushButton('Calibrate'); btn_calib.clicked.connect(self._calibrate)
        btn_save_full = QPushButton('Save Full'); btn_save_full.clicked.connect(self._save_full)
        btn_save_hourly = QPushButton('Save Hourly'); btn_save_hourly.clicked.connect(self._save_hourly)
        self.slope_label = QLabel('Slope: --')
        self.int_label   = QLabel('Intercept: --')
        self.r2_label    = QLabel('R²: --')
        lay = QVBoxLayout()
        for widgets in [
            (QLabel('Probe CSV:'), self.online_edit, btn_online),
            (QLabel('Manual CSV:'), self.offline_edit, btn_offline),
            (QLabel('Process ID:'), self.process_edit),
            (QLabel('Tolerance (h):'), self.tol_edit),
            (btn_calib, btn_save_full, btn_save_hourly),
            (self.slope_label, self.int_label, self.r2_label)
        ]:
            h = QHBoxLayout()
            for w in widgets: h.addWidget(w)
            lay.addLayout(h)
        container = QWidget(); container.setLayout(lay)
        self.setCentralWidget(container)

    def _browse_online(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Select Probe CSV', filter='*.csv;*.txt')
        if path: self.online_edit.setText(path)

    def _browse_offline(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Select Manual CSV', filter='*.csv;*.txt')
        if path: self.offline_edit.setText(path)

    def _calibrate(self):
        try:
            process = self.process_edit.text().strip() or 'Unknown'
            odf = load_online_data(self.online_edit.text())
            mdf = load_offline_data(self.offline_edit.text())
            slope, intercept, r2, merged, full, hourly = calibrate(odf, mdf, float(self.tol_edit.text()))
            self.results = (full, hourly)
            self.slope_label.setText(f'Slope: {slope:.5f}')
            self.int_label.setText(f'Intercept: {intercept:.5f}')
            self.r2_label.setText(f'R²: {r2:.3f}')

            # Combined QC plot with process ID and secondary y-axis
            fig, ax1 = plt.subplots(figsize=(6,4))
            ax1.plot(full['culture_time_h'], full['turbidity_AU'], 'o-', label='Online Turbidity (AU)')
            ax1.set_xlabel('Culture Time (h)')
            ax1.set_ylabel('Turbidity (AU)')
            ax1.set_title(f'QC Plot - {process}')
            ax2 = ax1.twinx()
            ax2.plot(merged['culture_time_h'], merged['OD'], 's--', label='Offline OD')
            ax2.set_ylabel('OD')
            ax1.legend(loc='upper left')
            ax2.legend(loc='upper right')
            plt.tight_layout()
            # auto-generate filenames
            default_qc = f"Turbidity_vs_OD_{process}.png"
            qc_path, _ = QFileDialog.getSaveFileName(self, 'Save QC Plot', default_qc, filter='*.png')
            if qc_path:
                fig.savefig(qc_path)
            plt.show()

            # Calibration curve with process ID annotation
            fig2, axc = plt.subplots()
            axc.scatter(merged['turbidity_signal'], merged['OD'], label='Data')
            xs = np.array(axc.get_xlim())
            axc.plot(xs, slope*xs+intercept, '--', label='Fit')
            formula = f'OD = {slope:.4f}\u00D7AU + {intercept:.4f} (R²={r2:.2f})'
            axc.text(0.05, 0.95, formula, transform=axc.transAxes, va='top')
            axc.set(xlabel='Turbidity (AU)', ylabel='OD', title=f'Calibration Curve - {process}')
            axc.legend()
            default_cal = f"Calibration_{process}.png"
            cal_path, _ = QFileDialog.getSaveFileName(self, 'Save Calibration Plot', default_cal, filter='*.png')
            if cal_path:
                fig2.savefig(cal_path)
            plt.show()
        except Exception as e:
            QMessageBox.critical(self, 'Error', str(e))

    def _save_full(self):
        if not self.results:
            QMessageBox.warning(self, 'Warning', 'Run calibration first.')
            return
        full, _ = self.results
        process = self.process_edit.text().strip()
        if not process:
            QMessageBox.warning(self, 'Warning', 'Enter a Process ID before saving.')
            return
        default_csv = f"Turbidity_vs_OD_{process}.csv"
        path, _ = QFileDialog.getSaveFileName(self, 'Save Full Data', default_csv, filter='*.csv;*.txt')
        if path:
            df = full.copy()
            long_df = pd.melt(
                df,
                id_vars=['culture_time_h'],
                value_vars=['turbidity_AU', 'OD_calibrated'],
                var_name='Variable',
                value_name='Value'
            )
            long_df['Process'] = process
            long_df.rename(columns={'culture_time_h': 'Time [h]'}, inplace=True)
            long_df['Variable'] = long_df['Process'] + ' - ' + long_df['Variable']
            long_df.to_csv(path, index=False)

    def _save_hourly(self):
        if not self.results:
            QMessageBox.warning(self, 'Warning', 'Run calibration first.')
            return
        _, hourly = self.results
        process = self.process_edit.text().strip()
        if not process:
            QMessageBox.warning(self, 'Warning', 'Enter a Process ID before saving.')
            return
        default_hr = f"Turbidity_vs_OD_{process}_hourly.csv"
        path, _ = QFileDialog.getSaveFileName(self, 'Save Hourly Data', default_hr, filter='*.csv;*.txt')
        if path:
            df = hourly.copy()
            long_df = pd.melt(
                df,
                id_vars=['culture_time_h'],
                value_vars=['turbidity_AU', 'OD_calibrated'],
                var_name='Variable',
                value_name='Value'
            )
            long_df['Process'] = process
            long_df.rename(columns={'culture_time_h': 'Time [h]'}, inplace=True)
            long_df['Variable'] = long_df['Process'] + ' - ' + long_df['Variable']
            long_df.to_csv(path, index=False)

if __name__ == '__main__':
    app = QApplication(sys.argv)
    win = CalibApp(); win.show()
    sys.exit(app.exec())
