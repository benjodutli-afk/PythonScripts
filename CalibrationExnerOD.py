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

# Load online probe data for new probe: parse DateTime and Offset to get culture_time_h and turbidity
def load_online_data(path):
    sep = sniff_sep(path)
    df = pd.read_csv(
        path,
        sep=sep,
        engine='python',
        encoding='latin-1',
        on_bad_lines='skip'
    )
    # clean column names
    df.columns = df.columns.str.replace('^\ufeff', '', regex=True).str.strip()
    # parse datetime
    if 'DateTime' in df.columns:
        dt = df['DateTime'].astype(str).str.split('_').str[0]
        df['DateTimeParsed'] = pd.to_datetime(dt, format='%Y-%m-%d %H:%M:%S', errors='coerce')
    elif 'Date' in df.columns and 'Time' in df.columns:
        df['DateTimeParsed'] = pd.to_datetime(
            df['Date'].astype(str) + ' ' + df['Time'].astype(str),
            format='%d.%m.%Y %H:%M:%S',
            errors='coerce'
        )
    else:
        raise ValueError(f"Online file missing 'DateTime' (or 'Date'+'Time'); cols: {df.columns.tolist()}")
    # Offset marks inoculation (0 until inoculated, then 1)
    if 'Offset' not in df.columns:
        raise ValueError(f"Online file missing 'Offset'; cols: {df.columns.tolist()}")
    df['Offset'] = pd.to_numeric(df['Offset'], errors='coerce').fillna(0).astype(int)
    # find inoculation index
    inoc_idxs = df.index[df['Offset'] == 1]
    if inoc_idxs.empty:
        raise ValueError("No Offset==1 found to determine inoculation time")
    i0 = inoc_idxs[0]
    # drop all data before inoculation
    df = df.iloc[i0:].copy()
    # recompute culture time relative to inoculation
    t0 = df['DateTimeParsed'].iloc[0]
    df['culture_time_h'] = (df['DateTimeParsed'] - t0).dt.total_seconds() / 3600
    # turbidity signal
    if 'AU' not in df.columns:
        raise ValueError(f"Online file missing 'AU'; cols: {df.columns.tolist()}")
    df = df.rename(columns={'AU': 'turbidity_AU'})
    return df[['culture_time_h', 'turbidity_AU']]

# Load offline manual data: same as before
def load_offline_data(path):
    sep = sniff_sep(path)
    df = pd.read_csv(path, sep=sep, engine='python', encoding='latin-1', on_bad_lines='skip')
    df.columns = df.columns.str.replace('^\ufeff', '', regex=True).str.strip()
    if 'Time [h]' in df.columns:
        df['culture_time_h'] = pd.to_numeric(df['Time [h]'], errors='coerce')
    elif 'Culture Time' in df.columns:
        df['culture_time_h'] = pd.to_timedelta(df['Culture Time'], errors='coerce').dt.total_seconds() / 3600
    else:
        raise ValueError(f"Offline missing time; cols: {df.columns.tolist()}")
    if 'OD [-]' in df.columns:
        df['OD'] = pd.to_numeric(df['OD [-]'], errors='coerce')
    elif 'OD' in df.columns:
        df['OD'] = pd.to_numeric(df['OD'], errors='coerce')
    else:
        raise ValueError(f"Offline missing OD; cols: {df.columns.tolist()}")
    df = df.dropna(subset=['culture_time_h','OD'])
    # drop any negative times (pre-inoc if times relative)
    df = df[df['culture_time_h'] >= 0].copy()
    return df[['culture_time_h','OD']]

# Calibration: nearest-neighbor matching, compute R², fit linear, apply, keep full and hourly
def calibrate(online_df, offline_df, tol_h=None):
    # ensure online has only post-inoculation data
    on = online_df.dropna().sort_values('culture_time_h').reset_index(drop=True)
    # ensure offline only post-inoculation points
    off = offline_df.dropna().sort_values('culture_time_h').reset_index(drop=True)
    matched = []
    for _, row in off.iterrows():
        t = row['culture_time_h']
        diffs = (on['culture_time_h'] - t).abs()
        idx = diffs.idxmin()
        matched.append({
            'culture_time_h': t,
            'turbidity_AU': on.at[idx, 'turbidity_AU'],
            'OD': row['OD']
        })
    merged = pd.DataFrame(matched)
    if merged.empty:
        raise ValueError("No calibration points matched.")
    X = merged[['turbidity_AU']].values
    y = merged['OD'].values
    model = LinearRegression().fit(X, y)
    slope, intercept = model.coef_[0], model.intercept_
    r2 = model.score(X, y)
    on['OD_calibrated'] = on['turbidity_AU'] * slope + intercept
    # hourly downsample
    hourly = on.copy()
    hourly['hour'] = hourly['culture_time_h'].round().astype(int)
    hourly = hourly.groupby('hour').first().reset_index(drop=True)
    return slope, intercept, r2, merged, on, hourly

class CalibApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Turbidity → OD Calibrator')
        self.resize(600, 380)
        self.results = None
        self._build_ui()

    def _build_ui(self):
        self.online_edit = QLineEdit(); btn_online = QPushButton('Browse'); btn_online.clicked.connect(self._browse_online)
        self.offline_edit = QLineEdit(); btn_offline = QPushButton('Browse'); btn_offline.clicked.connect(self._browse_offline)
        self.process_edit = QLineEdit()
        self.tol_edit = QLineEdit('0.1')
        btn_calib = QPushButton('Calibrate'); btn_calib.clicked.connect(self._calibrate)
        btn_save_long = QPushButton('Save Long'); btn_save_long.clicked.connect(self._save_long)
        btn_save_hourly = QPushButton('Save Hourly'); btn_save_hourly.clicked.connect(self._save_hourly)
        self.slope_label = QLabel('Slope: --'); self.int_label = QLabel('Intercept: --'); self.r2_label = QLabel('R²: --')
        lay = QVBoxLayout()
        for widgets in [
            (QLabel('Probe CSV:'), self.online_edit, btn_online),
            (QLabel('Manual CSV:'), self.offline_edit, btn_offline),
            (QLabel('Process ID:'), self.process_edit),
            (QLabel('Tolerance (h):'), self.tol_edit),
            (btn_calib, btn_save_long, btn_save_hourly),
            (self.slope_label, self.int_label, self.r2_label)
        ]:
            h = QHBoxLayout()
            for w in widgets: h.addWidget(w)
            lay.addLayout(h)
        container = QWidget(); container.setLayout(lay)
        self.setCentralWidget(container)

    def _browse_online(self):
        p, _ = QFileDialog.getOpenFileName(self, 'Select Probe CSV', '*.csv;*.txt')
        if p: self.online_edit.setText(p)

    def _browse_offline(self):
        p, _ = QFileDialog.getOpenFileName(self, 'Select Manual CSV', '*.csv;*.txt')
        if p: self.offline_edit.setText(p)

    def _calibrate(self):
        try:
            proc = self.process_edit.text().strip() or 'Unknown'
            odf = load_online_data(self.online_edit.text())
            mdf = load_offline_data(self.offline_edit.text())
            slope, intercept, r2, merged, full, hourly = calibrate(odf, mdf, float(self.tol_edit.text()))
            self.results = (full, merged, hourly)
            self.slope_label.setText(f'Slope: {slope:.5f}')
            self.int_label.setText(f'Intercept: {intercept:.5f}')
            self.r2_label.setText(f'R²: {r2:.3f}')
            
            # QC plot without pre-inoc data
            fig, ax1 = plt.subplots(figsize=(6,4))
            ax1.plot(full['culture_time_h'], full['turbidity_AU'], 'o-', label='Online Turbidity (AU)')
            ax1.set_xlabel('Culture Time (h)')
            ax1.set_ylabel('Turbidity (AU)')
            ax1.set_title(f'Data QC - {proc}')
            ax2 = ax1.twinx()
            ax2.plot(merged['culture_time_h'], merged['OD'], 's--', label='Offline OD')
            ax2.set_ylabel('OD')
            ax1.legend(loc='upper left'); ax2.legend(loc='upper right')
            plt.tight_layout()
            default_qc = f"Turbidity_vs_OD_{proc}.png"
            qc_path, _ = QFileDialog.getSaveFileName(self, 'Save QC Plot', default_qc, '*.png')
            if qc_path:
                fig.savefig(qc_path)
            plt.show()

            # calibration curve
            fig2, axc = plt.subplots(figsize=(5,4))
            axc.scatter(merged['turbidity_AU'], merged['OD'], label='Data')
            xs = np.array(axc.get_xlim())
            axc.plot(xs, slope*xs+intercept, '--', label=f'Fit (R²={r2:.2f})')
            axc.set(xlabel='Turbidity (AU)', ylabel='OD', title=f'Calibration - {proc}')
            formula = f'OD = {slope:.4f}×AU + {intercept:.4f}'
            axc.text(0.05, 0.95, formula, transform=axc.transAxes, va='top')
            axc.legend(); plt.tight_layout()
            default_cal = f"Calibration_{proc}.png"
            cal_path, _ = QFileDialog.getSaveFileName(self, 'Save Calibration Plot', default_cal, '*.png')
            if cal_path:
                fig2.savefig(cal_path)
            plt.show()
        except Exception as e:
            QMessageBox.critical(self, 'Error', str(e))

    def _save_long(self):
        if not self.results:
            QMessageBox.warning(self, 'Warning', 'Run calibration first.'); return
        full, _, _ = self.results
        proc = self.process_edit.text().strip()
        if not proc:
            QMessageBox.warning(self, 'Warning', 'Enter a Process ID.'); return
        default = f"Turbidity_vs_OD_{proc}.csv"
        p, _ = QFileDialog.getSaveFileName(self, 'Save Long Format', default, '*.csv;*.txt')
        if p:
            df = full.copy()
            long_df = pd.melt(df, id_vars=['culture_time_h'],
                              value_vars=['turbidity_AU','OD_calibrated'],
                              var_name='Variable', value_name='Value')
            long_df['Process'] = proc
            long_df.rename(columns={'culture_time_h':'Time [h]'}, inplace=True)
            long_df['Variable'] = long_df['Process'] + ' - ' + long_df['Variable']
            long_df.to_csv(p, index=False)

    def _save_hourly(self):
        if not self.results:
            QMessageBox.warning(self, 'Warning', 'Run calibration first.'); return
        _, _, hourly = self.results
        proc = self.process_edit.text().strip()
        if not proc:
            QMessageBox.warning(self, 'Warning', 'Enter a Process ID.'); return
        default = f"Turbidity_vs_OD_{proc}_hourly.csv"
        p, _ = QFileDialog.getSaveFileName(self, 'Save Hourly Format', default, '*.csv;*.txt')
        if p:
            df = hourly.copy()
            long_df = pd.melt(df, id_vars=['culture_time_h'],
                              value_vars=['turbidity_AU','OD_calibrated'],
                              var_name='Variable', value_name='Value')
            long_df['Process'] = proc
            long_df.rename(columns={'culture_time_h':'Time [h]'}, inplace=True)
            long_df['Variable'] = long_df['Process'] + ' - ' + long_df['Variable']
            long_df.to_csv(p, index=False)

if __name__ == '__main__':
    app = QApplication(sys.argv)
    win = CalibApp(); win.show()
    sys.exit(app.exec())
