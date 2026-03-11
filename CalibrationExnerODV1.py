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

# Utility: detect delimiter in CSV/TXT
def sniff_sep(path):
    with open(path, 'r', encoding='latin-1', errors='ignore') as f:
        sample = f.read(5000)
    dialect = csv.Sniffer().sniff(sample, delimiters=[',',';','\t'])
    return dialect.delimiter

# Load online data (new probe): parse DateTime and Offset, drop pre-inoculation, keep raw timestamps
def load_online_data(path):
    sep = sniff_sep(path)
    df = pd.read_csv(path, sep=sep, engine='python', encoding='latin-1', on_bad_lines='skip')
    # clean headers
    df.columns = df.columns.str.replace(r'^\ufeff','',regex=True).str.strip()
    # parse DateTime
    if 'DateTime' in df.columns:
        # split off any trailing _###
        times = df['DateTime'].astype(str).str.split('_').str[0]
        df['DateTimeParsed'] = pd.to_datetime(times, format='%Y-%m-%d %H:%M:%S', errors='coerce')
    elif 'Date' in df.columns and 'Time' in df.columns:
        df['DateTimeParsed'] = pd.to_datetime(
            df['Date'].astype(str) + ' ' + df['Time'].astype(str),
            format='%d.%m.%Y %H:%M:%S', errors='coerce'
        )
    else:
        raise ValueError(f"Online file missing DateTime (or Date+Time); cols: {df.columns.tolist()}")
    # parse Offset (0 until inoculated, then 1)
    if 'Offset' not in df.columns:
        raise ValueError(f"Online file missing 'Offset'; cols: {df.columns.tolist()}")
    df['Offset'] = pd.to_numeric(df['Offset'], errors='coerce').fillna(0).astype(int)
    # find first inoculation index
    inoc_idx = df.index[df['Offset'] == 1]
    if inoc_idx.empty:
        raise ValueError("No Offset==1 found to determine inoculation time")
    i0 = inoc_idx[0]
    # drop pre-inoculation rows
    df = df.iloc[i0:].reset_index(drop=True)
    # rename turbidity signal
    if 'AU' not in df.columns:
        raise ValueError(f"Online file missing 'AU'; cols: {df.columns.tolist()}")
    df = df.rename(columns={'AU': 'turbidity_AU'})
    return df[['DateTimeParsed','turbidity_AU']]

# Load offline manual data: parse first timestamp as t0, fallback to Time[h]
def load_offline_data(path):
    sep = sniff_sep(path)
    df = pd.read_csv(path, sep=sep, engine='python', encoding='latin-1', on_bad_lines='skip')
    df.columns = df.columns.str.replace(r'^\ufeff','',regex=True).str.strip()
    t0 = None
    # try real timestamp
    if 'Date/time' in df.columns:
        df['DateTimeParsed'] = pd.to_datetime(
            df['Date/time'], format='%d.%m.%Y %H:%M', errors='coerce'
        )
        df = df[df['DateTimeParsed'].notna()].copy()
        if df.empty:
            raise ValueError("Offline file has 'Date/time' but no valid entries.")
        t0 = df['DateTimeParsed'].iloc[0]
        df['culture_time_h'] = (df['DateTimeParsed'] - t0).dt.total_seconds() / 3600
    elif 'Time [h]' in df.columns:
        df['culture_time_h'] = pd.to_numeric(df['Time [h]'], errors='coerce')
        df = df.dropna(subset=['culture_time_h']).copy()
    else:
        raise ValueError(f"Offline missing both 'Date/time' and 'Time [h]'; cols: {df.columns.tolist()}")
    # parse OD
    if 'OD [-]' in df.columns:
        df['OD'] = pd.to_numeric(df['OD [-]'], errors='coerce')
    elif 'OD' in df.columns:
        df['OD'] = pd.to_numeric(df['OD'], errors='coerce')
    else:
        raise ValueError(f"Offline missing OD column; cols: {df.columns.tolist()}")
    df = df.dropna(subset=['OD','culture_time_h']).copy()
    # if only Time[h] fallback, drop negative
    if t0 is None:
        df = df[df['culture_time_h'] >= 0].copy()
    return df[['culture_time_h','OD']], t0

# Calibration routine: nearest-neighbor fit + hourly downsample
def calibrate(online_df, offline_df, tol_h=None):
    on = online_df.dropna(subset=['culture_time_h','turbidity_AU']).sort_values('culture_time_h').reset_index(drop=True)
    off = offline_df.dropna(subset=['culture_time_h','OD']).sort_values('culture_time_h').reset_index(drop=True)
    matched = []
    for _, row in off.iterrows():
        t = row['culture_time_h']
        diffs = (on['culture_time_h'] - t).abs()
        i = diffs.idxmin()
        matched.append({
            'culture_time_h': t,
            'turbidity_AU': on.at[i, 'turbidity_AU'],
            'OD':            row['OD']
        })
    merged = pd.DataFrame(matched)
    if merged.empty:
        raise ValueError("No calibration points matched.")
    X = merged[['turbidity_AU']].values
    y = merged['OD'].values
    model = LinearRegression().fit(X, y)
    slope, intercept = model.coef_[0], model.intercept_
    r2 = model.score(X, y)
    on['OD_calibrated'] = on['turbidity_AU']*slope + intercept
    # hourly downsample
    hourly = on.copy()
    hourly['hour'] = hourly['culture_time_h'].round().astype(int)
    hourly = hourly.groupby('hour').first().reset_index(drop=True)
    return slope, intercept, r2, merged, on, hourly

class CalibApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Turbidity → OD Calibrator (New Probe)')
        self.resize(650, 400)
        self.results = None
        self._build_ui()

    def _build_ui(self):
        self.online_edit  = QLineEdit(); btn_o = QPushButton('Browse'); btn_o.clicked.connect(self._browse_online)
        self.offline_edit = QLineEdit(); btn_m = QPushButton('Browse'); btn_m.clicked.connect(self._browse_offline)
        self.process_edit = QLineEdit()
        self.tol_edit     = QLineEdit('0.1')
        btn_calib   = QPushButton('Calibrate');    btn_calib.clicked.connect(self._calibrate)
        btn_save_l  = QPushButton('Save Long');    btn_save_l.clicked.connect(self._save_long)
        btn_save_h  = QPushButton('Save Hourly');  btn_save_h.clicked.connect(self._save_hourly)
        self.slope_lbl = QLabel('Slope: --')
        self.int_lbl   = QLabel('Intercept: --')
        self.r2_lbl    = QLabel('R²: --')

        lay = QVBoxLayout()
        for row in [
            (QLabel('Probe CSV:'), self.online_edit,  btn_o),
            (QLabel('Manual CSV:'),self.offline_edit, btn_m),
            (QLabel('Process ID:'),self.process_edit),
            (QLabel('Tolerance (h):'), self.tol_edit),
            (btn_calib, btn_save_l, btn_save_h),
            (self.slope_lbl, self.int_lbl, self.r2_lbl)
        ]:
            h = QHBoxLayout()
            for w in row: h.addWidget(w)
            lay.addLayout(h)
        container = QWidget(); container.setLayout(lay)
        self.setCentralWidget(container)

    def _browse_online(self):
        p,_ = QFileDialog.getOpenFileName(self,'Select Probe CSV','*.csv;*.txt')
        if p: self.online_edit.setText(p)
    def _browse_offline(self):
        p,_ = QFileDialog.getOpenFileName(self,'Select Manual CSV','*.csv;*.txt')
        if p: self.offline_edit.setText(p)

    def _calibrate(self):
        try:
            proc = self.process_edit.text().strip() or 'Unknown'
            raw_online = load_online_data(self.online_edit.text())
            off_df, t0 = load_offline_data(self.offline_edit.text())

            # compute culture_time_h on online data
            odf = raw_online.copy()
            if t0 is not None:
                odf['culture_time_h'] = (odf['DateTimeParsed'] - t0).dt.total_seconds()/3600
            else:
                t0_off = odf['DateTimeParsed'].iloc[0]
                odf['culture_time_h'] = (odf['DateTimeParsed'] - t0_off).dt.total_seconds()/3600
            odf = odf[odf['culture_time_h'] >= 0].copy()

            slope, intercept, r2, merged, full, hourly = calibrate(odf, off_df, float(self.tol_edit.text()))
            self.results = (full, merged, hourly)
            self.slope_lbl.setText(f'Slope: {slope:.5f}')
            self.int_lbl.setText(f'Intercept: {intercept:.5f}')
            self.r2_lbl.setText(f'R²: {r2:.3f}')

            # QC plot
            fig, ax1 = plt.subplots(figsize=(6,4))
            ax1.plot(full['culture_time_h'], full['turbidity_AU'], 'o-', label='Online Turbidity')
            ax1.set_xlabel('Culture Time (h)'); ax1.set_ylabel('Turbidity (AU)')
            ax1.set_title(f'Data QC - {proc}')
            ax2 = ax1.twinx()
            ax2.plot(merged['culture_time_h'], merged['OD'], 's--', label='Offline OD')
            ax2.set_ylabel('OD')
            ax1.legend(loc='upper left'); ax2.legend(loc='upper right')
            plt.tight_layout()
            qc_def = f"Turbidity_vs_OD_{proc}.png"
            qc_p,_ = QFileDialog.getSaveFileName(self,'Save QC Plot',qc_def,'*.png')
            if qc_p: fig.savefig(qc_p)
            plt.show()

            # calibration curve
            fig2, axc = plt.subplots(figsize=(5,4))
            axc.scatter(merged['turbidity_AU'], merged['OD'], label='Data')
            xs = np.array(axc.get_xlim())
            axc.plot(xs, slope*xs+intercept, '--', label=f'Fit (R²={r2:.2f})')
            axc.set(xlabel='Turbidity (AU)',ylabel='OD',title=f'Calibration - {proc}')
            formula = f'OD = {slope:.4f}×AU + {intercept:.4f}'
            axc.text(0.05,0.95,formula,transform=axc.transAxes,va='top')
            axc.legend(); plt.tight_layout()
            cal_def = f"Calibration_{proc}.png"
            cal_p,_ = QFileDialog.getSaveFileName(self,'Save Calibration Plot',cal_def,'*.png')
            if cal_p: fig2.savefig(cal_p)
            plt.show()

        except Exception as e:
            QMessageBox.critical(self,'Error',str(e))

    def _save_long(self):
        if not self.results:
            QMessageBox.warning(self,'Warning','Run calibration first.'); return
        full, _, _ = self.results
        proc = self.process_edit.text().strip()
        if not proc:
            QMessageBox.warning(self,'Warning','Enter a Process ID.'); return
        default = f"Turbidity_vs_OD_{proc}.csv"
        p,_ = QFileDialog.getSaveFileName(self,'Save Long Format',default,'*.csv;*.txt')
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
            QMessageBox.warning(self,'Warning','Run calibration first.'); return
        _, _, hourly = self.results
        proc = self.process_edit.text().strip()
        if not proc:
            QMessageBox.warning(self,'Warning','Enter a Process ID.'); return
        default = f"Turbidity_vs_OD_{proc}_hourly.csv"
        p,_ = QFileDialog.getSaveFileName(self,'Save Hourly Format',default,'*.csv;*.txt')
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
