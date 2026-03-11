import sys
import os
import re
import pandas as pd
import matplotlib.pyplot as plt
from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QFileDialog, QLabel,
    QTableWidget, QTableWidgetItem, QHeaderView, QLineEdit, QFormLayout
)
from PyQt6.QtCore import Qt

def normalize_col(col: str) -> str:
    return ''.join(ch for ch in col if ch.isalnum()).lower()

class DataManagementTool(QWidget):
    def __init__(self):
        super().__init__()
        self.df = None
        self.processed_df = None
        self.online_file = None
        self.current_process = None
        self.initUI()

    def initUI(self):
        self.setWindowTitle("Data Management Tool – Data Processing")
        self.setGeometry(100, 100, 900, 650)
        layout = QVBoxLayout()

        btnLayout = QHBoxLayout()
        self.loadButton = QPushButton("Load CSV File")
        self.loadButton.clicked.connect(self.loadFile)
        btnLayout.addWidget(self.loadButton)

        self.processButton = QPushButton("Process Data")
        self.processButton.clicked.connect(self.processData)
        btnLayout.addWidget(self.processButton)

        self.exportButton = QPushButton("Export Processed Data")
        self.exportButton.clicked.connect(self.exportData)
        btnLayout.addWidget(self.exportButton)

        self.clearButton = QPushButton("Clear Data")
        self.clearButton.clicked.connect(self.clearData)
        btnLayout.addWidget(self.clearButton)

        self.quitButton = QPushButton("Quit")
        self.quitButton.clicked.connect(QApplication.instance().quit)
        btnLayout.addWidget(self.quitButton)
        layout.addLayout(btnLayout)

        self.statusLabel = QLabel("No file loaded")
        layout.addWidget(self.statusLabel)

        self.tableWidget = QTableWidget()
        layout.addWidget(self.tableWidget)

        self.renamingLayout = QFormLayout()
        self.processInput = QLineEdit()
        self.renamingLayout.addRow("Process Name (optional):", self.processInput)
        layout.addLayout(self.renamingLayout)

        self.setLayout(layout)

    def loadFile(self):
        filePath, _ = QFileDialog.getOpenFileName(
            self, "Open CSV File", "", "CSV Files (*.csv);;All Files (*)"
        )
        if not filePath:
            return

        self.online_file = filePath
        self.statusLabel.setText(f"Loaded File: {filePath}")
        try:
            self.df = pd.read_csv(
                filePath,
                sep=';',
                decimal=',',
                engine='python',
                quotechar='"'
            )

            date_cols = [c for c in self.df.columns if normalize_col(c).startswith('datetime')]
            if date_cols:
                dt = date_cols[0]
                self.df.rename(columns={dt: 'Date Time'}, inplace=True)
                for extra in date_cols[1:]:
                    self.df.drop(columns=[extra], inplace=True)
                self.df['Date Time'] = pd.to_datetime(
                    self.df['Date Time'], infer_datetime_format=True, errors='coerce'
                )

            self.statusLabel.setText("File loaded. Preview raw data.")
            self.displayPreview(self.df.head(10))
        except Exception as e:
            self.statusLabel.setText(f"Error loading file: {e}")

    def displayPreview(self, preview_df):
        self.tableWidget.clear()
        self.tableWidget.setColumnCount(len(preview_df.columns))
        self.tableWidget.setHorizontalHeaderLabels(preview_df.columns)
        self.tableWidget.setRowCount(len(preview_df))
        for i, row in preview_df.iterrows():
            for j, cell in enumerate(row):
                self.tableWidget.setItem(i, j, QTableWidgetItem(str(cell)))
        self.tableWidget.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)

    def processData(self):
        if self.df is None:
            self.statusLabel.setText("No data loaded to process.")
            return

        manual = self.processInput.text().strip()
        if manual:
            proc_label = manual
        else:
            fname = os.path.basename(self.online_file or '')
            m = re.search(r'[Bb]ioreactor[_\s]?(\d+)', fname)
            proc_label = f"Bioreactor {m.group(1)}" if m else 'Process'
        self.current_process = proc_label

        # Pump renaming maps
        pump_base = {"Pump1": "Acid pump", "Pump2": "Base pump", "Pump3": "AF pump", "Pump4": "Feed pump"}
        pump_vol = {"Pump1": "Acid vol. pumped", "Pump2": "Base vol. pumped", "Pump3": "AF vol. pumped", "Pump4": "Feed vol. pumped"}

        mapping = {}
        for col in self.df.columns:
            if col == 'Date Time': continue
            parts = [s.strip() for s in col.split(',', 1)]
            var = parts[0]
            unit = parts[1] if len(parts) > 1 else None
            # handle pump variables
            if var in pump_base:
                var_name = pump_base[var]
            elif var.endswith('.Duration') and var.split('.')[0] in pump_vol:
                base = var.split('.')[0]
                var_name = pump_vol[base]
            else:
                var_name = var
            new_col = f"{self.current_process} - {var_name}"
            if unit:
                new_col += f" [{unit.strip('–').strip()}]"
            mapping[col] = new_col
        df2 = self.df.rename(columns=mapping)

        proc_cols = [c for c in df2.columns if c.startswith(f"{proc_label} -")]
        phase = next((c for c in proc_cols if 'Phase' in c), None)
        if not phase:
            self.statusLabel.setText("No phase column found.")
            return
        batch = df2.loc[df2[phase] == 'Batch', 'Date Time']
        if batch.empty:
            self.statusLabel.setText("No Batch event found.")
            return
        zero = batch.min()

        df_proc = df2[['Date Time'] + proc_cols].copy()
        df_proc['Time [h]'] = (df_proc['Date Time'] - zero).dt.total_seconds() / 3600.0
        df_proc = df_proc[df_proc['Time [h]'] >= 0]
        df_proc['Process'] = proc_label

        df_long = df_proc.melt(
            id_vars=['Time [h]', 'Process'],
            value_vars=proc_cols,
            var_name='Variable',
            value_name='Value'
        ).dropna(subset=['Value'])
        self.processed_df = df_long

        self.statusLabel.setText("Data processed to long format.")
        self.displayPreview(self.processed_df.head(10))

    def exportData(self):
        if self.processed_df is None:
            self.statusLabel.setText("No processed data to export.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export CSV", "", "CSV Files (*.csv)")
        if not path:
            return
        try:
            self.processed_df.to_csv(path, index=False)
            self.statusLabel.setText(f"Exported to: {path}")
        except Exception as e:
            self.statusLabel.setText(f"Error exporting: {e}")

    def clearData(self):
        self.df = None
        self.processed_df = None
        self.online_file = None
        self.current_process = None
        self.statusLabel.setText("Data cleared.")
        self.tableWidget.clear()

if __name__ == '__main__':
    app = QApplication(sys.argv)
    dark_stylesheet = """
    QWidget { background-color: #2b2b2b; color: #dcdcdc; }
    QPushButton { background-color: #3c3f41; color: #dcdcdc; padding: 5px; border: 1px solid #555; border-radius:4px; }
    QPushButton:hover { background-color: #4c5052; }
    QTableWidget, QLineEdit { background-color: #3c3f41; color: #dcdcdc; border:1px solid #555; }
    QHeaderView::section { background-color: #3c3f41; color: #dcdcdc; border:1px solid #555; }
    """
    app.setStyleSheet(dark_stylesheet)
    w = DataManagementTool()
    w.show()
    sys.exit(app.exec())
