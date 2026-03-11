import sys
import os
import re
import pandas as pd

from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QFileDialog, QLabel,
    QTableWidget, QTableWidgetItem, QHeaderView, QLineEdit, QFormLayout
)
from PyQt6.QtCore import Qt


def build_tidy_from_export(
    df: pd.DataFrame,
    process_name: str,
    time_name: str = "Time [h]",
) -> pd.DataFrame:
    """
    Convert sparse export with:
        - row 0: units
        - rows 1..: data
    into tidy long format:

        Time [h] | Process | Variable | Value | Source

    Prefix rules:
        OV_* -> offline
        PV_* -> online
        SP_* -> online
    """

    if df.empty:
        raise ValueError("DataFrame is empty.")

    # --- separate units row and data rows ---
    units_row = df.iloc[0]
    data = df.iloc[1:].copy()

    # Make sure time column exists
    if time_name not in data.columns:
        raise KeyError(
            f"Time column '{time_name}' not found. "
            f"Available names: {list(data.columns)}"
        )

    # Build metadata maps per column (except time)
    source_map = {}
    unit_map = {}
    varlabel_map = {}

    for col in data.columns:
        if col == time_name:
            continue

        base = str(col).strip()
        unit_val = units_row[col]
        unit_str = str(unit_val).strip() if pd.notna(unit_val) else ""

        # Determine source + clean variable name
        if base.startswith("OV_"):
            source = "offline"
            clean_name = base[len("OV_"):]
        elif base.startswith("PV_"):
            source = "online"
            clean_name = base[len("PV_"):]
        elif base.startswith("SP_"):
            source = "online"
            clean_name = base[len("SP_"):]
        else:
            source = "online"
            clean_name = base

        clean_name = clean_name.replace("_", " ")

        # Variable label including unit
        if unit_str:
            var_label = f"{clean_name} [{unit_str}]"
        else:
            var_label = clean_name

        full_var_label = f"{process_name} - {var_label}"

        source_map[col] = source
        unit_map[col] = unit_str
        varlabel_map[col] = full_var_label

    # --- melt to long format ---
    value_cols = [c for c in data.columns if c != time_name]

    long_df = data.melt(
        id_vars=[time_name],
        value_vars=value_cols,
        var_name="RawName",
        value_name="Value",
    )

    # Map metadata
    long_df["Source"] = long_df["RawName"].map(source_map).fillna("online")
    long_df["Variable"] = long_df["RawName"].map(varlabel_map).fillna(long_df["RawName"])
    long_df["Process"] = process_name

    # Convert to numeric
    long_df[time_name] = pd.to_numeric(long_df[time_name], errors="coerce")
    long_df["Value"] = pd.to_numeric(long_df["Value"], errors="coerce")

    # Drop rows with no value
    long_df = long_df.dropna(subset=["Value"])

    # Reorder columns
    tidy_df = long_df[[time_name, "Process", "Variable", "Value", "Source"]]

    # Sort for neatness
    tidy_df = tidy_df.sort_values(by=[time_name, "Variable"]).reset_index(drop=True)

    return tidy_df


class SparseExportTidyTool(QWidget):
    """
    GUI tool for tidying sparse export files (OV_/PV_/SP_ + units row).
    """

    def __init__(self):
        super().__init__()
        self.df = None             # raw DataFrame (header row + units + data)
        self.processed_df = None   # tidy long-format DataFrame
        self.input_file = None
        self.current_process = None
        self.initUI()

    def initUI(self):
        self.setWindowTitle("Data Management Tool – Sparse Export Tidy")
        self.setGeometry(100, 100, 900, 650)
        layout = QVBoxLayout()

        # --- Buttons row ---
        btnLayout = QHBoxLayout()

        self.loadButton = QPushButton("Load Export File")
        self.loadButton.clicked.connect(self.loadFile)
        btnLayout.addWidget(self.loadButton)

        self.processButton = QPushButton("Process to Tidy Format")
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

        # --- Status label ---
        self.statusLabel = QLabel("No file loaded")
        layout.addWidget(self.statusLabel)

        # --- Table preview ---
        self.tableWidget = QTableWidget()
        layout.addWidget(self.tableWidget)

        # --- Process name input ---
        self.renamingLayout = QFormLayout()
        self.processInput = QLineEdit()
        self.processInput.setPlaceholderText("e.g. ZHAW25-CW1301 (optional)")
        self.renamingLayout.addRow("Process Name (optional):", self.processInput)
        layout.addLayout(self.renamingLayout)

        self.setLayout(layout)

    # -------- File loading & preview --------

    def loadFile(self):
        filePath, _ = QFileDialog.getOpenFileName(
            self,
            "Open Export File",
            "",
            "Data files (*.csv *.tsv *.txt);;All Files (*)"
        )
        if not filePath:
            return

        self.input_file = filePath
        self.statusLabel.setText(f"Loaded File: {filePath}")

        try:
            # --- auto-detect separator from first line (semicolon vs tab) ---
            with open(filePath, "r", encoding="utf-8", errors="ignore") as f:
                first_line = f.readline()

            if first_line.count("\t") > first_line.count(";"):
                sep_guess = "\t"
            else:
                sep_guess = ";"

            # Read with single header row; units will be the first data row
            df = pd.read_csv(
                filePath,
                sep=sep_guess,
                header=0,          # only first row is header
                engine="python"
                # add decimal="," if needed
            )

            self.df = df
            self.processed_df = None

            self.statusLabel.setText(
                f"File loaded with separator '{sep_guess}'. Preview raw data (top 10 rows)."
            )
            self.displayPreview(self.df.head(10))

        except Exception as e:
            self.df = None
            self.statusLabel.setText(f"Error loading file: {e}")

    def displayPreview(self, preview_df: pd.DataFrame):
        """
        Show a small preview in the QTableWidget.
        """
        self.tableWidget.clear()

        if preview_df is None or preview_df.empty:
            self.tableWidget.setRowCount(0)
            self.tableWidget.setColumnCount(0)
            return

        cols = [str(c) for c in preview_df.columns]

        self.tableWidget.setColumnCount(len(cols))
        self.tableWidget.setHorizontalHeaderLabels(cols)
        self.tableWidget.setRowCount(len(preview_df))

        for i, (_, row) in enumerate(preview_df.iterrows()):
            for j, cell in enumerate(row):
                item = QTableWidgetItem(str(cell))
                self.tableWidget.setItem(i, j, item)

        self.tableWidget.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)

    # -------- Processing --------

    def processData(self):
        if self.df is None:
            self.statusLabel.setText("No data loaded to process.")
            return

        # Determine process label
        manual = self.processInput.text().strip()
        if manual:
            proc_label = manual
        else:
            # Try to infer something from filename (e.g. ZHAW25-CW1301 or Bioreactor 1)
            fname = os.path.basename(self.input_file or "")
            m_code = re.search(r"[A-Za-z0-9]+-[A-Za-z0-9]+", fname)
            if m_code:
                proc_label = m_code.group(0)
            else:
                m_bio = re.search(r"[Bb]ioreactor[_\s]?(\d+)", fname)
                proc_label = f"Bioreactor {m_bio.group(1)}" if m_bio else "Process"

        self.current_process = proc_label

        try:
            tidy = build_tidy_from_export(self.df, process_name=self.current_process)
            self.processed_df = tidy
            self.statusLabel.setText(
                f"Data processed to tidy long format for process '{self.current_process}'."
            )
            self.displayPreview(self.processed_df.head(10))
        except Exception as e:
            self.processed_df = None
            self.statusLabel.setText(f"Error processing data: {e}")

    # -------- Export & clear --------

    def exportData(self):
        if self.processed_df is None:
            self.statusLabel.setText("No processed data to export.")
            return

        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Tidy CSV",
            "",
            "CSV Files (*.csv);;All Files (*)"
        )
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
        self.input_file = None
        self.current_process = None
        self.statusLabel.setText("Data cleared.")
        self.tableWidget.clear()
        self.tableWidget.setRowCount(0)
        self.tableWidget.setColumnCount(0)


if __name__ == "__main__":
    app = QApplication(sys.argv)

    # Dark theme like your other tool
    dark_stylesheet = """
    QWidget { background-color: #2b2b2b; color: #dcdcdc; }
    QPushButton { background-color: #3c3f41; color: #dcdcdc; padding: 5px; border: 1px solid #555; border-radius:4px; }
    QPushButton:hover { background-color: #4c5052; }
    QTableWidget, QLineEdit { background-color: #3c3f41; color: #dcdcdc; border:1px solid #555; }
    QHeaderView::section { background-color: #3c3f41; color: #dcdcdc; border:1px solid #555; }
    """
    app.setStyleSheet(dark_stylesheet)

    w = SparseExportTidyTool()
    w.show()
    sys.exit(app.exec())
