import sys
import pandas as pd
import matplotlib.pyplot as plt
from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QFileDialog, QLabel,
    QTableWidget, QTableWidgetItem, QHeaderView, QLineEdit, QFormLayout
)
from PyQt6.QtCore import Qt

def normalize_col(col: str) -> str:
    """Normalize a column name by removing non-alphanumeric characters and converting to lowercase."""
    return ''.join(ch for ch in col if ch.isalnum()).lower()

class DataManagementTool(QWidget):
    def __init__(self):
        super().__init__()
        self.df = None                   # Original loaded online data (wide format)
        self.processed_df = None         # Final processed (aligned, long-format) data
        self.online_file = None          # Path of the loaded file
        self.renaming_map = {}           # Mapping for process renaming (e.g., {"Bioreactor 1": "Process1"})
        self.initUI()

    def initUI(self):
        self.setWindowTitle("Data Management Tool – Data Processing")
        self.setGeometry(100, 100, 900, 650)
        layout = QVBoxLayout()

        # Top buttons: Load, Process, Export, Clear, Quit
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

        # Status label for file and messages.
        self.statusLabel = QLabel("No file loaded")
        layout.addWidget(self.statusLabel)

        # Data preview table for processed data
        self.tableWidget = QTableWidget()
        layout.addWidget(self.tableWidget)

        # Renaming input fields (for processes)
        self.renamingLayout = QFormLayout()
        self.renamingInputs = {}
        for i in range(1, 5):
            line_edit = QLineEdit()
            self.renamingInputs[i] = line_edit
            self.renamingLayout.addRow(f"Bioreactor {i} -> Process Name:", line_edit)
        layout.addLayout(self.renamingLayout)

        self.setLayout(layout)

    def loadFile(self):
        filePath, _ = QFileDialog.getOpenFileName(
            self, "Open CSV File (Online Data)", "", "CSV Files (*.csv);;All Files (*)"
        )
        if filePath:
            self.online_file = filePath
            self.statusLabel.setText(f"Loaded File: {filePath}")
            try:
                # Auto-detect delimiter.
                self.df = pd.read_csv(filePath, sep=None, engine='python', quotechar='"')
                # Ensure there is a "Date Time" column.
                if "Date Time" not in self.df.columns:
                    for col in self.df.columns:
                        if normalize_col(col) == "datetime":
                            self.df.rename(columns={col: "Date Time"}, inplace=True)
                            break
                # Convert "Date Time" column.
                self.df["Date Time"] = pd.to_datetime(self.df["Date Time"], infer_datetime_format=True, errors='coerce')
                self.df.dropna(subset=["Date Time"], inplace=True)
                self.statusLabel.setText("File loaded successfully.")
                self.displayPreview(self.df.head(100))
            except Exception as e:
                self.statusLabel.setText(f"Error loading file: {e}")

    def displayPreview(self, preview_df):
        """Display preview (first 10 rows) of a DataFrame in the table."""
        if preview_df is not None:
            self.tableWidget.clear()
            self.tableWidget.setColumnCount(len(preview_df.columns))
            self.tableWidget.setHorizontalHeaderLabels(preview_df.columns)
            self.tableWidget.setRowCount(len(preview_df))
            for i, row in preview_df.iterrows():
                for j, cell in enumerate(row):
                    self.tableWidget.setItem(i, j, QTableWidgetItem(str(cell)))
            self.tableWidget.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)

    def processData(self):
        """
        Process the loaded online data:
         1. Apply renaming from input fields.
         2. For each bioreactor, compute a process-specific aligned time column based on the first "Batch phase" event.
         3. Remove rows with negative time.
         4. Melt the data to long format with columns: "Time [h]", "Process", "Variable", "Value".
        """
        if self.df is None:
            self.statusLabel.setText("No data loaded to process.")
            return

        # 1. Apply renaming (if provided).
        for i in range(1, 5):
            proc = f"Bioreactor {i}"
            new_name = self.renamingInputs[i].text().strip()
            if new_name:
                self.renaming_map[proc] = new_name
        # Also, update column names accordingly.
        self.df.columns = [self.renameColumn(col) for col in self.df.columns]

        # 2. Process each bioreactor.
        processes = ["Bioreactor 1", "Bioreactor 2", "Bioreactor 3", "Bioreactor 4"]
        aligned_list = []
        for proc in processes:
            # Use renamed process if available.
            proc_name = self.renaming_map.get(proc, proc)
            # Find columns for this process (those starting with either the original or renamed process string, followed by " -").
            proc_cols = [col for col in self.df.columns if col.startswith(proc + " -") or col.startswith(proc_name + " -")]
            if not proc_cols:
                continue
            # Expect a phase column containing "Phase" for this process.
            phase_col = None
            for col in proc_cols:
                if "Phase" in col:
                    phase_col = col
                    break
            if phase_col is None:
                continue
            # Find the first occurrence of "Batch phase" in the phase column.
            batch_times = self.df.loc[self.df[phase_col] == "Batch phase", "Date Time"]
            if batch_times.empty:
                continue
            zero_time = batch_times.min()
            df_proc = self.df[["Date Time"] + proc_cols].copy()
            # Compute aligned time in hours.
            df_proc["Time [h]"] = (df_proc["Date Time"] - zero_time).dt.total_seconds() / 3600.0
            # Discard rows with negative time.
            df_proc = df_proc[df_proc["Time [h]"] >= 0]
            if df_proc.empty:
                continue
            df_proc["Process"] = proc_name
            # Melt the dataframe: id_vars = ["Time [h]", "Process"], value_vars = other columns.
            value_vars = [col for col in proc_cols if col not in {"Date Time", "Time [h]"}]
            df_long = df_proc.melt(id_vars=["Time [h]", "Process"], value_vars=value_vars,
                                   var_name="Variable", value_name="Value")
            df_long = df_long.dropna(subset=["Value"])
            aligned_list.append(df_long)
        if aligned_list:
            self.processed_df = pd.concat(aligned_list, ignore_index=True)
            self.statusLabel.setText("Data processed successfully.")
            self.displayPreview(self.processed_df.head(1000))
        else:
            self.statusLabel.setText("Processing failed: Check bioreactor columns and 'Batch Phase' events.")

    def renameColumn(self, column_name: str) -> str:
        """Apply unit corrections and renaming mapping to a column name."""
        unit_map = {
            "Stir speed": "Stir speed [rpm]",
            "DO": "DO [%]",
            "volume pumped": "volume pumped [mL]",
            "flow rate": "flow rate [mL/h]",
            "Air flow": "Air flow [mL/min]",
            "O2 flow": "O2 flow [mL/min]",
            "gas flow": "gas flow [mL/min]",
            "Temperature": "Temperature [°C]",
            "Volume": "Volume [mL]"
        }
        for key, value in unit_map.items():
            if key in column_name and value not in column_name:
                column_name = column_name.replace(key, value)
        for proc, new_name in self.renaming_map.items():
            if proc in column_name:
                column_name = column_name.replace(proc, new_name)
        return column_name

    def exportData(self):
        """
        Export the processed (aligned, long-format) data to a CSV file.
        The exported file contains columns: "Time [h]", "Process", "Variable", "Value".
        """
        if self.processed_df is None:
            self.statusLabel.setText("No processed data to export.")
            return
        filePath, _ = QFileDialog.getSaveFileName(
            self, "Export Processed Data CSV File", "", "CSV Files (*.csv);;All Files (*)"
        )
        if filePath:
            try:
                self.processed_df.to_csv(filePath, index=False, sep=",", quotechar='"')
                self.statusLabel.setText(f"Processed data exported to: {filePath}")
            except Exception as e:
                self.statusLabel.setText(f"Error exporting data: {e}")

    def clearData(self):
        self.df = None
        self.processed_df = None
        self.online_file = None
        self.statusLabel.setText("Data cleared. Load a new file.")
        self.tableWidget.clear()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    
    # Set dark mode theme for the main UI.
    dark_stylesheet = """
    QWidget {
        background-color: #2b2b2b;
        color: #dcdcdc;
    }
    QPushButton {
        background-color: #3c3f41;
        border: 1px solid #555555;
        border-radius: 4px;
        padding: 5px;
    }
    QPushButton:hover {
        background-color: #4c5052;
    }
    QLineEdit, QTableWidget {
        background-color: #3c3f41;
        color: #dcdcdc;
        border: 1px solid #555555;
    }
    QHeaderView::section {
        background-color: #3c3f41;
        color: #dcdcdc;
        padding: 4px;
        border: 1px solid #555555;
    }
    """
    app.setStyleSheet(dark_stylesheet)
    
    window = DataManagementTool()
    window.show()
    sys.exit(app.exec())
