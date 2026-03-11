import sys
import pandas as pd
import matplotlib.pyplot as plt  # Optional: if you want to preview plots
from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QFileDialog, QLabel,
    QTableWidget, QTableWidgetItem, QHeaderView, QLineEdit, QFormLayout
)
from PyQt6.QtCore import Qt

def normalize_col(col: str) -> str:
    """Return a lower-case version of the column name with non-alphanumeric characters removed."""
    return ''.join(ch for ch in col if ch.isalnum()).lower()

class OfflineDataTidyingTool(QWidget):
    def __init__(self):
        super().__init__()
        self.df_offline = None          # Raw offline data (wide format)
        self.proc_offline = None        # Processed offline data (long format)
        self.offline_files = []
        self.initUI()

    def initUI(self):
        self.setWindowTitle("Offline Data Tidying Tool")
        self.setGeometry(100, 100, 1000, 600)
        layout = QVBoxLayout()

        # Top row: Load Offline Files, Process Data, Export Data, Clear, Quit
        btnLayout = QHBoxLayout()
        self.loadButton = QPushButton("Load Offline CSV Files")
        self.loadButton.clicked.connect(self.loadFiles)
        btnLayout.addWidget(self.loadButton)
        self.processButton = QPushButton("Process Offline Data")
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

        # Process name input
        self.processInput = QLineEdit()
        self.processInput.setPlaceholderText("Enter process name/number (e.g., Offline1)")
        layout.addWidget(self.processInput)

        # Status label
        self.statusLabel = QLabel("No data loaded")
        layout.addWidget(self.statusLabel)

        # Data preview table
        self.tableWidget = QTableWidget()
        layout.addWidget(self.tableWidget)

        self.setLayout(layout)

    def loadFiles(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "Select Offline Data CSV Files", "", "CSV Files (*.csv);;All Files (*)"
        )
        if files:
            self.offline_files = files
            dfs = []
            for file in files:
                try:
                    df = pd.read_csv(file, sep=None, engine='python', quotechar='"', encoding='latin1')
                    if "Time [h]" not in df.columns:
                        raise ValueError("Each offline file must contain a 'Time [h]' column.")
                    df = df.dropna(subset=["Time [h]"])
                    dfs.append(df)
                except Exception as e:
                    self.statusLabel.setText(f"Error loading file {file}: {e}")
                    print(f"Error loading file {file}: {e}")
            if dfs:
                self.df_offline = pd.concat(dfs, ignore_index=True)
                self.statusLabel.setText(f"Loaded {len(self.offline_files)} offline file(s).")
                self.previewData(self.df_offline.head(10))

    def processData(self):
        if self.df_offline is None:
            self.statusLabel.setText("Load offline data first.")
            return
        proc_name = self.processInput.text().strip()
        if not proc_name:
            self.statusLabel.setText("Please enter a process name/number for offline data.")
            return
        # Rename all columns except "Time [h]" by adding the process prefix.
        renamed = {col: f"{proc_name} - {col}" for col in self.df_offline.columns if col != "Time [h]"}
        df_renamed = self.df_offline.rename(columns=renamed)
        # Convert to long format using melt.
        id_vars = ["Time [h]"]
        df_long = pd.melt(df_renamed, id_vars=id_vars, var_name="Variable", value_name="Value")
        # Add a Process column.
        df_long["Process"] = proc_name
        self.proc_offline = df_long
        self.statusLabel.setText("Offline data processed into long format.")
        self.previewData(df_long.head(10))


    def previewData(self, df_preview):
        if df_preview is not None:
            self.tableWidget.clear()
            self.tableWidget.setColumnCount(len(df_preview.columns))
            self.tableWidget.setHorizontalHeaderLabels(df_preview.columns)
            self.tableWidget.setRowCount(len(df_preview))
            for i, row in df_preview.iterrows():
                for j, cell in enumerate(row):
                    self.tableWidget.setItem(i, j, QTableWidgetItem(str(cell)))
            self.tableWidget.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)

    def exportData(self):
        if self.proc_offline is None:
            self.statusLabel.setText("No processed offline data to export.")
            return
        filePath, _ = QFileDialog.getSaveFileName(
            self, "Export Processed Offline Data CSV File", "", "CSV Files (*.csv);;All Files (*)"
        )
        if filePath:
            try:
                self.proc_offline.to_csv(filePath, index=False, sep=",", quotechar='"')
                self.statusLabel.setText(f"Processed offline data exported to: {filePath}")
            except Exception as e:
                self.statusLabel.setText(f"Error exporting data: {e}")

    def clearData(self):
        self.df_offline = None
        self.proc_offline = None
        self.offline_files = []
        self.statusLabel.setText("Data cleared. Load new files.")
        self.tableWidget.clear()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    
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
    
    window = OfflineDataTidyingTool()
    window.show()
    sys.exit(app.exec())
