import sys
import io
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
    QFileDialog, QLabel, QMessageBox, QTextEdit, QListWidget, QListWidgetItem, QLineEdit, QSizePolicy
)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPixmap, QImage
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# Global list of variables to exclude from data analysis.
EXCLUDE_VARIABLES = [
    "ACE form. Rate",
    "ACE form. Rate.1",
    "Acid flow rate [mL/h]",
    "Air flow [mL/min]",
    "Base flow rate [mL/h]",
    "CC measured",
    "CC pred",
    "CO2 flow [mL/min]",
    "Comments",
    "Condition 1",
    "Condition 2",
    "Date/time",
    "Dilution CC",
    "Feed#1 volume pumped [mL]",
    "Feed#2 volume pumped [mL]",
    "Glc feeded",
    "Glc uptake rate",
    "Glc uptake rate.1",
    "Inlet CO2%",
    "NH3 form. Rate",
    "NH3 form. Rate.1",
    "OD dilution",
    "OD measure",
    "OD pred",
    "Phase",
    "Sampling events",
    "Value Condition 1",
    "Value Condition 2",
    "td",
    "td.1"
]

class DataAnalysisTool(QWidget):
    def __init__(self):
        super().__init__()
        self.online_df = None
        self.offline_df = None
        self.integrated_df = None
        self.popup_window = None  # For separate visualization window
        self.initUI()
    
    def initUI(self):
        self.setWindowTitle("Bioprocess Data Analysis Tool")
        self.setGeometry(100, 100, 1200, 800)
        
        mainLayout = QVBoxLayout()
        
        # Top row: Data loading and clear data buttons.
        topLayout = QHBoxLayout()
        self.loadOnlineButton = QPushButton("Load Online Data")
        self.loadOnlineButton.clicked.connect(self.load_online_data)
        topLayout.addWidget(self.loadOnlineButton)
        
        self.loadOfflineButton = QPushButton("Load Offline Data")
        self.loadOfflineButton.clicked.connect(self.load_offline_data)
        topLayout.addWidget(self.loadOfflineButton)
        
        self.clearDataButton = QPushButton("Clear Data")
        self.clearDataButton.clicked.connect(self.clear_data)
        topLayout.addWidget(self.clearDataButton)
        
        mainLayout.addLayout(topLayout)
        
        # Files loaded label.
        self.filesLabel = QLabel("No data loaded")
        mainLayout.addWidget(self.filesLabel)
        
        # Process selection widget.
        procSelectLabel = QLabel("Select processes to analyze (leave unselected for all or for single-process PCA):")
        mainLayout.addWidget(procSelectLabel)
        self.procListWidget = QListWidget()
        self.procListWidget.setSelectionMode(QListWidget.SelectionMode.MultiSelection)
        mainLayout.addWidget(self.procListWidget)
        
        # Variable selection widget.
        varSelectLabel = QLabel("Select variables to analyze (leave unselected to use all):")
        mainLayout.addWidget(varSelectLabel)
        # Layout for variable search and selection buttons.
        varButtonsLayout = QHBoxLayout()
        self.varSearchField = QLineEdit()
        self.varSearchField.setPlaceholderText("Type to filter variables...")
        self.varSearchField.textChanged.connect(self.filter_variable_list)
        varButtonsLayout.addWidget(self.varSearchField)
        
        self.selectAllVarsButton = QPushButton("Select All")
        self.selectAllVarsButton.clicked.connect(self.select_all_variables)
        varButtonsLayout.addWidget(self.selectAllVarsButton)
        
        self.clearVarSelectionButton = QPushButton("Clear Selection")
        self.clearVarSelectionButton.clicked.connect(self.clear_variable_selection)
        varButtonsLayout.addWidget(self.clearVarSelectionButton)
        
        mainLayout.addLayout(varButtonsLayout)
        
        self.varListWidget = QListWidget()
        self.varListWidget.setSelectionMode(QListWidget.SelectionMode.MultiSelection)
        mainLayout.addWidget(self.varListWidget)
        
        # Analysis buttons.
        analysisLayout = QHBoxLayout()
        
        self.preprocessButton = QPushButton("Preprocessing & Quality Check")
        self.preprocessButton.clicked.connect(self.preprocess_quality_check)
        analysisLayout.addWidget(self.preprocessButton)
        
        self.edaButton = QPushButton("Exploratory Data Analysis")
        self.edaButton.clicked.connect(self.perform_eda)
        analysisLayout.addWidget(self.edaButton)
        
        # New PCA button for single-process analysis.
        self.pcaSingleButton = QPushButton("PCA (Single Process)")
        self.pcaSingleButton.clicked.connect(self.perform_pca_single_process)
        analysisLayout.addWidget(self.pcaSingleButton)
        
        self.clusteringButton = QPushButton("Clustering (Variables)")
        self.clusteringButton.clicked.connect(self.perform_clustering)
        analysisLayout.addWidget(self.clusteringButton)
        
        self.integrateButton = QPushButton("Integrate Online & Offline Data")
        self.integrateButton.clicked.connect(self.integrate_data)
        analysisLayout.addWidget(self.integrateButton)
        
        self.openVizButton = QPushButton("Open Visualization in New Window")
        self.openVizButton.clicked.connect(self.open_visualization_window)
        analysisLayout.addWidget(self.openVizButton)
        
        mainLayout.addLayout(analysisLayout)
        
        # Log area to display text output.
        self.logTextEdit = QTextEdit()
        self.logTextEdit.setReadOnly(True)
        mainLayout.addWidget(self.logTextEdit)
        
        # Embedded Matplotlib canvas for plots.
        self.fig, self.ax = plt.subplots(figsize=(10, 6))
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        mainLayout.addWidget(self.canvas)
        
        self.setLayout(mainLayout)
    
    def update_files_label(self):
        online_text = "Online Data Loaded" if self.online_df is not None else "No online data"
        offline_text = "Offline Data Loaded" if self.offline_df is not None else "No offline data"
        self.filesLabel.setText(f"{online_text} | {offline_text}")
        self.update_process_list()
        self.update_variable_list()
    
    def update_process_list(self):
        processes = set()
        if self.online_df is not None:
            processes.update(self.online_df["Process"].unique())
        if self.offline_df is not None:
            processes.update(self.offline_df["Process"].unique())
        self.procListWidget.clear()
        for proc in sorted(processes):
            item = QListWidgetItem(proc)
            item.setCheckState(Qt.CheckState.Unchecked)
            self.procListWidget.addItem(item)
    
    def update_variable_list(self):
        variables = set()
        if self.online_df is not None:
            variables.update(self.online_df["Base Variable"].unique())
        if self.offline_df is not None:
            variables.update(self.offline_df["Base Variable"].unique())
        # Exclude unwanted variables.
        variables = {var for var in variables if var not in EXCLUDE_VARIABLES}
        self.varListWidget.clear()
        for var in sorted(variables):
            item = QListWidgetItem(var)
            item.setCheckState(Qt.CheckState.Unchecked)
            self.varListWidget.addItem(item)
    
    def filter_variable_list(self):
        search_text = self.varSearchField.text().lower()
        for i in range(self.varListWidget.count()):
            item = self.varListWidget.item(i)
            item.setHidden(search_text not in item.text().lower())
    
    def select_all_variables(self):
        for i in range(self.varListWidget.count()):
            item = self.varListWidget.item(i)
            item.setCheckState(Qt.CheckState.Checked)
    
    def clear_variable_selection(self):
        for i in range(self.varListWidget.count()):
            item = self.varListWidget.item(i)
            item.setCheckState(Qt.CheckState.Unchecked)
    
    def get_selected_processes(self):
        selected = []
        for i in range(self.procListWidget.count()):
            item = self.procListWidget.item(i)
            if item.checkState() == Qt.CheckState.Checked:
                selected.append(item.text())
        return selected
    
    def get_selected_variables(self):
        selected = []
        for i in range(self.varListWidget.count()):
            item = self.varListWidget.item(i)
            if item.checkState() == Qt.CheckState.Checked:
                selected.append(item.text())
        return selected
    
    def load_online_data(self):
        files, _ = QFileDialog.getOpenFileNames(self, "Select Online CSV Files", "", "CSV Files (*.csv);;All Files (*)")
        if files:
            dfs = []
            for file in files:
                try:
                    df = pd.read_csv(file, sep=",", low_memory=False)
                    required = {"Time [h]", "Process", "Variable", "Value"}
                    if not required.issubset(df.columns):
                        raise ValueError(f"File {file} missing required columns.")
                    dfs.append(df)
                except Exception as e:
                    QMessageBox.warning(self, "Load Error", f"Error loading {file}:\n{e}")
            if dfs:
                self.online_df = pd.concat(dfs, ignore_index=True)
                self.online_df["Base Variable"] = self.online_df["Variable"].apply(
                    lambda v: v.split(" - ", 1)[1].strip() if " - " in v else v)
                self.logTextEdit.append("Online data loaded successfully.")
                self.update_files_label()
    
    def load_offline_data(self):
        files, _ = QFileDialog.getOpenFileNames(self, "Select Offline CSV Files", "", "CSV Files (*.csv);;All Files (*)")
        if files:
            dfs = []
            for file in files:
                try:
                    df = pd.read_csv(file, sep=",", low_memory=False, encoding="latin1")
                    required = {"Time [h]", "Process", "Variable", "Value"}
                    if not required.issubset(df.columns):
                        raise ValueError(f"File {file} missing required columns.")
                    df.dropna(subset=["Time [h]"], inplace=True)
                    dfs.append(df)
                except Exception as e:
                    QMessageBox.warning(self, "Load Error", f"Error loading {file}:\n{e}")
            if dfs:
                self.offline_df = pd.concat(dfs, ignore_index=True)
                self.offline_df["Base Variable"] = self.offline_df["Variable"].apply(
                    lambda v: v.split(" - ", 1)[1].strip() if " - " in v else v)
                self.logTextEdit.append("Offline data loaded successfully.")
                self.update_files_label()
    
    def clear_data(self):
        self.online_df = None
        self.offline_df = None
        self.integrated_df = None
        self.logTextEdit.append("Data cleared.")
        self.filesLabel.setText("No data loaded")
        self.procListWidget.clear()
        self.varListWidget.clear()
        self.fig.clf()
        self.canvas.draw()
    
    def preprocess_quality_check(self):
        report = ""
        if self.online_df is not None:
            report += "Online Data:\n" + str(self.online_df.describe(include="all")) + "\n"
            report += "Missing values:\n" + str(self.online_df.isnull().sum()) + "\n\n"
        if self.offline_df is not None:
            report += "Offline Data:\n" + str(self.offline_df.describe(include="all")) + "\n"
            report += "Missing values:\n" + str(self.offline_df.isnull().sum()) + "\n\n"
        if not report:
            QMessageBox.information(self, "Preprocessing", "No data loaded.")
            return
        self.logTextEdit.append("Preprocessing & Quality Check Report:\n" + report)
        self.fig.clf()
        ax = self.fig.add_subplot(111)
        ax.axis('off')
        ax.text(0.01, 0.99, report, verticalalignment='top', fontsize=8, wrap=True)
        self.canvas.draw()
    
    def perform_eda(self):
        if self.online_df is None and self.offline_df is None:
            QMessageBox.information(self, "EDA", "No data loaded.")
            return
        data_frames = []
        if self.online_df is not None:
            online = self.online_df.copy()
            online["Source"] = "Online"
            data_frames.append(online)
        if self.offline_df is not None:
            offline = self.offline_df.copy()
            offline["Source"] = "Offline"
            data_frames.append(offline)
        combined = pd.concat(data_frames, ignore_index=True)
        
        combined["Value"] = pd.to_numeric(combined["Value"], errors="coerce")
        
        selected_procs = self.get_selected_processes()
        if selected_procs:
            combined = combined[combined["Process"].isin(selected_procs)]
            self.logTextEdit.append("EDA: Filtering for processes: " + ", ".join(selected_procs))
        
        try:
            pivot_table = combined.pivot_table(index="Process", columns="Base Variable", values="Value", aggfunc='mean')
            pivot_table = pivot_table.apply(pd.to_numeric, errors='coerce')
        except Exception as e:
            QMessageBox.warning(self, "EDA", f"Error creating pivot table:\n{e}")
            return
        
        corr = pivot_table.corr()
        self.fig.clf()
        ax = self.fig.add_subplot(111)
        cax = ax.matshow(corr, cmap='coolwarm')
        self.fig.colorbar(cax)
        ax.set_xticks(range(len(corr.columns)))
        ax.set_yticks(range(len(corr.columns)))
        ax.set_xticklabels(corr.columns, rotation=90, fontsize=8)
        ax.set_yticklabels(corr.columns, fontsize=8)
        ax.set_title("Correlation Heatmap", pad=20)
        self.canvas.draw()
        self.logTextEdit.append("EDA: Correlation heatmap generated.")
    
    def perform_pca_single_process(self):
        """
        Perform PCA on a single process using timepoints from BOTH offline and online data.
        Rows are timepoints (from the "Time [h]" column) and columns are variables.
        A biplot is created with blue points for time samples (annotated with time)
        and red arrows showing variable loadings.
        """
        selected_procs = self.get_selected_processes()
        if len(selected_procs) != 1:
            QMessageBox.warning(self, "PCA", "Please select exactly one process for single-process PCA analysis.")
            return
        
        process = selected_procs[0]
        
        # We need at least one of the dataframes to be present
        if self.offline_df is None and self.online_df is None:
            QMessageBox.information(self, "PCA", "No data (online/offline) loaded.")
            return
        
        # Subset the data for this single process
        offline_data = pd.DataFrame()
        online_data = pd.DataFrame()
        if self.offline_df is not None:
            offline_data = self.offline_df[self.offline_df["Process"] == process].copy()
        if self.online_df is not None:
            online_data = self.online_df[self.online_df["Process"] == process].copy()
        
        # If you want to include only those online time points that have a matching offline time:
        if not offline_data.empty and not online_data.empty:
            offline_times = offline_data["Time [h]"].unique()
            # Keep only online rows whose time is in the offline time set
            online_data = online_data[online_data["Time [h]"].isin(offline_times)]
        
        # Combine offline and online for this process
        df = pd.concat([offline_data, online_data], ignore_index=True)
        
        # Exclude unwanted variables
        df = df[~df["Base Variable"].isin(EXCLUDE_VARIABLES)]
        
        # Convert Value to numeric
        df["Value"] = pd.to_numeric(df["Value"], errors="coerce")
        
        # Pivot table: rows = timepoints, columns = variables
        pivot_table = df.pivot_table(index="Time [h]", 
                                    columns="Base Variable", 
                                    values="Value", 
                                    aggfunc='mean')
        pivot_table = pivot_table.sort_index()
        
        # If variables are selected, use only those that are available
        selected_vars = self.get_selected_variables()
        if selected_vars:
            available_vars = list(set(selected_vars).intersection(set(pivot_table.columns)))
            if not available_vars:
                QMessageBox.warning(self, "PCA", 
                                    "None of the selected variables are available in the combined data for this process.")
                return
            pivot_table = pivot_table[available_vars]
            self.logTextEdit.append("PCA: Using selected variables: " + ", ".join(available_vars))
        
        # Drop rows (time points) that have missing values
        pivot_table = pivot_table.dropna()
        
        # Ensure we have at least 2 timepoints and 2 variables
        if pivot_table.shape[0] < 2 or pivot_table.shape[1] < 2:
            QMessageBox.warning(self, "PCA", 
                                "Not enough data for PCA (need >=2 timepoints and >=2 variables).")
            return
        
        # Scale data
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(pivot_table)
        
        # Perform PCA
        pca = PCA(n_components=2)
        try:
            scores = pca.fit_transform(X_scaled)
        except Exception as e:
            QMessageBox.warning(self, "PCA", f"Error performing PCA:\n{e}")
            return
        
        loadings = pca.components_.T
        explained_variance = pca.explained_variance_ratio_
        
        # Create biplot
        self.fig.clf()
        ax = self.fig.add_subplot(111)
        
        # Plot scores as blue points
        ax.scatter(scores[:, 0], scores[:, 1], color='blue', label='Time Points')
        for i, t in enumerate(pivot_table.index):
            ax.annotate(f"{t:.1f}", (scores[i, 0], scores[i, 1]), fontsize=8)
        
        # Plot loadings as red arrows
        scale_factor = np.max(np.abs(scores)) * 0.7
        for j, var in enumerate(pivot_table.columns):
            ax.arrow(0, 0, loadings[j, 0]*scale_factor, loadings[j, 1]*scale_factor,
                    color='red', width=0.005, head_width=0.05)
            ax.text(loadings[j, 0]*scale_factor*1.1, loadings[j, 1]*scale_factor*1.1, var,
                    color='red', fontsize=8)
        
        ax.set_xlabel(f"PC1 ({explained_variance[0]*100:.1f}%)")
        ax.set_ylabel(f"PC2 ({explained_variance[1]*100:.1f}%)")
        ax.set_title(f"PCA Biplot for Process {process} (Online + Offline)")
        self.canvas.draw()
        
        self.logTextEdit.append(
            f"PCA performed on process {process} with {pivot_table.shape[0]} timepoints "
            f"and {pivot_table.shape[1]} variables (offline + online)."
        )

    
    def perform_clustering(self):
        """
        Perform K-Means clustering on the variables (using a pivot table with Base Variable as rows
        and Process as columns) from the combined data.
        """
        if self.online_df is None and self.offline_df is None:
            QMessageBox.information(self, "Clustering", "No data loaded.")
            return
        data_frames = []
        if self.online_df is not None:
            online = self.online_df.copy()
            online["Source"] = "Online"
            data_frames.append(online)
        if self.offline_df is not None:
            offline = self.offline_df.copy()
            offline["Source"] = "Offline"
            data_frames.append(offline)
        combined = pd.concat(data_frames, ignore_index=True)
        
        combined["Value"] = pd.to_numeric(combined["Value"], errors="coerce")
        
        selected_procs = self.get_selected_processes()
        if selected_procs:
            combined = combined[combined["Process"].isin(selected_procs)]
            self.logTextEdit.append("Clustering: Filtering for processes: " + ", ".join(selected_procs))
        
        try:
            pivot_table = combined.pivot_table(index="Base Variable", columns="Process", values="Value", aggfunc='mean')
            pivot_table = pivot_table.apply(pd.to_numeric, errors='coerce')
            pivot_table = pivot_table.loc[~pivot_table.index.isin(EXCLUDE_VARIABLES)]
            pivot_table = pivot_table.dropna()
        except Exception as e:
            QMessageBox.warning(self, "Clustering", f"Error creating pivot table:\n{e}")
            return
        
        if pivot_table.empty:
            QMessageBox.information(self, "Clustering", "Pivot table is empty after dropping missing values.")
            return
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(pivot_table)
        pca = PCA(n_components=2)
        pca_components = pca.fit_transform(X_scaled)
        
        n_clusters = 2  # Default; could be parameterized
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        clusters = kmeans.fit_predict(X_scaled)
        
        self.fig.clf()
        ax = self.fig.add_subplot(111)
        scatter = ax.scatter(pca_components[:, 0], pca_components[:, 1], c=clusters, cmap='viridis')
        for i, var in enumerate(pivot_table.index):
            ax.annotate(var, (pca_components[i, 0], pca_components[i, 1]), fontsize=8)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.set_title("K-Means Clustering on Variables (PCA Projection)")
        self.canvas.draw()
        self.logTextEdit.append("Clustering performed. Clusters: " + str(np.unique(clusters)))
    
    def integrate_data(self):
        if self.online_df is None and self.offline_df is None:
            QMessageBox.information(self, "Integration", "No data loaded.")
            return
        data_frames = []
        if self.online_df is not None:
            online = self.online_df.copy()
            online["Source"] = "Online"
            data_frames.append(online)
        if self.offline_df is not None:
            offline = self.offline_df.copy()
            offline["Source"] = "Offline"
            data_frames.append(offline)
        self.integrated_df = pd.concat(data_frames, ignore_index=True)
        self.logTextEdit.append("Data integrated. Total records: " + str(len(self.integrated_df)))
        
        if 'Base Variable' in self.integrated_df.columns:
            variable = self.integrated_df["Base Variable"].unique()[0]
            df_subset = self.integrated_df[self.integrated_df["Base Variable"] == variable]
            self.fig.clf()
            ax = self.fig.add_subplot(111)
            sources = df_subset["Source"].unique()
            data_to_plot = [pd.to_numeric(df_subset[df_subset["Source"] == s]["Value"], errors='coerce').dropna() for s in sources]
            ax.boxplot(data_to_plot, labels=sources)
            ax.set_title(f"Distribution of {variable} by Source")
            ax.set_ylabel(variable)
            self.canvas.draw()
            self.logTextEdit.append(f"Integrated data: Boxplot generated for {variable}.")
        else:
            QMessageBox.information(self, "Integration", "No 'Base Variable' column found in integrated data.")
    
    def open_visualization_window(self):
        buf = io.BytesIO()
        self.fig.savefig(buf, format="png")
        buf.seek(0)
        image = QImage.fromData(buf.getvalue())
        pixmap = QPixmap.fromImage(image)
        
        self.popup_window = QWidget()
        self.popup_window.setWindowTitle("Visualization - Separate Window")
        layout = QVBoxLayout()
        label = QLabel()
        label.setPixmap(pixmap)
        layout.addWidget(label)
        self.popup_window.setLayout(layout)
        self.popup_window.resize(pixmap.width(), pixmap.height())
        self.popup_window.show()
        self.logTextEdit.append("Opened visualization in a separate window.")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = DataAnalysisTool()
    window.show()
    sys.exit(app.exec())
