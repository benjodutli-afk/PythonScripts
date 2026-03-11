import sys
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from mpl_toolkits.axes_grid1 import host_subplot
import mpl_toolkits.axisartist as AA
from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QFileDialog,
    QLabel, QLineEdit, QListWidget, QListWidgetItem, QSizePolicy, QGridLayout
)
from PyQt6.QtCore import Qt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas

############################################
# Global function: assign each process a unique color.
# We use the tab10 (or tab20) colormap.
############################################
def get_global_proc_color_map(processes):
    cmap = plt.cm.tab10 if len(processes) <= 10 else plt.cm.tab20
    color_map = {}
    for i, proc in enumerate(sorted(processes)):
        frac = i / max(len(processes) - 1, 1)
        color_map[proc] = cmap(frac)
    return color_map

############################################
# Pre-defined styles for variables:
# For online data: different linestyles.
# For offline data: different markers.
############################################
online_linestyles = ["-", "--", "-.", ":"]
offline_markers = ["o", "s", "^", "D", "v", "x", "*", "p"]

############################################
# Main GUI class with embedded preview and full plot option.
############################################
class DataVisualizationComparisonTool(QWidget):
    def __init__(self):
        super().__init__()
        self.online_df = None    # Expected columns: "Time [h]", "Process", "Variable", "Value"
        self.offline_df = None   # Same structure
        self.online_files = []
        self.offline_files = []
        self.all_base_vars = []  # "Base Variable" (extracted from "Variable")
        self.all_processes = []  # Unique process names
        self.var_check_state = {}
        self.proc_check_state = {}
        self.initUI()

    def initUI(self):
        self.setWindowTitle("Matplotlib Multi-Y-Axis Visualization")
        self.setGeometry(100, 100, 1200, 800)
        mainLayout = QVBoxLayout()

        # Top row: Load Online, Load Offline, Clear Data, Quit.
        topBtnLayout = QHBoxLayout()
        self.loadOnlineButton = QPushButton("Load Online Data Files")
        self.loadOnlineButton.clicked.connect(self.loadOnlineData)
        topBtnLayout.addWidget(self.loadOnlineButton)
        self.loadOfflineButton = QPushButton("Load Offline Data Files")
        self.loadOfflineButton.clicked.connect(self.loadOfflineData)
        topBtnLayout.addWidget(self.loadOfflineButton)
        self.clearDataButton = QPushButton("Clear Data")
        self.clearDataButton.clicked.connect(self.clearData)
        topBtnLayout.addWidget(self.clearDataButton)
        self.quitButton = QPushButton("Quit")
        self.quitButton.clicked.connect(QApplication.instance().quit)
        topBtnLayout.addWidget(self.quitButton)
        mainLayout.addLayout(topBtnLayout)

        # Files loaded label.
        self.filesLabel = QLabel("No data loaded")
        mainLayout.addWidget(self.filesLabel)

        # Grid layout for selection panels.
        grid = QGridLayout()

        # Variable selection panel.
        varPanel = QVBoxLayout()
        varLabel = QLabel("Select Variables (Base Variables):")
        varPanel.addWidget(varLabel)
        self.varSearchLineEdit = QLineEdit()
        self.varSearchLineEdit.setPlaceholderText("Search variables...")
        self.varSearchLineEdit.textChanged.connect(self.filterVarList)
        varPanel.addWidget(self.varSearchLineEdit)
        self.varListWidget = QListWidget()
        self.varListWidget.itemChanged.connect(self.onVarItemChanged)
        varPanel.addWidget(self.varListWidget)
        # Buttons for variables.
        varBtnLayout = QHBoxLayout()
        self.selectAllVarsButton = QPushButton("Select All")
        self.selectAllVarsButton.clicked.connect(self.selectAllVars)
        varBtnLayout.addWidget(self.selectAllVarsButton)
        self.clearVarsButton = QPushButton("Clear Selection")
        self.clearVarsButton.clicked.connect(self.clearVars)
        varBtnLayout.addWidget(self.clearVarsButton)
        varPanel.addLayout(varBtnLayout)
        grid.addLayout(varPanel, 0, 0)

        # Process selection panel.
        procPanel = QVBoxLayout()
        procLabel = QLabel("Select Processes:")
        procPanel.addWidget(procLabel)
        self.procSearchLineEdit = QLineEdit()
        self.procSearchLineEdit.setPlaceholderText("Search processes...")
        self.procSearchLineEdit.textChanged.connect(self.filterProcList)
        procPanel.addWidget(self.procSearchLineEdit)
        self.procListWidget = QListWidget()
        self.procListWidget.itemChanged.connect(self.onProcItemChanged)
        procPanel.addWidget(self.procListWidget)
        # Buttons for processes.
        procBtnLayout = QHBoxLayout()
        self.selectAllProcsButton = QPushButton("Select All")
        self.selectAllProcsButton.clicked.connect(self.selectAllProcs)
        procBtnLayout.addWidget(self.selectAllProcsButton)
        self.clearProcsButton = QPushButton("Clear Selection")
        self.clearProcsButton.clicked.connect(self.clearProcs)
        procBtnLayout.addWidget(self.clearProcsButton)
        procPanel.addLayout(procBtnLayout)
        grid.addLayout(procPanel, 0, 1)

        mainLayout.addLayout(grid)

        # Plot and preview buttons.
        btnLayout = QHBoxLayout()
        self.updatePreviewButton = QPushButton("Update Preview")
        self.updatePreviewButton.clicked.connect(self.updatePreview)
        btnLayout.addWidget(self.updatePreviewButton)
        self.fullPlotButton = QPushButton("Create Full Plot")
        self.fullPlotButton.clicked.connect(self.createFullPlot)
        btnLayout.addWidget(self.fullPlotButton)
        mainLayout.addLayout(btnLayout)

        # Embedded Matplotlib canvas for preview.
        self.fig, self.ax = plt.subplots(figsize=(10, 6))
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.canvas.updateGeometry()
        mainLayout.addWidget(self.canvas)

        self.setLayout(mainLayout)

    ############################################
    # Data Loading Functions
    ############################################
    def loadOnlineData(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "Select Online CSV Files", "", "CSV Files (*.csv);;All Files (*)"
        )
        if files:
            self.online_files = files
            dfs = []
            for file in files:
                try:
                    df = pd.read_csv(file, sep=",", low_memory=False)
                    required = {"Time [h]", "Process", "Variable", "Value"}
                    if not required.issubset(set(df.columns)):
                        raise ValueError(f"File {file} missing required columns.")
                    dfs.append(df)
                except Exception as e:
                    print(f"Error loading {file}: {e}")
            if dfs:
                self.online_df = pd.concat(dfs, ignore_index=True)
                # Create a new column "Base Variable" by extracting text after " - "
                self.online_df["Base Variable"] = self.online_df["Variable"].apply(
                    lambda v: v.split(" - ", 1)[1].strip() if " - " in v else v)
                self.updateFilesLabel()
                self.updateSelections()

    def loadOfflineData(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "Select Offline CSV Files", "", "CSV Files (*.csv);;All Files (*)"
        )
        if files:
            self.offline_files = files
            dfs = []
            for file in files:
                try:
                    df = pd.read_csv(file, sep=",", low_memory=False, encoding="latin1")
                    required = {"Time [h]", "Process", "Variable", "Value"}
                    if not required.issubset(set(df.columns)):
                        raise ValueError(f"File {file} missing required columns.")
                    df.dropna(subset=["Time [h]"], inplace=True)
                    dfs.append(df)
                except Exception as e:
                    print(f"Error loading {file}: {e}")
            if dfs:
                self.offline_df = pd.concat(dfs, ignore_index=True)
                self.offline_df["Base Variable"] = self.offline_df["Variable"].apply(
                    lambda v: v.split(" - ", 1)[1].strip() if " - " in v else v)
                self.updateFilesLabel()
                self.updateSelections()

    def updateFilesLabel(self):
        online_text = "Online Files:\n" + "\n".join(self.online_files) if self.online_files else "No online files loaded"
        offline_text = "Offline Files:\n" + "\n".join(self.offline_files) if self.offline_files else "No offline files loaded"
        self.filesLabel.setText(online_text + "\n\n" + offline_text)

    def updateSelections(self):
        vars_online = set()
        procs_online = set()
        if self.online_df is not None:
            vars_online = set(self.online_df["Base Variable"].unique())
            procs_online = set(self.online_df["Process"].unique())
        vars_offline = set()
        procs_offline = set()
        if self.offline_df is not None:
            vars_offline = set(self.offline_df["Base Variable"].unique())
            procs_offline = set(self.offline_df["Process"].unique())
        all_vars = sorted(list(vars_online.union(vars_offline)))
        all_procs = sorted(list(procs_online.union(procs_offline)))
        self.all_base_vars = all_vars
        self.all_processes = all_procs

        self.varListWidget.clear()
        self.var_check_state = {}
        for var in all_vars:
            item = QListWidgetItem(var)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked)
            self.varListWidget.addItem(item)
            self.var_check_state[var] = False

        self.procListWidget.clear()
        self.proc_check_state = {}
        for proc in all_procs:
            item = QListWidgetItem(proc)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked)
            self.procListWidget.addItem(item)
            self.proc_check_state[proc] = False

    def filterVarList(self):
        search_text = self.varSearchLineEdit.text().lower()
        for i in range(self.varListWidget.count()):
            item = self.varListWidget.item(i)
            item.setHidden(search_text not in item.text().lower())

    def filterProcList(self):
        search_text = self.procSearchLineEdit.text().lower()
        for i in range(self.procListWidget.count()):
            item = self.procListWidget.item(i)
            item.setHidden(search_text not in item.text().lower())

    def onVarItemChanged(self, item: QListWidgetItem):
        self.var_check_state[item.text()] = (item.checkState() == Qt.CheckState.Checked)

    def onProcItemChanged(self, item: QListWidgetItem):
        self.proc_check_state[item.text()] = (item.checkState() == Qt.CheckState.Checked)

    def selectAllVars(self):
        for i in range(self.varListWidget.count()):
            item = self.varListWidget.item(i)
            item.setCheckState(Qt.CheckState.Checked)
            self.var_check_state[item.text()] = True

    def clearVars(self):
        for i in range(self.varListWidget.count()):
            item = self.varListWidget.item(i)
            item.setCheckState(Qt.CheckState.Unchecked)
            self.var_check_state[item.text()] = False

    def selectAllProcs(self):
        for i in range(self.procListWidget.count()):
            item = self.procListWidget.item(i)
            item.setCheckState(Qt.CheckState.Checked)
            self.proc_check_state[item.text()] = True

    def clearProcs(self):
        for i in range(self.procListWidget.count()):
            item = self.procListWidget.item(i)
            item.setCheckState(Qt.CheckState.Unchecked)
            self.proc_check_state[item.text()] = False

    def clearData(self):
        self.online_df = None
        self.offline_df = None
        self.online_files = []
        self.offline_files = []
        self.var_check_state = {}
        self.proc_check_state = {}
        self.varListWidget.clear()
        self.procListWidget.clear()
        self.filesLabel.setText("Data cleared. Load new files.")
        # Clear preview canvas.
        self.fig.clf()
        self.canvas.draw()

    def plotSelectedData(self):
        if self.online_df is None and self.offline_df is None:
            self.filesLabel.setText("No data to plot.")
            return None

        sel_vars = sorted([v for v, chk in self.var_check_state.items() if chk])
        sel_procs = sorted([p for p, chk in self.proc_check_state.items() if chk])
        if not sel_vars:
            self.filesLabel.setText("No variables selected.")
            return None
        if not sel_procs:
            self.filesLabel.setText("No processes selected.")
            return None

        # Create a global process color map (each process gets its own color).
        proc_color_map = get_global_proc_color_map(sel_procs)

        # For each variable, assign a unique online linestyle and offline marker.
        online_style = lambda i: online_linestyles[i % len(online_linestyles)]
        offline_marker = lambda i: offline_markers[i % len(offline_markers)]

        # Create host subplot with multiple overlaid y-axes.
        fig = plt.figure(figsize=(10,6))
        host = host_subplot(111, axes_class=AA.Axes)
        plt.subplots_adjust(right=0.75)

        parasite_axes = []
        for i in range(1, len(sel_vars)):
            par = host.twinx()
            offset = 60 * i
            new_fixed_axis = par.get_grid_helper().new_fixed_axis
            par.axis["right"] = new_fixed_axis(loc="right", axes=par, offset=(offset, 0))
            par.axis["right"].toggle(all=True)
            parasite_axes.append(par)
        axes = [host] + parasite_axes

        # Plot each variable (each on its own y-axis).
        for i, var in enumerate(sel_vars):
            ax = axes[i]
            ax.set_ylabel(var, fontsize=12)
            if i == 0:
                host.set_xlabel("Time [h]", fontsize=12)
            # Use variable-specific styles.
            var_online_style = online_style(i)
            var_offline_marker = offline_marker(i)
            # For each process, plot online and offline data.
            for proc in sel_procs:
                legend_key = f"{var} - {proc}"
                # Use the global process color.
                color = proc_color_map.get(proc, "black")
                sub_online = self.online_df[(self.online_df["Base Variable"] == var) & (self.online_df["Process"] == proc)] \
                    if self.online_df is not None else pd.DataFrame()
                sub_offline = self.offline_df[(self.offline_df["Base Variable"] == var) & (self.offline_df["Process"] == proc)] \
                    if self.offline_df is not None else pd.DataFrame()
                if not sub_online.empty:
                    ax.plot(sub_online["Time [h]"],
                            pd.to_numeric(sub_online["Value"], errors='coerce'),
                            linestyle=var_online_style, color=color, label=legend_key)
                if not sub_offline.empty:
                    # If online data is missing, give offline a label.
                    off_label = legend_key if sub_online.empty else "_nolegend_"
                    ax.plot(sub_offline["Time [h]"],
                            pd.to_numeric(sub_offline["Value"], errors='coerce'),
                            linestyle="--", marker=var_offline_marker, color=color, label=off_label)
        handles, labels = host.get_legend_handles_labels()
        if handles:
            host.legend(handles, labels, loc="best")
        return fig

    def updatePreview(self):
        fig = self.plotSelectedData()
        if fig is not None:
            self.fig.clf()
            self.fig = fig
            self.canvas.figure = self.fig
            self.canvas.draw()

    def createFullPlot(self):
        fig = self.plotSelectedData()
        if fig is not None:
            import matplotlib.pyplot as plt
            plt.close('all')
            fig.show()

############################################

if __name__ == "__main__":
    app = QApplication(sys.argv)
    light_stylesheet = """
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
    app.setStyleSheet(light_stylesheet)
    window = DataVisualizationComparisonTool()
    window.show()
    sys.exit(app.exec())
