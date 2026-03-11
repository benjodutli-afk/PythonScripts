import sys
import pandas as pd
import matplotlib.pyplot as plt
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
def get_global_proc_color_map(processes):
    cmap = plt.cm.tab10 if len(processes) <= 10 else plt.cm.tab20
    color_map = {}
    for i, proc in enumerate(sorted(processes)):
        frac = i / max(len(processes) - 1, 1)
        color_map[proc] = cmap(frac)
    return color_map

online_linestyles = ["-", "--", "-.", ":"]
offline_markers    = ["o", "s", "^", "D", "v", "x", "*", "p"]

class DataVisualizationComparisonTool(QWidget):
    def __init__(self):
        super().__init__()
        self.online_df      = None    # Expected cols: Time [h], Process, Variable, Value
        self.offline_df     = None
        self.online_files   = []
        self.offline_files  = []
        self.all_base_vars  = []
        self.all_processes  = []
        self.var_check_state = {}
        self.proc_check_state = {}
        self.initUI()

    def initUI(self):
        self.setWindowTitle("Matplotlib Multi-Y-Axis Visualization")
        self.setGeometry(100, 100, 1200, 800)
        mainLayout = QVBoxLayout()

        # Top buttons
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

        # Files loaded label
        self.filesLabel = QLabel("No data loaded")
        mainLayout.addWidget(self.filesLabel)

        # Selection grid: variables and processes
        grid = QGridLayout()

        # Variable panel
        varPanel = QVBoxLayout()
        varPanel.addWidget(QLabel("Select Variables (Base Variables):"))
        self.varSearchLineEdit = QLineEdit()
        self.varSearchLineEdit.setPlaceholderText("Search variables...")
        self.varSearchLineEdit.textChanged.connect(self.filterVarList)
        varPanel.addWidget(self.varSearchLineEdit)
        self.varListWidget = QListWidget()
        self.varListWidget.itemChanged.connect(self.onVarItemChanged)
        varPanel.addWidget(self.varListWidget)
        varBtnLayout = QHBoxLayout()
        self.selectAllVarsButton = QPushButton("Select All")
        self.selectAllVarsButton.clicked.connect(self.selectAllVars)
        varBtnLayout.addWidget(self.selectAllVarsButton)
        self.clearVarsButton = QPushButton("Clear Selection")
        self.clearVarsButton.clicked.connect(self.clearVars)
        varBtnLayout.addWidget(self.clearVarsButton)
        varPanel.addLayout(varBtnLayout)
        grid.addLayout(varPanel, 0, 0)

        # Process panel
        procPanel = QVBoxLayout()
        procPanel.addWidget(QLabel("Select Processes:"))
        self.procSearchLineEdit = QLineEdit()
        self.procSearchLineEdit.setPlaceholderText("Search processes...")
        self.procSearchLineEdit.textChanged.connect(self.filterProcList)
        procPanel.addWidget(self.procSearchLineEdit)
        self.procListWidget = QListWidget()
        self.procListWidget.itemChanged.connect(self.onProcItemChanged)
        procPanel.addWidget(self.procListWidget)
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

        # Preview & full-plot buttons
        btnLayout = QHBoxLayout()
        self.updatePreviewButton = QPushButton("Update Preview")
        self.updatePreviewButton.clicked.connect(self.updatePreview)
        btnLayout.addWidget(self.updatePreviewButton)
        self.fullPlotButton = QPushButton("Create Full Plot")
        self.fullPlotButton.clicked.connect(self.createFullPlot)
        btnLayout.addWidget(self.fullPlotButton)
        mainLayout.addLayout(btnLayout)

        # Embedded Matplotlib canvas
        self.fig, self.ax = plt.subplots(figsize=(10, 6))
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        mainLayout.addWidget(self.canvas)

        self.setLayout(mainLayout)

    ############################################
    # Data Loading Functions
    ############################################
    def loadOnlineData(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "Select Online CSV Files", "", "CSV Files (*.csv);;All Files (*)"
        )
        if not files:
            return
        self.online_files = files
        dfs = []
        for file in files:
            try:
                df = pd.read_csv(file, sep=",", low_memory=False)
                required = {"Time [h]", "Process", "Variable", "Value"}
                if not required.issubset(df.columns):
                    raise ValueError(f"File {file} missing required columns.")
                dfs.append(df)
            except Exception as e:
                print(f"Error loading {file}: {e}")
        if dfs:
            self.online_df = pd.concat(dfs, ignore_index=True)
            self.online_df["Base Variable"] = self.online_df["Variable"].apply(
                lambda v: v.split(" - ", 1)[1].strip() if " - " in v else v
            )
            self.updateFilesLabel()
            self.updateSelections()

    def loadOfflineData(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "Select Offline CSV Files", "", "CSV Files (*.csv);;All Files (*)"
        )
        if not files:
            return
        self.offline_files = files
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
                print(f"Error loading {file}: {e}")
        if dfs:
            self.offline_df = pd.concat(dfs, ignore_index=True)
            self.offline_df["Base Variable"] = self.offline_df["Variable"].apply(
                lambda v: v.split(" - ", 1)[1].strip() if " - " in v else v
            )
            self.updateFilesLabel()
            self.updateSelections()

    def updateFilesLabel(self):
        online_text = "Online Files:\n" + "\n".join(self.online_files) if self.online_files else "No online files loaded"
        offline_text = "Offline Files:\n" + "\n".join(self.offline_files) if self.offline_files else "No offline files loaded"
        self.filesLabel.setText(online_text + "\n\n" + offline_text)

    def updateSelections(self):
        vars_online = set(self.online_df["Base Variable"].unique()) if self.online_df is not None else set()
        procs_online = set(self.online_df["Process"].unique()) if self.online_df is not None else set()
        vars_offline = set(self.offline_df["Base Variable"].unique()) if self.offline_df is not None else set()
        procs_offline = set(self.offline_df["Process"].unique()) if self.offline_df is not None else set()

        self.all_base_vars = sorted(vars_online.union(vars_offline))
        self.all_processes = sorted(procs_online.union(procs_offline))

        self.varListWidget.clear()
        self.var_check_state.clear()
        for var in self.all_base_vars:
            item = QListWidgetItem(var)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked)
            self.varListWidget.addItem(item)
            self.var_check_state[var] = False

        self.procListWidget.clear()
        self.proc_check_state.clear()
        for proc in self.all_processes:
            item = QListWidgetItem(proc)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked)
            self.procListWidget.addItem(item)
            self.proc_check_state[proc] = False

    def filterVarList(self):
        txt = self.varSearchLineEdit.text().lower()
        for i in range(self.varListWidget.count()):
            item = self.varListWidget.item(i)
            item.setHidden(txt not in item.text().lower())

    def filterProcList(self):
        txt = self.procSearchLineEdit.text().lower()
        for i in range(self.procListWidget.count()):
            item = self.procListWidget.item(i)
            item.setHidden(txt not in item.text().lower())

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
        self.online_df      = None
        self.offline_df     = None
        self.online_files   = []
        self.offline_files  = []
        self.var_check_state.clear()
        self.proc_check_state.clear()
        self.varListWidget.clear()
        self.procListWidget.clear()
        self.filesLabel.setText("Data cleared. Load new files.")
        self.fig.clf()
        self.canvas.draw()

    ############################################
    # Plotting
    ############################################
    def plotSelectedData(self):
        if self.online_df is None and self.offline_df is None:
            self.filesLabel.setText("No data to plot.")
            return None

        sel_vars  = sorted(v for v, chk in self.var_check_state.items() if chk)
        sel_procs = sorted(p for p, chk in self.proc_check_state.items() if chk)
        if not sel_vars:
            self.filesLabel.setText("No variables selected.")
            return None
        if not sel_procs:
            self.filesLabel.setText("No processes selected.")
            return None

        proc_color_map = get_global_proc_color_map(sel_procs)
        cmap = plt.get_cmap('tab10')                        # 10 distinct colors 
        proc_color_map = {                                  # map each proc to one color
        proc: cmap(i % cmap.N)
        for i, proc in enumerate(sel_procs)
        }
        online_style   = lambda i: online_linestyles[i % len(online_linestyles)]
        offline_marker = lambda i: offline_markers[i % len(offline_markers)]

        fig = plt.figure(figsize=(10, 6))
        host = host_subplot(111, axes_class=AA.Axes)
        plt.subplots_adjust(right=0.75)

        # create extra y-axes
        parasite_axes = []
        for i in range(1, len(sel_vars)):
            par = host.twinx()
            offset = 60 * i
            new_ax = par.get_grid_helper().new_fixed_axis
            par.axis["right"] = new_ax(loc="right", axes=par, offset=(offset, 0))
            par.axis["right"].toggle(all=True)
            parasite_axes.append(par)
        axes = [host] + parasite_axes

        # plot each variable on its axis
        for i, var in enumerate(sel_vars):
            ax = axes[i]
            ax.set_ylabel(var, fontsize=12)
            if i == 0:
                ax.set_xlabel("Time [h]", fontsize=12)

            ls = online_style(i)
            mk = offline_marker(i)

            for proc in sel_procs:
                label = f"{var} - {proc}"
                color = proc_color_map.get(proc, "black")

                # online
                sub_on = (self.online_df[(self.online_df["Base Variable"] == var) &
                                          (self.online_df["Process"] == proc)]
                          if self.online_df is not None else pd.DataFrame())
                if not sub_on.empty:
                    y = pd.to_numeric(sub_on["Value"], errors="coerce")
                    mask = y.notna() & (y != 0)
                    ax.plot(sub_on["Time [h]"][mask],
                            y[mask],
                            linestyle=ls,
                            color=color,
                            label=label)

                # offline
                sub_off = (self.offline_df[(self.offline_df["Base Variable"] == var) &
                                           (self.offline_df["Process"] == proc)]
                           if self.offline_df is not None else pd.DataFrame())
                if not sub_off.empty:
                    y2 = pd.to_numeric(sub_off["Value"], errors="coerce")
                    mask2 = y2.notna() & (y2 != 0)
                    off_label = label if sub_on.empty else "_nolegend_"
                    ax.plot(sub_off["Time [h]"][mask2],
                            y2[mask2],
                            linestyle="--",
                            marker=mk,
                            color=color,
                            label=off_label)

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
            plt.close("all")
            fig.show()

if __name__ == "__main__":
    app = QApplication(sys.argv)

    # Light/dark hybrid stylesheet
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
