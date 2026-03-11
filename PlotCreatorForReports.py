import sys
import os
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import host_subplot
import mpl_toolkits.axisartist as AA
from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QFileDialog,
    QLabel, QComboBox, QGridLayout, QSizePolicy, QListWidget, QListWidgetItem
)
from PyQt6.QtCore import Qt

############################################
# Helper: assign a unique color for each (variable, process) pair.
# Uses the plasma colormap (softer palette).
############################################
def get_color_for_pair(i_var, i_proc, n_vars, n_procs, cmap=plt.cm.plasma):
    hue = (i_var * n_procs + i_proc) / float(n_vars * n_procs)
    return cmap(hue)

############################################
# Global function: assign each process a unique color.
############################################
def get_global_proc_color_map(processes):
    cmap = plt.cm.tab10 if len(processes) <= 10 else plt.cm.tab20
    color_map = {}
    for i, proc in enumerate(sorted(processes)):
        frac = i / max(len(processes) - 1, 1)
        color_map[proc] = cmap(frac)
    return color_map

############################################
# Pre-defined variable groups for report plots.
# Offline: 2 groups; Online: 3 groups.
############################################
OFFLINE_VARS = [
    ["OD [-]", "Acetate [mg/L]", "NH3 [mM]", "Glucose [g/L]"],
    ["OD [-]", "Cellcount [Cells/mL]", "IgG [mg/L]", "IgG/OD"]
]
ONLINE_VARS = [
    ["OD [-]", "pH", "Acid volume pumped [mL]", "Base volume pumped [mL]"],
    ["OD [-]", "DO [%]", "Stir speed [rpm]", "O2 flow [mL/min]", "Total gas flow [mL/min]"],
    ["OD [-]", "Off-gas CO2%", "Feed#1 flow rate [mL/h]", "O2 flow [mL/min]"]
]

# New descriptive names for each group.
OFFLINE_GROUP_NAMES = ["Growth & Metabolites", "Growth and Productformation"]
ONLINE_GROUP_NAMES = ["pH Control", "DO control", "Feed & CO2 production"]

############################################
# Report Plotter GUI
############################################
class ReportPlotter(QWidget):
    def __init__(self):
        super().__init__()
        self.online_df = None    # Expected columns: "Time [h]", "Process", "Variable", "Value"
        self.offline_df = None   # Same structure
        self.online_files = []
        self.offline_files = []
        self.initUI()

    def initUI(self):
        self.setWindowTitle("Report Plotter")
        self.setGeometry(100, 100, 600, 300)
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

        # Process selection: ComboBox.
        procLayout = QHBoxLayout()
        procLabel = QLabel("Select Process:")
        procLayout.addWidget(procLabel)
        self.processCombo = QComboBox()
        procLayout.addWidget(self.processCombo)
        mainLayout.addLayout(procLayout)

        # Button to generate and save report plots.
        self.savePlotsButton = QPushButton("Save Report Plots")
        self.savePlotsButton.clicked.connect(self.generateReportPlots)
        mainLayout.addWidget(self.savePlotsButton)

        self.setLayout(mainLayout)

    ############################################
    # Data Loading Functions
    ############################################
    def loadOnlineData(self):
        files, _ = QFileDialog.getOpenFileNames(self, "Select Online CSV Files", "", "CSV Files (*.csv);;All Files (*)")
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
                    pass
            if dfs:
                self.online_df = pd.concat(dfs, ignore_index=True)
                # Create "Base Variable" column.
                self.online_df["Base Variable"] = self.online_df["Variable"].apply(
                    lambda v: v.split(" - ", 1)[1].strip() if " - " in v else v.strip())
                self.updateFilesLabel()
                self.updateProcessList()

    def loadOfflineData(self):
        files, _ = QFileDialog.getOpenFileNames(self, "Select Offline CSV Files", "", "CSV Files (*.csv);;All Files (*)")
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
                    pass
            if dfs:
                self.offline_df = pd.concat(dfs, ignore_index=True)
                self.offline_df["Base Variable"] = self.offline_df["Variable"].apply(
                    lambda v: v.split(" - ", 1)[1].strip() if " - " in v else v.strip())
                self.updateFilesLabel()
                self.updateProcessList()

    def updateFilesLabel(self):
        online_text = "Online Files:\n" + "\n".join(self.online_files) if self.online_files else "No online files loaded"
        offline_text = "Offline Files:\n" + "\n".join(self.offline_files) if self.offline_files else "No offline files loaded"
        self.filesLabel.setText(online_text + "\n\n" + offline_text)

    def updateProcessList(self):
        procs_online = set(self.online_df["Process"].unique()) if self.online_df is not None else set()
        procs_offline = set(self.offline_df["Process"].unique()) if self.offline_df is not None else set()
        all_procs = sorted(list(procs_online.union(procs_offline)))
        self.processCombo.clear()
        for proc in all_procs:
            self.processCombo.addItem(proc)

    def clearData(self):
        self.online_df = None
        self.offline_df = None
        self.online_files = []
        self.offline_files = []
        self.processCombo.clear()
        self.filesLabel.setText("Data cleared. Load new files.")

    ############################################
    # Plotting Functions for Report Plots.
    # Each predefined group will be its own figure with multiple y-axes.
    ############################################
    def plotOfflineGroup(self, process, var_list, group_index):
        df = self.offline_df[self.offline_df["Process"] == process] if self.offline_df is not None else None
        if df is None or df.empty:
            return None

        ### NEW LINES (Offline): Find last OD time in offline data for this process ###
        od_mask = df["Base Variable"].str.strip().str.lower() == "od [-]"
        od_df = df[od_mask].copy()
        od_df["NumericValue"] = pd.to_numeric(od_df["Value"], errors='coerce')
        od_df.dropna(subset=["NumericValue"], inplace=True)
        if not od_df.empty:
            last_od_time = od_df["Time [h]"].max()
            # Filter all offline data up to that last OD time
            df = df[df["Time [h]"] <= last_od_time]
        ### END NEW LINES ###

        fig = plt.figure(figsize=(14, 9))
        host = host_subplot(111, axes_class=AA.Axes)
        plt.subplots_adjust(left=0.25, right=0.95)
        total_series = len(var_list)
        parasite_axes = []
        offset_delta = 50
        for i in range(1, total_series):
            par = host.twinx()
            offset = offset_delta * i
            new_fixed_axis = par.get_grid_helper().new_fixed_axis
            par.axis["right"] = new_fixed_axis(loc="right", axes=par, offset=(offset, 0))
            par.axis["right"].toggle(all=True)
            parasite_axes.append(par)
        axes = [host] + parasite_axes

        for i, var in enumerate(var_list):
            var_clean = var.strip().lower()
            sub_df = df[df["Base Variable"].str.strip().str.lower() == var_clean]
            if sub_df.empty:
                continue
            sub_df = sub_df.copy()  # avoid SettingWithCopyWarning
            sub_df["NumericValue"] = pd.to_numeric(sub_df["Value"], errors='coerce')
            sub_df = sub_df[sub_df["NumericValue"] != 0]
            if sub_df.empty:
                continue

            color = get_color_for_pair(i, 0, total_series, 1)
            axes[i].plot(
                sub_df["Time [h]"],
                sub_df["NumericValue"],
                linestyle="--",
                marker="o",
                color=color,
                label=var
            )
            axes[i].set_ylabel(var, fontsize=10)
            if var_clean != "ph":
                axes[i].set_ylim(bottom=0)
        host.set_title(f"{process} {OFFLINE_GROUP_NAMES[group_index]}")
        host.set_xlabel("Time [h]")
        host.legend(loc="upper left")
        plt.tight_layout()
        return fig

    def plotOnlineGroup(self, process, var_list, group_index):
        df = self.online_df[self.online_df["Process"] == process] if self.online_df is not None else None
        if df is None or df.empty:
            return None

        ### NEW LINES (Online): Determine cutoff time using OD [-] ###
        # Try online OD first.
        od_mask = df["Base Variable"].str.strip().str.lower() == "od [-]"
        od_df = df[od_mask].copy()
        od_df["NumericValue"] = pd.to_numeric(od_df["Value"], errors='coerce')
        od_df.dropna(subset=["NumericValue"], inplace=True)
        # If no online OD, try offline OD for the same process.
        if od_df.empty and self.offline_df is not None:
            offline_df = self.offline_df[self.offline_df["Process"] == process]
            od_mask_off = offline_df["Base Variable"].str.strip().str.lower() == "od [-]"
            od_df = offline_df[od_mask_off].copy()
            od_df["NumericValue"] = pd.to_numeric(od_df["Value"], errors='coerce')
            od_df.dropna(subset=["NumericValue"], inplace=True)
        if not od_df.empty:
            last_od_time = od_df["Time [h]"].max()
            # Filter online data up to last OD time.
            df = df[df["Time [h]"] <= last_od_time]
        ### END NEW LINES ###

        fig = plt.figure(figsize=(14, 9))
        host = host_subplot(111, axes_class=AA.Axes)
        plt.subplots_adjust(left=0.25, right=0.95)
        total_series = len(var_list)
        parasite_axes = []
        offset_delta = 50
        for i in range(1, total_series):
            par = host.twinx()
            offset = offset_delta * i
            new_fixed_axis = par.get_grid_helper().new_fixed_axis
            par.axis["right"] = new_fixed_axis(loc="right", axes=par, offset=(offset, 0))
            par.axis["right"].toggle(all=True)
            parasite_axes.append(par)
        axes = [host] + parasite_axes

        for i, var in enumerate(var_list):
            var_clean = var.strip().lower()
            sub_df = df[df["Base Variable"].str.strip().str.lower() == var_clean]

            # For OD [-], if online data doesn't have it, try offline data and apply the same cutoff.
            if var_clean == "od [-]" and sub_df.empty and self.offline_df is not None:
                offline_df = self.offline_df[self.offline_df["Process"] == process]
                sub_df = offline_df[offline_df["Base Variable"].str.strip().str.lower() == "od [-]"]
                if not od_df.empty:
                    last_od_time = od_df["Time [h]"].max()
                    sub_df = sub_df[sub_df["Time [h]"] <= last_od_time]
            if sub_df.empty:
                continue

            color = get_color_for_pair(i, 0, total_series, 1)

            # Decide on line style for OD [-] vs. other variables.
            if var_clean == "od [-]":
                linestyle, marker = "--", "o"
            else:
                linestyle, marker = "-", ""

            axes[i].plot(
                sub_df["Time [h]"],
                pd.to_numeric(sub_df["Value"], errors='coerce'),
                linestyle=linestyle,
                marker=marker,
                color=color,
                label=var
            )
            axes[i].set_ylabel(var, fontsize=10)
            if var_clean != "ph":
                axes[i].set_ylim(bottom=0)
        host.set_title(f"{process} {ONLINE_GROUP_NAMES[group_index]}")
        host.set_xlabel("Time [h]")
        host.legend(loc="upper left")
        plt.tight_layout()
        return fig

    def generateReportPlots(self):
        process = self.processCombo.currentText()
        if not process:
            return
        folder = QFileDialog.getExistingDirectory(self, "Select Folder to Save Plots")
        if not folder:
            return

        for idx, var_group in enumerate(OFFLINE_VARS):
            fig = self.plotOfflineGroup(process, var_group, idx)
            if fig is not None:
                safe_name = OFFLINE_GROUP_NAMES[idx].replace(" ", "_").replace("&", "and")
                filename = os.path.join(folder, f"{process}_{safe_name}.png")
                fig.savefig(filename, bbox_inches="tight", pad_inches=0.5)

        for idx, var_group in enumerate(ONLINE_VARS):
            fig = self.plotOnlineGroup(process, var_group, idx)
            if fig is not None:
                safe_name = ONLINE_GROUP_NAMES[idx].replace(" ", "_").replace("&", "and")
                filename = os.path.join(folder, f"{process}_{safe_name}.png")
                fig.savefig(filename, bbox_inches="tight", pad_inches=0.5)

    def updatePreview(self):
        process = self.processCombo.currentText()
        if not process:
            return
        off_fig = self.plotOfflineGroup(process, OFFLINE_VARS[0], 0)
        on_fig = self.plotOnlineGroup(process, ONLINE_VARS[0], 0)
        if off_fig is None and on_fig is None:
            return
        preview_fig, axs = plt.subplots(2, 1, figsize=(14, 12))
        if off_fig is not None and off_fig.axes:
            off_ax = off_fig.axes[0]
            for line in off_ax.get_lines():
                axs[0].plot(line.get_xdata(), line.get_ydata(), label=line.get_label(), color=line.get_color())
            axs[0].set_title(f"{process} {OFFLINE_GROUP_NAMES[0]} Preview")
            axs[0].legend(loc="upper left")
            axs[0].set_xlabel("Time [h]")
        if on_fig is not None and on_fig.axes:
            on_ax = on_fig.axes[0]
            for line in on_ax.get_lines():
                axs[1].plot(line.get_xdata(), line.get_ydata(), label=line.get_label(), color=line.get_color())
            axs[1].set_title(f"{process} {ONLINE_GROUP_NAMES[0]} Preview")
            axs[1].legend(loc="upper left")
            axs[1].set_xlabel("Time [h]")
        preview_fig.tight_layout()
        preview_fig.show()

    def createFullPlot(self):
        self.generateReportPlots()
        off_fig = self.plotOfflineGroup(self.processCombo.currentText(), OFFLINE_VARS[0], 0)
        on_fig = self.plotOnlineGroup(self.processCombo.currentText(), ONLINE_VARS[0], 0)
        if off_fig is not None:
            plt.figure(off_fig.number)
            plt.show()
        if on_fig is not None:
            plt.figure(on_fig.number)
            plt.show()

    ############################################
    # Overriding updateSelections to update the process combo.
    ############################################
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

        self.varListWidget = QListWidget()  # reinitialize list widget
        for var in all_vars:
            item = QListWidgetItem(var)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked)
            self.varListWidget.addItem(item)
        self.updateProcessList()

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
    QLineEdit, QListWidget {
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
    window = ReportPlotter()
    window.show()
    sys.exit(app.exec())
