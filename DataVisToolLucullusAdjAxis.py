import sys
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import host_subplot
import mpl_toolkits.axisartist as AA

from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QFileDialog,
    QLabel, QLineEdit, QListWidget, QListWidgetItem, QSizePolicy, QGridLayout,
    QMessageBox, QCheckBox,
    QDialog, QTableWidget, QTableWidgetItem, QComboBox, QHeaderView
)
from PyQt6.QtCore import Qt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas


############################################
# Global function: assign each process a unique color.
def get_global_proc_color_map(processes):
    cmap = plt.cm.tab10 if len(processes) <= 10 else plt.cm.tab20
    color_map = {}
    for i, proc in enumerate(sorted(processes)):
        frac = i / max(len(processes) - 1, 1)
        color_map[proc] = cmap(frac)
    return color_map


# Styles remain distinct for online vs offline
online_linestyles = ["-", "--", "-.", ":"]
offline_markers = ["o", "s", "^", "D", "v", "x", "*", "p"]


# Robust CSV reader with delimiter + encoding fallback
def read_csv_smart(path):
    """Robust CSV reader that prefers sniffing and rejects 1-col parses."""
    # 1) Try pandas' sniffer (handles , ; \t |, etc.)
    try:
        df = pd.read_csv(path, sep=None, engine="python", low_memory=False)
        if df.shape[1] > 1:
            return df
    except Exception:
        pass

    # 2) Fallbacks with sanity check (avoid 1-col false parses)
    for sep in [",", ";", "\t", "|"]:
        for enc in ["utf-8", "utf-8-sig", "latin1"]:
            try:
                df = pd.read_csv(path, sep=sep, encoding=enc, low_memory=False)
                if df.shape[1] > 1:
                    return df
            except Exception:
                continue

    raise ValueError("Could not parse CSV with common delimiters/encodings.")


def _canonicalize_columns(df):
    # strip spaces and lower for matching
    df = df.copy()
    df.columns = df.columns.astype(str).str.strip()
    lower_map = {c.lower(): c for c in df.columns}
    # canonical required names
    canon_targets = {
        "time [h]": "Time [h]",
        "process": "Process",
        "variable": "Variable",
        "value": "Value",
        "source": "Source",
    }
    rename = {}
    for key_lower, canon_name in canon_targets.items():
        if key_lower in lower_map:
            rename[lower_map[key_lower]] = canon_name
    if rename:
        df = df.rename(columns=rename)
    return df


def prepare_df(df, filename_hint=""):
    df = _canonicalize_columns(df)
    required = {"Time [h]", "Process", "Variable", "Value", "Source"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(
            f"Missing required columns {sorted(missing)} in file {filename_hint or ''}."
            f"Required: {sorted(required)}"
        )

    df = df.copy()
    # Normalize source to lowercase strings 'online' / 'offline'
    df["Source"] = df["Source"].astype(str).str.strip().str.lower()

    # Base Variable = part after "Process - "
    df["Base Variable"] = df["Variable"].apply(
        lambda v: v.split(" - ", 1)[1].strip()
        if isinstance(v, str) and " - " in v
        else v
    )

    # Clean Time [h]
    df.dropna(subset=["Time [h]"], inplace=True)
    df["Time [h]"] = pd.to_numeric(df["Time [h]"], errors="coerce")
    df.dropna(subset=["Time [h]"], inplace=True)

    # Value numeric for plotting
    df["Value"] = pd.to_numeric(df["Value"], errors="coerce")

    return df


############################################
# Axis Settings Dialog
############################################
class AxisSettingsDialog(QDialog):
    """
    Editor for per-variable axis settings.

    settings format:
      settings[var] = {
          "auto": bool,
          "ymin": float|None,
          "ymax": float|None,
          "scale": "linear"|"log",
          "force0": bool,
      }
    """

    def __init__(self, parent, variables, settings_dict):
        super().__init__(parent)
        self.setWindowTitle("Axis settings (per variable)")
        self.resize(820, 420)

        self.variables = list(variables)
        self.settings = {k: dict(v) for k, v in (settings_dict or {}).items()}

        layout = QVBoxLayout(self)

        self.table = QTableWidget(len(self.variables), 6, self)
        self.table.setHorizontalHeaderLabels(
            ["Variable", "Auto", "Y min", "Y max", "Scale", "Force bottom=0"]
        )
        self.table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch
        )
        for c in range(1, 6):
            self.table.horizontalHeader().setSectionResizeMode(
                c, QHeaderView.ResizeMode.ResizeToContents
            )

        for r, var in enumerate(self.variables):
            s = self.settings.get(
                var,
                {"auto": True, "ymin": None, "ymax": None, "scale": "linear", "force0": False},
            )

            # Variable name (read-only)
            it = QTableWidgetItem(var)
            it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(r, 0, it)

            # Auto checkbox
            auto_it = QTableWidgetItem("")
            auto_it.setFlags(auto_it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            auto_it.setCheckState(
                Qt.CheckState.Checked if s.get("auto", True) else Qt.CheckState.Unchecked
            )
            self.table.setItem(r, 1, auto_it)

            # ymin / ymax
            ymin = "" if s.get("ymin", None) is None else str(s["ymin"])
            ymax = "" if s.get("ymax", None) is None else str(s["ymax"])
            self.table.setItem(r, 2, QTableWidgetItem(ymin))
            self.table.setItem(r, 3, QTableWidgetItem(ymax))

            # scale combo
            combo = QComboBox()
            combo.addItems(["linear", "log"])
            combo.setCurrentText(s.get("scale", "linear"))
            self.table.setCellWidget(r, 4, combo)

            # force bottom=0 checkbox
            f0_it = QTableWidgetItem("")
            f0_it.setFlags(f0_it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            f0_it.setCheckState(
                Qt.CheckState.Checked if s.get("force0", False) else Qt.CheckState.Unchecked
            )
            self.table.setItem(r, 5, f0_it)

        layout.addWidget(self.table)

        btns = QHBoxLayout()
        self.btn_auto_all = QPushButton("Set Auto for all")
        self.btn_auto_all.clicked.connect(self._set_auto_all)
        btns.addWidget(self.btn_auto_all)

        self.btn_force0_all = QPushButton("Force bottom=0 for all")
        self.btn_force0_all.clicked.connect(self._force0_all)
        btns.addWidget(self.btn_force0_all)

        btns.addStretch()

        ok_btn = QPushButton("OK")
        ok_btn.clicked.connect(self.accept)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btns.addWidget(ok_btn)
        btns.addWidget(cancel_btn)

        layout.addLayout(btns)

    def _set_auto_all(self):
        for r in range(self.table.rowCount()):
            self.table.item(r, 1).setCheckState(Qt.CheckState.Checked)

    def _force0_all(self):
        for r in range(self.table.rowCount()):
            self.table.item(r, 5).setCheckState(Qt.CheckState.Checked)

    def get_settings(self):
        out = {}
        for r in range(self.table.rowCount()):
            var = self.table.item(r, 0).text()

            auto = self.table.item(r, 1).checkState() == Qt.CheckState.Checked

            ymin_txt = (self.table.item(r, 2).text() or "").strip()
            ymax_txt = (self.table.item(r, 3).text() or "").strip()

            ymin = None if ymin_txt == "" else float(ymin_txt)
            ymax = None if ymax_txt == "" else float(ymax_txt)

            combo = self.table.cellWidget(r, 4)
            scale = combo.currentText() if combo else "linear"

            force0 = self.table.item(r, 5).checkState() == Qt.CheckState.Checked

            if not auto and ymin is not None and ymax is not None and ymin >= ymax:
                raise ValueError(f"For '{var}': Y min must be < Y max.")

            out[var] = {"auto": auto, "ymin": ymin, "ymax": ymax, "scale": scale, "force0": force0}
        return out


############################################
# Main Tool
############################################
class DataVisualizationComparisonTool(QWidget):
    def __init__(self):
        super().__init__()
        self.data_df = None  # Expected cols: Time [h], Process, Variable, Value, Source
        self.data_files = []
        self.all_base_vars = []
        self.all_processes = []
        self.var_check_state = {}
        self.proc_check_state = {}

        # NEW: per-variable axis settings
        self.axis_settings = {}  # var -> dict(auto,ymin,ymax,scale,force0)

        self.initUI()

    def initUI(self):
        self.setWindowTitle("Matplotlib Multi-Y-Axis Visualization")
        self.setGeometry(100, 100, 1200, 800)
        mainLayout = QVBoxLayout()

        # Top buttons
        topBtnLayout = QHBoxLayout()
        self.loadDataButton = QPushButton("Load Data File(s)")
        self.loadDataButton.clicked.connect(self.loadData)
        topBtnLayout.addWidget(self.loadDataButton)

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

        # NEW: axis settings
        self.axisSettingsButton = QPushButton("Axis settings…")
        self.axisSettingsButton.clicked.connect(self.openAxisSettings)
        btnLayout.addWidget(self.axisSettingsButton)

        self.fullPlotButton = QPushButton("Create Full Plot")
        self.fullPlotButton.clicked.connect(self.createFullPlot)
        btnLayout.addWidget(self.fullPlotButton)

        mainLayout.addLayout(btnLayout)

        # Legend controls (show/hide + outside-left)
        legendLayout = QHBoxLayout()
        self.showLegendCheck = QCheckBox("Show legend")
        self.showLegendCheck.setChecked(True)
        self.legendOutsideCheck = QCheckBox("Place outside (left)")
        legendLayout.addWidget(self.showLegendCheck)
        legendLayout.addWidget(self.legendOutsideCheck)
        legendLayout.addStretch()
        mainLayout.addLayout(legendLayout)

        # Embedded Matplotlib canvas
        self.fig, self.ax = plt.subplots(figsize=(10, 6))
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        mainLayout.addWidget(self.canvas)

        self.setLayout(mainLayout)

    ############################################
    # Data Loading Functions
    ############################################
    def loadData(self):
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Select CSV File(s) with 'Source' column",
            "",
            "CSV Files (*.csv);;All Files (*)",
        )
        if not files:
            return

        self.data_files = files
        dfs = []
        errors = []
        for f in files:
            try:
                raw = read_csv_smart(f)
                df = prepare_df(raw, filename_hint=f)
                dfs.append(df)
            except Exception as e:
                errors.append(f"{f}: {e}\n")

        if errors:
            QMessageBox.warning(self, "Load error", "".join(errors))

        if not dfs:
            return

        try:
            self.data_df = pd.concat(dfs, ignore_index=True)
        except Exception as e:
            QMessageBox.critical(self, "Concatenate error", str(e))
            return

        self.updateFilesLabel()
        self.updateSelections()

        # Ensure axis settings exist for all variables (optional convenience)
        for v in self.all_base_vars:
            self.axis_settings.setdefault(
                v, {"auto": True, "ymin": None, "ymax": None, "scale": "linear", "force0": False}
            )

    def updateFilesLabel(self):
        if not self.data_files:
            self.filesLabel.setText("No data loaded")
            return
        sources = set(self.data_df["Source"].unique()) if self.data_df is not None else set()
        src_txt = ", ".join(sorted(sources)) if sources else "—"
        files_text = "Data Files (sources: " + src_txt + ")\n" + "\n".join(self.data_files)
        self.filesLabel.setText(files_text)

    def updateSelections(self):
        if self.data_df is None or self.data_df.empty:
            return

        self.all_base_vars = sorted(self.data_df["Base Variable"].dropna().astype(str).unique())
        self.all_processes = sorted(self.data_df["Process"].dropna().astype(str).unique())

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
        self.var_check_state[item.text()] = item.checkState() == Qt.CheckState.Checked

    def onProcItemChanged(self, item: QListWidgetItem):
        self.proc_check_state[item.text()] = item.checkState() == Qt.CheckState.Checked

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
        self.data_df = None
        self.data_files = []
        self.var_check_state.clear()
        self.proc_check_state.clear()
        self.varListWidget.clear()
        self.procListWidget.clear()

        # keep axis_settings or clear it — choose your preference:
        # self.axis_settings.clear()

        self.filesLabel.setText("Data cleared. Load new files.")
        self.fig.clf()
        self.canvas.draw()

    ############################################
    # Axis settings UI
    ############################################
    def openAxisSettings(self):
        if self.data_df is None or self.data_df.empty:
            QMessageBox.information(self, "No data", "Load data first.")
            return

        sel_vars = sorted(v for v, chk in self.var_check_state.items() if chk)
        vars_for_dialog = sel_vars if sel_vars else self.all_base_vars

        # ensure default settings exist
        for v in vars_for_dialog:
            self.axis_settings.setdefault(
                v, {"auto": True, "ymin": None, "ymax": None, "scale": "linear", "force0": False}
            )

        dlg = AxisSettingsDialog(self, vars_for_dialog, self.axis_settings)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            try:
                new_settings = dlg.get_settings()
            except ValueError as e:
                QMessageBox.warning(self, "Invalid axis settings", str(e))
                return

            self.axis_settings.update(new_settings)
            # optional auto-refresh:
            # self.updatePreview()

    ############################################
    # Plotting
    ############################################
    def plotSelectedData(self):
        if self.data_df is None or self.data_df.empty:
            self.filesLabel.setText("No data to plot.")
            return None

        sel_vars = sorted(v for v, chk in self.var_check_state.items() if chk)
        sel_procs = sorted(p for p, chk in self.proc_check_state.items() if chk)
        if not sel_vars:
            self.filesLabel.setText("No variables selected.")
            return None
        if not sel_procs:
            self.filesLabel.setText("No processes selected.")
            return None

        # choose coloring strategy
        cmap = plt.get_cmap("tab10")
        single_proc = len(sel_procs) == 1

        if single_proc:
            # Color by variable (for single-process view)
            var_color_map = {var: cmap(i % cmap.N) for i, var in enumerate(sel_vars)}
        else:
            # Color by process (for comparisons)
            proc_color_map = {proc: cmap(i % cmap.N) for i, proc in enumerate(sel_procs)}

        online_style = lambda i: online_linestyles[i % len(online_linestyles)]
        offline_marker = lambda i: offline_markers[i % len(offline_markers)]

        fig = plt.figure(figsize=(10, 6))
        host = host_subplot(111, axes_class=AA.Axes)

        # Leave room on the right for parasite axes; add left space if legend is outside-left
        left_margin = 0.15
        right_margin = 0.75  # right side reserved for multiple y-axes
        if hasattr(self, "legendOutsideCheck") and self.legendOutsideCheck.isChecked():
            left_margin = 0.30  # space for legend on the left
        plt.subplots_adjust(left=left_margin, right=right_margin)

        # create extra y-axes per variable (shifted to the right)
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

            # pull settings (defaults)
            s = self.axis_settings.get(
                var, {"auto": True, "ymin": None, "ymax": None, "scale": "linear", "force0": False}
            )
            scale = (s.get("scale") or "linear").lower()
            force0 = bool(s.get("force0", False))
            user_auto = bool(s.get("auto", True))
            user_ymin = s.get("ymin", None)
            user_ymax = s.get("ymax", None)

            # apply scale early
            ax.set_yscale(scale)

            ls = online_style(i)
            mk = offline_marker(i)

            offline_present = False

            # for log + force0, we may need smallest positive value
            min_pos = float("inf")

            for proc in sel_procs:
                # choose color + legend label depending on mode
                if single_proc:
                    color = var_color_map.get(var, "black")
                    label_txt = var  # legend shows variables only
                else:
                    color = proc_color_map.get(proc, "black")
                    label_txt = f"{var} - {proc}"

                gave_label = False

                sub = self.data_df[
                    (self.data_df["Base Variable"] == var) & (self.data_df["Process"] == proc)
                ]
                if sub.empty:
                    continue

                # ONLINE
                sub_on = sub[sub["Source"] == "online"].sort_values("Time [h]")
                if not sub_on.empty:
                    y = sub_on["Value"]
                    mask = y.notna() & (y != 0)
                    if mask.any():
                        # update min positive
                        pos = y[mask][y[mask] > 0]
                        if not pos.empty:
                            min_pos = min(min_pos, float(pos.min()))

                    ax.plot(
                        sub_on["Time [h]"][mask],
                        y[mask],
                        linestyle=ls,
                        color=color,
                        label=label_txt,
                    )
                    gave_label = True

                # OFFLINE
                sub_off = sub[sub["Source"] == "offline"].sort_values("Time [h]")
                if not sub_off.empty:
                    y2 = sub_off["Value"]
                    mask2 = y2.notna() & (y2 != 0)
                    if mask2.any():
                        offline_present = True
                        pos2 = y2[mask2][y2[mask2] > 0]
                        if not pos2.empty:
                            min_pos = min(min_pos, float(pos2.min()))

                    ax.plot(
                        sub_off["Time [h]"][mask2],
                        y2[mask2],
                        linestyle="--",
                        marker=mk,
                        color=color,
                        label=(label_txt if not gave_label else "_nolegend_"),
                    )

            # ---- apply y-limits after plotting ----
            if not user_auto:
                # manual limits (optionally overridden by force0)
                bottom = user_ymin
                top = user_ymax

                if force0:
                    if scale == "log":
                        # for log we cannot use 0, choose smallest positive if possible
                        bottom = min_pos if min_pos != float("inf") else 1e-6
                    else:
                        bottom = 0.0

                # avoid invalid bottom for log
                if scale == "log" and bottom is not None and bottom <= 0:
                    bottom = min_pos if min_pos != float("inf") else 1e-6

                if bottom is not None or top is not None:
                    ax.set_ylim(bottom=bottom, top=top)

            else:
                # auto scaling
                if force0:
                    # force0 takes priority over offline rule
                    if scale == "log":
                        bottom = min_pos if min_pos != float("inf") else 1e-6
                        ax.set_ylim(bottom=bottom)
                    else:
                        ymin, ymax = ax.get_ylim()
                        if ymax <= 0:
                            ymax = 1
                        ax.set_ylim(bottom=0, top=ymax)
                else:
                    # keep your existing behavior: if offline present, start at 0 (linear only)
                    if offline_present and scale != "log":
                        ymin, ymax = ax.get_ylim()
                        if ymax <= 0:
                            ymax = 1
                        ax.set_ylim(bottom=0, top=ymax)

        # Legend: respect UI controls, outside on the LEFT to avoid collisions with right axes
        handles, labels = host.get_legend_handles_labels()
        if handles and hasattr(self, "showLegendCheck") and self.showLegendCheck.isChecked():
            if hasattr(self, "legendOutsideCheck") and self.legendOutsideCheck.isChecked():
                host.legend(
                    handles,
                    labels,
                    loc="upper right",
                    bbox_to_anchor=(-0.22, 1.0),  # outside LEFT of the axes
                    borderaxespad=0.0,
                    frameon=True,
                )
            else:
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
