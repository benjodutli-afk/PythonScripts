from __future__ import annotations

from typing import Dict, Optional

import pandas as pd

from PyQt6.QtCore import pyqtSignal, Qt
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QComboBox, QLineEdit,
    QSpinBox, QDoubleSpinBox, QPushButton, QFormLayout, QGroupBox,
    QListWidget, QListWidgetItem, QMessageBox, QCheckBox
)

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from calculations import CalcSpec


class CalculationTab(QWidget):
    """UI for defining and previewing calculations.

    Design principle:
    - Computing a result does *not* automatically add it to the session variable list.
    - Users can preview + sanity-check, then explicitly "Accept" to make it available.
    """

    computeRequested = pyqtSignal(str, dict)     # (calc_key, config)
    acceptRequested = pyqtSignal()              # user accepts current preview
    discardRequested = pyqtSignal()             # user discards current preview
    clearRequested = pyqtSignal()               # clear all accepted calcs in session

    def __init__(self, registry: Dict[str, CalcSpec]):
        super().__init__()
        self.registry = registry

        self._param_widgets: dict[str, object] = {}
        self._var_list: list[str] = []
        # Keep the last provided variable sets so we can re-apply when the user toggles chaining.
        self._base_vars: list[str] = []
        self._accepted_vars: list[str] = []
        self._pending_df: Optional[pd.DataFrame] = None
        self._pending_meta: dict = {}

        self._build_ui()

    # ---------------- UI ----------------

    def _build_ui(self):
        layout = QVBoxLayout(self)

        # --- Definition group ---
        def_group = QGroupBox("Define calculation")
        def_layout = QVBoxLayout(def_group)

        top = QHBoxLayout()
        top.addWidget(QLabel("Calculation:"))
        self.calcCombo = QComboBox()
        for key, spec in self.registry.items():
            self.calcCombo.addItem(spec.name, userData=key)
        self.calcCombo.currentIndexChanged.connect(self._rebuild_form)
        top.addWidget(self.calcCombo, 1)

        self.chainCheck = QCheckBox("Allow using accepted calculated variables as inputs")
        self.chainCheck.setChecked(True)
        self.chainCheck.stateChanged.connect(self._recompute_available_vars)
        top.addWidget(self.chainCheck)
        def_layout.addLayout(top)

        self.formBox = QGroupBox("Inputs & parameters")
        self.formLayout = QFormLayout(self.formBox)
        def_layout.addWidget(self.formBox)

        out_row = QHBoxLayout()
        self.outputName = QLineEdit()
        self.outputName.setPlaceholderText("e.g., OUR [mmol/L/h]")
        out_row.addWidget(QLabel("Output name:"))
        out_row.addWidget(self.outputName, 1)
        def_layout.addLayout(out_row)

        btn_row = QHBoxLayout()
        self.computeBtn = QPushButton("Compute preview")
        self.computeBtn.clicked.connect(self._on_compute_clicked)
        btn_row.addWidget(self.computeBtn)

        self.acceptBtn = QPushButton("Accept into session variables")
        self.acceptBtn.setEnabled(False)
        self.acceptBtn.clicked.connect(lambda: self.acceptRequested.emit())
        btn_row.addWidget(self.acceptBtn)

        self.discardBtn = QPushButton("Discard preview")
        self.discardBtn.setEnabled(False)
        self.discardBtn.clicked.connect(lambda: self.discardRequested.emit())
        btn_row.addWidget(self.discardBtn)

        self.clearBtn = QPushButton("Clear accepted calculations")
        self.clearBtn.clicked.connect(lambda: self.clearRequested.emit())
        btn_row.addWidget(self.clearBtn)
        btn_row.addStretch(1)
        def_layout.addLayout(btn_row)

        layout.addWidget(def_group)

        # --- Preview group ---
        prev_group = QGroupBox("Preview & sanity check")
        prev_layout = QVBoxLayout(prev_group)

        prev_top = QHBoxLayout()
        prev_top.addWidget(QLabel("Preview run:"))
        self.previewRunCombo = QComboBox()
        self.previewRunCombo.currentIndexChanged.connect(self._redraw_preview_plot)
        prev_top.addWidget(self.previewRunCombo, 1)
        self.previewInfo = QLabel("No preview computed yet.")
        self.previewInfo.setWordWrap(True)
        prev_top.addWidget(self.previewInfo, 2)
        prev_layout.addLayout(prev_top)

        self.fig = Figure(figsize=(6, 3))
        self.canvas = FigureCanvas(self.fig)
        prev_layout.addWidget(self.canvas)

        layout.addWidget(prev_group)

        # --- Accepted list ---
        list_group = QGroupBox("Accepted calculated variables (session)")
        list_layout = QVBoxLayout(list_group)
        self.calcVarsList = QListWidget()
        list_layout.addWidget(self.calcVarsList)
        layout.addWidget(list_group)

        self._rebuild_form()

    # ---------------- Data/refresh ----------------

    def set_available_variables(self, base_vars: list[str], accepted_vars: Optional[list[str]] = None):
        """Provide available variable names for the input selectors.

        This avoids requiring a full measurement dataframe load just to populate the dropdowns.
        """
        self._base_vars = sorted({str(v) for v in (base_vars or []) if str(v).strip()})
        self._accepted_vars = sorted({str(v) for v in (accepted_vars or []) if str(v).strip()})
        self._recompute_available_vars()

    def _recompute_available_vars(self):
        base = list(self._base_vars)
        if self.chainCheck.isChecked():
            base = sorted(set(base).union(self._accepted_vars))
        self._var_list = base

        # update variable combos in the dynamic form
        for w in self._param_widgets.values():
            if isinstance(w, QComboBox) and w.property("is_var_combo") is True:
                current = w.currentText()
                w.blockSignals(True)
                w.clear()
                w.addItems(self._var_list)
                if current and current in self._var_list:
                    w.setCurrentText(current)
                w.blockSignals(False)

        # accepted calc list (display only)
        self.calcVarsList.clear()
        for name in self._accepted_vars:
            QListWidgetItem(name, self.calcVarsList)

    def refresh_variable_lists(self, df_for_inputs: pd.DataFrame, accepted_calc_df: Optional[pd.DataFrame] = None):
        """Refresh available variable names for input selection.

        df_for_inputs should usually be the *measurement* dataframe.
        If chainCheck is enabled, accepted_calc_df variables are appended.
        """
        base_vars: list[str]
        if df_for_inputs is None or df_for_inputs.empty or "Base Variable" not in df_for_inputs.columns:
            base_vars = []
        else:
            base_vars = sorted(df_for_inputs["Base Variable"].dropna().astype(str).unique())

        if self.chainCheck.isChecked() and accepted_calc_df is not None and not accepted_calc_df.empty:
            extra = sorted(accepted_calc_df["Base Variable"].dropna().astype(str).unique())
            base_vars = sorted(set(base_vars).union(extra))

        accepted_vars = []
        if accepted_calc_df is not None and not accepted_calc_df.empty and "Base Variable" in accepted_calc_df.columns:
            accepted_vars = sorted(accepted_calc_df["Base Variable"].dropna().astype(str).unique())

        self.set_available_variables(base_vars, accepted_vars)

    def set_pending_preview(self, derived_df: Optional[pd.DataFrame], meta: Optional[dict] = None):
        self._pending_df = derived_df if derived_df is not None else None
        self._pending_meta = meta or {}
        has = self._pending_df is not None and not self._pending_df.empty
        self.acceptBtn.setEnabled(has)
        self.discardBtn.setEnabled(has)

        # update preview run choices
        self.previewRunCombo.blockSignals(True)
        self.previewRunCombo.clear()
        if has and "RunId" in self._pending_df.columns:
            run_ids = list(pd.unique(self._pending_df["RunId"]))
            self.previewRunCombo.addItems([str(r) for r in run_ids])
        self.previewRunCombo.blockSignals(False)

        self._update_preview_info()
        self._redraw_preview_plot()

    def get_pending_df(self) -> Optional[pd.DataFrame]:
        return self._pending_df

    def clear_pending_preview(self):
        self.set_pending_preview(None, None)

    # ---------------- Form building ----------------

    def _current_spec(self) -> CalcSpec:
        key = self.calcCombo.currentData()
        return self.registry[key]

    def _rebuild_form(self):
        # clear existing
        while self.formLayout.count():
            item = self.formLayout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)

        self._param_widgets = {}

        spec = self._current_spec()

        # input variables
        for i, label in enumerate(spec.input_vars, start=1):
            cb = QComboBox()
            cb.setProperty("is_var_combo", True)
            cb.addItems(self._var_list)
            self.formLayout.addRow(f"{label}:", cb)
            self._param_widgets[f"var_{i}"] = cb

        # parameters
        for p in spec.params:
            if p.type == "int":
                w = QSpinBox()
                w.setRange(-10**9, 10**9)
                w.setValue(int(p.default))
            elif p.type == "float":
                w = QDoubleSpinBox()
                w.setDecimals(6)
                w.setRange(-1e12, 1e12)
                w.setValue(float(p.default))
            elif p.type == "bool":
                w = QCheckBox()
                w.setChecked(bool(p.default))
            elif p.type == "choice":
                w = QComboBox()
                w.addItems([])
                if p.default is not None:
                    w.setCurrentText(str(p.default))
            else:
                w = QLineEdit()
                if p.default is not None:
                    w.setText(str(p.default))
            self.formLayout.addRow(f"{p.label}:", w)
            self._param_widgets[p.key] = w

        # default output name if empty
        if not self.outputName.text().strip():
            self.outputName.setText("")

    # ---------------- Actions ----------------

    def _on_compute_clicked(self):
        spec = self._current_spec()
        key = self.calcCombo.currentData()

        config: dict = {}
        # variables
        for i in range(1, len(spec.input_vars) + 1):
            cb = self._param_widgets.get(f"var_{i}")
            config[f"var_{i}"] = cb.currentText().strip() if isinstance(cb, QComboBox) else ""

        out_name = self.outputName.text().strip()
        if not out_name:
            QMessageBox.information(self, "Missing output name", "Please provide an output name for the calculated variable.")
            return
        config["output_name"] = out_name

        # params
        for p in spec.params:
            w = self._param_widgets[p.key]
            if isinstance(w, QSpinBox):
                config[p.key] = int(w.value())
            elif isinstance(w, QDoubleSpinBox):
                config[p.key] = float(w.value())
            elif isinstance(w, QCheckBox):
                config[p.key] = bool(w.isChecked())
            elif isinstance(w, QComboBox):
                config[p.key] = w.currentText()
            else:
                config[p.key] = str(w.text()).strip()

        self.computeRequested.emit(key, config)

    # ---------------- Preview helpers ----------------

    def _update_preview_info(self):
        df = self._pending_df
        if df is None or df.empty:
            self.previewInfo.setText("No preview computed yet.")
            return

        out_name = str(self._pending_meta.get("output_name", "")).strip() or str(df.get("Base Variable", pd.Series([""])).iloc[0])
        n = len(df)
        n_runs = df["RunId"].nunique() if "RunId" in df.columns else 1
        n_nan = int(df["Value"].isna().sum()) if "Value" in df.columns else 0

        msg = f"Preview for '{out_name}': {n} points across {n_runs} run(s). NaNs: {n_nan}."

        # basic range
        if "Value" in df.columns:
            v = pd.to_numeric(df["Value"], errors="coerce")
            finite = v[np.isfinite(v)]
            if len(finite) > 0:
                msg += f" Range: {finite.min():.4g} … {finite.max():.4g}."
        self.previewInfo.setText(msg)

    def _redraw_preview_plot(self):
        self.fig.clear()
        ax = self.fig.add_subplot(111)

        df = self._pending_df
        if df is None or df.empty:
            ax.text(0.5, 0.5, "No preview", ha="center", va="center")
            self.canvas.draw()
            return

        run_id = self.previewRunCombo.currentText().strip()
        plot_df = df
        if run_id and "RunId" in df.columns:
            plot_df = df[df["RunId"].astype(str) == run_id]

        if plot_df.empty:
            ax.text(0.5, 0.5, "No data for selection", ha="center", va="center")
            self.canvas.draw()
            return

        x = pd.to_numeric(plot_df.get("Time [h]"), errors="coerce")
        y = pd.to_numeric(plot_df.get("Value"), errors="coerce")
        ax.plot(x, y)
        ax.set_xlabel("Time [h]")
        ax.set_ylabel(str(plot_df.get("Base Variable").iloc[0]) if "Base Variable" in plot_df.columns else "Value")
        ax.grid(True, alpha=0.3)

        self.canvas.draw()
