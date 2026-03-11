from __future__ import annotations

from typing import Dict, Optional

import pandas as pd
import numpy as np
import html
import json

import io
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib import rcParams
from PyQt6.QtGui import QPixmap, QImage, QStandardItemModel, QStandardItem, QFont

from PyQt6.QtCore import pyqtSignal, Qt, QSettings, QSignalBlocker
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QComboBox, QLineEdit,
    QSpinBox, QDoubleSpinBox, QPushButton, QFormLayout, QGroupBox,
    QListWidget, QListWidgetItem, QMessageBox, QCheckBox, QDialog, QTextBrowser, QInputDialog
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

    def __init__(self, registry: Dict[str, CalcSpec]):
        super().__init__()
        self.registry = registry

        # Persisted calc templates (similar to Visualization templates)
        self.qsettings = QSettings("BPDB", "BioprocessDataBank")
        self._calc_templates: dict = {}
        self._load_calc_templates()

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
        self._populate_calc_combo()
        self.calcCombo.currentIndexChanged.connect(self._rebuild_form)
        top.addWidget(self.calcCombo, 1)

        # Context help for the selected calculation
        self.helpBtn = QPushButton("Help")
        self.helpBtn.setToolTip("Show explanation, formula and parameter guidance")
        self.helpBtn.clicked.connect(self._show_calc_help)
        top.addWidget(self.helpBtn)

        self.chainCheck = QCheckBox("Allow using accepted calculated variables as inputs")
        self.chainCheck.setChecked(True)
        self.chainCheck.stateChanged.connect(self._recompute_available_vars)
        top.addWidget(self.chainCheck)
        def_layout.addLayout(top)
        # Formula display (read-only). We render LaTeX-like formulas to an image so they
        # are readable and consistent in dark mode, and show a legend next to it.
        self._formula_pixmap_raw: Optional[QPixmap] = None
        self.formulaBox = QWidget()
        fb_l = QHBoxLayout(self.formulaBox)
        fb_l.setContentsMargins(0, 0, 0, 0)
        fb_l.setSpacing(10)

        self.formulaImage = QLabel()
        self.formulaImage.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.formulaImage.setMinimumHeight(180)
        self.formulaImage.setStyleSheet(
            "background: #ffffff; border: 1px solid #999; border-radius: 6px; padding: 6px;"
        )
        self.formulaImage.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        fb_l.addWidget(self.formulaImage, 3)

        self.formulaLegend = QLabel()
        self.formulaLegend.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.formulaLegend.setWordWrap(True)
        self.formulaLegend.setStyleSheet(
            "background: #ffffff; color: #000000; border: 1px solid #999; border-radius: 6px; padding: 8px;"
        )
        self.formulaLegend.setMinimumHeight(180)
        self.formulaLegend.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        fb_l.addWidget(self.formulaLegend, 2)

        def_layout.addWidget(self.formulaBox)


        # --- Templates (per calculation) ---
        tmpl_row = QHBoxLayout()
        tmpl_row.addWidget(QLabel("Template:"))
        self.templateCombo = QComboBox()
        self.templateCombo.setMinimumWidth(220)
        tmpl_row.addWidget(self.templateCombo)
        self.btn_template_load = QPushButton("Load")
        self.btn_template_load.clicked.connect(self._load_selected_template)
        tmpl_row.addWidget(self.btn_template_load)
        self.btn_template_save = QPushButton("Save…")
        self.btn_template_save.clicked.connect(self._save_current_template)
        tmpl_row.addWidget(self.btn_template_save)
        self.btn_template_delete = QPushButton("Delete")
        self.btn_template_delete.clicked.connect(self._delete_selected_template)
        tmpl_row.addWidget(self.btn_template_delete)
        tmpl_row.addStretch()
        def_layout.addLayout(tmpl_row)


        self.formBox = QGroupBox("Inputs & parameters")
        self.formLayout = QFormLayout(self.formBox)
        def_layout.addWidget(self.formBox)

        out_row = QHBoxLayout()
        self.outputName = QLineEdit()
        self.outputName.setPlaceholderText("e.g., OUR [mmol/L/h]")
        out_row.addWidget(QLabel("Output name:"))
        out_row.addWidget(self.outputName, 1)
        # Show an inferred output unit based on selected input-unit parameters.
        # This is informational only (units are not persisted separately today),
        # but helps prevent common unit-mismatch mistakes.
        self.outputUnitLabel = QLabel("")
        self.outputUnitLabel.setToolTip("Inferred output unit based on selected unit/basis options.")
        self.outputUnitLabel.setStyleSheet("color:#bbb; padding-left:8px;")
        out_row.addWidget(self.outputUnitLabel)
        def_layout.addLayout(out_row)

        # Optional reduction before persisting to DB (useful for high-frequency signals)
        red_row = QHBoxLayout()
        red_row.addWidget(QLabel("Save interval:"))
        self.saveIntervalCombo = QComboBox()
        # Store minutes as userData (None = no reduction)
        self.saveIntervalCombo.addItem("No reduction", userData=None)
        self.saveIntervalCombo.addItem("1 min", userData=1)
        self.saveIntervalCombo.addItem("5 min", userData=5)
        self.saveIntervalCombo.addItem("10 min", userData=10)
        self.saveIntervalCombo.addItem("30 min", userData=30)
        self.saveIntervalCombo.addItem("1 h", userData=60)
        self.saveIntervalCombo.setCurrentIndex(0)
        red_row.addWidget(self.saveIntervalCombo, 1)
        def_layout.addLayout(red_row)

        btn_row = QHBoxLayout()
        self.computeBtn = QPushButton("Compute preview")
        self.computeBtn.clicked.connect(self._on_compute_clicked)
        btn_row.addWidget(self.computeBtn)

        self.acceptBtn = QPushButton("Save to database")
        self.acceptBtn.setEnabled(False)
        self.acceptBtn.clicked.connect(lambda: self.acceptRequested.emit())
        btn_row.addWidget(self.acceptBtn)

        self.discardBtn = QPushButton("Discard preview")
        self.discardBtn.setEnabled(False)
        self.discardBtn.clicked.connect(lambda: self.discardRequested.emit())
        btn_row.addWidget(self.discardBtn)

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
        # Update the info panel too (e.g., calibration fit summary per run)
        self.previewRunCombo.currentIndexChanged.connect(self._update_preview_info)
        prev_top.addWidget(self.previewRunCombo, 1)
        self.previewInfo = QLabel("No preview computed yet.")
        self.previewInfo.setWordWrap(True)
        prev_top.addWidget(self.previewInfo, 2)
        prev_layout.addLayout(prev_top)

        self.fig = Figure(figsize=(6, 3))
        self.canvas = FigureCanvas(self.fig)
        prev_layout.addWidget(self.canvas)

        layout.addWidget(prev_group)

        self._rebuild_form()

    # ---------------- Data/refresh ----------------


    def _populate_calc_combo(self):
        """Populate the calculation selector from the registry (grouped by category)."""
        # Preserve previous selection if possible
        prev_key = None
        try:
            prev_key = self.calcCombo.currentData()
        except Exception:
            prev_key = None

        model = QStandardItemModel()

        # Group specs by category then name
        groups: dict[str, list[CalcSpec]] = {}
        for key, spec in (self.registry or {}).items():
            cat = (spec.category or "Other").strip() or "Other"
            groups.setdefault(cat, []).append(spec)

        # Fallback when nothing is registered
        if not groups:
            self.calcCombo.clear()
            self.calcCombo.addItem("(no calculations registered)", userData=None)
            self.calcCombo.setEnabled(False)
            return

        self.calcCombo.setEnabled(True)

        row_for_key: dict[str, int] = {}
        row = 0

        for cat in sorted(groups.keys(), key=lambda s: s.lower()):
            # Category header (non-selectable)
            header = QStandardItem(cat)
            header_font = QFont()
            header_font.setBold(True)
            header.setFont(header_font)
            header.setFlags(Qt.ItemFlag.NoItemFlags)  # not selectable
            model.appendRow(header)
            row += 1

            # Items
            for spec in sorted(groups[cat], key=lambda sp: sp.name.lower()):
                item = QStandardItem(f"  {spec.name}")
                item.setData(spec.key, Qt.ItemDataRole.UserRole)
                model.appendRow(item)
                row_for_key[spec.key] = row
                row += 1

        self.calcCombo.blockSignals(True)
        self.calcCombo.setModel(model)

        # Restore selection if possible; otherwise pick the first real item.
        target_row = row_for_key.get(prev_key)
        if target_row is None:
            # first selectable item is after the first header
            target_row = min(row_for_key.values()) if row_for_key else 0

        self.calcCombo.setCurrentIndex(int(target_row))
        self.calcCombo.blockSignals(False)

    # ---------------- Templates ----------------

    def _load_calc_templates(self):
        raw = self.qsettings.value("calc_templates", "")
        data = {}
        try:
            if isinstance(raw, str) and raw.strip():
                data = json.loads(raw)
        except Exception:
            data = {}
        if not isinstance(data, dict):
            data = {}
        self._calc_templates = data

    def _save_calc_templates(self):
        try:
            self.qsettings.setValue("calc_templates", json.dumps(self._calc_templates))
        except Exception:
            # do not crash UI due to settings write issues
            pass

    def _current_calc_key(self) -> str:
        try:
            return str(self.calcCombo.currentData() or "")
        except Exception:
            return ""

    def _refresh_template_combo(self):
        if not hasattr(self, "templateCombo"):
            return
        calc_key = self._current_calc_key()
        presets = self._calc_templates.get(calc_key, [])
        if not isinstance(presets, list):
            presets = []
        blocker = QSignalBlocker(self.templateCombo)
        self.templateCombo.clear()
        self.templateCombo.addItem("— Select template —", None)
        for p in sorted(
            [pp for pp in presets if isinstance(pp, dict) and pp.get("name")],
            key=lambda pp: str(pp.get("name", "")).lower(),
        ):
            name = str(p.get("name"))
            self.templateCombo.addItem(name, name)

    def _collect_template_payload(self) -> dict:
        spec = self._current_spec()
        cfg = self._collect_config_for_unit()
        payload = {
            "config": cfg,
            "output_name": str(self.outputName.text()).strip(),
            "save_interval_min": self.saveIntervalCombo.currentData(),
            "calc_key": str(getattr(spec, "key", "")),
        }
        return payload

    def _apply_template_payload(self, payload: dict):
        if not isinstance(payload, dict):
            return
        cfg = payload.get("config", {})
        if not isinstance(cfg, dict):
            cfg = {}

        # Apply variable selectors (only if variable exists)
        spec = self._current_spec()
        for i in range(1, len(spec.input_vars) + 1):
            w = self._param_widgets.get(f"var_{i}")
            if not isinstance(w, QComboBox):
                continue
            desired = str(cfg.get(f"var_{i}", "") or "").strip()
            if desired:
                idx = w.findText(desired)
                if idx >= 0:
                    w.setCurrentIndex(idx)
                else:
                    # keep empty if not found (names differ across systems)
                    w.setCurrentIndex(0)
            else:
                w.setCurrentIndex(0)

        # Apply params
        for p in spec.params:
            w = self._param_widgets.get(p.key)
            if w is None:
                continue
            val = cfg.get(p.key, None)
            try:
                if isinstance(w, QSpinBox):
                    if val is None:
                        val = int(p.default or 0)
                    w.setValue(int(val))
                elif isinstance(w, QDoubleSpinBox):
                    if val is None:
                        # sentinel "No limit" if available
                        if w.specialValueText():
                            w.setValue(w.minimum())
                        else:
                            w.setValue(float(p.default or 0.0))
                    else:
                        w.setValue(float(val))
                elif isinstance(w, QCheckBox):
                    w.setChecked(bool(val))
                elif isinstance(w, QComboBox):
                    if val is None:
                        continue
                    idx = w.findText(str(val))
                    if idx >= 0:
                        w.setCurrentIndex(idx)
                elif isinstance(w, QLineEdit):
                    w.setText("" if val is None else str(val))
            except Exception:
                continue

        # Output name and save interval
        outn = str(payload.get("output_name", "") or "").strip()
        self.outputName.setText(outn)

        interval = payload.get("save_interval_min", None)
        try:
            idx = self.saveIntervalCombo.findData(interval)
            if idx >= 0:
                self.saveIntervalCombo.setCurrentIndex(idx)
        except Exception:
            pass

        self._update_output_unit_display()

    def _save_current_template(self):
        calc_key = self._current_calc_key()
        if not calc_key:
            return

        name, ok = QInputDialog.getText(self, "Save template", "Template name:")
        if not ok or not name.strip():
            return
        name = name.strip()

        payload = self._collect_template_payload()
        presets = self._calc_templates.get(calc_key, [])
        if not isinstance(presets, list):
            presets = []

        # Replace if exists
        presets = [p for p in presets if not (isinstance(p, dict) and p.get("name") == name)]
        presets.append({"name": name, **payload})
        self._calc_templates[calc_key] = presets
        self._save_calc_templates()
        self._refresh_template_combo()

        idx = self.templateCombo.findData(name)
        if idx >= 0:
            self.templateCombo.setCurrentIndex(idx)

    def _load_selected_template(self):
        calc_key = self._current_calc_key()
        name = self.templateCombo.currentData()
        if not calc_key or not name:
            return
        presets = self._calc_templates.get(calc_key, [])
        preset = next((p for p in presets if isinstance(p, dict) and p.get("name") == name), None)
        if not preset:
            return
        self._apply_template_payload(preset)

    def _delete_selected_template(self):
        calc_key = self._current_calc_key()
        name = self.templateCombo.currentData()
        if not calc_key or not name:
            return
        resp = QMessageBox.question(self, "Delete template", f"Delete template '{name}'?")
        if resp != QMessageBox.StandardButton.Yes:
            return
        presets = self._calc_templates.get(calc_key, [])
        if isinstance(presets, list):
            presets = [p for p in presets if not (isinstance(p, dict) and p.get("name") == name)]
            self._calc_templates[calc_key] = presets
            self._save_calc_templates()
        self._refresh_template_combo()
        self.templateCombo.setCurrentIndex(0)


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
                # Always include an empty option so calculations can define optional inputs.
                w.addItem("")
                w.addItems(self._var_list)
                if current and current in self._var_list:
                    w.setCurrentText(current)
                w.blockSignals(False)

        # No separate "accepted variables" list is shown anymore; calculated values are
        # either pending (preview) or persisted to the DB.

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
            # Show user-friendly RunName (if available) while keeping RunId as internal data.
            cols = [c for c in ["RunId", "RunName"] if c in self._pending_df.columns]
            uniq = self._pending_df[cols].drop_duplicates()
            for _, row in uniq.iterrows():
                rid = str(row.get("RunId"))
                rname = str(row.get("RunName")) if "RunName" in row and pd.notna(row.get("RunName")) else ""
                label = rname.strip() if rname.strip() else rid
                self.previewRunCombo.addItem(label, userData=rid)
        self.previewRunCombo.blockSignals(False)
        # Force an update even if there is only one run (Qt won't emit currentIndexChanged
        # when the index stays at 0).
        if self.previewRunCombo.count() > 0:
            self.previewRunCombo.setCurrentIndex(0)


        self._update_preview_info()
        self._redraw_preview_plot()

    def get_pending_df(self) -> Optional[pd.DataFrame]:
        return self._pending_df

    def get_save_interval_minutes(self) -> int | None:
        """Return selected reduction interval in minutes (None = no reduction)."""
        try:
            return self.saveIntervalCombo.currentData()
        except Exception:
            return None

    def clear_pending_preview(self):
        self.set_pending_preview(None, None)

    # ---------------- Form building ----------------

    def _current_spec(self) -> CalcSpec:
        key = self.calcCombo.currentData()
        return self.registry[key]

    def _rebuild_form(self):

        # Update formula view (prefer LaTeX -> rendered image)
        spec = self._current_spec()
        self._set_formula_view(spec)
        # clear existing
        while self.formLayout.count():
            item = self.formLayout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)

        self._param_widgets = {}

        spec = self._current_spec()

        # input variables
        # Enable compact unit selectors shown inline next to the corresponding variable selector.
        skey = str(getattr(spec, "key", ""))
        offgas_inline = ("offgas" in skey)
        specific_rate_inline = skey.startswith("specific_rate_")
        growth_inline = skey.startswith("specific_growth_rate")
        qo2_inline = skey in {"qo2", "qco2"}
        kpi_inline = skey.startswith("kpi_")
        tip_inline = skey == "tip_speed"

        if offgas_inline:
            inline_map = {1: "flow_units", 2: "o2_units", 3: "co2_units", 4: "vol_units", 5: "air_flow_units", 6: "o2_flow_units"}
        elif specific_rate_inline:
            # Put unit/basis selectors right next to the concentration, biomass and volume variables.
            inline_map = {1: "c_per", 2: "biomass_per", 3: "vol_units"}
        elif growth_inline:
            # Growth-rate variants that use volume should have volume units right next to the V selector.
            inline_map = {2: "vol_units"} if any(getattr(p, "key", "") == "vol_units" for p in spec.params) else {}
        elif qo2_inline:
            # qO2 and qCO2: biomass basis belongs next to the biomass selector.
            inline_map = {2: "biomass_per"} if any(getattr(p, "key", "") == "biomass_per" for p in spec.params) else {}
        elif kpi_inline:
            # KPI calculations: keep unit/basis selectors right next to the corresponding variables.
            if skey in {"kpi_cumulative", "kpi_productivity"}:
                inline_map = {1: "c_per", 3: "biomass_per", 4: "vol_units"}
            elif skey == "kpi_yield":
                inline_map = {1: "biomass_per", 7: "vol_units"}
            else:
                inline_map = {}
        else:
            inline_map = {}

        # Tip speed: show the speed unit selector inline next to the RPM variable selector.
        if tip_inline:
            inline_map = {1: "speed_unit"}

        for i, label in enumerate(spec.input_vars, start=1):
            cb = QComboBox()
            cb.setProperty("is_var_combo", True)
            cb.addItem("")
            cb.addItems(self._var_list)

            if i in inline_map:
                roww = QWidget()
                hlay = QHBoxLayout(roww)
                hlay.setContentsMargins(0, 0, 0, 0)
                hlay.addWidget(cb, 3)

                ukey = inline_map[i]
                ucb = QComboBox()
                ucb.setProperty("is_unit_combo", True)
                if ukey in ("o2_units", "co2_units"):
                    # Explicit selection only. Default to Percent because most systems report %.
                    ucb.addItems(["Percent (0-100)", "Fraction (0-1)"])
                elif ukey in ("flow_units", "air_flow_units", "o2_flow_units"):
                    ucb.addItems(["L/min", "mL/min"])
                elif ukey == "c_per":
                    ucb.addItems(["per L", "per mL"])
                elif ukey == "biomass_per":
                    ucb.addItems(["per L", "per mL"])
                elif ukey == "c_per":
                    ucb.addItems(["per L", "per mL"])
                elif ukey == "vol_units":
                    ucb.addItems(["L", "mL"])
                elif ukey == "speed_unit":
                    ucb.addItems(["RPM", "1/s"])
                hlay.addWidget(ucb, 1)

                self.formLayout.addRow(f"{label}:", roww)
                self._param_widgets[f"var_{i}"] = cb
                self._param_widgets[ukey] = ucb
            else:
                self.formLayout.addRow(f"{label}:", cb)
                self._param_widgets[f"var_{i}"] = cb

        # parameters
        # If we created inline unit/basis selectors next to variables, skip rendering duplicates here.
        skip_param_keys = set(inline_map.values()) if inline_map else set()

        # Tip speed: render diameter input and its unit selector on one row.
        if tip_inline and any(getattr(p, "key", "") == "diameter_unit" for p in spec.params):
            skip_param_keys.add("diameter_unit")
        for p in spec.params:
            if p.key in skip_param_keys:
                self._param_widgets[p.key] = self._param_widgets.get(p.key)  # already created inline
                continue

            # Tip speed: inline diameter unit selector right next to the diameter value.
            if tip_inline and p.key == "impeller_diameter":
                # Build diameter spinbox
                w = QDoubleSpinBox()
                w.setDecimals(6)
                w.setRange(-1e12, 1e12)
                w.setValue(float(p.default) if p.default is not None else 0.0)

                # Build unit combo (from the diameter_unit param choices)
                unit_param = next((pp for pp in spec.params if getattr(pp, "key", "") == "diameter_unit"), None)
                ucb = QComboBox()
                ucb.setProperty("is_unit_combo", True)
                ucb.addItems([str(c) for c in (getattr(unit_param, "choices", None) or ["m", "cm", "mm"])])
                # Default
                default_u = getattr(unit_param, "default", "m") if unit_param is not None else "m"
                if default_u is not None:
                    ucb.setCurrentText(str(default_u))

                roww = QWidget()
                hlay = QHBoxLayout(roww)
                hlay.setContentsMargins(0, 0, 0, 0)
                hlay.addWidget(w, 3)
                hlay.addWidget(ucb, 1)

                self.formLayout.addRow(f"{p.label}:", roww)
                self._param_widgets[p.key] = w
                self._param_widgets["diameter_unit"] = ucb
                continue
            if getattr(p, "choices", None):
                w = QComboBox()
                w.addItems([str(c) for c in (p.choices or [])])
                if p.default is not None and str(p.default) in [str(c) for c in (p.choices or [])]:
                    w.setCurrentText(str(p.default))
            elif p.type == "int":
                w = QSpinBox()
                w.setRange(-10**9, 10**9)
                w.setValue(int(p.default))
            elif p.type == "float":
                w = QDoubleSpinBox()
                w.setDecimals(6)
                # For optional floats (default None), use the minimum value as a sentinel and show a friendly label.
                if p.default is None:
                    w.setRange(-1.0, 1e12)
                    w.setSpecialValueText("No limit")
                    w.setValue(w.minimum())
                else:
                    w.setRange(-1e12, 1e12)
                    w.setValue(float(p.default))
            elif p.type == "bool":
                w = QCheckBox()
                w.setChecked(bool(p.default))
            else:
                w = QLineEdit()
                if p.default is not None:
                    w.setText(str(p.default))
            self.formLayout.addRow(f"{p.label}:", w)
            self._param_widgets[p.key] = w

        # default output name if empty
        if not self.outputName.text().strip():
            # For tip speed, provide a useful default that includes the unit.
            if tip_inline:
                self.outputName.setText("Tip speed [m/s]")
            else:
                self.outputName.setText("")

        # --- live unit inference (informational) ---
        # Reconnect change signals for the newly created widgets.
        def _connect(w):
            try:
                if isinstance(w, QComboBox):
                    w.currentTextChanged.connect(self._update_output_unit_display)
                elif isinstance(w, QSpinBox):
                    w.valueChanged.connect(self._update_output_unit_display)
                elif isinstance(w, QDoubleSpinBox):
                    w.valueChanged.connect(self._update_output_unit_display)
                elif isinstance(w, QCheckBox):
                    w.stateChanged.connect(self._update_output_unit_display)
                elif isinstance(w, QLineEdit):
                    w.textChanged.connect(self._update_output_unit_display)
            except Exception:
                pass

        for w in self._param_widgets.values():
            _connect(w)
        _connect(self.outputName)
        self._update_output_unit_display()

        # update template dropdown for this calculation
        self._refresh_template_combo()


    def _collect_config_for_unit(self) -> dict:
        """Collect current UI selections into a config dict (without requiring an output name)."""
        spec = self._current_spec()
        cfg: dict = {}
        for i in range(1, len(spec.input_vars) + 1):
            cb = self._param_widgets.get(f"var_{i}")
            cfg[f"var_{i}"] = cb.currentText().strip() if isinstance(cb, QComboBox) else ""
        for p in spec.params:
            w = self._param_widgets.get(p.key)
            if w is None:
                continue
            if isinstance(w, QSpinBox):
                cfg[p.key] = int(w.value())
            elif isinstance(w, QDoubleSpinBox):
                if w.specialValueText() and w.value() == w.minimum():
                    cfg[p.key] = None
                else:
                    cfg[p.key] = float(w.value())
            elif isinstance(w, QCheckBox):
                cfg[p.key] = bool(w.isChecked())
            elif isinstance(w, QComboBox):
                cfg[p.key] = w.currentText()
            else:
                cfg[p.key] = str(w.text()).strip()
        return cfg


    def _infer_output_unit(self, spec: CalcSpec, cfg: dict) -> str:
        """Infer an output unit string from the calculation spec and selected unit/basis params.

        Note: the app does not yet store physical units for each base variable (e.g., g/L vs mmol/L).
        So this returns a *structured* unit expression that reflects the selected bases
        (per L vs per mL, L vs mL, /h) and points out when the result matches an input's unit.
        """
        key = str(getattr(spec, "key", ""))

        # Helpers
        c_per = str(cfg.get("c_per", "per L"))
        biomass_per = str(cfg.get("biomass_per", "per L"))
        vol_units = str(cfg.get("vol_units", "L"))

        def _vol_symbol():
            return "L" if vol_units == "L" else "mL"

        # Growth rate
        if key.startswith("specific_growth_rate"):
            return "1/h"

        # Offgas core rates (OUR/CER) are volumetric per time.
        if key in {"offgas_our", "our_offgas", "offgas_cer", "cer_offgas"}:
            return "(amount)/L/h"

        # Specific rates from concentration balance: compound per biomass per time.
        if key.startswith("specific_rate_"):
            # We don't know the compound mass unit, so show it symbolically.
            return "(compound)/(biomass)/h"

        # qO2/qCO2: (OUR or CER)/(biomass conc) -> amount/biomass/time
        if key in {"qo2", "qco2"}:
            return "(amount)/(biomass)/h"

        # RQ is a ratio
        if key == "rq":
            return "-"

        # KPI: Yield is a ratio
        if key == "kpi_yield":
            return "- (ratio)"

        # KPI: cumulative
        if key == "kpi_cumulative":
            kind = str(cfg.get("kind", "Amount in reactor (C·V)"))
            if kind.startswith("Amount"):
                # amount = C * V. C basis is per L or per mL; V is L or mL.
                return "(amount) (C×V)"
            return "(amount) (∫ q·X·V dt)"

        # KPI: productivity
        if key == "kpi_productivity":
            prod_type = str(cfg.get("prod_type", "Volumetric"))
            if prod_type.startswith("Volumetric"):
                return "(compound)/L/h"
            # specific productivity matches qP
            return "(compound)/(biomass)/h"

        # Transforms: derivative and moving average
        if key == "derivative":
            return "(input)/h"
        if key == "moving_average":
            return "same as input"

        # Default
        return ""


    def _update_output_unit_display(self):
        try:
            spec = self._current_spec()
            cfg = self._collect_config_for_unit()
            unit = self._infer_output_unit(spec, cfg)
            if unit:
                self.outputUnitLabel.setText(f"Unit: {unit}")
            else:
                self.outputUnitLabel.setText("")
        except Exception:
            self.outputUnitLabel.setText("")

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
                # If a special value text is set, treat the minimum as a "no value" sentinel.
                if w.specialValueText() and w.value() == w.minimum():
                    config[p.key] = None
                else:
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

        # Off-gas sanity hints
        ck = str(self._pending_meta.get("calc_key", ""))
        if ck in ("offgas_our","our_offgas") and "Value" in df.columns:
            vv = pd.to_numeric(df["Value"], errors="coerce")
            if vv.notna().any() and vv.median() < 0:
                msg += "  ⚠ OUR is negative (often means O2_out > O2_in or inlet mode/units mismatch)."
        if ck in {"offgas_our","offgas_cer","our_offgas","cer_offgas"} and "Value" in df.columns:
            # Warn if gas fractions look like percent but units set to fraction (or vice versa).
            pass

        # basic range
        if "Value" in df.columns:
            v = pd.to_numeric(df["Value"], errors="coerce")
            finite = v[np.isfinite(v)]
            if len(finite) > 0:
                msg += f" Range: {finite.min():.4g} … {finite.max():.4g}."

        # Show calibration model summary (formula + R²) if present.
        # We embed this in the 'Source' string in the calc plugin.
        ck = str(self._pending_meta.get("calc_key", ""))
        if ck == "calibrate_signal" and "Source" in df.columns:
            try:
                run_id = str(self.previewRunCombo.currentData() or "").strip()
                df_sel = df
                if run_id and "RunId" in df.columns:
                    df_sel = df[df["RunId"].astype(str) == run_id]
                # pick first non-empty source
                srcs = [s for s in df_sel["Source"].dropna().astype(str).unique().tolist() if s.strip()]
                if srcs:
                    # source format: "calc:<name> (<human>; R²=...; ref=...)"
                    src = srcs[0]
                    # Keep it readable: extract the content inside parentheses if present
                    if "(" in src and ")" in src:
                        inside = src.split("(", 1)[1].rsplit(")", 1)[0]
                        msg += f"  Fit: {inside}."
                    else:
                        msg += f"  Fit: {src}."
            except Exception:
                pass
        self.previewInfo.setText(msg)

    def _redraw_preview_plot(self):
        self.fig.clear()
        ax = self.fig.add_subplot(111)

        df = self._pending_df
        if df is None or df.empty:
            ax.text(0.5, 0.5, "No preview", ha="center", va="center")
            self.canvas.draw()
            return

        # Prefer stored RunId (userData), fall back to displayed label.
        run_id = str(self.previewRunCombo.currentData() or self.previewRunCombo.currentText()).strip()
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
    def _render_latex_to_pixmap(self, latex: str) -> Optional[QPixmap]:
        """Render a LaTeX-like string to a pixmap.

        We deliberately avoid requiring a full LaTeX installation (usetex=False).
        Matplotlib's mathtext does not support environments like \begin{aligned},
        so we support a small subset by splitting multiline formulas and rendering
        each line with mathtext.
        """
        try:
            src = (latex or "").strip()
            if not src:
                return None

            # Strip common wrappers.
            src = src.replace("\\begin{aligned}", "").replace("\\end{aligned}", "")
            src = src.replace("\\begin{align*}", "").replace("\\end{align*}", "")

            # Split into lines (handle both literal newlines and LaTeX line breaks).
            src = src.replace("\\\\", "\n")
            lines = [ln.strip() for ln in src.splitlines() if ln.strip()]
            # Remove alignment markers (&) which mathtext doesn't understand well.
            lines = [ln.replace("&", "") for ln in lines]

            # Use a more "math-like" font for the formula (STIX) and render at high DPI
            # so it stays crisp when scaled.
            # We set rcParams here (not globally) to avoid impacting the rest of the app.
            old_fontset = rcParams.get("mathtext.fontset", "dejavusans")
            old_family = rcParams.get("font.family", ["DejaVu Sans"])
            rcParams["mathtext.fontset"] = "stix"
            rcParams["font.family"] = ["STIXGeneral", "DejaVu Sans"]

            fig_h = max(1.6, 0.7 + 0.46 * len(lines))
            fig = Figure(figsize=(8.2, fig_h), dpi=320)
            canvas = FigureCanvasAgg(fig)
            ax = fig.add_axes([0, 0, 1, 1])
            ax.axis("off")

            import re

            # Render each line from top to bottom.
            top = 0.93
            step = 0.88 / max(1, len(lines))
            y = top
            for ln in lines:
                # Matplotlib mathtext supports only a subset of LaTeX.
                # Many of our formulas use headings like "\\textbf{...}".
                # Render such headings as plain (bold) text to avoid mathtext errors.
                m = re.match(r"^\\\\textbf\{(.+?)\}$", ln)
                if m:
                    heading = m.group(1).replace("\\\\,", " ")
                    ax.text(0.02, y, heading, fontsize=15, fontweight="bold", va="top", ha="left")
                else:
                    # Strip remaining \textbf{...} wrappers if present.
                    ln2 = re.sub(r"\\\\textbf\{([^}]*)\}", r"\\mathrm{\\1}", ln)
                    ax.text(0.02, y, f"${ln2}$", fontsize=20, va="top", ha="left")
                y -= step

            canvas.draw()
            buf = io.BytesIO()
            fig.savefig(
                buf,
                format="png",
                transparent=False,
                facecolor="white",
                bbox_inches="tight",
                pad_inches=0.18,
            )
            buf.seek(0)
            qimg = QImage.fromData(buf.getvalue(), "PNG")
            if qimg.isNull():
                return None
            pm = QPixmap.fromImage(qimg)
            return pm
        except Exception:
            return None
        finally:
            # Restore rcParams.
            try:
                rcParams["mathtext.fontset"] = old_fontset
                rcParams["font.family"] = old_family
            except Exception:
                pass

    @staticmethod
    def _latex_symbol_to_html(sym: str) -> str:
        """Convert simple LaTeX-ish subscripts to HTML with <sub>.

        Supports:
          - base_{sub}
          - base_sub
          - the same patterns with a trailing suffix, e.g. q_{CO_2}(t)
        """
        s = (sym or "").strip()
        if not s:
            return ""

        # Basic replacements for common gases.
        s = s.replace("CO_2", "CO₂").replace("O_2", "O₂").replace("N_2", "N₂")

        import re

        # base_{sub} with optional suffix
        m = re.match(r"^([A-Za-z]+)_\{([^}]+)\}(.*)$", s)
        if m:
            base, sub, suffix = m.group(1), m.group(2), m.group(3)
            sub = sub.replace("CO_2", "CO₂").replace("O_2", "O₂").replace("N_2", "N₂")
            return f"{html.escape(base)}<sub>{html.escape(sub)}</sub>{html.escape(suffix)}"

        # base_sub (no braces), e.g. V_M, with optional suffix
        m2 = re.match(r"^([A-Za-z]+)_([A-Za-z0-9]+)(.*)$", s)
        if m2:
            base, sub, suffix = m2.group(1), m2.group(2), m2.group(3)
            sub = sub.replace("CO_2", "CO₂").replace("O_2", "O₂").replace("N_2", "N₂")
            return f"{html.escape(base)}<sub>{html.escape(sub)}</sub>{html.escape(suffix)}"

        return html.escape(s)

    @staticmethod
    def _latex_inline_to_html(expr: str) -> str:
        """Convert a short LaTeX-ish inline expression to HTML.

        Supports multiple occurrences of base_{sub} and base_sub.
        Example: '1 − y_{O_2,⋅} − y_{CO_2,⋅}'
        """
        import re

        s = (expr or "")
        if not s:
            return ""

        # Normalize common gas tokens first.
        s = s.replace("CO_2", "CO₂").replace("O_2", "O₂").replace("N_2", "N₂")

        # Find subscript tokens.
        pat = re.compile(r"([A-Za-z]+)_\{([^}]+)\}|([A-Za-z]+)_([A-Za-z0-9]+)")
        out = []
        last = 0
        for m in pat.finditer(s):
            out.append(html.escape(s[last:m.start()]))
            if m.group(1) is not None:
                base, sub = m.group(1), m.group(2)
            else:
                base, sub = m.group(3), m.group(4)
            sub = sub.replace("CO_2", "CO₂").replace("O_2", "O₂").replace("N_2", "N₂")
            out.append(f"{html.escape(base)}<sub>{html.escape(sub)}</sub>")
            last = m.end()
        out.append(html.escape(s[last:]))
        return "".join(out)

    def _set_formula_view(self, spec):
        # Formula image
        latex = getattr(spec, "formula_latex", "") or ""
        self._formula_pixmap_raw = None
        if latex.strip():
            pm = self._render_latex_to_pixmap(latex.strip())
            if pm is not None:
                self._formula_pixmap_raw = pm
                self._apply_scaled_formula_pixmap()
                self.formulaImage.setText("")
            else:
                self.formulaImage.setPixmap(QPixmap())
                self.formulaImage.setText(getattr(spec, "formula", "") or "")
        else:
            # fallback: plain text
            self.formulaImage.setPixmap(QPixmap())
            self.formulaImage.setText(getattr(spec, "formula", "") or "")

        # Legend
        legend = getattr(spec, "formula_legend", None) or []
        if legend:
            # Preferred format: list of (symbol, description) tuples.
            # Fallback: list of strings.
            if isinstance(legend, list) and legend and isinstance(legend[0], (tuple, list)) and len(legend[0]) >= 2:
                rows = []
                for item in legend:
                    sym = str(item[0])
                    desc = str(item[1])
                    sym_html = self._latex_symbol_to_html(sym)
                    # Math-ish font for the symbol; normal UI font for the description.
                    # If the description is wrapped in $...$, treat it as a math-ish inline expression.
                    desc_is_math = desc.strip().startswith("$") and desc.strip().endswith("$") and len(desc.strip()) >= 2
                    if desc_is_math:
                        inner = desc.strip()[1:-1]
                        desc_html = self._latex_inline_to_html(inner)
                        desc_style = "font-family: STIXGeneral, Cambria Math, Times New Roman; font-size: 13pt; color:#000"
                    else:
                        desc_html = html.escape(desc)
                        desc_style = "font-size:10pt; color:#000"
                    rows.append(
                        "<tr>"
                        f"<td style='padding:2px 10px 2px 0; white-space:nowrap; font-family: STIXGeneral, Cambria Math, Times New Roman; font-size: 13pt; color:#000'>{sym_html}</td>"
                        f"<td style='padding:2px 0; {desc_style}'>{desc_html}</td>"
                        "</tr>"
                    )
                table = (
                    "<div style='font-size:11pt; color:#000'>"
                    "<b>Variables</b>"
                    "<table style='margin-top:6px; border-collapse:collapse;'>"
                    + "".join(rows)
                    + "</table></div>"
                )
                self.formulaLegend.setText(table)
            else:
                items = "<br>".join([html.escape(str(x)) for x in legend])
                self.formulaLegend.setText(f"<b>Variables</b><br>{items}")
        else:
            self.formulaLegend.setText("")

    def _apply_scaled_formula_pixmap(self):
        """Scale the raw formula pixmap to the current label size smoothly."""
        if self._formula_pixmap_raw is None:
            return
        target = self.formulaImage.size()
        pm = self._formula_pixmap_raw.scaled(
            target,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.formulaImage.setPixmap(pm)

    def _show_calc_help(self):
        """Show a help dialog explaining the selected calculation and its inputs."""
        try:
            key = self.calcCombo.currentData()
            spec = self.registry.get(key) if key else None
            if spec is None:
                QMessageBox.information(self, "Help", "No calculation selected.")
                return

            dlg = QDialog(self)
            dlg.setWindowTitle(f"Help — {spec.name}")
            dlg.setMinimumSize(740, 520)
            lay = QVBoxLayout(dlg)

            tb = QTextBrowser()
            tb.setOpenExternalLinks(False)
            tb.setStyleSheet("QTextBrowser{background:#ffffff; color:#000000; border:1px solid #bbb; border-radius:6px; padding:10px;}")

            # Build HTML help from spec metadata.
            desc = html.escape(getattr(spec, "description", "") or "")
            inputs = getattr(spec, "input_vars", None) or []
            params = getattr(spec, "params", None) or []

            inputs_html = "".join([f"<li>{html.escape(str(x))}</li>" for x in inputs]) or "<li>(none)</li>"

            param_rows = []
            for p in params:
                try:
                    name = html.escape(getattr(p, "label", getattr(p, "name", "")) or "")
                    keyp = html.escape(getattr(p, "name", "") or "")
                    default = getattr(p, "default", None)
                    default_txt = "" if default is None else html.escape(str(default))
                    help_txt = html.escape(getattr(p, "help", "") or "")
                    choices = getattr(p, "choices", None) or []
                    choices_txt = "" if not choices else html.escape(", ".join(map(str, choices)))
                    extra = []
                    if default_txt:
                        extra.append(f"default: <code>{default_txt}</code>")
                    if choices_txt:
                        extra.append(f"choices: <code>{choices_txt}</code>")
                    extra_txt = ("<br>" + " • ".join(extra)) if extra else ""
                    param_rows.append(
                        "<tr>"
                        f"<td style='padding:6px 10px; white-space:nowrap'><b>{name}</b><br><span style='color:#666'><code>{keyp}</code></span></td>"
                        f"<td style='padding:6px 10px'>{help_txt}{extra_txt}</td>"
                        "</tr>"
                    )
                except Exception:
                    continue

            params_html = "".join(param_rows) or "<tr><td style='padding:6px 10px' colspan='2'>(none)</td></tr>"

            tb.setHtml(
                "<h2 style='margin:0 0 8px 0'>" + html.escape(spec.name) + "</h2>"
                + (f"<p style='margin:0 0 10px 0'>{desc}</p>" if desc else "")
                + (lambda u: f"<p style='margin:0 0 10px 0'><b>Output unit:</b> <code>{html.escape(u)}</code></p>" if u else "")(self._infer_output_unit(spec, self._collect_config_for_unit()))
                + "<h3 style='margin:14px 0 6px 0'>How to use</h3>"
                + "<ol style='margin-top:0'>"
                + "<li>Select the required input variables. If you want to use calculated variables, enable the checkbox in the top right.</li>"
                + "<li>Adjust parameters (e.g., units, switch time, smoothing) as needed.</li>"
                + "<li>Click <b>Compute preview</b>, sanity-check the plot, then <b>Save to database</b>.</li>"
                + "</ol>"
                + "<h3 style='margin:14px 0 6px 0'>Required inputs</h3>"
                + f"<ul style='margin-top:0'>{inputs_html}</ul>"
                + "<h3 style='margin:14px 0 6px 0'>Parameters</h3>"
                + "<table style='border-collapse:collapse; width:100%' border='1' cellpadding='0' cellspacing='0'>"
                + "<tbody>" + params_html + "</tbody></table>"
            )

            lay.addWidget(tb, 1)

            # Also show the rendered formula image if available.
            if self._formula_pixmap_raw is not None:
                img = QLabel()
                img.setAlignment(Qt.AlignmentFlag.AlignCenter)
                img.setStyleSheet("background:#fff; border:1px solid #bbb; border-radius:6px; padding:6px;")
                img.setPixmap(self._formula_pixmap_raw.scaledToWidth(680, Qt.TransformationMode.SmoothTransformation))
                lay.addWidget(QLabel("Formula:"))
                lay.addWidget(img)

            btns = QHBoxLayout()
            btns.addStretch(1)
            close_btn = QPushButton("Close")
            close_btn.clicked.connect(dlg.accept)
            btns.addWidget(close_btn)
            lay.addLayout(btns)

            dlg.exec()
        except Exception as e:
            QMessageBox.warning(self, "Help", f"Failed to open help: {e}")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._apply_scaled_formula_pixmap()