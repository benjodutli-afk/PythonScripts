from __future__ import annotations

from typing import Dict, Optional

import html
import json

import pandas as pd

from PyQt6.QtCore import pyqtSignal, Qt, QSettings
from PyQt6.QtGui import QStandardItemModel, QStandardItem, QFont
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QComboBox, QLineEdit,
    QSpinBox, QDoubleSpinBox, QPushButton, QFormLayout, QGroupBox,
    QListWidget, QListWidgetItem, QMessageBox, QCheckBox, QTextBrowser,
    QToolButton, QAbstractItemView, QDialog, QDialogButtonBox, QInputDialog
)

from stats import StatsSpec, StatsResult


class OptionalFloatInput(QWidget):
    """Checkbox + spinbox that can represent a float or None."""

    def __init__(self, *, decimals: int = 6, parent: QWidget | None = None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)

        self.chk = QCheckBox()
        self.chk.setToolTip("Enable this limit")
        lay.addWidget(self.chk)

        self.spin = QDoubleSpinBox()
        self.spin.setDecimals(decimals)
        self.spin.setMaximum(1e18)
        self.spin.setMinimum(-1e18)
        self.spin.setEnabled(False)
        lay.addWidget(self.spin, 1)

        self.chk.toggled.connect(self.spin.setEnabled)

    def set_value(self, value: float | None):
        if value is None:
            self.chk.setChecked(False)
            self.spin.setValue(0.0)
        else:
            self.chk.setChecked(True)
            try:
                self.spin.setValue(float(value))
            except Exception:
                self.spin.setValue(0.0)

    def value(self) -> float | None:
        if not self.chk.isChecked():
            return None
        return float(self.spin.value())


class AliasSetMultiSelect(QWidget):
    """Multi-select widget for choosing one or more alias-set roles."""

    changed = pyqtSignal()

    def __init__(self, alias_sets: dict[str, list[str]] | None = None, parent: QWidget | None = None):
        super().__init__(parent)
        self._alias_sets: dict[str, list[str]] = {}
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)

        self.list = QListWidget()
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.list.itemSelectionChanged.connect(self.changed)
        lay.addWidget(self.list)

        self.set_alias_sets(alias_sets or {})

    def set_alias_sets(self, alias_sets: dict[str, list[str]]):
        prev = set(self.get_selected())
        self._alias_sets = {str(k): list(v or []) for k, v in (alias_sets or {}).items()}
        self.list.blockSignals(True)
        try:
            self.list.clear()
            for name in sorted(self._alias_sets.keys(), key=lambda s: s.lower()):
                it = QListWidgetItem(name)
                self.list.addItem(it)
                if name in prev:
                    it.setSelected(True)
        finally:
            self.list.blockSignals(False)

    def get_selected(self) -> list[str]:
        return [it.text() for it in self.list.selectedItems()]

    def set_selected(self, names: list[str]):
        want = set([str(n) for n in (names or [])])
        self.list.blockSignals(True)
        try:
            for i in range(self.list.count()):
                it = self.list.item(i)
                it.setSelected(it.text() in want)
        finally:
            self.list.blockSignals(False)


class MultiVariablePicker(QWidget):
    """Select multiple variable names for a single measurement concept.

    This solves cross-system nomenclature issues (e.g. DO [%] vs pO2 [%]).
    """

    changed = pyqtSignal()
    # Emitted when user wants to persist the current candidates as a global alias set
    saveAsRequested = pyqtSignal(list)  # selected candidates

    def __init__(
        self,
        available: list[str] | None = None,
        parent: QWidget | None = None,
        *,
        show_alias_selector: bool = True,
    ):
        super().__init__(parent)
        self._available = sorted({str(v) for v in (available or []) if str(v).strip()})
        self._alias_sets: dict[str, list[str]] = {}
        self._show_alias_selector = bool(show_alias_selector)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)

        top = QHBoxLayout()
        if self._show_alias_selector:
            top.addWidget(QLabel("Alias set:"))
            self.aliasCombo = QComboBox()
            self.aliasCombo.setMinimumWidth(160)
            self.aliasCombo.currentIndexChanged.connect(self._apply_alias_set)
            top.addWidget(self.aliasCombo)

        self.combo = QComboBox()
        self.combo.setEditable(True)
        self.combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.combo.setMinimumWidth(220)
        top.addWidget(self.combo, 1)

        self.btn_add = QToolButton()
        self.btn_add.setText("Add")
        self.btn_add.clicked.connect(self._add_current)
        top.addWidget(self.btn_add)

        self.btn_clear = QToolButton()
        self.btn_clear.setText("Clear")
        self.btn_clear.clicked.connect(self.clear)
        top.addWidget(self.btn_clear)

        self.btn_save = QToolButton()
        self.btn_save.setText("Save as…")
        self.btn_save.setToolTip("Save current candidates as a reusable alias set")
        self.btn_save.clicked.connect(lambda: self.saveAsRequested.emit(self.get_selected()))
        top.addWidget(self.btn_save)
        lay.addLayout(top)

        self.list = QListWidget()
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.list.setMaximumHeight(90)
        self.list.itemDoubleClicked.connect(lambda _it: self._remove_selected())
        lay.addWidget(self.list)

        rm_row = QHBoxLayout()
        rm_row.addStretch(1)
        self.btn_remove = QToolButton()
        self.btn_remove.setText("Remove selected")
        self.btn_remove.clicked.connect(self._remove_selected)
        rm_row.addWidget(self.btn_remove)
        lay.addLayout(rm_row)

        self.set_available(self._available)

        if self._show_alias_selector:
            self.set_alias_sets({})

    def set_alias_sets(self, alias_sets: dict[str, list[str]]):
        """Provide global alias sets: {"Dissolved oxygen": ["DO [%]", "pO2 [%]"]}."""
        self._alias_sets = {str(k): [str(v) for v in (vals or [])] for k, vals in (alias_sets or {}).items()}
        if not self._show_alias_selector:
            return
        prev = self.aliasCombo.currentText() if hasattr(self, "aliasCombo") else ""
        self.aliasCombo.blockSignals(True)
        try:
            self.aliasCombo.clear()
            self.aliasCombo.addItem("")
            for name in sorted(self._alias_sets.keys(), key=lambda s: s.lower()):
                self.aliasCombo.addItem(name)
            if prev:
                idx = self.aliasCombo.findText(prev)
                if idx >= 0:
                    self.aliasCombo.setCurrentIndex(idx)
        finally:
            self.aliasCombo.blockSignals(False)

    def _apply_alias_set(self):
        if not self._show_alias_selector:
            return
        name = (self.aliasCombo.currentText() or "").strip()
        if not name:
            return
        vals = self._alias_sets.get(name, [])
        # Do not filter values by current availability; allow cross-system synonyms.
        self.set_selected(list(dict.fromkeys([v for v in vals if str(v).strip()])))
        self.changed.emit()

    def set_available(self, available: list[str]):
        self._available = sorted({str(v) for v in (available or []) if str(v).strip()})
        self.combo.blockSignals(True)
        try:
            self.combo.clear()
            self.combo.addItem("")
            self.combo.addItems(self._available)
        finally:
            self.combo.blockSignals(False)
        # IMPORTANT: Do NOT drop existing selections just because they're not
        # currently available. This is required for cross-system nomenclature
        # where synonyms might not exist in the currently selected runs.

    def _add_current(self):
        txt = (self.combo.currentText() or "").strip()
        if not txt:
            return
        existing = set(self.get_selected())
        if txt in existing:
            return
        it = QListWidgetItem(txt)
        self.list.addItem(it)
        self.changed.emit()

    def _remove_selected(self):
        for it in list(self.list.selectedItems()):
            row = self.list.row(it)
            self.list.takeItem(row)
        self.changed.emit()

    def clear(self):
        self.list.clear()
        self.changed.emit()

    def get_selected(self) -> list[str]:
        return [self.list.item(i).text() for i in range(self.list.count())]

    def set_selected(self, values: list[str]):
        self.list.clear()
        for v in (values or []):
            v = str(v).strip()
            if not v:
                continue
            self.list.addItem(QListWidgetItem(v))


class AliasSetEditDialog(QDialog):
    """Create or edit a single alias set (name + candidate variable names)."""

    def __init__(
        self,
        *,
        available_vars: list[str],
        existing_name: str | None = None,
        existing_values: list[str] | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Alias set")
        self._available_vars = available_vars or []

        layout = QVBoxLayout(self)

        form = QFormLayout()
        self.nameEdit = QLineEdit()
        if existing_name:
            self.nameEdit.setText(existing_name)
        form.addRow("Name:", self.nameEdit)

        self.picker = MultiVariablePicker(self._available_vars, show_alias_selector=False)
        self.picker.set_selected(existing_values or [])
        form.addRow("Candidates:", self.picker)

        layout.addLayout(form)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        layout.addWidget(btns)

    def get_data(self) -> tuple[str, list[str]]:
        name = (self.nameEdit.text() or "").strip()
        vals = [v for v in (self.picker.get_selected() or []) if str(v).strip()]
        # de-duplicate preserving order
        vals = list(dict.fromkeys(vals))
        return name, vals


class AliasSetManagerDialog(QDialog):
    """Manage global alias sets stored in QSettings."""

    def __init__(
        self,
        *,
        alias_sets: dict[str, list[str]],
        available_vars: list[str],
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Alias sets")
        self.resize(650, 420)

        self._available_vars = available_vars or []
        self._alias_sets: dict[str, list[str]] = {str(k): list(v or []) for k, v in (alias_sets or {}).items()}

        root = QVBoxLayout(self)

        mid = QHBoxLayout()
        root.addLayout(mid, 1)

        self.list = QListWidget()
        self.list.setMinimumWidth(220)
        self.list.currentRowChanged.connect(self._render_preview)
        mid.addWidget(self.list)

        right = QVBoxLayout()
        mid.addLayout(right, 1)

        self.preview = QTextBrowser()
        self.preview.setHtml("<i>Select an alias set to preview its candidates.</i>")
        right.addWidget(self.preview, 1)

        btn_row = QHBoxLayout()
        self.btn_add = QPushButton("Add")
        self.btn_edit = QPushButton("Edit")
        self.btn_remove = QPushButton("Remove")
        self.btn_add.clicked.connect(self._add)
        self.btn_edit.clicked.connect(self._edit)
        self.btn_remove.clicked.connect(self._remove)
        btn_row.addWidget(self.btn_add)
        btn_row.addWidget(self.btn_edit)
        btn_row.addWidget(self.btn_remove)
        btn_row.addStretch(1)
        right.addLayout(btn_row)

        bottom = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bottom.accepted.connect(self.accept)
        bottom.rejected.connect(self.reject)
        root.addWidget(bottom)

        self._refresh_list(select_first=True)

    def _refresh_list(self, *, select_first: bool = False, select_name: str | None = None):
        self.list.blockSignals(True)
        try:
            self.list.clear()
            for name in sorted(self._alias_sets.keys(), key=lambda s: s.lower()):
                self.list.addItem(QListWidgetItem(name))
        finally:
            self.list.blockSignals(False)

        if select_name:
            items = self.list.findItems(select_name, Qt.MatchFlag.MatchExactly)
            if items:
                self.list.setCurrentItem(items[0])
                return
        if select_first and self.list.count() > 0:
            self.list.setCurrentRow(0)
        else:
            self._render_preview()

    def _current_name(self) -> str | None:
        it = self.list.currentItem()
        return it.text() if it else None

    def _render_preview(self, *_):
        name = self._current_name()
        if not name:
            self.preview.setHtml("<i>No alias set selected.</i>")
            return
        vals = self._alias_sets.get(name, [])
        safe = "<br/>".join([html.escape(str(v)) for v in vals]) if vals else "<i>(empty)</i>"
        self.preview.setHtml(f"<b>{html.escape(name)}</b><br/><br/>{safe}")

    def _add(self):
        dlg = AliasSetEditDialog(available_vars=self._available_vars, parent=self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        name, vals = dlg.get_data()
        if not name:
            QMessageBox.warning(self, "Alias sets", "Please enter a name.")
            return
        if name in self._alias_sets:
            QMessageBox.warning(self, "Alias sets", f"An alias set named '{name}' already exists.")
            return
        self._alias_sets[name] = vals
        self._refresh_list(select_name=name)

    def _edit(self):
        name = self._current_name()
        if not name:
            return
        dlg = AliasSetEditDialog(
            available_vars=self._available_vars,
            existing_name=name,
            existing_values=self._alias_sets.get(name, []),
            parent=self,
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        new_name, vals = dlg.get_data()
        if not new_name:
            QMessageBox.warning(self, "Alias sets", "Please enter a name.")
            return
        if new_name != name and new_name in self._alias_sets:
            QMessageBox.warning(self, "Alias sets", f"An alias set named '{new_name}' already exists.")
            return
        # Rename if needed
        if new_name != name:
            self._alias_sets.pop(name, None)
        self._alias_sets[new_name] = vals
        self._refresh_list(select_name=new_name)

    def _remove(self):
        name = self._current_name()
        if not name:
            return
        if QMessageBox.question(self, "Alias sets", f"Remove alias set '{name}'?") != QMessageBox.StandardButton.Yes:
            return
        self._alias_sets.pop(name, None)
        self._refresh_list(select_first=True)

    def get_alias_sets(self) -> dict[str, list[str]]:
        # de-duplicate + normalize
        out: dict[str, list[str]] = {}
        for k, vals in self._alias_sets.items():
            k = str(k).strip()
            if not k:
                continue
            clean = [str(v).strip() for v in (vals or []) if str(v).strip()]
            out[k] = list(dict.fromkeys(clean))
        return out


class StatisticsTab(QWidget):
    """UI for defining + previewing statistics (plugin-based)."""

    computeRequested = pyqtSignal(str, dict)  # (stat_key, config)

    def __init__(self, registry: Dict[str, StatsSpec]):
        super().__init__()
        self.registry = registry
        self.qsettings = QSettings("BPDB", "BioprocessDataBank")

        # Global alias sets (measurement concept -> candidate variable names)
        self._alias_sets: dict[str, list[str]] = self._load_alias_sets()

        self._param_widgets: dict[str, object] = {}
        self._base_vars: list[str] = []
        self._pending: StatsResult | None = None

        self._build_ui()

    # -------- Alias set persistence --------

    def _load_alias_sets(self) -> dict[str, list[str]]:
        """Load alias sets from QSettings."""
        raw = self.qsettings.value("stats/alias_sets", "{}")
        try:
            data = json.loads(raw) if isinstance(raw, str) else (raw or {})
        except Exception:
            data = {}
        out: dict[str, list[str]] = {}
        if isinstance(data, dict):
            for k, vals in data.items():
                k = str(k).strip()
                if not k:
                    continue
                if not isinstance(vals, (list, tuple)):
                    continue
                clean = [str(v).strip() for v in vals if str(v).strip()]
                out[k] = list(dict.fromkeys(clean))
        return out

    def _save_alias_sets(self):
        try:
            self.qsettings.setValue("stats/alias_sets", json.dumps(self._alias_sets, ensure_ascii=False))
        except Exception:
            # Non-fatal
            pass

    # -------- Public API --------

    def set_available_variables(self, base_vars: list[str]):
        self._base_vars = sorted({str(v) for v in (base_vars or []) if str(v).strip()})
        # Update variable pickers in the form
        for w in self._param_widgets.values():
            if isinstance(w, MultiVariablePicker):
                w.set_available(self._base_vars)

    def set_pending_result(self, res: StatsResult | None):
        self._pending = res
        self._render_result()

    # -------- UI --------

    def _build_ui(self):
        layout = QVBoxLayout(self)

        def_group = QGroupBox("Define statistic")
        def_layout = QVBoxLayout(def_group)

        top = QHBoxLayout()
        top.addWidget(QLabel("Statistic:"))
        self.statCombo = QComboBox()
        self._populate_combo()
        self.statCombo.currentIndexChanged.connect(self._rebuild_form)
        top.addWidget(self.statCombo, 1)

        self.aliasBtn = QPushButton("Alias sets…")
        self.aliasBtn.setToolTip("Define reusable alias sets for cross-system variable nomenclature")
        self.aliasBtn.clicked.connect(self._on_manage_alias_sets)
        top.addWidget(self.aliasBtn)

        self.computeBtn = QPushButton("Compute")
        self.computeBtn.clicked.connect(self._on_compute_clicked)
        top.addWidget(self.computeBtn)
        def_layout.addLayout(top)

        self.formBox = QGroupBox("Inputs & parameters")
        self.formLayout = QFormLayout(self.formBox)
        def_layout.addWidget(self.formBox)
        layout.addWidget(def_group)

        prev_group = QGroupBox("Results")
        prev_layout = QVBoxLayout(prev_group)
        self.resultInfo = QLabel("No statistic computed yet.")
        self.resultInfo.setWordWrap(True)
        prev_layout.addWidget(self.resultInfo)
        self.resultView = QTextBrowser()
        self.resultView.setOpenExternalLinks(False)
        prev_layout.addWidget(self.resultView, 1)
        layout.addWidget(prev_group, 1)

        self._rebuild_form()

    def _populate_combo(self):
        prev_key = None
        try:
            prev_key = self.statCombo.currentData()
        except Exception:
            prev_key = None

        model = QStandardItemModel()
        groups: dict[str, list[StatsSpec]] = {}
        for key, spec in (self.registry or {}).items():
            cat = (spec.category or "Other").strip() or "Other"
            groups.setdefault(cat, []).append(spec)

        if not groups:
            self.statCombo.clear()
            self.statCombo.addItem("(no statistics registered)", userData=None)
            self.statCombo.setEnabled(False)
            return
        self.statCombo.setEnabled(True)

        row_for_key: dict[str, int] = {}
        row = 0
        for cat in sorted(groups.keys(), key=lambda s: s.lower()):
            header = QStandardItem(cat)
            f = QFont(); f.setBold(True)
            header.setFont(f)
            header.setFlags(Qt.ItemFlag.NoItemFlags)
            model.appendRow(header)
            row += 1

            for spec in sorted(groups[cat], key=lambda sp: sp.name.lower()):
                item = QStandardItem(f"  {spec.name}")
                item.setData(spec.key, Qt.ItemDataRole.UserRole)
                model.appendRow(item)
                row_for_key[spec.key] = row
                row += 1

        self.statCombo.setModel(model)

        if prev_key in row_for_key:
            self.statCombo.setCurrentIndex(row_for_key[prev_key])
        else:
            # first selectable item
            for i in range(self.statCombo.count()):
                if self.statCombo.itemData(i) is not None:
                    self.statCombo.setCurrentIndex(i)
                    break

    def _current_spec(self) -> StatsSpec:
        key = self.statCombo.currentData()
        return self.registry[key]

    def _on_manage_alias_sets(self):
        """Open the global alias set manager dialog."""
        dlg = AliasSetManagerDialog(
            alias_sets=self._alias_sets,
            available_vars=self._base_vars,
            parent=self,
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        self._alias_sets = dlg.get_alias_sets()
        self._save_alias_sets()
        # Refresh all existing variable pickers
        for w in self._param_widgets.values():
            if isinstance(w, MultiVariablePicker):
                w.set_alias_sets(self._alias_sets)

    def _on_save_alias_set_from_picker(self, candidates: list):
        """Save the current candidate variable list as a global alias set."""
        vals = [str(v).strip() for v in (candidates or []) if str(v).strip()]
        vals = list(dict.fromkeys(vals))
        if not vals:
            QMessageBox.information(self, "Alias sets", "Nothing to save: the candidate list is empty.")
            return

        name, ok = QInputDialog.getText(self, "Save alias set", "Alias set name:")
        if not ok:
            return
        name = (name or "").strip()
        if not name:
            QMessageBox.warning(self, "Alias sets", "Please enter a name.")
            return
        if name in self._alias_sets:
            if QMessageBox.question(
                self,
                "Alias sets",
                f"Alias set '{name}' already exists. Overwrite it?",
            ) != QMessageBox.StandardButton.Yes:
                return

        self._alias_sets[name] = vals
        self._save_alias_sets()

        # Refresh all alias selectors so the new set is immediately available
        for w in self._param_widgets.values():
            if isinstance(w, MultiVariablePicker):
                w.set_alias_sets(self._alias_sets)
            elif isinstance(w, AliasSetMultiSelect):
                w.set_alias_sets(self._alias_sets)

    def _rebuild_form(self):
        while self.formLayout.count():
            item = self.formLayout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self._param_widgets.clear()

        spec = self._current_spec()

        # Variable pickers (multi-select)
        for i, label in enumerate(spec.input_vars or []):
            w = MultiVariablePicker(self._base_vars)
            w.set_alias_sets(self._alias_sets)
            w.saveAsRequested.connect(self._on_save_alias_set_from_picker)
            self._param_widgets[f"var_{i+1}"] = w
            self.formLayout.addRow(label + ":", w)

        # Parameter widgets
        for p in spec.params or []:
            if p.type == "int":
                w = QSpinBox()
                w.setMaximum(10**9)
                if p.default is not None:
                    try:
                        w.setValue(int(p.default))
                    except Exception:
                        pass
            elif p.type == "float":
                # If default is None, treat as optional (checkbox to enable)
                if p.default is None:
                    w = OptionalFloatInput(decimals=6)
                    w.set_value(None)
                else:
                    w = QDoubleSpinBox()
                    w.setDecimals(6)
                    w.setMaximum(1e18)
                    w.setMinimum(-1e18)
                    try:
                        w.setValue(float(p.default))
                    except Exception:
                        pass
            elif p.type == "bool":
                w = QCheckBox()
                w.setChecked(bool(p.default))
            elif p.type == "alias_set_multi":
                w = AliasSetMultiSelect(self._alias_sets)
                # default may be a list of names
                if isinstance(p.default, (list, tuple)):
                    w.set_selected(list(p.default))
            else:
                if p.choices:
                    w = QComboBox()
                    w.addItems([str(c) for c in p.choices])
                    if p.default in p.choices:
                        w.setCurrentText(str(p.default))
                else:
                    w = QLineEdit()
                    if p.default is not None:
                        w.setText(str(p.default))

            if p.help:
                w.setToolTip(p.help)
            self._param_widgets[p.key] = w
            self.formLayout.addRow(p.label + ":", w)

        # Optional: show description
        desc = QLabel(html.escape(spec.description or ""))
        desc.setWordWrap(True)
        desc.setStyleSheet("color:#888;")
        self.formLayout.addRow("", desc)

    def _collect_config(self) -> dict:
        cfg: dict = {}
        for k, w in self._param_widgets.items():
            if isinstance(w, MultiVariablePicker):
                cfg[k] = w.get_selected()
            elif isinstance(w, AliasSetMultiSelect):
                cfg[k] = w.get_selected()
            elif isinstance(w, QSpinBox):
                cfg[k] = int(w.value())
            elif isinstance(w, OptionalFloatInput):
                cfg[k] = w.value()
            elif isinstance(w, QDoubleSpinBox):
                cfg[k] = float(w.value())
            elif isinstance(w, QCheckBox):
                cfg[k] = bool(w.isChecked())
            elif isinstance(w, QComboBox):
                cfg[k] = str(w.currentText())
            elif isinstance(w, QLineEdit):
                txt = w.text()
                cfg[k] = txt
        # Provide global alias sets to plugins (read-only)
        cfg["_alias_sets"] = dict(self._alias_sets)
        return cfg

    def _on_compute_clicked(self):
        try:
            key = self.statCombo.currentData()
            if not key:
                return
            cfg = self._collect_config()
            self.computeRequested.emit(key, cfg)
        except Exception as e:
            QMessageBox.critical(self, "Statistics", f"Failed to start statistic: {e}")

    def _render_result(self):
        res = self._pending
        if res is None or res.table is None or res.table.empty:
            self.resultInfo.setText("No results.")
            self.resultView.setHtml("<i>No results to display.</i>")
            return

        self.resultInfo.setText("Computed successfully.")
        try:
            css = """
            <style>
            body { color: #e6e6e6; }
            table { border-collapse: collapse; margin-bottom: 18px; }
            th, td { padding: 4px 8px; border: 1px solid #555; }
            th { background: #2b2b2b; color: #f0f0f0; }
            td { background: #1e1e1e; color: #e6e6e6; }
            h3 { margin: 10px 0 6px 0; }
            </style>
            """

            sections = []
            main_tbl = res.table.copy()
            sections.append(main_tbl.to_html(index=False, border=0))

            for name, tbl in (res.extra_tables or {}).items():
                if tbl is None or getattr(tbl, "empty", False):
                    continue
                safe_name = html.escape(str(name))
                sections.append(f"<h3>{safe_name}</h3>" + tbl.to_html(index=False, border=0))

            self.resultView.setHtml(css + "\n".join(sections))
        except Exception:
            # Fallback to text
            self.resultView.setPlainText(str(res.table))
