
from __future__ import annotations

from dataclasses import dataclass
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QGroupBox, QRadioButton, QButtonGroup,
    QLabel, QComboBox, QCheckBox, QPushButton, QLineEdit, QFileDialog, QMessageBox,
    QSpinBox
)

@dataclass
class ExportOptions:
    scope: str  # 'checked' | 'selected' | 'experiment'
    variables: str  # 'all' | 'checked'
    fmt: str  # 'csv_long' | 'xlsx_wide'
    csv_delimiter: str
    include_metadata_sheet: bool
    reduce_enabled: bool
    reduce_every_value: int
    reduce_every_unit: str  # 'min' | 'h'
    path: str

class ExportDataDialog(QDialog):
    def __init__(self, parent=None, default_path: str = "", has_checked_vars: bool = False):
        super().__init__(parent)
        self.setWindowTitle("Export data")
        self.setModal(True)

        self._opts: ExportOptions | None = None

        layout = QVBoxLayout(self)

        # Scope
        g_scope = QGroupBox("Runs to export")
        scope_l = QVBoxLayout(g_scope)
        self.rb_checked = QRadioButton("Checked runs (plot selection)")
        self.rb_selected = QRadioButton("Highlighted/selected runs")
        self.rb_experiment = QRadioButton("All runs in selected experiment")
        self.rb_checked.setChecked(True)
        scope_l.addWidget(self.rb_checked)
        scope_l.addWidget(self.rb_selected)
        scope_l.addWidget(self.rb_experiment)
        layout.addWidget(g_scope)

        self.scope_group = QButtonGroup(self)
        for rb in (self.rb_checked, self.rb_selected, self.rb_experiment):
            self.scope_group.addButton(rb)

        # Variables
        g_vars = QGroupBox("Variables")
        vars_l = QVBoxLayout(g_vars)
        self.rb_vars_all = QRadioButton("All variables (for chosen runs)")
        self.rb_vars_checked = QRadioButton("Only checked variables (from variable list)")
        # Default: if user has checked vars, use checked; else all.
        if has_checked_vars:
            self.rb_vars_checked.setChecked(True)
        else:
            self.rb_vars_all.setChecked(True)
        vars_l.addWidget(self.rb_vars_all)
        vars_l.addWidget(self.rb_vars_checked)
        layout.addWidget(g_vars)

        # Format
        fmt_row = QHBoxLayout()
        fmt_row.addWidget(QLabel("Format:"))
        self.fmt_combo = QComboBox()
        self.fmt_combo.addItem("CSV (.csv) – long format", userData="csv_long")
        self.fmt_combo.addItem("Excel (.xlsx) – wide format", userData="xlsx_wide")
        fmt_row.addWidget(self.fmt_combo, 1)
        layout.addLayout(fmt_row)

        # CSV options
        csv_row = QHBoxLayout()
        csv_row.addWidget(QLabel("CSV delimiter:"))
        self.csv_delim = QComboBox()
        self.csv_delim.addItem("Comma (,)", userData=",")
        self.csv_delim.addItem("Semicolon (;)", userData=";")
        self.csv_delim.addItem("Tab (\t)", userData="\t")
        self.csv_delim.setCurrentIndex(1)  # semicolon default (common in EU/Excel)
        csv_row.addWidget(self.csv_delim, 1)
        layout.addLayout(csv_row)

        # Reduction options
        g_red = QGroupBox("Reduce data")
        red_l = QHBoxLayout(g_red)
        self.reduce_check = QCheckBox("Export every")
        self.reduce_check.setChecked(False)
        self.reduce_value = QSpinBox()
        self.reduce_value.setRange(1, 10_000)
        self.reduce_value.setValue(60)
        self.reduce_unit = QComboBox()
        self.reduce_unit.addItem("min", userData="min")
        self.reduce_unit.addItem("h", userData="h")
        red_l.addWidget(self.reduce_check)
        red_l.addWidget(self.reduce_value)
        red_l.addWidget(self.reduce_unit)
        red_l.addStretch()
        layout.addWidget(g_red)

        # XLSX options
        self.chk_meta_sheet = QCheckBox("Include run metadata sheet (Excel only)")
        self.chk_meta_sheet.setChecked(True)
        layout.addWidget(self.chk_meta_sheet)

        # Path
        path_row = QHBoxLayout()
        path_row.addWidget(QLabel("Output file:"))
        self.path_edit = QLineEdit()
        self.path_edit.setText(default_path or "")
        path_row.addWidget(self.path_edit, 1)
        self.browse_btn = QPushButton("Browse…")
        self.browse_btn.clicked.connect(self._browse)
        path_row.addWidget(self.browse_btn)
        layout.addLayout(path_row)

        # Buttons
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self.ok_btn = QPushButton("Export")
        self.ok_btn.clicked.connect(self._on_ok)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(self.cancel_btn)
        btn_row.addWidget(self.ok_btn)
        layout.addLayout(btn_row)

        self.fmt_combo.currentIndexChanged.connect(self._sync_widgets)
        self._sync_widgets()
        self._sync_ok_enabled()

        self.path_edit.textChanged.connect(self._sync_ok_enabled)

    def _sync_ok_enabled(self):
        self.ok_btn.setEnabled(bool(self.path_edit.text().strip()))

    def _sync_widgets(self):
        fmt = self.fmt_combo.currentData()
        is_csv = (fmt == "csv_long")
        self.csv_delim.setEnabled(is_csv)
        self.chk_meta_sheet.setEnabled(fmt == "xlsx_wide")

        # If user changed format, adjust suggested extension if empty
        p = self.path_edit.text().strip()
        if p:
            return

    def _browse(self):
        fmt = self.fmt_combo.currentData()
        if fmt == "csv_long":
            path, _ = QFileDialog.getSaveFileName(self, "Export CSV", "", "CSV (*.csv)")
            if path and not path.lower().endswith(".csv"):
                path += ".csv"
        else:  # xlsx_wide
            path, _ = QFileDialog.getSaveFileName(self, "Export Excel", "", "Excel (*.xlsx)")
            if path and not path.lower().endswith(".xlsx"):
                path += ".xlsx"
        if path:
            self.path_edit.setText(path)

    def _on_ok(self):
        path = self.path_edit.text().strip()
        fmt = self.fmt_combo.currentData()
        # Normalize extension to chosen format
        if fmt == "csv_long" and path and not path.lower().endswith(".csv"):
            path += ".csv"
        if fmt == "xlsx_wide" and path:
            # Replace a wrong extension if user typed it (e.g., .csv)
            if path.lower().endswith(".csv"):
                path = path[:-4] + ".xlsx"
            elif not path.lower().endswith(".xlsx"):
                path += ".xlsx"
        # write back normalized path for consistency
        self.path_edit.setText(path)
        if not path:
            QMessageBox.warning(self, "Export", "Please choose an output file.")
            return

        scope = "checked" if self.rb_checked.isChecked() else "selected" if self.rb_selected.isChecked() else "experiment"
        variables = "checked" if self.rb_vars_checked.isChecked() else "all"
        fmt = self.fmt_combo.currentData()
        csv_delim = self.csv_delim.currentData()
        include_meta = bool(self.chk_meta_sheet.isChecked())
        reduce_enabled = bool(self.reduce_check.isChecked())
        reduce_every_value = int(self.reduce_value.value())
        reduce_every_unit = str(self.reduce_unit.currentData())

        self._opts = ExportOptions(
            scope=scope,
            variables=variables,
            fmt=fmt,
            csv_delimiter=csv_delim,
            include_metadata_sheet=include_meta,
            reduce_enabled=reduce_enabled,
            reduce_every_value=reduce_every_value,
            reduce_every_unit=reduce_every_unit,
            path=path,
        )
        self.accept()

    @property
    def options(self) -> ExportOptions | None:
        return self._opts