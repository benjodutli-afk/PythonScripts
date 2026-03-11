import sys
import os
import json
import uuid
import sqlite3
import hashlib
from datetime import datetime
from io_utils import sha256_file, read_csv_smart, prepare_df, online_linestyles, offline_markers
from storage import Storage


import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import host_subplot
import mpl_toolkits.axisartist as AA

from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout,QCompleter, QPushButton, QFileDialog,
    QLabel, QLineEdit, QListWidget, QListWidgetItem, QSizePolicy,
    QMessageBox, QCheckBox, QDialog, QTextEdit, QTableWidget, QTableWidgetItem, QComboBox,
    QHeaderView, QSplitter, QInputDialog, QFormLayout, QMenu, QTabWidget,
    QToolButton, QFrame
)
from PyQt6.QtCore import Qt, QPoint, QTimer
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas






############################################
# Dialogs
############################################
class AxisSettingsDialog(QDialog):
    def __init__(self, parent, variables, settings_dict):
        super().__init__(parent)
        self.setWindowTitle("Axis settings (per variable)")
        self.resize(860, 420)

        self.variables = list(variables)
        self.settings = {k: dict(v) for k, v in (settings_dict or {}).items()}

        layout = QVBoxLayout(self)

        self.table = QTableWidget(len(self.variables), 6, self)
        self.table.setHorizontalHeaderLabels(
            ["Variable", "Auto", "Y min", "Y max", "Scale", "Force bottom=0"]
        )
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for c in range(1, 6):
            self.table.horizontalHeader().setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)

        for r, var in enumerate(self.variables):
            s = self.settings.get(
                var,
                {"auto": True, "ymin": None, "ymax": None, "scale": "linear", "force0": False},
            )

            it = QTableWidgetItem(var)
            it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(r, 0, it)

            auto_it = QTableWidgetItem("")
            auto_it.setFlags(auto_it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            auto_it.setCheckState(Qt.CheckState.Checked if s.get("auto", True) else Qt.CheckState.Unchecked)
            self.table.setItem(r, 1, auto_it)

            ymin = "" if s.get("ymin", None) is None else str(s["ymin"])
            ymax = "" if s.get("ymax", None) is None else str(s["ymax"])
            self.table.setItem(r, 2, QTableWidgetItem(ymin))
            self.table.setItem(r, 3, QTableWidgetItem(ymax))

            combo = QComboBox()
            combo.addItems(["linear", "log"])
            combo.setCurrentText(s.get("scale", "linear"))
            self.table.setCellWidget(r, 4, combo)

            f0_it = QTableWidgetItem("")
            f0_it.setFlags(f0_it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            f0_it.setCheckState(Qt.CheckState.Checked if s.get("force0", False) else Qt.CheckState.Unchecked)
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


class ExperimentMetadataDialog(QDialog):
    def __init__(self, parent, name: str, notes: str):
        super().__init__(parent)
        self.setWindowTitle("Edit experiment")
        self.resize(520, 220)

        layout = QVBoxLayout(self)
        form = QFormLayout()

        self.nameEdit = QLineEdit()
        self.nameEdit.setText(name or "")
        form.addRow("Experiment name:", self.nameEdit)

        self.notesEdit = QLineEdit()
        self.notesEdit.setText(notes or "")
        form.addRow("Notes:", self.notesEdit)

        layout.addLayout(form)

        btns = QHBoxLayout()
        btns.addStretch()
        ok_btn = QPushButton("OK")
        ok_btn.clicked.connect(self.accept)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btns.addWidget(ok_btn)
        btns.addWidget(cancel_btn)
        layout.addLayout(btns)

    def get_result(self):
        name = self.nameEdit.text().strip()
        if not name:
            raise ValueError("Experiment name cannot be empty.")
        notes = self.notesEdit.text().strip()
        return name, notes


class ExperimentPickerDialog(QDialog):
    def __init__(self, parent, experiments: list[tuple[str, str]], title="Select experiment(s)"):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(600, 420)

        self.experiments = experiments

        layout = QVBoxLayout(self)
        self.list = QListWidget()
        for exp_id, exp_name in experiments:
            it = QListWidgetItem(exp_name)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Unchecked)
            it.setData(Qt.ItemDataRole.UserRole, exp_id)
            self.list.addItem(it)
        layout.addWidget(self.list)

        btns = QHBoxLayout()
        btns.addStretch()
        ok_btn = QPushButton("OK")
        ok_btn.clicked.connect(self.accept)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btns.addWidget(ok_btn)
        btns.addWidget(cancel_btn)
        layout.addLayout(btns)

    def selected_experiment_ids(self) -> list[str]:
        out = []
        for i in range(self.list.count()):
            it = self.list.item(i)
            if it.checkState() == Qt.CheckState.Checked:
                out.append(it.data(Qt.ItemDataRole.UserRole))
        return out


class RunMetadataDialog(QDialog):
    def __init__(
        self,
        parent,
        run_name: str,
        keys: list[str],
        existing: dict,
        *,
        vocab: dict[str, list[str]] | None = None,
        strain_suggestions: list[str] | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle(f"Run metadata: {run_name}")
        self.resize(680, 420)

        self.keys = list(keys)
        self.vocab = vocab or {}
        self.strain_suggestions = list(strain_suggestions or [])

        self.widgets: dict[str, object] = {}

        layout = QVBoxLayout(self)
        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)

        for k in self.keys:
            existing_val = (existing or {}).get(k, "") or ""

            # Controlled vocabulary -> dropdown
            if k in self.vocab:
                cb = QComboBox()
                cb.setEditable(False)
                cb.addItem("")  # allow empty
                for opt in self.vocab[k]:
                    cb.addItem(opt)
                # keep unknown existing values visible (legacy)
                if existing_val and existing_val not in self.vocab[k]:
                    cb.addItem(existing_val)
                cb.setCurrentText(existing_val)
                self.widgets[k] = cb
                form.addRow(k, cb)
                continue

            # Strain -> free text with autocomplete
            if k == "Strain":
                e = QLineEdit()
                e.setText(existing_val)
                if self.strain_suggestions:
                    comp = QCompleter(self.strain_suggestions, self)
                    comp.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
                    comp.setFilterMode(Qt.MatchFlag.MatchContains)
                    e.setCompleter(comp)
                self.widgets[k] = e
                form.addRow(k, e)
                continue

            # Comments -> multiline
            if k == "Comments":
                te = QTextEdit()
                te.setAcceptRichText(False)
                te.setMinimumHeight(90)
                te.setPlainText(existing_val)
                self.widgets[k] = te
                form.addRow(k, te)
                continue

            # Default -> single line text
            e = QLineEdit()
            e.setText(existing_val)
            self.widgets[k] = e
            form.addRow(k, e)

        layout.addLayout(form)

        btns = QHBoxLayout()
        btns.addStretch()
        ok_btn = QPushButton("OK")
        ok_btn.clicked.connect(self.accept)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btns.addWidget(ok_btn)
        btns.addWidget(cancel_btn)
        layout.addLayout(btns)

    def get_result(self) -> dict:
        out: dict[str, str] = {}
        for k in self.keys:
            w = self.widgets.get(k)
            if isinstance(w, QComboBox):
                out[k] = (w.currentText() or "").strip()
            elif isinstance(w, QTextEdit):
                out[k] = (w.toPlainText() or "").strip()
            elif isinstance(w, QLineEdit):
                out[k] = (w.text() or "").strip()
            else:
                out[k] = ""
        return out

    


class ImportRunMetadataDialog(QDialog):
    """
    Table-style metadata entry for a list of run/process names.
    Returns:
      - mapping: {run_name: {key: value, ...}, ...}
      - overwrite: bool
    """
    def __init__(
        self,
        parent,
        run_names: list[str],
        keys: list[str],
        prefill_by_run: dict[str, dict] | None = None,
        default_overwrite: bool = True,
        *,
        vocab: dict[str, list[str]] | None = None,
        strain_suggestions: list[str] | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Add run metadata (recommended)")
        self.resize(1040, 560)

        self.run_names = list(run_names)
        self.keys = list(keys)
        self.prefill_by_run = prefill_by_run or {}
        self.vocab = vocab or {}
        self.strain_suggestions = list(strain_suggestions or [])

        layout = QVBoxLayout(self)

        info = QLabel(
            "Fill metadata per run/process.\n"
            "Tip: You can fill the first row and then click 'Copy first row → all'.\n"
            "Dropdowns are controlled vocabularies; Strain is free text with suggestions; Comments is multiline."
        )
        info.setWordWrap(True)
        layout.addWidget(info)

        self.overwriteCheck = QCheckBox("Overwrite existing values (if run already has metadata)")
        self.overwriteCheck.setChecked(bool(default_overwrite))
        layout.addWidget(self.overwriteCheck)

        self.table = QTableWidget(len(self.run_names), 1 + len(self.keys), self)
        headers = ["Run / Process"] + self.keys
        self.table.setHorizontalHeaderLabels(headers)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        for c in range(1, self.table.columnCount()):
            if self.table.horizontalHeaderItem(c).text() == "Comments":
                self.table.horizontalHeader().setSectionResizeMode(c, QHeaderView.ResizeMode.Stretch)
            else:
                self.table.horizontalHeader().setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)

        self._cell_widgets: dict[tuple[int, str], object] = {}

        for r, rn in enumerate(self.run_names):
            it = QTableWidgetItem(rn)
            it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(r, 0, it)

            pre = self.prefill_by_run.get(rn, {}) or {}

            for j, k in enumerate(self.keys, start=1):
                v = (pre.get(k, "") or "")

                if k in self.vocab:
                    cb = QComboBox()
                    cb.setEditable(False)
                    cb.addItem("")
                    for opt in self.vocab[k]:
                        cb.addItem(opt)
                    if v and v not in self.vocab[k]:
                        cb.addItem(v)
                    cb.setCurrentText(v)
                    self.table.setCellWidget(r, j, cb)
                    self._cell_widgets[(r, k)] = cb
                    continue

                if k == "Strain":
                    e = QLineEdit()
                    e.setText(v)
                    if self.strain_suggestions:
                        comp = QCompleter(self.strain_suggestions, self)
                        comp.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
                        comp.setFilterMode(Qt.MatchFlag.MatchContains)
                        e.setCompleter(comp)
                    self.table.setCellWidget(r, j, e)
                    self._cell_widgets[(r, k)] = e
                    continue

                if k == "Comments":
                    te = QTextEdit()
                    te.setAcceptRichText(False)
                    te.setPlainText(v)
                    te.setMinimumHeight(70)
                    self.table.setCellWidget(r, j, te)
                    self._cell_widgets[(r, k)] = te
                    self.table.setRowHeight(r, max(self.table.rowHeight(r), 82))
                    continue

                self.table.setItem(r, j, QTableWidgetItem(v))

        layout.addWidget(self.table)

        btns = QHBoxLayout()
        self.btn_copy = QPushButton("Copy first row → all")
        self.btn_copy.clicked.connect(self.copy_first_row_to_all)
        btns.addWidget(self.btn_copy)

        btns.addStretch()

        ok_btn = QPushButton("Continue import")
        ok_btn.clicked.connect(self.accept)
        cancel_btn = QPushButton("Cancel import")
        cancel_btn.clicked.connect(self.reject)
        btns.addWidget(ok_btn)
        btns.addWidget(cancel_btn)
        layout.addLayout(btns)

    def _get_cell_value(self, r: int, k: str) -> str:
        w = self._cell_widgets.get((r, k))
        if isinstance(w, QComboBox):
            return (w.currentText() or "").strip()
        if isinstance(w, QTextEdit):
            return (w.toPlainText() or "").strip()
        if isinstance(w, QLineEdit):
            return (w.text() or "").strip()
        col = 1 + self.keys.index(k)
        it = self.table.item(r, col)
        return (it.text().strip() if it else "")

    def _set_cell_value(self, r: int, k: str, value: str):
        w = self._cell_widgets.get((r, k))
        if isinstance(w, QComboBox):
            opts = [w.itemText(i) for i in range(w.count())]
            if value and value not in opts:
                w.addItem(value)
            w.setCurrentText(value)
            return
        if isinstance(w, QTextEdit):
            w.setPlainText(value or "")
            return
        if isinstance(w, QLineEdit):
            w.setText(value or "")
            return
        col = 1 + self.keys.index(k)
        it = self.table.item(r, col)
        if it is None:
            it = QTableWidgetItem("")
            self.table.setItem(r, col, it)
        it.setText(value or "")

    def copy_first_row_to_all(self):
        if self.table.rowCount() < 1:
            return
        for k in self.keys:
            v0 = self._get_cell_value(0, k)
            for r in range(1, self.table.rowCount()):
                self._set_cell_value(r, k, v0)

    def get_result(self):
        mapping: dict[str, dict[str, str]] = {}
        for r in range(self.table.rowCount()):
            rn = self.table.item(r, 0).text()
            kv: dict[str, str] = {}
            for k in self.keys:
                kv[k] = self._get_cell_value(r, k)
            mapping[rn] = kv
        overwrite = self.overwriteCheck.isChecked()
        return mapping, overwrite



############################################
# Main App
############################################
class DataBankApp(QWidget):
    PROCESS_KEYS = ["System", "Media", "Feedingstrategy", "Processmode", "Strain", "Comments"]

    METADATA_VOCAB = {
        "System": [
            "Pre-pilot3/UD50", "ambr250", "MiniFors 1L", "MiniFors 2L", "MiniFors 4L",
            "Pre-pilot1_2", "D-DCU 30L", "D-DCU 100L", "STR 50L", "Shake flask",
            "Biolector I", "BioLector XT"
        ],
        "Media": ["Chemically defined", "Complex"],
        "Feedingstrategy": ["Step-wise", "Linear", "Exponential", "Constant"],
        "Processmode": ["Batch", "Fedbatch", "Continuous (chemostat)", "Continuous (perfusion)"],
    }


    def __init__(self, storage: Storage):
        super().__init__()
        self.storage = storage

        self.current_project_id = None
        self.current_experiment_id = None

        # Highlighting: "pinned" runs via right-click star
        self.pinned_highlight_run_ids = set()
        self.run_map = {}          # run_id -> info
        self.run_check_state = {}  # run_id -> bool

        self.data_df = None
        self.axis_settings = {}
        self.var_check_state = {}

        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.timeout.connect(self.refresh_plot_data)

        self.initUI()
        self.refresh_projects()

    def refresh_plot_data(self):
        """
        Timer callback to refresh the plot preview.
        Kept separate so we can debounce frequent UI updates.
        """
        try:
        # If your app uses an embedded preview canvas:
            self.updatePreview()
        except Exception as e:
        # Avoid hard-crashing on plotting issues
            try:
                from PyQt6.QtWidgets import QMessageBox
                QMessageBox.warning(self, "Plot refresh error", str(e))
            except Exception:
                print("Plot refresh error:", e)


    def delete_selected_project(self):
        it = self.projectList.currentItem()
        if not it:
            QMessageBox.information(self, "No selection", "Select a project first.")
            return

        project_id = it.data(Qt.ItemDataRole.UserRole)
        project_name = it.text().replace("★", "").strip()

        # Optional: prevent deleting the last project (you can remove this if you want)
        # projects = self.storage.list_projects()
        # if len(projects) <= 1:
        #     QMessageBox.information(self, "Not allowed", "You cannot delete the last project.")
        #     return

        msg = (
            f"You are about to DELETE the project:\n\n"
            f"  {project_name}\n\n"
            f"This will permanently delete ALL data in this project:\n"
            f"  • experiments\n"
            f"  • runs/processes\n"
            f"  • measurements\n"
            f"  • metadata\n\n"
            f"This cannot be undone.\n\n"
            f"Do you want to continue?"
        )

        if not self.confirm_delete("Delete project", msg):
            return

        try:
            self.storage.delete_project(project_id)
        except Exception as e:
            QMessageBox.critical(self, "Delete failed", str(e))
            return

        # Clear current selections
        self.current_project_id = None
        self.current_experiment_id = None
        self.projectSummaryLabel.setText("Selected project: —")
        self.experimentSummaryLabel.setText("Selected experiment: —")
        self.expList.clear()
        self.runBrowser.clear()
        self.data_df = None
        self.varListWidget.clear()
        self.var_check_state.clear()
        self.fig.clf()
        self.canvas.draw()

        # Refresh UI
        self.refresh_projects()
        self.refresh_experiments()
        self.refresh_run_browser()


    def archive_selected_project(self):
        it = self.projectList.currentItem()
        if not it:
            QMessageBox.information(self, "No selection", "Select a project first.")
            return

        project_id = it.data(Qt.ItemDataRole.UserRole)
        project_name = it.text().replace("★", "").replace("(archived)", "").strip()

        if not self.confirm_delete(
            "Archive project",
            f"Archive project '{project_name}'?\n\n"
            "This will hide the project (and its experiments) from normal lists.\n"
            "Data is NOT deleted and can be restored.\n\nContinue?"
        ):
            return

        try:
            self.storage.archive_project(project_id)
        except Exception as e:
            QMessageBox.critical(self, "Archive failed", str(e))
            return

        if self.current_project_id == project_id:
            self.current_project_id = None
            self.current_experiment_id = None
            self.projectSummaryLabel.setText("Selected project: —")
            self.experimentSummaryLabel.setText("Selected experiment: —")
            self.expList.clear()
            self.runBrowser.clear()
            self.data_df = None
            self.varListWidget.clear()
            self.var_check_state.clear()
            self.fig.clf()
            self.canvas.draw()

        self.refresh_projects()
        self.refresh_experiments()
        self.refresh_run_browser()
        self.schedule_refresh_plot_data(0)

    def restore_selected_project(self):
        it = self.projectList.currentItem()
        if not it:
            QMessageBox.information(self, "No selection", "Select a project first.")
            return

        project_id = it.data(Qt.ItemDataRole.UserRole)
        project_name = it.text().replace("★", "").replace("(archived)", "").strip()

        try:
            self.storage.restore_project(project_id)
        except Exception as e:
            QMessageBox.critical(self, "Restore failed", str(e))
            return

        QMessageBox.information(self, "Restored", f"Project '{project_name}' restored.")
        self.refresh_projects()

    def archive_experiment(self):
        it = self.expList.currentItem()
        if not it:
            return
        exp_id = it.data(Qt.ItemDataRole.UserRole)

        if not self.confirm_delete(
            "Archive experiment",
            "Archive selected experiment?\n\n"
            "This hides it from normal lists. Data is NOT deleted and can be restored.\n\nContinue?"
        ):
            return

        try:
            self.storage.archive_experiment(exp_id)
        except Exception as e:
            QMessageBox.critical(self, "Archive failed", str(e))
            return

        if self.current_experiment_id == exp_id:
            self.current_experiment_id = None
            self.experimentSummaryLabel.setText("Selected experiment: —")

        self.refresh_experiments()
        self.refresh_run_browser()
        self.schedule_refresh_plot_data()

    def restore_experiment(self):
        it = self.expList.currentItem()
        if not it:
            return
        exp_id = it.data(Qt.ItemDataRole.UserRole)

        try:
            self.storage.restore_experiment(exp_id)
        except Exception as e:
            QMessageBox.critical(self, "Restore failed", str(e))
            return

        self.refresh_experiments()

    def confirm_delete(self, title: str, message: str) -> bool:
        resp = QMessageBox.question(
            self,
            title,
            message,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No
        )
        return resp == QMessageBox.StandardButton.Yes


    def set_selected_project_as_default(self):
        it = self.projectList.currentItem()
        if not it:
            QMessageBox.information(self, "No selection", "Select a project first.")
            return
        pid = it.data(Qt.ItemDataRole.UserRole)
        self.storage.set_default_project(pid)
        self.refresh_projects()

    def clear_default_project(self):
        self.storage.set_default_project(None)
        self.refresh_projects()

    def _strain_suggestions_for_current_project(self) -> list[str]:
            try:
                pid = getattr(self, "current_project_id", None)
                if not pid:
                    return []
                return self.storage.distinct_run_metadata_values_in_project(pid, "Strain")
            except Exception:
                return []

    def initUI(self):
        self.setWindowTitle("Bioprocess DataBank")
        self.setGeometry(100, 100, 1750, 980)

        root = QHBoxLayout(self)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter)

        ########################################
        # LEFT SIDE: Collapsible sections
        ########################################
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(6, 6, 6, 6)
        left_layout.setSpacing(8)

        def make_section(title: str):
            header = QToolButton()
            header.setText(title)
            header.setCheckable(True)
            header.setChecked(True)
            header.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            header.setArrowType(Qt.ArrowType.DownArrow)
            header.setStyleSheet("QToolButton { font-weight: bold; padding: 6px; }")

            content = QFrame()
            content.setFrameShape(QFrame.Shape.StyledPanel)
            content_layout = QVBoxLayout(content)
            content_layout.setContentsMargins(8, 8, 8, 8)
            content_layout.setSpacing(6)

            def toggle(checked: bool):
                content.setVisible(checked)
                header.setArrowType(Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow)

            header.toggled.connect(toggle)
            return header, content, content_layout

        # Projects
        proj_header, proj_content, proj_layout = make_section("Projects")
        left_layout.addWidget(proj_header)

        self.projectSummaryLabel = QLabel("Selected project: —")
        self.projectSummaryLabel.setStyleSheet("QLabel { color: #cfcfcf; padding: 2px 8px; }")
        left_layout.addWidget(self.projectSummaryLabel)

        proj_layout.addWidget(QLabel("Projects:"))
        self.projectList = QListWidget()
        self.projectList.itemSelectionChanged.connect(self.on_project_selected)
        proj_layout.addWidget(self.projectList)

        self.showArchivedProjectsCheck = QCheckBox("Show archived projects")
        self.showArchivedProjectsCheck.setChecked(False)
        self.showArchivedProjectsCheck.stateChanged.connect(self.refresh_projects)
        proj_layout.addWidget(self.showArchivedProjectsCheck)

        # Buttons inside the *content* area (not on the header)
        proj_btns = QHBoxLayout()
        self.btn_new_project = QPushButton("New project")
        self.btn_new_project.clicked.connect(self.create_project)
        proj_btns.addWidget(self.btn_new_project)

        self.btn_set_default_project = QPushButton("Set as default")
        self.btn_set_default_project.clicked.connect(self.set_selected_project_as_default)
        proj_btns.addWidget(self.btn_set_default_project)

        self.btn_clear_default_project = QPushButton("Clear default")
        self.btn_clear_default_project.clicked.connect(self.clear_default_project)
        proj_btns.addWidget(self.btn_clear_default_project)

        self.btn_archive_project = QPushButton("Archive project")
        self.btn_archive_project.clicked.connect(self.archive_selected_project)
        proj_btns.addWidget(self.btn_archive_project)

        self.btn_restore_project = QPushButton("Restore project")
        self.btn_restore_project.clicked.connect(self.restore_selected_project)
        proj_btns.addWidget(self.btn_restore_project)


        proj_btns.addStretch()
        proj_layout.addLayout(proj_btns)

        left_layout.addWidget(proj_content)


        # Experiments
        exp_header, exp_content, exp_layout = make_section("Experiments")
        left_layout.addWidget(exp_header)

        self.experimentSummaryLabel = QLabel("Selected experiment: —")
        self.experimentSummaryLabel.setStyleSheet("QLabel { color: #cfcfcf; padding: 2px 8px; }")
        left_layout.addWidget(self.experimentSummaryLabel)

        exp_layout.addWidget(QLabel("Experiments:"))
        self.expSearch = QLineEdit()
        self.expSearch.setPlaceholderText("Search experiments (name/notes)…")
        self.expSearch.textChanged.connect(self.refresh_experiments)
        exp_layout.addWidget(self.expSearch)

        self.expList = QListWidget()
        self.expList.itemSelectionChanged.connect(self.on_experiment_selected)
        exp_layout.addWidget(self.expList)

        self.showArchivedExperimentsCheck = QCheckBox("Show archived experiments")
        self.showArchivedExperimentsCheck.setChecked(False)
        self.showArchivedExperimentsCheck.stateChanged.connect(self.refresh_experiments)
        exp_layout.addWidget(self.showArchivedExperimentsCheck)

        exp_btns1 = QHBoxLayout()
        self.btn_import_new = QPushButton("Import → New experiment")
        self.btn_import_new.clicked.connect(self.import_new_experiment)
        exp_btns1.addWidget(self.btn_import_new)

        self.btn_append = QPushButton("Append → Selected experiment")
        self.btn_append.clicked.connect(self.append_to_selected_experiment)
        exp_btns1.addWidget(self.btn_append)
        exp_layout.addLayout(exp_btns1)

        exp_btns2 = QHBoxLayout()
        self.btn_edit_exp = QPushButton("Edit experiment")
        self.btn_edit_exp.clicked.connect(self.edit_experiment)
        exp_btns2.addWidget(self.btn_edit_exp)

        self.btn_archive_exp = QPushButton("Archive experiment")
        self.btn_archive_exp.clicked.connect(self.archive_experiment)
        exp_btns2.addWidget(self.btn_archive_exp)

        self.btn_restore_exp = QPushButton("Restore experiment")
        self.btn_restore_exp.clicked.connect(self.restore_experiment)
        exp_btns2.addWidget(self.btn_restore_exp)
        exp_layout.addLayout(exp_btns2)

        left_layout.addWidget(exp_content)

        # Runs
        runs_header, runs_content, runs_layout = make_section("Runs / Processes")
        left_layout.addWidget(runs_header)

        runs_layout.addWidget(QLabel("Runs / Processes (check = plot, select = highlight):"))
        runs_layout.addWidget(QLabel("Tip: use Ctrl/Shift to select multiple runs for highlighting (does not affect plotting)."))
        self.runSearch = QLineEdit()
        self.runSearch.setPlaceholderText("Search runs… (name / experiment / metadata)")
        self.runSearch.textChanged.connect(self.refresh_run_browser)
        runs_layout.addWidget(self.runSearch)

        # Missing metadata helpers
        self.onlyMissingMetaCheck = QCheckBox("Only runs with missing metadata")
        self.onlyMissingMetaCheck.setChecked(False)
        self.onlyMissingMetaCheck.stateChanged.connect(self.refresh_run_browser)


        self.missingMetaKeyCombo = QComboBox()
        self.missingMetaKeyCombo.addItem("Any required field")
        self.missingMetaKeyCombo.addItems(["System", "Media", "Feedingstrategy", "Processmode", "Strain"])
        self.missingMetaKeyCombo.currentIndexChanged.connect(self.refresh_run_browser)
        self.onlyMissingMetaCheck.stateChanged.connect(self.on_project_selected)
        self.missingMetaKeyCombo.currentIndexChanged.connect(self.on_project_selected)



        missingRow = QHBoxLayout()
        missingRow.addWidget(self.onlyMissingMetaCheck)
        missingRow.addWidget(QLabel("Missing:"))
        missingRow.addWidget(self.missingMetaKeyCombo)
        missingRow.addStretch()
        runs_layout.addLayout(missingRow)


        tip = QLabel("Tip: ☑ = plot run, click/Ctrl/Shift-select = highlight. Right‑click a run to pin ★.")
        tip.setWordWrap(True)
        tip.setStyleSheet("QLabel { color: #bdbdbd; padding: 2px 2px; }")
        runs_layout.addWidget(tip)

        self.runBrowser = QListWidget()
        self.runBrowser.itemChanged.connect(self.on_run_item_changed)
        self.runBrowser.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.runBrowser.itemSelectionChanged.connect(self.schedule_refresh_plot_data)
        self.runBrowser.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.runBrowser.customContextMenuRequested.connect(self.open_run_context_menu)
        runs_layout.addWidget(self.runBrowser)

        run_btns = QHBoxLayout()
        self.btn_clear_run = QPushButton("Clear run selection")
        self.btn_clear_run.clicked.connect(self.clear_run_selection)
        run_btns.addWidget(self.btn_clear_run)

        self.btn_assign = QPushButton("Assign selected run(s)…")
        self.btn_assign.clicked.connect(self.assign_selected_runs)
        run_btns.addWidget(self.btn_assign)

        self.btn_unassign = QPushButton("Unassign selected from selected experiment")
        self.btn_unassign.clicked.connect(self.unassign_selected_runs_from_selected_experiment)
        run_btns.addWidget(self.btn_unassign)
        runs_layout.addLayout(run_btns)

        self.btn_edit_runmeta = QPushButton("Edit metadata of selected run (one)")
        self.btn_edit_runmeta.clicked.connect(self.edit_single_run_metadata)
        runs_layout.addWidget(self.btn_edit_runmeta)

        left_layout.addWidget(runs_content)

        # Default fold state
        proj_header.setChecked(False)
        exp_header.setChecked(False)
        runs_header.setChecked(True)

        splitter.addWidget(left)
        left.setMinimumWidth(520)

        ########################################
        # RIGHT SIDE: Tabs
        ########################################
        right = QWidget()
        right_layout = QVBoxLayout(right)

        self.rightTabs = QTabWidget()
        right_layout.addWidget(self.rightTabs)

        # Visualization
        tab_viz = QWidget()
        mainLayout = QVBoxLayout(tab_viz)

        self.activeLabel = QLabel("Select run(s) in the Runs list.")
        mainLayout.addWidget(self.activeLabel)

        mainLayout.addWidget(QLabel("Select Variables:"))
        self.varSearch = QLineEdit()
        self.varSearch.setPlaceholderText("Search variables...")
        self.varSearch.textChanged.connect(self.filterVarList)
        mainLayout.addWidget(self.varSearch)

        self.varListWidget = QListWidget()
        self.varListWidget.itemChanged.connect(self.onVarItemChanged)
        mainLayout.addWidget(self.varListWidget)

        varBtns = QHBoxLayout()
        b = QPushButton("Select All")
        b.clicked.connect(self.selectAllVars)
        varBtns.addWidget(b)
        b = QPushButton("Clear")
        b.clicked.connect(self.clearVars)
        varBtns.addWidget(b)
        varBtns.addStretch()
        mainLayout.addLayout(varBtns)

        btnLayout = QHBoxLayout()
        self.btn_preview = QPushButton("Update Preview")
        self.btn_preview.clicked.connect(self.updatePreview)
        btnLayout.addWidget(self.btn_preview)

        self.btn_axis = QPushButton("Axis settings…")
        self.btn_axis.clicked.connect(self.openAxisSettings)
        btnLayout.addWidget(self.btn_axis)

        self.btn_full = QPushButton("Create Full Plot")
        self.btn_full.clicked.connect(self.createFullPlot)
        btnLayout.addWidget(self.btn_full)

        btnLayout.addStretch()
        mainLayout.addLayout(btnLayout)

        legendLayout = QHBoxLayout()
        self.showLegendCheck = QCheckBox("Show legend")
        self.showLegendCheck.setChecked(True)

        self.legendOutsideCheck = QCheckBox("Place outside (left)")
        self.legendOutsideCheck.setChecked(False)

        self.showExperimentInLegendCheck = QCheckBox("Show experiment(s) in legend")
        self.showExperimentInLegendCheck.setChecked(False)

        self.highlightSelectedRunsCheck = QCheckBox("Highlight selected runs (from run list)")
        self.highlightSelectedRunsCheck.setChecked(True)

        legendLayout.addWidget(self.showLegendCheck)
        legendLayout.addWidget(self.legendOutsideCheck)
        legendLayout.addWidget(self.showExperimentInLegendCheck)
        legendLayout.addWidget(self.highlightSelectedRunsCheck)
        legendLayout.addStretch()
        mainLayout.addLayout(legendLayout)

        self.fig, self.ax = plt.subplots(figsize=(10, 6))
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        mainLayout.addWidget(self.canvas)

        self.rightTabs.addTab(tab_viz, "Visualization")

        # Placeholders
        tab_calc = QWidget()
        lc = QVBoxLayout(tab_calc)
        lc.addWidget(QLabel("Calculations (coming soon): growth rates, glucose consumption, OUR, etc."))
        lc.addStretch()
        self.rightTabs.addTab(tab_calc, "Calculations")

        tab_stats = QWidget()
        ls = QVBoxLayout(tab_stats)
        ls.addWidget(QLabel("Statistics (coming soon): comparisons, tests, regressions, etc."))
        ls.addStretch()
        self.rightTabs.addTab(tab_stats, "Statistics")

        splitter.addWidget(right)
        splitter.setStretchFactor(1, 1)
        self.setLayout(root)

    ############################################
    # Projects / Experiments
    ############################################
    def refresh_projects(self):
        self.projectList.clear()
        include_archived = bool(getattr(self, "showArchivedProjectsCheck", None) and self.showArchivedProjectsCheck.isChecked())
        projects = self.storage.list_projects(include_archived=include_archived)
        default_pid = self.storage.get_default_project()

        default_row = None
        first_row = None

        for idx, row in enumerate(projects):
            pid, name, created_at, archived_at = row
            label = name
            if archived_at:
                label = f"{label}  (archived)"
            if default_pid and pid == default_pid and not archived_at:
                label = f"{label}  ★"

            it = QListWidgetItem(label)
            it.setData(Qt.ItemDataRole.UserRole, pid)
            self.projectList.addItem(it)

            if first_row is None:
                first_row = idx
            if default_pid and pid == default_pid:
                default_row = idx

        if self.projectList.count() > 0:
            if default_row is not None:
                self.projectList.setCurrentRow(default_row)
            elif self.current_project_id is None:
                self.projectList.setCurrentRow(first_row or 0)
        else:
            self.current_project_id = None
            self.projectSummaryLabel.setText("Selected project: —")
            self.current_experiment_id = None
            self.experimentSummaryLabel.setText("Selected experiment: —")
            self.expList.clear()
            self.runBrowser.clear()

    def on_project_selected(self):
        it = self.projectList.currentItem()
        if not it:
            self.current_project_id = None
            self.projectSummaryLabel.setText("Selected project: —")
            self.experimentSummaryLabel.setText("Selected experiment: —")
            self.expList.clear()
            self.runBrowser.clear()
            return
        
        q = ""
        if hasattr(self, "runSearchLineEdit"):
            q = self.runSearchLineEdit.text().strip()


        self.current_project_id = it.data(Qt.ItemDataRole.UserRole)
        self.projectSummaryLabel.setText(f"Selected project: {it.text()}")

        self.current_experiment_id = None
        self.experimentSummaryLabel.setText("Selected experiment: —")

        self.refresh_experiments()
        self.refresh_run_browser()
        self.schedule_refresh_plot_data()

        required_keys = ["System", "Media", "Feedingstrategy", "Processmode", "Strain"]

        only_missing = getattr(self, "onlyMissingMetaCheck", None) and self.onlyMissingMetaCheck.isChecked()
        missing_choice = getattr(self, "missingMetaKeyCombo", None).currentText() if getattr(self, "missingMetaKeyCombo", None) else "Any required field"
        specific_key = None if missing_choice in (None, "", "Any required field") else missing_choice

        if only_missing:
            rows = self.storage.runs_missing_metadata_in_project(
                self.current_project_id,
                required_keys,
                specific_key=specific_key,
                limit=700
            )
        else:
            # your existing logic
            rows = self.storage.search_runs_in_project(self.current_project_id, q, limit=700)

        

    def create_project(self):
        name, ok = QInputDialog.getText(self, "New project", "Project name:")
        if not ok or not name.strip():
            return
        pid = self.storage.ensure_project(name.strip())
        self.refresh_projects()
        for i in range(self.projectList.count()):
            it = self.projectList.item(i)
            if it.data(Qt.ItemDataRole.UserRole) == pid:
                self.projectList.setCurrentItem(it)
                break

    def refresh_experiments(self):
        self.expList.clear()
        if not self.current_project_id:
            return

        q = (self.expSearch.text() or "").strip().lower()
        include_archived = bool(getattr(self, "showArchivedExperimentsCheck", None) and self.showArchivedExperimentsCheck.isChecked())

        rows = self.storage.list_experiments_for_project(self.current_project_id, include_archived=include_archived)
        for exp_id, name, created_at, notes, archived_at in rows:
            blob = f"{name} {notes} {created_at}".lower()
            if q and q not in blob:
                continue

            title = name + ("  (archived)" if archived_at else "")
            it = QListWidgetItem(f"{title}\n{created_at}")
            it.setData(Qt.ItemDataRole.UserRole, exp_id)
            self.expList.addItem(it)

    def on_experiment_selected(self):
        it = self.expList.currentItem()
        self.current_experiment_id = it.data(Qt.ItemDataRole.UserRole) if it else None

        if it:
            exp_name = it.text().splitlines()[0].strip()
            self.experimentSummaryLabel.setText(f"Selected experiment: {exp_name}")
        else:
            self.experimentSummaryLabel.setText("Selected experiment: —")

        self.refresh_run_browser()
        self.schedule_refresh_plot_data()

        if self.current_experiment_id:
            axis, _ = self.storage.load_settings(self.current_experiment_id)
            for k, v in (axis or {}).items():
                self.axis_settings.setdefault(k, v)

    ############################################
    # Import / append (with metadata reminder dialog)
    ############################################
    def _collect_processes_from_prepared(self, prepared: list[tuple[str, pd.DataFrame]]) -> list[str]:
        procs = set()
        for _, df in prepared:
            for p in df["Process"].dropna().astype(str).unique():
                procs.add(str(p))
        return sorted(procs)

    def _prefill_metadata_for_processes(self, processes: list[str]) -> dict[str, dict]:
        out = {}
        if not self.current_project_id:
            return out
        for p in processes:
            rid = self.storage.get_run_id_by_name(self.current_project_id, p)
            if rid:
                out[p] = self.storage.get_run_metadata(rid)
        return out

    def _prompt_metadata_for_import(self, processes: list[str], default_overwrite: bool):
        prefill = self._prefill_metadata_for_processes(processes)
        dlg = ImportRunMetadataDialog(
            self, processes, self.PROCESS_KEYS,
            prefill_by_run=prefill,
            default_overwrite=default_overwrite,
            vocab=self.METADATA_VOCAB,
            strain_suggestions=self._strain_suggestions_for_current_project(),
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return None
        mapping, overwrite = dlg.get_result()

        any_filled = False
        for kv in mapping.values():
            for v in kv.values():
                if (v or "").strip():
                    any_filled = True
                    break
            if any_filled:
                break

        if not any_filled:
            resp = QMessageBox.question(
                self,
                "No metadata entered",
                "You did not enter any metadata.\n\nContinue anyway?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            )
            if resp != QMessageBox.StandardButton.Yes:
                return None

        return mapping, overwrite

    def _apply_metadata_mapping_to_project_runs(self, mapping: dict[str, dict], overwrite: bool):
        if not self.current_project_id:
            return
        for run_name, kv in (mapping or {}).items():
            rid = self.storage.get_run_id_by_name(self.current_project_id, run_name)
            if rid:
                self.storage.set_run_metadata(rid, kv, overwrite=overwrite)

    def import_new_experiment(self):
        if not self.current_project_id:
            QMessageBox.information(self, "No project", "Select or create a project first.")
            return

        files, _ = QFileDialog.getOpenFileNames(self, "Select CSV File(s)", "", "CSV Files (*.csv);;All Files (*)")
        if not files:
            return

        name, ok = QInputDialog.getText(self, "Experiment name", "Name this experiment:")
        if not ok or not name.strip():
            return
        notes, _ = QInputDialog.getText(self, "Experiment notes (optional)", "Notes:", text="")

        prepared = []
        errors = []
        for f in files:
            try:
                raw = read_csv_smart(f)
                df = prepare_df(raw, filename_hint=f)
                prepared.append((f, df))
            except Exception as e:
                errors.append(f"{f}: {e}\n")

        if errors:
            QMessageBox.warning(self, "Import warnings", "".join(errors))
        if not prepared:
            return

        processes = self._collect_processes_from_prepared(prepared)
        meta_res = self._prompt_metadata_for_import(processes, default_overwrite=True)
        if meta_res is None:
            return
        meta_mapping, overwrite = meta_res

        exp_id = self.storage.create_experiment(self.current_project_id, name.strip(), notes or "")

        try:
            result = self.storage.import_prepared_files_into_experiment(exp_id, self.current_project_id, prepared)
        except Exception as e:
            self.storage.delete_experiment(exp_id)
            QMessageBox.critical(self, "Import failed", str(e))
            return

        try:
            self._apply_metadata_mapping_to_project_runs(meta_mapping, overwrite=overwrite)
        except Exception as e:
            QMessageBox.warning(self, "Metadata warning", f"Import succeeded, but metadata could not be saved:\n{e}")

        all_vars = sorted(pd.concat([d[1] for d in prepared], ignore_index=True)["Base Variable"].dropna().astype(str).unique())
        axis_settings = {v: {"auto": True, "ymin": None, "ymax": None, "scale": "linear", "force0": False} for v in all_vars}
        self.storage.save_settings(exp_id, axis_settings, ui_state={})

        QMessageBox.information(
            self, "Import complete",
            "Experiment created.\n"
            f"Files imported: {result['inserted_files']}\n"
            f"Skipped (already in this experiment): {result['skipped_files_same_experiment']}\n"
            f"Runs created: {result.get('created_runs', 0)}\n"
            f"Runs linked by name: {result.get('linked_runs', 0)}\n"
            f"Rows inserted: {result['inserted_rows']}\n"
            f"Skipped measurement blocks (file already applied to run): {result.get('skipped_measurements_due_to_run_file', 0)}\n"
        )

        self.refresh_experiments()
        self.refresh_run_browser()

    def append_to_selected_experiment(self):
        it = self.expList.currentItem()
        if not it:
            QMessageBox.information(self, "No selection", "Select an experiment first.")
            return
        exp_id = it.data(Qt.ItemDataRole.UserRole)

        files, _ = QFileDialog.getOpenFileNames(self, "Select CSV File(s) to append", "", "CSV Files (*.csv);;All Files (*)")
        if not files:
            return

        prepared = []
        errors = []
        for f in files:
            try:
                raw = read_csv_smart(f)
                df = prepare_df(raw, filename_hint=f)
                prepared.append((f, df))
            except Exception as e:
                errors.append(f"{f}: {e}\n")

        if errors:
            QMessageBox.warning(self, "Append warnings", "".join(errors))
        if not prepared:
            return

        processes = self._collect_processes_from_prepared(prepared)
        meta_res = self._prompt_metadata_for_import(processes, default_overwrite=False)
        if meta_res is None:
            return
        meta_mapping, overwrite = meta_res

        exp = self.storage.get_experiment(exp_id)
        if not exp:
            return
        project_id = exp[1]

        try:
            result = self.storage.import_prepared_files_into_experiment(exp_id, project_id, prepared)
        except Exception as e:
            QMessageBox.critical(self, "Append failed", str(e))
            return

        try:
            self._apply_metadata_mapping_to_project_runs(meta_mapping, overwrite=overwrite)
        except Exception as e:
            QMessageBox.warning(self, "Metadata warning", f"Append succeeded, but metadata could not be saved:\n{e}")

        axis, _ = self.storage.load_settings(exp_id)
        all_vars = sorted(pd.concat([d[1] for d in prepared], ignore_index=True)["Base Variable"].dropna().astype(str).unique())
        for v in all_vars:
            axis.setdefault(v, {"auto": True, "ymin": None, "ymax": None, "scale": "linear", "force0": False})
        self.storage.save_settings(exp_id, axis, ui_state={})

        QMessageBox.information(
            self, "Append complete",
            f"Files imported: {result['inserted_files']}\n"
            f"Skipped (already in this experiment): {result['skipped_files_same_experiment']}\n"
            f"Runs created: {result.get('created_runs', 0)}\n"
            f"Runs linked by name: {result.get('linked_runs', 0)}\n"
            f"Rows inserted: {result['inserted_rows']}\n"
            f"Skipped measurement blocks (file already applied to run): {result.get('skipped_measurements_due_to_run_file', 0)}\n"
        )

        self.refresh_run_browser()
        self.schedule_refresh_plot_data()

    ############################################
    # Edit / delete experiment
    ############################################
    def edit_experiment(self):
        it = self.expList.currentItem()
        if not it:
            QMessageBox.information(self, "No selection", "Select an experiment first.")
            return
        exp_id = it.data(Qt.ItemDataRole.UserRole)
        row = self.storage.get_experiment(exp_id)
        if not row:
            return
        _, _, name, _, notes = row

        dlg = ExperimentMetadataDialog(self, name, notes)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            new_name, new_notes = dlg.get_result()
        except ValueError as e:
            QMessageBox.warning(self, "Invalid", str(e))
            return

        self.storage.update_experiment(exp_id, new_name, new_notes)
        self.refresh_experiments()
        self.refresh_run_browser()

    def delete_experiment(self):
        it = self.expList.currentItem()
        if not it:
            return
        exp_id = it.data(Qt.ItemDataRole.UserRole)
        resp = QMessageBox.question(
            self, "Delete experiment",
            "Delete selected experiment?\nRuns and measurements are NOT deleted (they may belong to other experiments).",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        if resp != QMessageBox.StandardButton.Yes:
            return

        self.storage.delete_experiment(exp_id)
        self.current_experiment_id = None
        self.experimentSummaryLabel.setText("Selected experiment: —")
        self.refresh_experiments()
        self.refresh_run_browser()
        self.schedule_refresh_plot_data()

    ############################################
    # Runs list (metadata-aware search + tooltip "what matched")
    ############################################
    def refresh_run_browser(self):
        """
        - Empty search box: show runs of selected experiment only
        - Non-empty search box: search across project (run name, exp name(s), metadata)
        Tooltip shows what matched.
        """
        self.runBrowser.blockSignals(True)
        self.runBrowser.clear()
        self.run_map.clear()

        if not self.current_project_id:
            self.runBrowser.blockSignals(False)
            return

        q = (self.runSearch.text() or "").strip()
        only_missing = hasattr(self, "onlyMissingMetaCheck") and self.onlyMissingMetaCheck.isChecked()
        missing_choice = self.missingMetaKeyCombo.currentText() if hasattr(self, "missingMetaKeyCombo") else "Any required field"
        specific_key = None if missing_choice == "Any required field" else missing_choice
        required_keys = ["System", "Media", "Feedingstrategy", "Processmode", "Strain"]


        if q:
            rows = self.storage.search_runs_in_project(self.current_project_id, q, limit=700)
            # rows: (run_id, run_name, exp_names, match_info)
            for run_id, run_name, exp_names, match_info in rows:
                prefix = "★ " if hasattr(self, "pinned_highlight_run_ids") and run_id in self.pinned_highlight_run_ids else ""
                label = f"{prefix}{run_name} (in: {exp_names})" if exp_names else f"{prefix}{run_name}"
                it = QListWidgetItem(label)
                it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled)
                checked = self.run_check_state.get(run_id, False)
                it.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
                it.setData(Qt.ItemDataRole.UserRole, run_id)

                # NEW (point 1): show what matched
                tip = (match_info.strip() if match_info else "Matched by search.").strip()
                if hasattr(self, "pinned_highlight_run_ids") and run_id in self.pinned_highlight_run_ids:
                    tip = (tip + "★ Pinned highlight").strip()
                it.setToolTip(tip)

                self.runBrowser.addItem(it)
                self.run_map[run_id] = {"run_id": run_id, "run_name": run_name, "exp_names": exp_names, "match_info": match_info}

        else:
            if not self.current_experiment_id:
                self.runBrowser.blockSignals(False)
                return

            rows = self.storage.list_runs_for_experiment_with_memberships(self.current_experiment_id)

            # Helper A: filter to only runs with missing metadata (within current experiment)
            if only_missing:
                filtered = []
                for run_id, run_name, exp_names in rows:
                    # Use project-wide missing check, but we only apply it to runs currently in this experiment
                    missing = self.storage.missing_required_metadata_for_run(run_id, required_keys)
                    if specific_key is None:
                        if missing:
                            filtered.append((run_id, run_name, exp_names))
                    else:
                        if specific_key in missing:
                            filtered.append((run_id, run_name, exp_names))
                rows = filtered

            for run_id, run_name, exp_names in rows:
                prefix = "★ " if hasattr(self, "pinned_highlight_run_ids") and run_id in self.pinned_highlight_run_ids else ""
                label = f"{prefix}{run_name} (in: {exp_names})" if exp_names else f"{prefix}{run_name}"
                it = QListWidgetItem(label)
                it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled)
                checked = self.run_check_state.get(run_id, False)
                it.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
                it.setData(Qt.ItemDataRole.UserRole, run_id)
                it.setToolTip("★ Pinned highlight" if hasattr(self, "pinned_highlight_run_ids") and run_id in self.pinned_highlight_run_ids else "")  # tooltipmal browsing
                self.runBrowser.addItem(it)
                self.run_map[run_id] = {"run_id": run_id, "run_name": run_name, "exp_names": exp_names, "match_info": ""}

        self.runBrowser.blockSignals(False)

    def on_run_item_changed(self, item: QListWidgetItem):
        run_id = item.data(Qt.ItemDataRole.UserRole)
        self.run_check_state[run_id] = (item.checkState() == Qt.CheckState.Checked)
        self.schedule_refresh_plot_data()

    def schedule_refresh_plot_data(self, delay_ms: int = 150):
        self._refresh_timer.start(delay_ms)

    def clear_run_selection(self):
        self.run_check_state.clear()
        for i in range(self.runBrowser.count()):
            it = self.runBrowser.item(i)
            it.setCheckState(Qt.CheckState.Unchecked)
        self.schedule_refresh_plot_data(0)

    def _selected_run_ids(self) -> list[str]:
        return sorted([rid for rid, chk in self.run_check_state.items() if chk])

    ############################################
    # Context menu + assign/unassign + metadata
    ############################################
    def open_run_context_menu(self, pos: QPoint):
        item = self.runBrowser.itemAt(pos)
        if item is None:
            return
        run_id = item.data(Qt.ItemDataRole.UserRole)

        menu = QMenu(self)
        act_select_only = menu.addAction("Select only this run")
        act_clear = menu.addAction("Clear selection")
        menu.addSeparator()
        act_pin = menu.addAction("Pin highlight ★" if run_id not in getattr(self, "pinned_highlight_run_ids", set()) else "Unpin highlight ★")
        act_clear_pins = menu.addAction("Clear all pinned highlights")
        act_assign = menu.addAction("Assign selected run(s) to experiment(s)…")
        act_unassign = menu.addAction("Unassign selected run(s) from selected experiment")
        menu.addSeparator()
        act_meta = menu.addAction("Edit metadata (this run)")
        menu.addSeparator()
        act_copy_name = menu.addAction("Copy run name")
        act_copy_id = menu.addAction("Copy run id")

        action = menu.exec(self.runBrowser.mapToGlobal(pos))
        if action is None:
            return

        if action == act_select_only:
            self.run_check_state = {run_id: True}
            for i in range(self.runBrowser.count()):
                it = self.runBrowser.item(i)
                rid = it.data(Qt.ItemDataRole.UserRole)
                it.setCheckState(Qt.CheckState.Checked if rid == run_id else Qt.CheckState.Unchecked)
            self.schedule_refresh_plot_data(0)

        elif action == act_clear:
            self.clear_run_selection()

        elif action == act_pin:
            self.toggle_pinned_highlight(run_id)

        elif action == act_clear_pins:
            self.clear_pinned_highlights()
        elif action == act_assign:
            self.assign_selected_runs()

        elif action == act_unassign:
            self.unassign_selected_runs_from_selected_experiment()

        elif action == act_meta:
            self.edit_run_metadata_for_run_id(run_id)

        elif action == act_copy_name:
            row = self.storage.con.execute("SELECT name FROM runs WHERE id=?;", (run_id,)).fetchone()
            name = row[0] if row else ""
            QApplication.clipboard().setText(name)

        elif action == act_copy_id:
            QApplication.clipboard().setText(run_id)


    def toggle_pinned_highlight(self, run_id: str):
        if not run_id:
            return
        if not hasattr(self, "pinned_highlight_run_ids"):
            self.pinned_highlight_run_ids = set()

        if run_id in self.pinned_highlight_run_ids:
            self.pinned_highlight_run_ids.remove(run_id)
        else:
            self.pinned_highlight_run_ids.add(run_id)

        # Update list labels (★) and redraw plot
        self.refresh_run_browser()
        self.schedule_refresh_plot_data(0)

    def clear_pinned_highlights(self):
        if hasattr(self, "pinned_highlight_run_ids"):
            self.pinned_highlight_run_ids.clear()
        self.refresh_run_browser()
        self.schedule_refresh_plot_data(0)

    def assign_selected_runs(self):
        if not self.current_project_id:
            return
        run_ids = self._selected_run_ids()
        if not run_ids:
            QMessageBox.information(self, "No runs selected", "Select one or more runs first.")
            return

        exps = self.storage.list_experiments_for_project(self.current_project_id)
        experiments = [(eid, name) for eid, name, _, _ in exps]
        if not experiments:
            QMessageBox.information(self, "No experiments", "Create an experiment first.")
            return

        dlg = ExperimentPickerDialog(self, experiments, title="Assign selected runs to experiments")
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        target_ids = dlg.selected_experiment_ids()
        if not target_ids:
            return

        for exp_id in target_ids:
            for rid in run_ids:
                self.storage.assign_run_to_experiment(exp_id, rid)

        self.refresh_run_browser()

    def unassign_selected_runs_from_selected_experiment(self):
        if not self.current_experiment_id:
            QMessageBox.information(self, "No experiment selected", "Select an experiment first.")
            return
        run_ids = self._selected_run_ids()
        if not run_ids:
            QMessageBox.information(self, "No runs selected", "Select one or more runs first.")
            return

        for rid in run_ids:
            self.storage.unassign_run_from_experiment(self.current_experiment_id, rid)

        self.refresh_run_browser()

    def edit_single_run_metadata(self):
        run_ids = self._selected_run_ids()
        if len(run_ids) != 1:
            QMessageBox.information(self, "Select exactly one", "Select exactly one run to edit its metadata.")
            return
        self.edit_run_metadata_for_run_id(run_ids[0])

    def edit_run_metadata_for_run_id(self, run_id: str):
        row = self.storage.con.execute("SELECT name FROM runs WHERE id=?;", (run_id,)).fetchone()
        run_name = row[0] if row else run_id
        existing = self.storage.get_run_metadata(run_id)

        dlg = RunMetadataDialog(
            self, run_name, self.PROCESS_KEYS, existing,
            vocab=self.METADATA_VOCAB,
            strain_suggestions=self._strain_suggestions_for_current_project(),
        )

        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        new_kv = dlg.get_result()
        self.storage.set_run_metadata(run_id, new_kv, overwrite=True)
        self.refresh_run_browser()

    ############################################
    # Variables / plotting
    ############################################
    def refresh_plot_data(self):
        run_ids = self._selected_run_ids()
        if not run_ids:
            self.data_df = None
            self.activeLabel.setText("Select run(s) in the Runs list.")
            self.varListWidget.blockSignals(True)
            self.varListWidget.clear()
            self.var_check_state.clear()
            self.varListWidget.blockSignals(False)
            self.fig.clf()
            self.canvas.draw()
            return

        self.data_df = self.storage.load_measurements_for_runs(run_ids)

        if len(run_ids) == 1 and self.data_df is not None and not self.data_df.empty:
            run_name = self.data_df["RunName"].iloc[0]
            exp_names = self.data_df["ExperimentNames"].iloc[0]
            self.activeLabel.setText(f"Selected: {run_name} (in: {exp_names})" if exp_names else f"Selected: {run_name}")
        else:
            self.activeLabel.setText(f"Selected {len(run_ids)} runs (comparison)")

        prev = dict(self.var_check_state)
        self.varListWidget.blockSignals(True)
        self.varListWidget.clear()
        self.var_check_state.clear()

        if self.data_df is not None and not self.data_df.empty:
            vars_ = sorted(self.data_df["Base Variable"].dropna().astype(str).unique())
            for v in vars_:
                it = QListWidgetItem(v)
                it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                checked = prev.get(v, False)
                it.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
                self.varListWidget.addItem(it)
                self.var_check_state[v] = checked
                self.axis_settings.setdefault(v, {"auto": True, "ymin": None, "ymax": None, "scale": "linear", "force0": False})

        self.varListWidget.blockSignals(False)

    def filterVarList(self):
        txt = (self.varSearch.text() or "").lower()
        for i in range(self.varListWidget.count()):
            item = self.varListWidget.item(i)
            item.setHidden(txt not in item.text().lower())

    def onVarItemChanged(self, item: QListWidgetItem):
        self.var_check_state[item.text()] = (item.checkState() == Qt.CheckState.Checked)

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

    def openAxisSettings(self):
        if self.data_df is None or self.data_df.empty:
            QMessageBox.information(self, "No data", "Select run(s) first.")
            return

        sel_vars = sorted(v for v, chk in self.var_check_state.items() if chk)
        vars_for_dialog = sel_vars if sel_vars else sorted(self.data_df["Base Variable"].dropna().astype(str).unique())

        for v in vars_for_dialog:
            self.axis_settings.setdefault(v, {"auto": True, "ymin": None, "ymax": None, "scale": "linear", "force0": False})

        dlg = AxisSettingsDialog(self, vars_for_dialog, self.axis_settings)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            try:
                new_settings = dlg.get_settings()
            except ValueError as e:
                QMessageBox.warning(self, "Invalid axis settings", str(e))
                return
            self.axis_settings.update(new_settings)

            if self.current_experiment_id:
                axis, _ = self.storage.load_settings(self.current_experiment_id)
                axis.update(self.axis_settings)
                self.storage.save_settings(self.current_experiment_id, axis, ui_state={})

    def plotSelectedData(self):
        if self.data_df is None or self.data_df.empty:
            return None

        sel_vars = sorted(v for v, chk in self.var_check_state.items() if chk)
        if not sel_vars:
            return None

        run_ids = self._selected_run_ids()
        if not run_ids:
            return None

        # Highlighting:
        # - Checked runs = plotted
        # - Selected run(s) in the run list = highlighted (others are faded)
        # - If nothing is selected, we also treat the *current* run (clicked item) as highlighted
        highlight_enabled = bool(getattr(self, "highlightSelectedRunsCheck", None) and self.highlightSelectedRunsCheck.isChecked())

        highlighted: set[str] = set()
        if highlight_enabled and hasattr(self, "runBrowser"):
            # 1) multi-selection (Ctrl/Shift)
            for it in self.runBrowser.selectedItems():
                rid = it.data(Qt.ItemDataRole.UserRole)
                if rid:
                    highlighted.add(rid)
            # Include pinned highlights (right-click ★)
            if hasattr(self, "pinned_highlight_run_ids"):
                highlighted |= set(self.pinned_highlight_run_ids)

            # 2) fallback: current item (so simply clicking one run is enough)
            if not highlighted:
                it = self.runBrowser.currentItem()
                if it:
                    rid = it.data(Qt.ItemDataRole.UserRole)
                    if rid:
                        highlighted.add(rid)

        # Fade others only if highlighting is enabled AND we have at least one highlighted run AND
        # we are plotting more than one run.
        fade_others = highlight_enabled and len(highlighted) > 0 and len(run_ids) > 1

        title_txt = f"Process {self.data_df['RunName'].iloc[0]}" if len(run_ids) == 1 else "Process comparison"

        cmap = plt.get_cmap("tab10")
        if len(run_ids) == 1:
            var_color_map = {v: cmap(i % cmap.N) for i, v in enumerate(sel_vars)}
            run_color_map = {}
        else:
            run_names = []
            for rid in run_ids:
                sub = self.data_df[self.data_df["RunId"] == rid]
                run_names.append(sub["RunName"].iloc[0] if not sub.empty else rid)
            run_color_map = {rn: cmap(i % cmap.N) for i, rn in enumerate(run_names)}
            var_color_map = {}

        online_style = lambda i: online_linestyles[i % len(online_linestyles)]
        offline_marker = lambda i: offline_markers[i % len(offline_markers)]

        fig = plt.figure(figsize=(10, 6))
        host = host_subplot(111, axes_class=AA.Axes)
        host.set_title(title_txt, fontsize=14, pad=12)

        left_margin = 0.15
        right_margin = 0.75
        if self.legendOutsideCheck.isChecked():
            left_margin = 0.30
        plt.subplots_adjust(left=left_margin, right=right_margin)

        parasite_axes = []
        for i in range(1, len(sel_vars)):
            par = host.twinx()
            offset = 60 * i
            new_ax = par.get_grid_helper().new_fixed_axis
            par.axis["right"] = new_ax(loc="right", axes=par, offset=(offset, 0))
            par.axis["right"].toggle(all=True)
            parasite_axes.append(par)
        axes = [host] + parasite_axes

        show_exp_in_legend = self.showExperimentInLegendCheck.isChecked()

        for i, var in enumerate(sel_vars):
            ax = axes[i]
            ax.set_ylabel(var, fontsize=12)
            if i == 0:
                ax.set_xlabel("Time [h]", fontsize=12)

            s = self.axis_settings.get(var, {"auto": True, "ymin": None, "ymax": None, "scale": "linear", "force0": False})
            scale = (s.get("scale") or "linear").lower()
            force0 = bool(s.get("force0", False))
            user_auto = bool(s.get("auto", True))
            user_ymin = s.get("ymin", None)
            user_ymax = s.get("ymax", None)
            ax.set_yscale(scale)

            ls = online_style(i)
            mk = offline_marker(i)

            offline_present = False
            min_pos = float("inf")

            for rid in run_ids:
                is_high = (rid in highlighted) if fade_others else True
                # Make the highlight *very* visible:
                alpha = 1.0 if is_high else 0.35
                lw = 2.4 if is_high else 1.4
                zorder = 5 if is_high else 2

                sub_run = self.data_df[(self.data_df["RunId"] == rid) & (self.data_df["Base Variable"] == var)]
                if sub_run.empty:
                    continue

                run_name = sub_run["RunName"].iloc[0]
                exp_names = sub_run["ExperimentNames"].iloc[0] if "ExperimentNames" in sub_run.columns else ""

                if len(run_ids) == 1:
                    color = var_color_map.get(var, "black")
                    label_txt = var
                else:
                    color = run_color_map.get(run_name, "black")
                    if show_exp_in_legend and exp_names:
                        label_txt = f"{var} - {exp_names} | {run_name}"
                    else:
                        label_txt = f"{var} - {run_name}"

                gave_label = False

                sub_on = sub_run[sub_run["Source"] == "online"].sort_values("Time [h]")
                if not sub_on.empty:
                    y = sub_on["Value"]
                    mask = y.notna() & (y != 0)
                    if mask.any():
                        pos = y[mask][y[mask] > 0]
                        if not pos.empty:
                            min_pos = min(min_pos, float(pos.min()))
                    ax.plot(sub_on["Time [h]"][mask], y[mask],
                            linestyle=ls, color=color, label=label_txt,
                            alpha=alpha, linewidth=lw, zorder=zorder)
                    gave_label = True

                sub_off = sub_run[sub_run["Source"] == "offline"].sort_values("Time [h]")
                if not sub_off.empty:
                    y2 = sub_off["Value"]
                    mask2 = y2.notna() & (y2 != 0)
                    if mask2.any():
                        offline_present = True
                        pos2 = y2[mask2][y2[mask2] > 0]
                        if not pos2.empty:
                            min_pos = min(min_pos, float(pos2.min()))
                    ax.plot(sub_off["Time [h]"][mask2], y2[mask2],
                            linestyle="--", marker=mk, color=color,
                            label=(label_txt if not gave_label else "_nolegend_"),
                            alpha=alpha, linewidth=lw, zorder=zorder)

            if not user_auto:
                bottom = user_ymin
                top = user_ymax

                if force0:
                    if scale == "log":
                        bottom = min_pos if min_pos != float("inf") else 1e-6
                    else:
                        bottom = 0.0

                if scale == "log" and bottom is not None and bottom <= 0:
                    bottom = min_pos if min_pos != float("inf") else 1e-6

                if bottom is not None or top is not None:
                    ax.set_ylim(bottom=bottom, top=top)
            else:
                if force0:
                    if scale == "log":
                        bottom = min_pos if min_pos != float("inf") else 1e-6
                        ax.set_ylim(bottom=bottom)
                    else:
                        ymin, ymax = ax.get_ylim()
                        if ymax <= 0:
                            ymax = 1
                        ax.set_ylim(bottom=0, top=ymax)
                else:
                    if offline_present and scale != "log":
                        ymin, ymax = ax.get_ylim()
                        if ymax <= 0:
                            ymax = 1
                        ax.set_ylim(bottom=0, top=ymax)

        handles, labels = host.get_legend_handles_labels()
        if handles and self.showLegendCheck.isChecked():
            if self.legendOutsideCheck.isChecked():
                host.legend(handles, labels, loc="upper right",
                            bbox_to_anchor=(-0.22, 1.0),
                            borderaxespad=0.0, frameon=True)
            else:
                host.legend(handles, labels, loc="best", frameon=True)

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


