from __future__ import annotations
import re

import os
import json
import uuid
from datetime import datetime
import logging
import hashlib
from PyQt6.QtCore import QSignalBlocker

from calculations import CALC_REGISTRY, apply_calculation
from .calculation_tab import CalculationTab

from stats import STAT_REGISTRY, apply_statistic
from .statistics_tab import StatisticsTab

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from cycler import cycler
from mpl_toolkits.axes_grid1 import host_subplot
import mpl_toolkits.axisartist as AA

from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QCompleter, QPushButton, QFileDialog,
    QLabel, QLineEdit, QListWidget, QListWidgetItem, QSizePolicy,
    QMessageBox, QCheckBox, QTableWidget, QTableWidgetItem, QComboBox,
    QHeaderView, QSplitter, QInputDialog, QFormLayout, QMenu, QTabWidget,
    QToolButton, QFrame, QDialog, QAbstractItemView
)
from PyQt6.QtCore import Qt, QPoint, QTimer, QSettings
from PyQt6.QtGui import QKeySequence, QShortcut
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas

from io_utils import read_csv_smart, prepare_df, online_linestyles, offline_markers, is_frequent_timeseries
from storage import Storage
from .dialogs_axis import AxisSettingsDialog
from .dialogs_experiment import ExperimentMetadataDialog, ExperimentPickerDialog
from .dialogs_run import RunMetadataDialog, MultiRunMetadataDialog
from .dialogs_import import ImportRunMetadataDialog
from .dialogs_import_options import ImportDataDialog
from .dialogs_export import ExportDataDialog
from .dialogs_plot_export import ExportPlotDialog
from .dialogs_admin import AdminActionsDialog

logger = logging.getLogger(__name__)


class RunListItemWidget(QWidget):
    """Custom row widget for the run list.

    Two independent toggles:
    - Select checkbox (include run in plots)
    - Star pin toggle (keep highlighted)
    """

    def __init__(self, label: str, checked: bool, pinned: bool, parent: QWidget | None = None):
        super().__init__(parent)
        self.check = QCheckBox(self)
        self.check.setChecked(bool(checked))

        self.star = QToolButton(self)
        self.star.setCheckable(True)
        self.star.setChecked(bool(pinned))
        self.star.setAutoRaise(True)
        self._sync_star_text()
        # Subtle visual hint; safe even if user has dark theme
        self.star.setStyleSheet("QToolButton{border:none;padding:0 4px;} QToolButton:checked{font-weight:700;}")

        self.label = QLabel(label, self)
        self.label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(2, 0, 2, 0)
        layout.setSpacing(6)
        layout.addWidget(self.check)
        layout.addWidget(self.star)
        layout.addWidget(self.label)

    def set_label(self, text: str):
        self.label.setText(text)

    def set_checked(self, checked: bool):
        self.check.setChecked(bool(checked))

    def set_pinned(self, pinned: bool):
        self.star.setChecked(bool(pinned))
        self._sync_star_text()

    def _sync_star_text(self):
        # Use outline star when not pinned, filled star when pinned
        self.star.setText("★" if self.star.isChecked() else "☆")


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

        # Global user settings (templates etc.)
        self.qsettings = QSettings("BPDB", "BioprocessDataBank")
        self._plot_presets: list[dict] = []
        self._preset_loaded_name: str | None = None

        # Variable visibility preferences (Frequent vs Other)
        # We store the *infrequent* variables so that by default all variables
        # appear in "Frequent" and the user can move rarely used ones to "Other".
        self._infrequent_vars: set[str] = set()
        self._load_infrequent_variables()

        self.current_project_id = None
        self.current_experiment_id = None

        # Highlighting: "pinned" runs via right-click star
        self.pinned_highlight_run_ids = set()
        self.run_map = {}          # run_id -> info
        self.run_check_state = {}  # run_id -> bool

        self.data_df = None
        self.calc_df = pd.DataFrame()  # kept for backward compatibility
        self._pending_calc_df = None
        self._pending_calc_meta = {}
        # Cache: avoid reloading measurements from DB when only the highlight selection changes
        self._loaded_run_ids: tuple[str, ...] = tuple()
        # Fast lookup for updating run labels (e.g., pin ★) without rebuilding the full list
        self._run_item_by_id: dict[str, QListWidgetItem] = {}
        self._run_widget_by_id: dict[str, RunListItemWidget] = {}
        self.axis_settings = {}
        self.var_check_state = {}

        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.timeout.connect(self.refresh_plot_data)

        # Separate debounce for highlight-only updates (run list selection & pin/unpin).
        # This keeps the UI snappy because we do not rebuild the entire figure when the
        # user is just selecting/highlighting runs.
        self._highlight_timer = QTimer(self)
        self._highlight_timer.setSingleShot(True)
        self._highlight_timer.timeout.connect(self.update_highlight_only)

        # Highlight performance: map run_id -> list of Line2D artists
        self._lines_by_run_id: dict[str, list] = {}
        self._last_highlight_signature = None  # (highlight_enabled, fade_others, frozenset(highlighted))

        self._var_timer = QTimer(self)
        self._var_timer.setSingleShot(True)
        self._var_timer.timeout.connect(self.refresh_variables_for_checked_runs)

        self._last_var_run_ids = None

        self.initUI()

        # Admin actions: hidden entry point (Ctrl+Alt+A)
        self._admin_shortcut = QShortcut(QKeySequence("Ctrl+Alt+A"), self)
        self._admin_shortcut.activated.connect(self.open_admin_actions)

        self._load_plot_presets()
        self.refresh_projects()

    # ---------------- Admin mode ----------------

    def _admin_hash(self, s: str) -> str:
        return hashlib.sha256((s or "").encode("utf-8")).hexdigest()

    def _ensure_admin_passcode(self):
        """Ensure an admin passcode hash exists in settings.

        Default passcode is 'admin'. Users can change it later by editing
        QSettings externally; we keep UI minimal for now.
        """
        if not self.qsettings.value("admin/pass_hash", ""):
            self.qsettings.setValue("admin/pass_hash", self._admin_hash("admin"))

    def open_admin_actions(self):
        """Open the admin-only actions dialog (hard delete)."""
        self._ensure_admin_passcode()
        expected = str(self.qsettings.value("admin/pass_hash", ""))

        pw, ok = QInputDialog.getText(
            self,
            "Admin mode",
            "Enter admin passcode:",
            QLineEdit.EchoMode.Password,
        )
        if not ok:
            return
        if self._admin_hash(pw) != expected:
            QMessageBox.warning(self, "Access denied", "Incorrect passcode.")
            return

        def _selected_runs_for_admin() -> list[tuple[str, str]]:
            """Return (run_id, label) for admin operations.

            Selection precedence:
              1) If one or more runs are selected in the run browser, use ONLY those.
              2) If no runs are selected, but one or more experiments are selected/current,
                 use ALL runs within those experiment(s).
            """
            out: list[tuple[str, str]] = []

            # 1) Explicit run selection in run browser
            try:
                selected_run_items = list(self.runBrowser.selectedItems() or [])
            except Exception:
                selected_run_items = []

            if selected_run_items:
                for it in selected_run_items:
                    rid = it.data(Qt.ItemDataRole.UserRole)
                    w = self.runBrowser.itemWidget(it)
                    label = ""
                    try:
                        label = w.label.text() if w else ""
                    except Exception:
                        label = ""
                    out.append((rid, label or str(rid)))
                return out

            # 2) No runs selected -> fall back to selected/current experiment(s)
            exp_ids: list[str] = []
            try:
                if hasattr(self, "expList") and self.expList is not None:
                    exp_items = self.expList.selectedItems() or []
                    if not exp_items and self.expList.currentItem() is not None:
                        exp_items = [self.expList.currentItem()]
                    for it in exp_items:
                        eid = it.data(Qt.ItemDataRole.UserRole)
                        if eid:
                            exp_ids.append(eid)
            except Exception:
                exp_ids = []

            if not exp_ids:
                return []

            seen = set()
            for eid in exp_ids:
                try:
                    rows = self.storage.list_runs_for_experiment_with_memberships(eid) or []
                except Exception:
                    rows = []
                for rid, rname, exp_names in rows:
                    if rid in seen:
                        continue
                    seen.add(rid)
                    label = str(rname or rid)
                    out.append((rid, label))

            out.sort(key=lambda x: (x[1] or "", str(x[0])))
            return out

        def _vars_for_admin() -> list[str]:
            runs = _selected_runs_for_admin()
            run_ids = [rid for rid, _ in runs]
            if not run_ids:
                return []
            try:
                vars_ = self.storage.get_variables_for_runs(run_ids)
            except Exception:
                return []
            return sorted({str(v) for v in (vars_ or []) if str(v).strip()})


        def _selected_projects_for_admin() -> list[tuple[str, str]]:
            out = []
            try:
                if hasattr(self, "projectList") and self.projectList is not None:
                    items = self.projectList.selectedItems() or []
                    if not items and self.projectList.currentItem() is not None:
                        items = [self.projectList.currentItem()]
                    for it in items:
                        pid = it.data(Qt.ItemDataRole.UserRole)
                        label = (it.text() or "").replace("★", "").strip()
                        out.append((pid, label or str(pid)))
            except Exception:
                pass
            return out

        def _selected_experiments_for_admin() -> list[tuple[str, str]]:
            out = []
            try:
                if hasattr(self, "expList") and self.expList is not None:
                    items = self.expList.selectedItems() or []
                    if not items and self.expList.currentItem() is not None:
                        items = [self.expList.currentItem()]
                    for it in items:
                        eid = it.data(Qt.ItemDataRole.UserRole)
                        label = (it.text() or "").replace("(archived)", "").strip()
                        out.append((eid, label or str(eid)))
            except Exception:
                pass
            return out

        def _refresh_after_admin():
            # Rebuild run browser + variables + plot view
            try:
                self.refresh_projects()
            except Exception:
                pass
            try:
                self.refresh_experiments()
            except Exception:
                pass
            try:
                self.refresh_run_browser()
            except Exception:
                pass
            try:
                self.refresh_variables_for_checked_runs()
            except Exception:
                pass
            try:
                self.refresh_plot_data()
            except Exception:
                pass


        dlg = AdminActionsDialog(
            self,
            storage=self.storage,
            run_provider=_selected_runs_for_admin,
            variable_provider=_vars_for_admin,
            refresh_callback=_refresh_after_admin,
            project_provider=_selected_projects_for_admin,
            experiment_provider=_selected_experiments_for_admin,
        )
        dlg.exec()

    def schedule_variable_refresh(self, *args, **kwargs):
        """Debounce variable list updates when runs are checked/unchecked."""
        if self._var_timer.isActive():
            self._var_timer.stop()
        # Variable list rebuild can be expensive; coalesce rapid toggles.
        self._var_timer.start(200)

    def refresh_variables_for_checked_runs(self):
        """Rebuild variable checklists based on the checked runs.

        Uses a cheap DISTINCT-variable query (no full measurement load),
        preserves previous check states, and splits variables into
        Frequent vs Other based on user preference.
        """
        run_ids = tuple(self._selected_run_ids())
        if run_ids == self._last_var_run_ids:
            return
        self._last_var_run_ids = run_ids

        prev = dict(self.var_check_state)

        vars_ = self.storage.get_variables_for_runs(list(run_ids)) if run_ids else []
        vars_clean = [str(v) for v in vars_]


        # Update calculation-tab variable dropdowns without loading full measurement data.
        if hasattr(self, "calcTab") and self.calcTab is not None:
            try:
                self.calcTab.set_available_variables(base_vars=vars_clean)
            except Exception:
                pass

        # Update statistics-tab variable pickers (multi-select alias lists)
        if hasattr(self, "statsTab") and self.statsTab is not None:
            try:
                self.statsTab.set_available_variables(base_vars=vars_clean)
            except Exception:
                pass

        vars_clean = sorted(set(vars_clean))

        infreq = set(self._infrequent_vars)

        def _fill_list(lw: QListWidget, names: list[str]):
            blocker = QSignalBlocker(lw)
            lw.setUpdatesEnabled(False)
            try:
                lw.clear()
                for var_name in names:
                    it = QListWidgetItem(var_name)
                    it.setData(Qt.ItemDataRole.UserRole, var_name)
                    it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled)
                    checked = bool(prev.get(var_name, False))
                    it.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
                    lw.addItem(it)
                    self.var_check_state[var_name] = checked
                    self.axis_settings.setdefault(
                        var_name,
                        {"auto": True, "ymin": None, "ymax": None, "scale": "linear", "force0": False},
                    )
            finally:
                lw.setUpdatesEnabled(True)

        # Reset state and repopulate
        self.var_check_state.clear()

        # Default: everything is "Frequent" unless the user explicitly moved it to "Other".
        frequent = sorted([v for v in vars_clean if v not in infreq])
        other = sorted([v for v in vars_clean if v in infreq])

        _fill_list(self.varListFrequent, frequent)
        _fill_list(self.varListOther, other)

        # Re-apply search filter if any
        if hasattr(self, "varSearch"):
            self.filterVarList(self.varSearch.text() or "")

    def schedule_highlight_update(self, *args, **kwargs):
        if self._highlight_timer.isActive():
            self._highlight_timer.stop()
        self._highlight_timer.start(120)
    
    def get_checked_run_ids(self):
        """Return run_ids for all runs that are checked for plotting."""
        return [rid for rid, chk in self.run_check_state.items() if chk]


    def update_highlight_only(self):
        """Update line alpha/linewidth based on current highlighted runs.

        Called when the *selection* in the run list changes or when the user pins/unpins a highlight.
        This function must stay lightweight: it should NOT rebuild the figure nor reload data.
        """
        try:
            if not getattr(self, "fig", None) or not getattr(self, "canvas", None):
                return

            run_ids = self._selected_run_ids()
            if not run_ids:
                return

            highlight_enabled = bool(
                getattr(self, "highlightSelectedRunsCheck", None)
                and self.highlightSelectedRunsCheck.isChecked()
            )

            highlighted: set[str] = set()
            if highlight_enabled and hasattr(self, "runBrowser"):
                # Selected items
                for it in self.runBrowser.selectedItems():
                    rid = it.data(Qt.ItemDataRole.UserRole)
                    if rid:
                        highlighted.add(rid)

                # Pinned highlights
                highlighted |= set(getattr(self, "pinned_highlight_run_ids", set()))

                # Fallback: current item
                if not highlighted:
                    it = self.runBrowser.currentItem()
                    if it:
                        rid = it.data(Qt.ItemDataRole.UserRole)
                        if rid:
                            highlighted.add(rid)

            fade_others = highlight_enabled and len(highlighted) > 0 and len(run_ids) > 1

            signature = (highlight_enabled, fade_others, frozenset(highlighted))
            if signature == getattr(self, "_last_highlight_signature", None):
                return
            self._last_highlight_signature = signature

            # Use per-run artist index built during plotting
            lines_by_run = getattr(self, "_lines_by_run_id", {}) or {}

            if not fade_others:
                # Normalize once
                for rid, lines in lines_by_run.items():
                    for ln in lines:
                        ln.set_alpha(1.0)
                        ln.set_linewidth(2.4)
                        ln.set_zorder(5)
            else:
                # Apply per run
                for rid in run_ids:
                    lines = lines_by_run.get(rid, [])
                    is_high = rid in highlighted
                    alpha = 1.0 if is_high else 0.35
                    lw = 2.4 if is_high else 1.4
                    z = 5 if is_high else 2
                    for ln in lines:
                        ln.set_alpha(alpha)
                        ln.set_linewidth(lw)
                        ln.set_zorder(z)

            self.canvas.draw_idle()
        except Exception:
            logger.exception("Highlight-only update failed")


    def delete_selected_project(self):
        """Hard delete is admin-only. Use Ctrl+Alt+A (Admin actions) to delete projects."""
        QMessageBox.information(
            self,
            "Admin mode required",
            "Hard delete is only available in Admin mode.\n\nUse Ctrl+Alt+A → Delete projects.",
        )
        try:
            self.open_admin_actions()
        except Exception:
            pass
        return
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
            logger.exception("Archive project failed: %s", project_id)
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
            self._loaded_run_ids = tuple()
            self.varListWidget.clear()
            self.var_check_state.clear()
            self.fig.clf()
            self.canvas.draw()

        self.refresh_projects()
        self.refresh_experiments()
        self._update_run_item_text(None)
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
            logger.exception("Restore project failed: %s", project_id)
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
            logger.exception("Archive experiment failed: %s", exp_id)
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
            logger.exception("Restore experiment failed: %s", exp_id)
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
        self.projectList.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.projectList.customContextMenuRequested.connect(self.open_project_context_menu)
        proj_layout.addWidget(self.projectList)

        self.showArchivedProjectsCheck = QCheckBox("Show archived projects")
        self.showArchivedProjectsCheck.setChecked(False)
        self.showArchivedProjectsCheck.stateChanged.connect(self.refresh_projects)
        proj_layout.addWidget(self.showArchivedProjectsCheck)

        # Keep the project area minimal: advanced actions live in the context menu
        proj_btns = QHBoxLayout()
        self.btn_new_project = QPushButton("New project")
        self.btn_new_project.clicked.connect(self.create_project)
        proj_btns.addWidget(self.btn_new_project)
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
        self.expList.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.expList.customContextMenuRequested.connect(self.open_experiment_context_menu)
        exp_layout.addWidget(self.expList)

        self.showArchivedExperimentsCheck = QCheckBox("Show archived experiments")
        self.showArchivedExperimentsCheck.setChecked(False)
        self.showArchivedExperimentsCheck.stateChanged.connect(self.refresh_experiments)
        exp_layout.addWidget(self.showArchivedExperimentsCheck)

        # Import entry point (other actions via right-click context menu)
        exp_btns = QHBoxLayout()
        self.btn_import_data = QPushButton("Import data…")
        self.btn_import_data.clicked.connect(self.open_import_data_dialog)
        exp_btns.addWidget(self.btn_import_data)
        exp_btns.addStretch()
        exp_layout.addLayout(exp_btns)

        left_layout.addWidget(exp_content)

        # Runs
        runs_header, runs_content, runs_layout = make_section("Runs / Processes")
        left_layout.addWidget(runs_header)

        runs_layout.addWidget(QLabel("Runs / Processes (check = plot, star = highlight):"))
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



        self.runBrowser = QListWidget()
        self.runBrowser.setUniformItemSizes(True)  # improves performance for large lists
        # Note: run "plot selection" is handled via a checkbox inside each row widget
        # (RunListItemWidget). We intentionally do not use QListWidgetItem's built-in
        # checkState, because we also provide a star pin toggle in the same row.
        self.runBrowser.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        # Highlight-only updates: selection should NOT rebuild/reload the plot.
        self.runBrowser.itemSelectionChanged.connect(self.schedule_highlight_update)
        self.runBrowser.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.runBrowser.customContextMenuRequested.connect(self.open_run_context_menu)
        runs_layout.addWidget(self.runBrowser)

        # Keep frequently used actions as buttons; move infrequent ones to right-click
        run_btns = QHBoxLayout()
        self.btn_clear_run = QPushButton("Clear run selection")
        self.btn_clear_run.clicked.connect(self.clear_run_selection)
        run_btns.addWidget(self.btn_clear_run)

        self.btn_select_all_runs = QPushButton("Select all (experiment)")
        self.btn_select_all_runs.clicked.connect(self.select_all_runs_in_selected_experiment)
        run_btns.addWidget(self.btn_select_all_runs)

        self.btn_export_data = QPushButton("Export data…")
        self.btn_export_data.clicked.connect(self.open_export_dialog)
        run_btns.addWidget(self.btn_export_data)

        run_btns.addStretch()
        runs_layout.addLayout(run_btns)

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

        # Variable lists split into Frequent and Other (user-controlled)
        self.varTabs = QTabWidget()
        self.varListFrequent = QListWidget()
        self.varListOther = QListWidget()

        for lw in (self.varListFrequent, self.varListOther):
            lw.itemChanged.connect(self.onVarItemChanged)
            lw.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
            lw.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            lw.customContextMenuRequested.connect(self.open_var_context_menu)

        self.varTabs.addTab(self.varListFrequent, "Frequent")
        self.varTabs.addTab(self.varListOther, "Other")
        mainLayout.addWidget(self.varTabs)

        varBtns = QHBoxLayout()
        b = QPushButton("Select All")
        b.clicked.connect(self.selectAllVars)
        varBtns.addWidget(b)
        b = QPushButton("Clear")
        b.clicked.connect(self.clearVars)
        varBtns.addWidget(b)

        b = QPushButton("To Frequent")
        b.clicked.connect(self.move_selected_vars_to_frequent)
        varBtns.addWidget(b)
        b = QPushButton("To Other")
        b.clicked.connect(self.move_selected_vars_to_other)
        varBtns.addWidget(b)

        varBtns.addStretch()
        mainLayout.addLayout(varBtns)

        # Backwards-compat: keep existing code working by aliasing primary list
        self.varListWidget = self.varListFrequent

        presetLayout = QHBoxLayout()
        presetLayout.addWidget(QLabel("Template:"))
        self.presetCombo = QComboBox()
        self.presetCombo.setMinimumWidth(220)
        presetLayout.addWidget(self.presetCombo)
        self.btn_preset_load = QPushButton("Load")
        self.btn_preset_load.clicked.connect(self.load_selected_preset)
        presetLayout.addWidget(self.btn_preset_load)
        self.btn_preset_save = QPushButton("Save…")
        self.btn_preset_save.clicked.connect(self.save_current_preset)
        presetLayout.addWidget(self.btn_preset_save)
        self.btn_preset_delete = QPushButton("Delete")
        self.btn_preset_delete.clicked.connect(self.delete_selected_preset)
        presetLayout.addWidget(self.btn_preset_delete)
        presetLayout.addStretch()
        mainLayout.addLayout(presetLayout)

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

        self.btn_export_plot = QPushButton("Export Plot…")
        self.btn_export_plot.clicked.connect(self.open_plot_export_dialog)
        btnLayout.addWidget(self.btn_export_plot)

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

        # Calculations
        self.calcTab = CalculationTab(CALC_REGISTRY)
        self.calcTab.computeRequested.connect(self._on_compute_calculation)
        self.calcTab.acceptRequested.connect(self._on_accept_calculation)
        self.calcTab.discardRequested.connect(self._on_discard_calculation)
        self.rightTabs.addTab(self.calcTab, "Calculations")

        # Statistics (plugin-based, similar to calculations)
        self.statsTab = StatisticsTab(STAT_REGISTRY)
        self.statsTab.computeRequested.connect(self._on_compute_statistic)
        self.rightTabs.addTab(self.statsTab, "Statistics")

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
            it.setData(Qt.ItemDataRole.UserRole + 1, bool(archived_at))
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

    def open_project_context_menu(self, pos: QPoint):
        it = self.projectList.itemAt(pos)
        if it is None:
            return
        # Ensure the right-clicked item becomes the current selection
        self.projectList.setCurrentItem(it)

        pid = it.data(Qt.ItemDataRole.UserRole)
        is_archived = bool(it.data(Qt.ItemDataRole.UserRole + 1))
        default_pid = self.storage.get_default_project()

        menu = QMenu(self)
        act_new = menu.addAction("New project…")
        menu.addSeparator()
        act_default = menu.addAction("Set as default")
        act_default.setEnabled((not is_archived) and bool(pid) and (pid != default_pid))
        act_clear_default = menu.addAction("Clear default")
        act_clear_default.setEnabled(bool(default_pid))
        menu.addSeparator()
        act_archive = menu.addAction("Archive project")
        act_restore = menu.addAction("Restore project")
        act_archive.setEnabled(not is_archived)
        act_restore.setEnabled(is_archived)

        action = menu.exec(self.projectList.mapToGlobal(pos))
        if action is None:
            return
        if action == act_new:
            self.create_project()
        elif action == act_default:
            self.set_selected_project_as_default()
        elif action == act_clear_default:
            self.clear_default_project()
        elif action == act_archive:
            self.archive_selected_project()
        elif action == act_restore:
            self.restore_selected_project()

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

        

    
    # ---------------- Calculations ----------------
    def _active_data_df(self, run_ids: list[str]):
        """Return measurements for run_ids from DB."""
        return self.storage.load_measurements_for_runs(run_ids)

    def _ensure_data_loaded_for_checked_runs(self) -> list[str]:
        run_ids = list(self.get_checked_run_ids()) if hasattr(self, "get_checked_run_ids") else []
        if not run_ids:
            return []
        run_ids_t = tuple(run_ids)
        if self.data_df is None or self.data_df.empty or run_ids_t != getattr(self, "_loaded_run_ids", tuple()):
            try:
                self.data_df = self.storage.load_measurements_for_runs(run_ids)
                self._loaded_run_ids = run_ids_t
            except Exception as e:
                QMessageBox.warning(self, "Load error", f"Could not load measurements for the selected runs.\n\n{e}")
                self.data_df = None
                return []
        return run_ids

    def _on_compute_calculation(self, calc_key: str, config: dict):
        """Compute a derived variable, show preview + sanity check, but do not add automatically."""
        run_ids = self._ensure_data_loaded_for_checked_runs()
        if not run_ids or self.data_df is None or self.data_df.empty:
            QMessageBox.information(self, "No data", "Please check at least one run with measurement data first.")
            return

        try:
            # allow chaining only with accepted calcs (not pending)
            base_df = self._active_data_df(run_ids)
            derived = apply_calculation(calc_key, base_df, run_ids=run_ids, config=config)
        except Exception as e:
            QMessageBox.warning(self, "Calculation error", f"{e}")
            return

        if derived is None or derived.empty:
            QMessageBox.information(self, "No result", "The calculation did not produce any results (missing inputs or not enough points).")
            self._pending_calc_df = None
            self._pending_calc_meta = {}
            self.calcTab.set_pending_preview(None, {})
            return

        # store as pending (preview)
        self._pending_calc_df = derived
        self._pending_calc_meta = {
            "calc_key": calc_key,
            "output_name": str(config.get("output_name", "")).strip(),
            "run_ids": list(run_ids),
            "config": dict(config),
        }
        self.calcTab.set_pending_preview(self._pending_calc_df, self._pending_calc_meta)

    # ---------------- Statistics ----------------
    def _on_compute_statistic(self, stat_key: str, config: dict):
        """Compute a statistic for the currently checked runs and show it in the Statistics tab."""
        run_ids = self._ensure_data_loaded_for_checked_runs()
        if not run_ids or self.data_df is None or self.data_df.empty:
            QMessageBox.information(self, "No data", "Please check at least one run with measurement data first.")
            return

        try:
            base_df = self._active_data_df(run_ids)
            res = apply_statistic(stat_key, base_df, run_ids=run_ids, config=config)
        except Exception as e:
            QMessageBox.warning(self, "Statistics error", f"{e}")
            try:
                if hasattr(self, "statsTab"):
                    self.statsTab.set_pending_result(None)
            except Exception:
                pass
            return

        try:
            if hasattr(self, "statsTab"):
                self.statsTab.set_pending_result(res)
        except Exception:
            pass

    def _on_accept_calculation(self):
        """Save the current calculation preview to the database (persists across sessions)."""
        if self._pending_calc_df is None or getattr(self._pending_calc_df, "empty", True):
            return

        df = self._pending_calc_df.copy()

        to_insert = df.rename(columns={
            "RunId": "run_id",
            "Source": "source",
            "Time [h]": "time_h",
            "Base Variable": "variable",
            "Value": "value",
        })

        to_insert = to_insert[["run_id", "source", "time_h", "variable", "value"]]

        # Optional reduction for high-frequency signals before persisting.
        try:
            interval_min = self.calcTab.get_save_interval_minutes()
        except Exception:
            interval_min = None
        if interval_min is not None:
            try:
                bw = float(interval_min) / 60.0  # hours
                tmp = to_insert.copy()
                tmp["time_h"] = pd.to_numeric(tmp["time_h"], errors="coerce")
                tmp["value"] = pd.to_numeric(tmp["value"], errors="coerce")
                tmp = tmp.dropna(subset=["run_id", "source", "variable", "time_h"])
                # Bin to the requested interval and average within each bin.
                tmp["_bin"] = (tmp["time_h"] // bw) * bw
                to_insert = (
                    tmp.groupby(["run_id", "source", "variable", "_bin"], as_index=False)["value"].mean()
                       .rename(columns={"_bin": "time_h"})
                )
            except Exception:
                logger.exception("Failed to reduce calculated data before saving; proceeding without reduction")

        try:
            # Persist to DB so calculated values are available across sessions.
            self.storage.add_measurements(to_insert, overwrite=True)
        except Exception as e:
            QMessageBox.critical(self, "Save to database failed", str(e))
            return

        self._pending_calc_df = None
        self._pending_calc_meta = {}
        self.calcTab.clear_pending_preview()

        # Force variable list refresh even if the same runs remain selected.
        self._last_var_run_ids = None

        self.refresh_variables_for_checked_runs()
        # Refresh plot/variable UI. The app uses a timer-based refresh pipeline.
        self.schedule_refresh_plot_data(0)


    def _on_discard_calculation(self):
        """Discard current preview."""
        self._pending_calc_df = None
        self._pending_calc_meta = {}
        if hasattr(self, "calcTab"):
            self.calcTab.clear_pending_preview()

    def _on_clear_calculations(self):
        """Clear the current preview calculation (does not affect DB)."""
        self._pending_calc_df = None
        self._pending_calc_meta = {}
        if hasattr(self, "calcTab"):
            self.calcTab.clear_pending_preview()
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
            it.setData(Qt.ItemDataRole.UserRole + 1, bool(archived_at))
            self.expList.addItem(it)

    def open_experiment_context_menu(self, pos: QPoint):
        it = self.expList.itemAt(pos)
        if it is None:
            return
        # Ensure the right-clicked item becomes the current selection
        self.expList.setCurrentItem(it)

        is_archived = bool(it.data(Qt.ItemDataRole.UserRole + 1))

        menu = QMenu(self)
        act_import = menu.addAction("Import data…")
        act_append = menu.addAction("Append data to this experiment…")
        act_append.setEnabled(bool(self.current_experiment_id) and (not is_archived))
        menu.addSeparator()
        act_edit = menu.addAction("Edit experiment")
        act_edit.setEnabled(bool(self.current_experiment_id) and (not is_archived))
        act_edit_runmeta = menu.addAction("Edit run metadata (experiment)")
        act_edit_runmeta.setEnabled(bool(self.current_experiment_id))
        menu.addSeparator()
        act_archive = menu.addAction("Archive experiment")
        act_restore = menu.addAction("Restore experiment")
        act_archive.setEnabled((not is_archived) and bool(self.current_experiment_id))
        act_restore.setEnabled(is_archived and bool(self.current_experiment_id))

        action = menu.exec(self.expList.mapToGlobal(pos))
        if action is None:
            return

        if action == act_import:
            self.open_import_data_dialog()
        elif action == act_append:
            # Direct shortcut into the import flow
            self.open_import_data_dialog(default_mode="append")
        elif action == act_edit:
            self.edit_experiment()
        elif action == act_edit_runmeta:
            self.edit_experiment_run_metadata()
        elif action == act_archive:
            self.archive_experiment()
        elif action == act_restore:
            self.restore_experiment()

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

    def edit_experiment_run_metadata(self):
        """Edit run metadata for all runs in the currently selected experiment.

        This intentionally mirrors the per-run table shown during import: metadata
        stays *per run*, but you can edit everything in one table.
        """
        if not self.current_experiment_id:
            QMessageBox.information(self, "No experiment selected", "Select an experiment first.")
            return

        rows = self.storage.list_runs_for_experiment_with_memberships(self.current_experiment_id)
        if not rows:
            QMessageBox.information(self, "No runs", "This experiment does not contain any runs.")
            return

        run_names = [r[1] for r in rows]
        name_to_id = {r[1]: r[0] for r in rows}
        prefill_by_run = {name: self.storage.get_run_metadata(rid) for name, rid in name_to_id.items()}

        dlg = ImportRunMetadataDialog(
            self,
            run_names,
            self.PROCESS_KEYS,
            prefill_by_run=prefill_by_run,
            default_overwrite=True,
            window_title="Edit run metadata (experiment)",
            ok_text="Save",
            cancel_text="Cancel",
            info_text=(
                "Edit metadata for all runs/processes in this experiment.\n"
                "Each row is saved to its corresponding run (metadata remains per run).\n"
                "Tip: Fill the first row and use 'Copy first row → all' if you want to apply common metadata."
            ),
            vocab=self.METADATA_VOCAB,
            strain_suggestions=self._strain_suggestions_for_current_project(),
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        mapping, overwrite = dlg.get_result()
        for rn, kv in (mapping or {}).items():
            rid = name_to_id.get(rn)
            if not rid:
                continue
            self.storage.set_run_metadata(rid, kv, overwrite=overwrite)

        self.refresh_run_browser()

    ############################################
    # Import / append (with metadata reminder dialog)
    ############################################
    def open_import_data_dialog(self, *, default_mode: str | None = None):
        """Single entry point for importing.

        For now this allows:
          - Import → New experiment
          - Append → Selected experiment
        """
        mode = default_mode or "new"
        if mode not in ("new", "append"):
            mode = "new"

        dlg = ImportDataDialog(
            self,
            can_append=bool(self.current_experiment_id),
            default_mode=mode,
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        chosen = dlg.mode
        if chosen == "append":
            if not self.current_experiment_id:
                QMessageBox.information(self, "Append", "Select an experiment first.")
                return
            self.append_to_selected_experiment()
        else:
            self.import_new_experiment()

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
                logger.exception("Failed to prepare file for import: %s", f)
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
            logger.exception("Import into experiment failed: exp_id=%s project_id=%s", exp_id, self.current_project_id)
            self.storage.delete_experiment(exp_id)
            QMessageBox.critical(self, "Import failed", str(e))
            return

        try:
            self._apply_metadata_mapping_to_project_runs(meta_mapping, overwrite=overwrite)
        except Exception as e:
            logger.exception("Applying metadata mapping failed after import")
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
                logger.exception("Failed to prepare file for append: %s", f)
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
            logger.exception("Append into experiment failed: exp_id=%s project_id=%s", exp_id, project_id)
            QMessageBox.critical(self, "Append failed", str(e))
            return

        try:
            self._apply_metadata_mapping_to_project_runs(meta_mapping, overwrite=overwrite)
        except Exception as e:
            logger.exception("Applying metadata mapping failed after append")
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
        """Hard delete is admin-only. Use Ctrl+Alt+A (Admin actions) to delete experiments."""
        QMessageBox.information(
            self,
            "Admin mode required",
            "Hard delete is only available in Admin mode.\n\nUse Ctrl+Alt+A → Delete experiments.",
        )
        try:
            self.open_admin_actions()
        except Exception:
            pass
        return
    def refresh_run_browser(self):
        """
        - Empty search box: show runs of selected experiment only
        - Non-empty search box: search across project (run name, exp name(s), metadata)
        Tooltip shows what matched.
        """
        self.runBrowser.blockSignals(True)
        self.runBrowser.clear()
        self.run_map.clear()
        self._run_item_by_id.clear()
        self._run_widget_by_id.clear()

        if not self.current_project_id:
            self.runBrowser.blockSignals(False)
            return

        q = (self.runSearch.text() or "").strip()
        only_missing = hasattr(self, "onlyMissingMetaCheck") and self.onlyMissingMetaCheck.isChecked()
        missing_choice = self.missingMetaKeyCombo.currentText() if hasattr(self, "missingMetaKeyCombo") else "Any required field"
        specific_key = None if missing_choice == "Any required field" else missing_choice
        required_keys = ["System", "Media", "Feedingstrategy", "Processmode", "Strain"]


        def _make_row_widget(run_id: str, run_name: str, exp_names: str, pinned: bool) -> RunListItemWidget:
            # Label shown in list (star handled by separate toggle)
            label = f"{run_name} (in: {exp_names})" if exp_names else f"{run_name}"

            checked = self.run_check_state.get(run_id, False)
            w = RunListItemWidget(label=label, checked=checked, pinned=pinned, parent=self.runBrowser)

            # Connect toggles -> app state
            # Use defaults in lambda to bind run_id early.
            w.check.toggled.connect(lambda state, rid=run_id: self.on_run_plot_toggled(rid, state))
            w.star.toggled.connect(lambda state, rid=run_id: self.on_run_pin_toggled(rid, state))
            return w

        if q:
            rows = self.storage.search_runs_in_project(self.current_project_id, q, limit=700)
            # rows: (run_id, run_name, exp_names, match_info)
            for run_id, run_name, exp_names, match_info in rows:
                pinned = run_id in self.pinned_highlight_run_ids

                it = QListWidgetItem()
                it.setFlags(it.flags() | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled)
                it.setData(Qt.ItemDataRole.UserRole, run_id)
                it.setData(Qt.ItemDataRole.UserRole + 1, run_name)
                it.setData(Qt.ItemDataRole.UserRole + 2, exp_names or "")

                w = _make_row_widget(run_id, run_name, exp_names or "", pinned)
                it.setSizeHint(w.sizeHint())

                # Tooltip: show what matched
                tip = (match_info.strip() if match_info else "Matched by search.").strip()
                if pinned:
                    tip = (tip + "\n★ Pinned highlight").strip()
                it.setToolTip(tip)

                self.runBrowser.addItem(it)
                self.runBrowser.setItemWidget(it, w)
                self._run_item_by_id[run_id] = it
                self._run_widget_by_id[run_id] = w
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
                pinned = run_id in self.pinned_highlight_run_ids

                it = QListWidgetItem()
                it.setFlags(it.flags() | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled)
                it.setData(Qt.ItemDataRole.UserRole, run_id)
                it.setData(Qt.ItemDataRole.UserRole + 1, run_name)
                it.setData(Qt.ItemDataRole.UserRole + 2, exp_names or "")

                w = _make_row_widget(run_id, run_name, exp_names or "", pinned)
                it.setSizeHint(w.sizeHint())
                it.setToolTip("★ Pinned highlight" if pinned else "")

                self.runBrowser.addItem(it)
                self.runBrowser.setItemWidget(it, w)
                self._run_item_by_id[run_id] = it
                self._run_widget_by_id[run_id] = w
                self.run_map[run_id] = {"run_id": run_id, "run_name": run_name, "exp_names": exp_names, "match_info": ""}

        self.runBrowser.blockSignals(False)

    def on_run_plot_toggled(self, run_id: str, state: bool):
        """Called when the per-row "plot" checkbox is toggled."""
        self.run_check_state[run_id] = bool(state)
        self.schedule_variable_refresh()
        self.schedule_refresh_plot_data()

    def on_run_pin_toggled(self, run_id: str, state: bool):
        """Called when the per-row star pin toggle is toggled."""
        if bool(state):
            self.pinned_highlight_run_ids.add(run_id)
        else:
            self.pinned_highlight_run_ids.discard(run_id)
        # Keep tooltip text in sync and update highlight visuals
        self._update_run_item_text(run_id)
        self.schedule_highlight_update(0)

    def schedule_refresh_plot_data(self, delay_ms: int = 150):
        self._refresh_timer.start(delay_ms)

    def clear_run_selection(self):
        self.run_check_state.clear()
        # Update visible widgets without triggering lots of intermediate updates
        for rid, w in list(self._run_widget_by_id.items()):
            with QSignalBlocker(w.check):
                w.set_checked(False)
        self.schedule_refresh_plot_data(0)

    def _selected_run_ids(self) -> list[str]:
        return sorted([rid for rid, chk in self.run_check_state.items() if chk])

    def select_all_runs_in_selected_experiment(self):
        """Check all runs that belong to the currently selected experiment."""
        if not self.current_experiment_id:
            QMessageBox.information(self, "No experiment selected", "Select an experiment first.")
            return

        try:
            rows = self.storage.list_runs_for_experiment_with_memberships(self.current_experiment_id)
        except Exception as e:
            QMessageBox.critical(self, "Select all runs", str(e))
            return

        if not rows:
            QMessageBox.information(self, "No runs", "This experiment does not contain any runs.")
            return

        # Mark all runs as checked in state (even if filtered out by search).
        for rid, *_ in rows:
            self.run_check_state[str(rid)] = True

        # Update visible widgets without triggering many intermediate updates
        for rid, w in list(self._run_widget_by_id.items()):
            if rid in self.run_check_state:
                with QSignalBlocker(w.check):
                    w.set_checked(bool(self.run_check_state.get(rid, False)))

        self.schedule_variable_refresh()
        self.schedule_refresh_plot_data(0)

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
        act_select_all_in_exp = menu.addAction("Select all runs in selected experiment")
        act_select_all_in_exp.setEnabled(bool(self.current_experiment_id))
        menu.addSeparator()
        act_assign = menu.addAction("Assign selected run(s) to experiment(s)…")
        act_unassign = menu.addAction("Unassign selected run(s) from selected experiment")
        act_export = menu.addAction("Export data…")
        menu.addSeparator()
        checked = self._selected_run_ids()
        act_meta_multi = None
        if checked and len(checked) > 1:
            act_meta_multi = menu.addAction("Edit metadata (checked runs)")
        act_meta = menu.addAction("Edit metadata (this run)")
        menu.addSeparator()
        act_copy_name = menu.addAction("Copy run name")
        act_copy_id = menu.addAction("Copy run id")

        action = menu.exec(self.runBrowser.mapToGlobal(pos))
        if action is None:
            return

        if action == act_select_only:
            self.run_check_state = {run_id: True}
            for rid, w in list(self._run_widget_by_id.items()):
                with QSignalBlocker(w.check):
                    w.set_checked(rid == run_id)
            self.schedule_variable_refresh()
            self.schedule_refresh_plot_data(0)

        elif action == act_clear:
            self.clear_run_selection()

        elif action == act_pin:
            self.toggle_pinned_highlight(run_id)

        elif action == act_clear_pins:
            self.clear_pinned_highlights()

        elif action == act_select_all_in_exp:
            self.select_all_runs_in_selected_experiment()
        elif action == act_assign:
            self.assign_selected_runs()

        elif action == act_unassign:
            self.unassign_selected_runs_from_selected_experiment()

        elif action == act_export:
            self.open_export_dialog()

        elif act_meta_multi is not None and action == act_meta_multi:
            self.edit_run_metadata_for_run_ids(checked)

        elif action == act_meta:
            self.edit_run_metadata_for_run_id(run_id)

        elif action == act_copy_name:
            row = self.storage.con.execute("SELECT name FROM runs WHERE id=?;", (run_id,)).fetchone()
            name = row[0] if row else ""
            QApplication.clipboard().setText(name)

        elif action == act_copy_id:
            QApplication.clipboard().setText(run_id)



    def _update_run_item_text(self, run_id: str | None = None):
        """Update the visible run list row label/tooltip without rebuilding the whole list.

        The star pin is represented by the per-row star toggle (RunListItemWidget),
        so we do not embed a ★ prefix into the text.
        """
        if not hasattr(self, "_run_item_by_id"):
            return

        def _fmt(run_name: str, exp_names: str) -> str:
            return f"{run_name} (in: {exp_names})" if exp_names else f"{run_name}"

        if run_id:
            it = self._run_item_by_id.get(run_id)
            if it is None:
                return
            run_name = it.data(Qt.ItemDataRole.UserRole + 1) or ""
            exp_names = it.data(Qt.ItemDataRole.UserRole + 2) or ""
            w = self._run_widget_by_id.get(run_id)
            if w:
                w.set_label(_fmt(str(run_name), str(exp_names)))
                with QSignalBlocker(w.star):
                    w.set_pinned(run_id in self.pinned_highlight_run_ids)
            # Keep tooltip note in sync
            it.setToolTip("★ Pinned highlight" if run_id in self.pinned_highlight_run_ids else "")
            return

        # Update all visible items
        for rid, it in list(self._run_item_by_id.items()):
            run_name = it.data(Qt.ItemDataRole.UserRole + 1) or ""
            exp_names = it.data(Qt.ItemDataRole.UserRole + 2) or ""
            w = self._run_widget_by_id.get(rid)
            if w:
                w.set_label(_fmt(str(run_name), str(exp_names)))
                with QSignalBlocker(w.star):
                    w.set_pinned(rid in self.pinned_highlight_run_ids)
            it.setToolTip("★ Pinned highlight" if rid in self.pinned_highlight_run_ids else "")


    def toggle_pinned_highlight(self, run_id: str):
        if not run_id:
            return
        if not hasattr(self, "pinned_highlight_run_ids"):
            self.pinned_highlight_run_ids = set()

        if run_id in self.pinned_highlight_run_ids:
            self.pinned_highlight_run_ids.remove(run_id)
        else:
            self.pinned_highlight_run_ids.add(run_id)

        # Update label in-place (fast) and redraw plot
        self._update_run_item_text(run_id)
        self.schedule_highlight_update(0)

    def clear_pinned_highlights(self):
        if hasattr(self, "pinned_highlight_run_ids"):
            self.pinned_highlight_run_ids.clear()
        self._update_run_item_text(None)
        self.schedule_highlight_update(0)

    def assign_selected_runs(self):
        if not self.current_project_id:
            return
        run_ids = self._selected_run_ids()
        if not run_ids:
            QMessageBox.information(self, "No runs selected", "Select one or more runs first.")
            return

        # Storage schemas can evolve; be tolerant to extra columns.
        # We only need (experiment_id, experiment_name) for the picker.
        exps = self.storage.list_experiments_for_project(self.current_project_id)
        experiments = [(row[0], row[1]) for row in exps]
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


    def edit_run_metadata_for_run_ids(self, run_ids: list[str]):
        """Batch-edit metadata for multiple runs.

        Only non-empty fields are applied to all runs.
        """
        run_ids = [str(r) for r in (run_ids or []) if r]
        if not run_ids:
            return

        dlg = MultiRunMetadataDialog(
            self,
            run_count=len(run_ids),
            keys=self.PROCESS_KEYS,
            vocab=self.METADATA_VOCAB,
            strain_suggestions=self._strain_suggestions_for_current_project(),
            title=f"Edit metadata for {len(run_ids)} runs",
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        kv = dlg.get_result_nonempty()
        if not kv:
            return

        # Apply to all selected runs (partial update only; leaves other keys untouched)
        for rid in run_ids:
            self.storage.set_run_metadata(rid, kv, overwrite=True)

        self.refresh_run_browser()

    ############################################
    # Variables / plotting
    ############################################
    def refresh_plot_data(self):
        """Refresh run-dependent UI state (label + variable list).

        Important: this should stay fast. We intentionally avoid loading full
        measurement tables here; full data is loaded lazily when plotting.
        """

        run_ids = self._selected_run_ids()  # checked runs

        if not run_ids:
            # Reset state
            self.data_df = None
            self._loaded_run_ids = tuple()
            self.activeLabel.setText("Select run(s) in the Runs list.")
            self.varListWidget.blockSignals(True)
            self.varListWidget.clear()
            self.var_check_state.clear()
            self.varListWidget.blockSignals(False)
            # Clear preview
            try:
                self.fig.clf()
                self.canvas.draw()
            except Exception:
                logger.exception("Failed to clear preview")
            return

        # Update label from cached run_map (no DB scan)
        if len(run_ids) == 1:
            rid = run_ids[0]
            info = self.run_map.get(rid, {})
            run_name = info.get("run_name", rid)
            exp_names = info.get("exp_names", "")
            self.activeLabel.setText(f"Selected: {run_name} (in: {exp_names})" if exp_names else f"Selected: {run_name}")
        else:
            self.activeLabel.setText(f"Selected {len(run_ids)} runs (comparison)")

        # Mark data as stale; load lazily on plot
        run_ids_t = tuple(run_ids)
        if run_ids_t != getattr(self, "_loaded_run_ids", tuple()):
            self.data_df = None
            self._loaded_run_ids = run_ids_t

        # Variable list: rebuild (debounced) based on checked runs.
        # Rebuilding the checklist can be costly for large datasets, so we debounce it.
        self.schedule_variable_refresh()

    def filterVarList(self, *args):
        """Filter variables in both Frequent and Other tabs."""
        txt = (self.varSearch.text() or "").lower()
        lists = []
        if hasattr(self, "varListFrequent") and hasattr(self, "varListOther"):
            lists = [self.varListFrequent, self.varListOther]
        elif hasattr(self, "varListWidget"):
            lists = [self.varListWidget]

        for lw in lists:
            for i in range(lw.count()):
                item = lw.item(i)
                item.setHidden(txt not in item.text().lower())

    def onVarItemChanged(self, item: QListWidgetItem):
        var = item.data(Qt.ItemDataRole.UserRole) or item.text()
        self.var_check_state[str(var)] = (item.checkState() == Qt.CheckState.Checked)

    def selectAllVars(self):
        # Bulk-update to avoid signal storms
        for lw in (self.varListFrequent, self.varListOther):
            blocker = QSignalBlocker(lw)
            lw.setUpdatesEnabled(False)
            try:
                for i in range(lw.count()):
                    item = lw.item(i)
                    item.setCheckState(Qt.CheckState.Checked)
                    var = str(item.data(Qt.ItemDataRole.UserRole) or item.text())
                    self.var_check_state[var] = True
            finally:
                lw.setUpdatesEnabled(True)
        self.schedule_refresh_plot_data(0)

    def clearVars(self):
        # Bulk-update to avoid signal storms
        for lw in (self.varListFrequent, self.varListOther):
            blocker = QSignalBlocker(lw)
            lw.setUpdatesEnabled(False)
            try:
                for i in range(lw.count()):
                    item = lw.item(i)
                    item.setCheckState(Qt.CheckState.Unchecked)
                    var = str(item.data(Qt.ItemDataRole.UserRole) or item.text())
                    self.var_check_state[var] = False
            finally:
                lw.setUpdatesEnabled(True)
        self.schedule_refresh_plot_data(0)



    # -------------------------
    # Variable visibility preferences (Frequent vs Other)
    # -------------------------
    def _load_infrequent_variables(self):
        """Load the set of infrequently used variables.

        We intentionally store *infrequent* variables so that all variables are
        considered "Frequent" by default (best first-run UX).
        """
        try:
            raw = self.qsettings.value("infrequent_variables", "")
            vals = set()
            if isinstance(raw, str) and raw.strip():
                vals = set(json.loads(raw))
            elif isinstance(raw, (list, tuple)):
                vals = set(str(x) for x in raw)
            self._infrequent_vars = set(str(x) for x in vals)
        except Exception:
            self._infrequent_vars = set()

    def _save_infrequent_variables(self):
        try:
            self.qsettings.setValue("infrequent_variables", json.dumps(sorted(self._infrequent_vars)))
        except Exception:
            logger.exception("Failed to save infrequent variables")

    def _current_var_list(self) -> QListWidget:
        if hasattr(self, "varTabs") and self.varTabs.currentIndex() == 1:
            return self.varListOther
        return self.varListFrequent

    def _selected_var_items(self) -> list[QListWidgetItem]:
        lw = self._current_var_list()
        return lw.selectedItems() or []

    def open_var_context_menu(self, pos):
        lw = self.sender()
        if not isinstance(lw, QListWidget):
            return
        item = lw.itemAt(pos)
        if item is None:
            return
        menu = QMenu(self)
        act_f = menu.addAction("Move to Frequent")
        act_o = menu.addAction("Move to Other")
        chosen = menu.exec(lw.mapToGlobal(pos))
        if chosen == act_f:
            self.move_selected_vars_to_frequent()
        elif chosen == act_o:
            self.move_selected_vars_to_other()

    def move_selected_vars_to_frequent(self):
        items = self._selected_var_items()
        if not items:
            return
        moved = []
        for it in items:
            var = str(it.data(Qt.ItemDataRole.UserRole) or it.text())
            moved.append(var)
            # Frequent means "not infrequent"
            self._infrequent_vars.discard(var)
        self._save_infrequent_variables()
        # Force rebuild even if the checked-run signature did not change
        self._last_var_run_ids = None
        self.refresh_variables_for_checked_runs()

    def move_selected_vars_to_other(self):
        items = self._selected_var_items()
        if not items:
            return
        moved = []
        for it in items:
            var = str(it.data(Qt.ItemDataRole.UserRole) or it.text())
            moved.append(var)
            # Other means infrequent/hidden
            self._infrequent_vars.add(var)
        self._save_infrequent_variables()
        self._last_var_run_ids = None
        self.refresh_variables_for_checked_runs()
    # -------------------------
    # Plot templates (global via QSettings)
    # -------------------------
    def _load_plot_presets(self):
        raw = self.qsettings.value("plot_presets", "")
        presets = []
        try:
            if isinstance(raw, str) and raw.strip():
                presets = json.loads(raw)
        except Exception:
            presets = []
        if not isinstance(presets, list):
            presets = []
        self._plot_presets = presets
        self._refresh_preset_combo()

    def _save_plot_presets(self):
        try:
            self.qsettings.setValue("plot_presets", json.dumps(self._plot_presets))
        except Exception:
            logger.exception("Failed to save plot presets")

    def _refresh_preset_combo(self):
        if not hasattr(self, "presetCombo"):
            return
        blocker = QSignalBlocker(self.presetCombo)
        self.presetCombo.clear()
        self.presetCombo.addItem("— Select template —", None)
        for p in self._plot_presets:
            name = p.get("name") if isinstance(p, dict) else None
            if name:
                self.presetCombo.addItem(str(name), str(name))

    def save_current_preset(self):
        # Capture current checked variables and axis slot mapping
        checked_vars = sorted([v for v, chk in self.var_check_state.items() if chk])
        if not checked_vars:
            QMessageBox.information(self, "Template", "No variables are checked. Check variables first, then save a template.")
            return

        name, ok = QInputDialog.getText(self, "Save template", "Template name:")
        if not ok or not name.strip():
            return
        name = name.strip()

        preset = {
            "name": name,
            "variables": checked_vars,
            "show_legend": bool(self.showLegendCheck.isChecked()),
            "legend_outside_left": bool(self.legendOutsideCheck.isChecked()),
            "show_experiment_in_legend": bool(self.showExperimentInLegendCheck.isChecked()),
            "highlight_selected_runs": bool(self.highlightSelectedRunsCheck.isChecked()),
        }

        # Replace if exists
        self._plot_presets = [p for p in self._plot_presets if not (isinstance(p, dict) and p.get("name") == name)]
        self._plot_presets.append(preset)
        self._plot_presets = sorted(self._plot_presets, key=lambda p: str(p.get("name", "")).lower())
        self._save_plot_presets()
        self._refresh_preset_combo()

        # Select it
        idx = self.presetCombo.findData(name)
        if idx >= 0:
            self.presetCombo.setCurrentIndex(idx)

    def load_selected_preset(self):
        name = self.presetCombo.currentData()
        if not name:
            return
        preset = next((p for p in self._plot_presets if isinstance(p, dict) and p.get("name") == name), None)
        if not preset:
            return

        vars_in_preset = preset.get("variables", [])

        # Apply check states (only for vars currently available)
        available = set()
        for i in range(self.varListWidget.count()):
            it = self.varListWidget.item(i)
            base = it.data(Qt.ItemDataRole.UserRole) or it.text()
            available.add(str(base))

        desired = set(str(v) for v in vars_in_preset)
        # Bulk apply to both lists to avoid signal storms
        for lw in (self.varListFrequent, self.varListOther):
            blocker = QSignalBlocker(lw)
            lw.setUpdatesEnabled(False)
            try:
                for i in range(lw.count()):
                    it = lw.item(i)
                    base = str(it.data(Qt.ItemDataRole.UserRole) or it.text())
                    check = base in desired
                    it.setCheckState(Qt.CheckState.Checked if check else Qt.CheckState.Unchecked)
                    self.var_check_state[base] = check
            finally:
                lw.setUpdatesEnabled(True)

        # Apply plot options
        try:
            self.showLegendCheck.setChecked(bool(preset.get("show_legend", True)))
            self.legendOutsideCheck.setChecked(bool(preset.get("legend_outside_left", False)))
            self.showExperimentInLegendCheck.setChecked(bool(preset.get("show_experiment_in_legend", False)))
            self.highlightSelectedRunsCheck.setChecked(bool(preset.get("highlight_selected_runs", True)))
        except Exception:
            pass

        self.schedule_refresh_plot_data()

    def delete_selected_preset(self):
        name = self.presetCombo.currentData()
        if not name:
            return
        resp = QMessageBox.question(self, "Delete template", f"Delete template '{name}'?")
        if resp != QMessageBox.StandardButton.Yes:
            return
        self._plot_presets = [p for p in self._plot_presets if not (isinstance(p, dict) and p.get("name") == name)]
        self._save_plot_presets()
        self._refresh_preset_combo()
        self.presetCombo.setCurrentIndex(0)

    # -------------------------
    # Plot export
    # -------------------------
    
    def _safe_filename_part(self, s: str, max_len: int = 18) -> str:
        """Make a string safe for filenames (Windows) and keep it short."""
        if s is None:
            return ""
        s = str(s)
        # remove common UI suffixes
        s = s.replace("  ★", "").replace("  (archived)", "")
        s = re.sub(r'[\\/:*?"<>|]+', "", s)
        s = re.sub(r"\s+", " ", s).strip()
        s = s.replace(" ", "_")
        return s[:max_len] if len(s) > max_len else s

    def _suggest_plot_export_basename(self) -> str:
        """Suggest a short plot export basename based on current selection."""
        # Project
        project = "Project"
        try:
            it = self.projectList.currentItem() if hasattr(self, "projectList") else None
            if it:
                project = self._safe_filename_part(it.text(), 15) or project
        except Exception:
            pass

        # Experiment label:
        # Prefer the currently selected experiment in the UI if all checked runs share it,
        # otherwise fall back to a common experiment across runs, else MultiExp.
        exp_label = None
        run_ids = list(self.get_checked_run_ids()) if hasattr(self, "get_checked_run_ids") else []
        current_exp_name = None
        try:
            eit = self.expList.currentItem() if hasattr(self, "expList") else None
            if eit:
                current_exp_name = self._safe_filename_part(eit.text(), 12)
        except Exception:
            current_exp_name = None

        try:
            if run_ids:
                per_run_sets = []
                for rid in run_ids:
                    info = self.run_map.get(rid) if hasattr(self, "run_map") else None
                    exp_names = (info or {}).get("exp_names") or ""
                    s = {x.strip() for x in str(exp_names).split(",") if x.strip()}
                    if s:
                        per_run_sets.append(s)

                if current_exp_name and per_run_sets and all(current_exp_name in s for s in per_run_sets):
                    exp_label = current_exp_name
                elif per_run_sets:
                    common = set.intersection(*per_run_sets)
                    if len(common) == 1:
                        exp_label = next(iter(common))
                    else:
                        if len(run_ids) > 1:
                            exp_label = "MultiExp"
                        elif len(run_ids) == 1 and per_run_sets:
                            exp_label = sorted(per_run_sets[0])[0]
        except Exception:
            exp_label = None

        if not exp_label:
            exp_label = current_exp_name or "Experiment"

        exp_part = self._safe_filename_part(exp_label, 12) or "Experiment"

        # Runs / Template
        run_ids = list(self.get_checked_run_ids()) if hasattr(self, "get_checked_run_ids") else []
        n_runs = len(run_ids)

        if n_runs > 1:
            return f"{project}_{exp_part}_Comparison"

        # single run
        run_part = "Run"
        if n_runs == 1:
            try:
                run_part = self._safe_filename_part(self.run_map.get(run_ids[0], {}).get("run_name", "Run"), 18) or "Run"
            except Exception:
                run_part = "Run"
        base = f"{project}_{exp_part}_{run_part}"

        # template only if selected
        try:
            tname = None
            if hasattr(self, "presetCombo"):
                tname = self.presetCombo.currentData()
            if tname:
                base += f"_{self._safe_filename_part(tname, 18)}"
        except Exception:
            pass
        return base
    def open_plot_export_dialog(self):
        """Unified plot export entry point (standard vs scientific)."""
        if not hasattr(self, "fig") or self.fig is None:
            QMessageBox.information(self, "Export plot", "No plot to export yet.")
            return

        default_dir = self.settings.value("last_plot_export_dir", "", type=str) if hasattr(self, "settings") else ""
        suggested = self._suggest_plot_export_basename()
        use_global_legend = bool(getattr(self, "globalLegendScientificCheck", None) and self.globalLegendScientificCheck.isChecked())

        dlg = ExportPlotDialog(
            self,
            default_dir=default_dir,
            suggested_basename=suggested,
            default_global_legend=use_global_legend,
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        opts = dlg.options
        if opts is None:
            return

        # Persist export dir
        try:
            out_dir = os.path.dirname(opts.path)
            if out_dir and hasattr(self, "settings"):
                self.settings.setValue("last_plot_export_dir", out_dir)
        except Exception:
            pass

        # Keep the checkbox in sync (it still lives in the UI because it's a quick toggle)
        if hasattr(self, "globalLegendScientificCheck"):
            self.globalLegendScientificCheck.setChecked(bool(opts.global_legend))

        if opts.kind == "scientific":
            self.export_scientific_plot(path=opts.path, global_legend=opts.global_legend)
        else:
            self.export_plot_image(path=opts.path, dpi=opts.dpi)

    def export_plot_image(self, path: str | None = None, *, dpi: int = 300):
        """Export the current preview figure.

        When *path* is None, a Save dialog is shown (backwards compatible).
        """
        if not hasattr(self, "fig") or self.fig is None:
            QMessageBox.information(self, "Export plot", "No plot to export yet.")
            return

        if not path:
            default_dir = self.settings.value("last_plot_export_dir", "", type=str) if hasattr(self, "settings") else ""
            suggested = self._suggest_plot_export_basename()
            default_path = os.path.join(default_dir, suggested + ".png") if default_dir else (suggested + ".png")

            path, _ = QFileDialog.getSaveFileName(
                self,
                "Export plot",
                default_path,
                "PNG Image (*.png);;SVG Vector (*.svg);;PDF (*.pdf)",
            )
            if not path:
                return

        lower = path.lower()
        if lower.endswith(".png"):
            self.fig.savefig(path, dpi=int(dpi), bbox_inches="tight")
        elif lower.endswith(".svg"):
            self.fig.savefig(path, bbox_inches="tight")
        elif lower.endswith(".pdf"):
            self.fig.savefig(path, bbox_inches="tight")
        else:
            path += ".png"
            self.fig.savefig(path, dpi=int(dpi), bbox_inches="tight")

        QMessageBox.information(self, "Export plot", f"Saved plot to:\n{path}")

    def export_scientific_plot(self, path: str | None = None, *, global_legend: bool | None = None):
            """Export a journal-style figure suitable for manuscripts.
    
            Key rules for the scientific export:
            - One variable per subplot
            - No shared x-axis (each subplot keeps its own x ticks/labels)
            - Multipage PDF when variables > 6 (6 per page)
            - Styling is based on sampling-frequency heuristics only (Source is ignored)
              * frequent series: line only (no markers), linestyle varies by run
              * infrequent series: dashed line + markers, marker varies by run
            - Apply per-variable axis settings from the Visualization tab (Axis settings dialog)
            """
            run_ids = self._ensure_data_loaded_for_checked_runs()
            if not run_ids:
                QMessageBox.information(self, "Export scientific", "Please check one or more runs first.")
                return
    
            df = self._active_data_df(run_ids)
            if df is None or getattr(df, "empty", True):
                QMessageBox.information(self, "Export scientific", "No measurement data available for the selected runs.")
                return
    
            # Variables: respect checked vars if any; otherwise export all in data.
            sel_vars = [v for v, chk in self.var_check_state.items() if chk] if hasattr(self, "var_check_state") else []
            vars_to_plot = [str(v) for v in sel_vars] if sel_vars else sorted(df["Base Variable"].dropna().astype(str).unique().tolist())
    
            if not vars_to_plot:
                QMessageBox.information(self, "Export scientific", "No variables selected.")
                return
    
            if not path:
                default_dir = self.settings.value("last_plot_export_dir", "", type=str) if hasattr(self, "settings") else ""
                suggested = self._suggest_plot_export_basename() + "_Scientific"
                default_path = os.path.join(default_dir, suggested + ".pdf") if default_dir else (suggested + ".pdf")
    
                path, _ = QFileDialog.getSaveFileName(
                    self,
                    "Export scientific plot",
                    default_path,
                    "PDF (*.pdf);;SVG Vector (*.svg);;PNG Image (*.png)",
                )
                if not path:
                    return

            lower = str(path).lower()
            if not (lower.endswith(".pdf") or lower.endswith(".svg") or lower.endswith(".png")):
                path += ".pdf"
                lower = path.lower()
    
            # Prepare data
            plot_df = df.copy()
            plot_df["Time [h]"] = pd.to_numeric(plot_df["Time [h]"], errors="coerce")
            plot_df["Value"] = pd.to_numeric(plot_df["Value"], errors="coerce")
            plot_df = plot_df.dropna(subset=["RunId", "Base Variable", "Time [h]", "Value"])
            plot_df["Base Variable"] = plot_df["Base Variable"].astype(str)
            plot_df = plot_df[plot_df["Base Variable"].isin(vars_to_plot)]
    
            if plot_df.empty:
                QMessageBox.information(self, "Export scientific", "No data to export for the chosen variables.")
                return
    
            # Colorblind-friendly palette (Okabe–Ito)
            okabe_ito = [
                "#000000", "#E69F00", "#56B4E9", "#009E73",
                "#F0E442", "#0072B2", "#D55E00", "#CC79A7",
            ]
    
            # 6 plots per page
            PAGE_LIMIT = 6
            chunks = [vars_to_plot[i:i + PAGE_LIMIT] for i in range(0, len(vars_to_plot), PAGE_LIMIT)]
    
            # Legend labels (run names):
            # IMPORTANT: Do NOT rely on self.run_map here.
            # self.run_map is typically scoped to the *currently selected experiment* in the UI.
            # When you check runs that are outside the active experiment, they may not exist in
            # run_map, so the label silently falls back to the RunId.
            #
            # The measurement query already joins the runs table and provides a reliable "RunName"
            # for every run, regardless of the currently selected experiment.
            run_order = list(dict.fromkeys(plot_df["RunId"].astype(str).tolist()))
            _name_map = (
                plot_df[["RunId", "RunName"]]
                .drop_duplicates(subset=["RunId"])
                .set_index("RunId")["RunName"]
                .to_dict()
            )

            run_label: dict[str, str] = {}
            for rid in run_order:
                nm = _name_map.get(rid)
                # Fallback chain: RunName from DF -> storage lookup -> rid
                if nm is None or (isinstance(nm, float) and pd.isna(nm)) or str(nm).strip() == "":
                    try:
                        info = self.storage.get_run_info_for_runs([rid])
                        if info is not None and not info.empty and "RunName" in info.columns:
                            nm = info["RunName"].iloc[0]
                    except Exception:
                        nm = None
                run_label[str(rid)] = str(nm) if nm is not None and str(nm).strip() != "" else str(rid)
            # Run-based styling for B/W compatibility.
            # Use *classic, highly distinct* linestyles so they remain recognizable
            # in legends and after PDF embedding.
            sci_linestyles = [
                "-",      # solid
                "--",     # dashed
                "-.",     # dash-dot
                ":",      # dotted
                (0, (6, 2, 1, 2)),  # dash-dot (short)
                (0, (9, 3)),        # long dash
            ]
            run_linestyle = lambda i: sci_linestyles[i % len(sci_linestyles)]
            run_marker = lambda i: offline_markers[i % len(offline_markers)]
    
            # Local rcParams for export only (does not affect UI plot)
            plt.rcParams.update({
                "font.size": 9,
                "axes.labelsize": 10,
                "axes.titlesize": 10,
                "xtick.labelsize": 8,
                "ytick.labelsize": 8,
                "legend.fontsize": 8,
                "lines.linewidth": 1.4,
            })
    
            use_global_legend = bool(global_legend) if global_legend is not None else bool(getattr(self, "globalLegendScientificCheck", None) and self.globalLegendScientificCheck.isChecked())

            def _make_figure(n_plots: int, global_legend: bool):
                # Layout: up to 3 plots => single column; 4–6 plots => 2 columns x 3 rows
                if n_plots <= 3:
                    ncols, nrows = 1, n_plots
                else:
                    ncols, nrows = 2, 3
    
                # More balanced aspect ratio than the first draft
                width_in = 7.4 if ncols == 2 else 5.2
                height_in = max(3.2, 2.35 * nrows) + (0.55 if global_legend else 0.0)
    
                # NOTE: constrained_layout + figure-level legends can get clipped in PDF/SVG.
                # For global legends, we manage spacing manually via tight_layout(rect=...).
                fig, axes = plt.subplots(
                    nrows,
                    ncols,
                    figsize=(width_in, height_in),
                    constrained_layout=False,
                )
                axes_list = list(axes.flatten()) if hasattr(axes, "flatten") else [axes]
                # Hide any unused axes
                for ax in axes_list[n_plots:]:
                    ax.set_visible(False)
                return fig, axes_list[:n_plots]
    
            def _apply_axis_settings(ax, var: str, sub: pd.DataFrame):
                s = self.axis_settings.get(
                    var,
                    {"auto": True, "ymin": None, "ymax": None, "scale": "linear", "force0": False},
                )
                scale = (s.get("scale") or "linear").lower()
                force0 = bool(s.get("force0", False))
                user_auto = bool(s.get("auto", True))
                user_ymin = s.get("ymin", None)
                user_ymax = s.get("ymax", None)
    
                # scale
                ax.set_yscale(scale)
    
                # Apply manual limits if requested
                if not user_auto and (user_ymin is not None or user_ymax is not None):
                    bottom = user_ymin
                    top = user_ymax
                    try:
                        ax.set_ylim(bottom=bottom, top=top)
                    except Exception:
                        pass
    
                # Force bottom=0 (or near-0 for log)
                if force0:
                    if scale == "log":
                        vals = pd.to_numeric(sub["Value"], errors="coerce")
                        vals = vals[vals > 0]
                        if not vals.empty:
                            bottom = float(vals.min()) / 10.0
                            try:
                                ax.set_ylim(bottom=bottom)
                            except Exception:
                                pass
                    else:
                        try:
                            ymin, ymax = ax.get_ylim()
                            ax.set_ylim(bottom=0, top=ymax)
                        except Exception:
                            pass
    
            def _draw_page(fig, axes, var_list: list[str], global_legend: bool):
                for ax, var in zip(axes, var_list):
                    ax.set_prop_cycle(cycler(color=okabe_ito))
    
                    sub = plot_df[plot_df["Base Variable"] == var]
                    if sub.empty:
                        ax.set_title(var, pad=8)
                        ax.set_xlabel("Time [h]", labelpad=6)
                        ax.set_ylabel(var)
                        continue
    
                    for idx, rid in enumerate(run_order):
                        s = sub[sub["RunId"].astype(str) == str(rid)].sort_values("Time [h]")
                        if s.empty:
                            continue
    
                        t = s["Time [h]"]
                        y = s["Value"]
    
                        frequent = is_frequent_timeseries(t)
                        color = okabe_ito[idx % len(okabe_ito)]
                        label = run_label.get(str(rid), str(rid))
    
                        if frequent:
                            ax.plot(
                                t, y,
                                linestyle=run_linestyle(idx),
                                marker=None,
                                linewidth=1.8,
                                solid_capstyle="butt",
                                dash_capstyle="butt",
                                color=color,
                                label=label,
                            )
                        else:
                            ax.plot(
                                t, y,
                                linestyle=(0, (4, 2)),
                                marker=run_marker(idx),
                                linewidth=1.2,
                                markersize=5,
                                color=color,
                                label=label,
                            )
    
                    ax.set_title(var, pad=8)
                    ax.set_xlabel("Time [h]", labelpad=6)
                    ax.set_ylabel(var)
    
                    _apply_axis_settings(ax, var, sub)
    
                    ax.grid(True, which="major", alpha=0.25)
    
                    if not global_legend:
                        if len(run_order) > 1 and bool(getattr(self, "showLegendCheck", None) and self.showLegendCheck.isChecked()):
                            ax.legend(loc="best", frameon=False)

                # One global legend per page (optional)
                if global_legend and len(run_order) > 1 and bool(getattr(self, "showLegendCheck", None) and self.showLegendCheck.isChecked()):
                    # Remove any per-axes legends
                    for ax in axes:
                        leg = ax.get_legend()
                        if leg is not None:
                            leg.remove()

                    # Build ONE legend entry per process that visually encodes BOTH styles:
                    #   - frequent: line-only, run-specific linestyle
                    #   - infrequent: dashed + run-specific marker
                    # This keeps the legend compact and journal-friendly.
                    from matplotlib.lines import Line2D
                    from matplotlib.legend_handler import HandlerTuple

                    handles, labels = [], []
                    for idx, rid in enumerate(run_order):
                        color = okabe_ito[idx % len(okabe_ito)]
                        name = run_label.get(str(rid), str(rid))
                        ls = run_linestyle(idx)
                        mk = run_marker(idx)

                        # Frequent: line-only (run-specific linestyle)
                        h_freq = Line2D(
                            [], [],
                            color=color,
                            linestyle=ls,
                            marker=None,
                            linewidth=1.6,
                            solid_capstyle="butt",
                            dash_capstyle="butt",
                        )

                        # Separator between frequent & infrequent styles (visual, not textual)
                        h_sep = Line2D([], [], color="0.35", linestyle="None", marker="|",
                                      markersize=14, markeredgewidth=1.3)

                        # Infrequent: dashed + marker (run-specific marker)
                        h_infreq = Line2D(
                            [], [],
                            color=color,
                            linestyle=(0, (4, 2)),
                            marker=mk,
                            markersize=6.5,
                            markeredgewidth=0.9,
                            linewidth=1.6,
                            solid_capstyle="butt",
                            dash_capstyle="butt",
                        )

                        # Tuple handle draws multiple symbols side-by-side.
                        handles.append((h_freq, h_sep, h_infreq))
                        labels.append(name)

                    # Place legend inside the figure canvas.
                    ncol = 1  # vertical legend for readability (longer handles)
                    fig.legend(
                        handles,
                        labels,
                        loc="upper center",
                        bbox_to_anchor=(0.5, 0.99),
                        ncol=ncol,
                        frameon=False,
                        handlelength=10.0,
                        columnspacing=1.2,
                        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.8)},
                                            )

                    # Manual spacing: reserve top margin for legend and avoid title/xlabel overlaps
                    try:
                        fig.subplots_adjust(
                            top=0.82,
                            bottom=0.08,
                            left=0.08,
                            right=0.98,
                            hspace=0.78,
                            wspace=0.22,
                        )
                    except Exception:
                        pass
    

            # Ensure adequate spacing for non-global-legend pages too (prevents title/xlabel overlaps)
            # When global legend is used, spacing is already applied above.
            def _finalize_layout(fig, global_legend: bool):
                if global_legend:
                    return
                try:
                    fig.subplots_adjust(
                        top=0.92,
                        bottom=0.08,
                        left=0.08,
                        right=0.98,
                        hspace=0.78,
                        wspace=0.22,
                    )
                except Exception:
                    pass

            try:
                if lower.endswith(".pdf") and len(chunks) > 1:
                    with PdfPages(path) as pdf:
                        for page_vars in chunks:
                            fig, axes = _make_figure(len(page_vars), use_global_legend)
                            _draw_page(fig, axes, page_vars, use_global_legend)
                            _finalize_layout(fig, use_global_legend)
                            pdf.savefig(fig)
                            plt.close(fig)
                elif len(chunks) == 1:
                    fig, axes = _make_figure(len(chunks[0]), use_global_legend)
                    _draw_page(fig, axes, chunks[0], use_global_legend)
                    _finalize_layout(fig, use_global_legend)
                    if lower.endswith(".png"):
                        fig.savefig(path, dpi=300)
                    else:
                        fig.savefig(path)
                    plt.close(fig)
                else:
                    base_name, ext = os.path.splitext(path)
                    for i, page_vars in enumerate(chunks, start=1):
                        out = f"{base_name}_p{i}{ext}"
                        fig, axes = _make_figure(len(page_vars), use_global_legend)
                        _draw_page(fig, axes, page_vars, use_global_legend)
                        _finalize_layout(fig, use_global_legend)
                        if lower.endswith(".png"):
                            fig.savefig(out, dpi=300)
                        else:
                            fig.savefig(out)
                        plt.close(fig)
    
                try:
                    if hasattr(self, "settings"):
                        self.settings.setValue("last_plot_export_dir", os.path.dirname(path))
                except Exception:
                    pass
    
                QMessageBox.information(self, "Export scientific", f"Saved scientific plot to:\n{path}")
            except Exception as e:
                logger.exception("Scientific export failed")
                QMessageBox.critical(self, "Export scientific", f"Export failed:\n\n{e}")
    
    def openAxisSettings(self):
        # Ensure we have data for axis settings (lazy load)
        if self.data_df is None or self.data_df.empty:
            run_ids = self._selected_run_ids()
            if not run_ids:
                QMessageBox.information(self, "No data", "Select (check) one or more runs first.")
                return
            try:
                self.data_df = self.storage.load_measurements_for_runs(run_ids)
                self._loaded_run_ids = tuple(run_ids)
            except Exception as e:
                logger.exception("Failed to load data for axis settings")
                QMessageBox.critical(self, "Load failed", str(e))
                return

        sel_vars = [v for v, chk in self.var_check_state.items() if chk]
        vars_for_dialog = sel_vars if sel_vars else sorted(self._active_data_df(run_ids)["Base Variable"].dropna().astype(str).unique())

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
        sel_vars = [v for v, chk in self.var_check_state.items() if chk]
        if not sel_vars:
            return None

        run_ids = self._selected_run_ids()
        # Reset per-plot artist index for fast highlight updates
        self._lines_by_run_id = {}
        if not run_ids:
            return None

        # Ensure measurement data is loaded for checked runs
        if not self._ensure_data_loaded_for_checked_runs():
            return None

        plot_df = self._active_data_df(run_ids)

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

        title_txt = f"Process {plot_df['RunName'].iloc[0]}" if len(run_ids) == 1 else "Process comparison"

        cmap = plt.get_cmap("tab10")
        if len(run_ids) == 1:
            var_color_map = {v: cmap(i % cmap.N) for i, v in enumerate(sel_vars)}
            run_color_map = {}
        else:
            run_names = []
            for rid in run_ids:
                sub = plot_df[plot_df["RunId"] == rid]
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

                sub_run = plot_df[(plot_df["RunId"] == rid) & (plot_df["Base Variable"] == var)]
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

                # Split into a "line-like" and "marker-like" part based purely on sampling frequency.
                # NOTE: Any "Source" column (if present) is ignored on purpose.
                frequent = is_frequent_timeseries(sub_run["Time [h]"])
                sub_line = sub_run.sort_values("Time [h]") if frequent else sub_run.iloc[0:0]
                sub_mark = sub_run.sort_values("Time [h]") if not frequent else sub_run.iloc[0:0]

                # LINE-LIKE
                if not sub_line.empty:
                    y = sub_line["Value"]
                    mask = y.notna() & (y != 0)
                    if mask.any():
                        pos = y[mask][y[mask] > 0]
                        if not pos.empty:
                            min_pos = min(min_pos, float(pos.min()))
                    (ln,) = ax.plot(
                        sub_line["Time [h]"][mask],
                        y[mask],
                        linestyle=ls,
                        color=color,
                        label=label_txt,
                        alpha=alpha,
                        linewidth=lw,
                        zorder=zorder,
                    )
                    ln.set_gid(rid)
                    self._lines_by_run_id.setdefault(rid, []).append(ln)
                    gave_label = True

                # MARKER-LIKE
                if not sub_mark.empty:
                    y2 = sub_mark["Value"]
                    mask2 = y2.notna() & (y2 != 0)
                    if mask2.any():
                        offline_present = True
                        pos2 = y2[mask2][y2[mask2] > 0]
                        if not pos2.empty:
                            min_pos = min(min_pos, float(pos2.min()))
                    (ln2,) = ax.plot(
                        sub_mark["Time [h]"][mask2],
                        y2[mask2],
                        linestyle=(0, (4, 2)),
                        marker=mk,
                        color=color,
                        label=(label_txt if not gave_label else "_nolegend_"),
                        alpha=alpha,
                        linewidth=lw,
                        zorder=zorder,
                    )
                    ln2.set_gid(rid)
                    self._lines_by_run_id.setdefault(rid, []).append(ln2)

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



    # ---------------- Export ----------------
    def open_export_dialog(self):
        try:
            has_checked_vars = any(self.var_check_state.values()) if hasattr(self, "var_check_state") else False
            dlg = ExportDataDialog(self, has_checked_vars=has_checked_vars)
            if dlg.exec() != QDialog.DialogCode.Accepted:
                return
            opts = dlg.options
            if not opts:
                return
            self.export_data(opts)
        except Exception:
            logger.exception("Export dialog failed")
            QMessageBox.critical(self, "Export", "Export failed. See logs/app.log for details.")

    def export_data(self, opts):
        def _sanitize_excel_sheet_name(name: str) -> str:
            """Excel sheet names: max 31 chars; cannot contain []:*?/\ and cannot be empty."""
            name = (name or "").strip()
            bad = r'[]:*?/\\'
            for ch in bad:
                name = name.replace(ch, "_")
            name = name[:31].strip()
            return name if name else "Sheet"

        # Determine runs
        run_ids: list[str] = []
        if opts.scope == "checked":
            run_ids = self.get_checked_run_ids() if hasattr(self, "get_checked_run_ids") else []
        elif opts.scope == "selected":
            run_ids = []
            for it in self.runBrowser.selectedItems():
                rid = it.data(Qt.ItemDataRole.UserRole)
                if rid:
                    run_ids.append(rid)
        elif opts.scope == "experiment":
            if not getattr(self, "current_experiment_id", None):
                QMessageBox.warning(self, "Export", "No experiment selected.")
                return
            rows = self.storage.list_runs_for_experiment_with_memberships(self.current_experiment_id)
            run_ids = [r[0] for r in rows]

        run_ids = list(dict.fromkeys(run_ids))  # preserve order, unique
        if not run_ids:
            QMessageBox.warning(self, "Export", "No runs selected for export.")
            return

        # Determine variables
        if opts.variables == "checked":
            checked_vars = [k for k, v in (self.var_check_state or {}).items() if v]
            variables = checked_vars or self.storage.get_variables_for_runs(run_ids)
        else:
            variables = self.storage.get_variables_for_runs(run_ids)

        # Load measurements (long) from DB
        df = self.storage.load_measurements_for_runs(run_ids)
        # Include accepted session calculations (not stored in DB) so they can be exported.
        try:
            if getattr(self, 'calc_df', None) is not None and not self.calc_df.empty:
                extra = self.calc_df[self.calc_df['RunId'].isin(run_ids)].copy()
                if not extra.empty:
                    df = pd.concat([df, extra], ignore_index=True)
        except Exception:
            pass
        if variables:
            df = df[df["Base Variable"].isin(variables)].copy()

        
        # Optional reduction (binning on Time [h])
        # IMPORTANT: Only apply reduction to *frequently sampled* variables.
        # For sparse variables (e.g., offline OD), keep original timestamps to avoid creating "ghost" points
        # at full-hour bins that would duplicate the original sparse measurements after re-import.
        if getattr(opts, "reduce_enabled", False):
            try:
                every = float(getattr(opts, "reduce_every_value", 0) or 0)
                unit = str(getattr(opts, "reduce_every_unit", "min"))
                if every > 0:
                    step_h = (every / 60.0) if unit == "min" else every
                    if step_h > 0 and not df.empty:
                        import numpy as np

                        df = df.copy()
                        df["_src"] = df["Source"].fillna("").astype(str)
                        df["_var"] = df["Base Variable"].astype(str)

                        key_cols = ["RunId", "_var", "_src"]

                        def _typical_dt_hours(s: pd.Series) -> float:
                            """Return a 'typical' dt (hours) that is robust to bursty sampling.

                            We use an upper quantile instead of the median so that long gaps
                            (e.g., overnight) influence the classification and we don't treat
                            day-only frequent measurements as a continuously logged signal.
                            """
                            x = pd.to_numeric(s, errors="coerce").dropna().to_numpy(dtype=float)
                            if x.size < 2:
                                return float("inf")
                            x = np.unique(np.sort(x))
                            if x.size < 2:
                                return float("inf")
                            d = np.diff(x)
                            d = d[d > 0]
                            if d.size == 0:
                                return float("inf")
                            return float(np.quantile(d, 0.75))

                        stats = (
                            df.groupby(key_cols, dropna=False)["Time [h]"]
                              .apply(_typical_dt_hours)
                              .reset_index(name="_typical_dt_h")
                        )
                        stats["_is_frequent"] = stats["_typical_dt_h"] <= (0.75 * float(step_h))

                        df = df.merge(stats[key_cols + ["_is_frequent"]], on=key_cols, how="left")
                        df["_is_frequent"] = df["_is_frequent"].fillna(False)

                        df_freq = df[df["_is_frequent"]].copy()
                        df_sparse = df[~df["_is_frequent"]].copy()

                        if not df_freq.empty:
                            b = np.floor(pd.to_numeric(df_freq["Time [h]"], errors="coerce").astype(float) / step_h) * step_h
                            df_freq["Time [h]"] = b
                            df_freq = (
                                df_freq.groupby(
                                    ["Time [h]", "RunId", "RunName", "ExperimentNames", "Base Variable", "Source"],
                                    as_index=False,
                                    dropna=False,
                                )
                                .agg({"Value": "mean"})
                            )

                        df_sparse = df_sparse.drop(columns=["_src", "_var", "_is_frequent"], errors="ignore")

                        if df_freq.empty:
                            df = df_sparse
                        elif df_sparse.empty:
                            df = df_freq
                        else:
                            df = pd.concat([df_sparse, df_freq], ignore_index=True)

            except Exception:
                logger.exception("Failed to reduce export data")

        if df.empty:
            QMessageBox.warning(self, "Export", "No data to export for the chosen runs/variables.")
            return

        # Sort for readability
        sort_cols = [c for c in ["RunName", "Base Variable", "Source", "Time [h]"] if c in df.columns]
        if sort_cols:
            df = df.sort_values(sort_cols)

        if opts.fmt == "csv_long":
            sep = opts.csv_delimiter if opts.csv_delimiter != "	" else "	"

            # Symmetric long CSV export:
            # Export columns: Process, Variable, Time [h], Value
            # (No Source column; frequency is inferred on import/visualization.)
            # Process comes from RunName (fallback: RunId)
            if "RunName" in df.columns:
                process_series = df["RunName"].copy()
                # Treat empty strings as missing
                process_series = process_series.where(process_series.astype(str).str.strip().ne(""), pd.NA)
                if "RunId" in df.columns:
                    process_series = process_series.fillna(df["RunId"])
            else:
                if "RunId" not in df.columns:
                    raise ValueError("Export requires either 'RunName' or 'RunId' to populate 'Process'.")
                process_series = df["RunId"].copy()

            df_out = pd.DataFrame({
                "Process": process_series,
                "Variable": df["Base Variable"] if "Base Variable" in df.columns else df.get("Variable"),
                "Time [h]": df["Time [h]"],
                "Value": df["Value"],
            })[["Process", "Variable", "Time [h]", "Value"]]

            df_out.to_csv(opts.path, index=False, sep=sep, encoding="utf-8-sig")

            QMessageBox.information(self, "Export", f"Exported CSV to:\n{opts.path}")
            return

        # Excel wide format
        # We mirror the visualization-tab logic:
        #   - "frequent" vs "sparse" is decided by is_frequent_timeseries(Time [h])
        #   - the Source column is NOT used for online/offline decisions
        #
        # Output sheets:
        #   Online  -> all frequent data (raw + calculated)
        #   Offline -> all sparse/infrequent data (raw + calculated)
        #
        # Traceability for calculated variables is handled via an extra
        # CalcMetadata sheet (formula/R²/etc.) when calculation sources are present.
        wide_sheets: dict[str, pd.DataFrame] = {}
        existing_sheet_names: set[str] = set()

        # Ensure RunName exists for wide headers
        if "RunName" not in df.columns and "RunId" in df.columns:
            df = df.copy()
            df["RunName"] = df["RunId"]

        # Determine frequent vs sparse per (RunId, Base Variable) using the same helper as plotting
        def _grp_is_frequent(g: pd.DataFrame) -> bool:
            try:
                return is_frequent_timeseries(g["Time [h]"])
            except Exception:
                return False

        freq_tbl = (
            df.groupby(["RunId", "Base Variable"], dropna=False)
              .apply(_grp_is_frequent)
              .reset_index(name="_is_frequent")
        )
        df = df.merge(freq_tbl, on=["RunId", "Base Variable"], how="left")
        df["_is_frequent"] = df["_is_frequent"].fillna(False)

        def _make_sheet(sub: pd.DataFrame, sheet_name: str):
            if sub.empty:
                return
            wide = sub.pivot_table(
                index="Time [h]",
                columns=["RunName", "Base Variable"],
                values="Value",
                aggfunc="mean",
            ).sort_index()
            wide.columns = [" | ".join([str(x) for x in col if str(x) != ""]) for col in wide.columns]
            wide = wide.reset_index()

            sn = _sanitize_excel_sheet_name(sheet_name)
            base_name = sn
            n = 1
            while sn in existing_sheet_names:
                suffix = f"_{n}"
                sn = _sanitize_excel_sheet_name(base_name[: 31 - len(suffix)] + suffix)
                n += 1
            existing_sheet_names.add(sn)
            wide_sheets[sn] = wide

        # All data: Online/Offline (frequent/sparse)
        _make_sheet(df[(df["_is_frequent"])].copy(), "Online")
        _make_sheet(df[(~df["_is_frequent"])].copy(), "Offline")

        # Build calculation metadata (best-effort) for traceability.
        # We do NOT use this for splitting; only for a dedicated sheet.
        calc_meta_df = None
        if "Source" in df.columns:
            src = df["Source"].fillna("").astype(str)
            calc_rows = df[src.str.startswith("calc:")].copy()
            if not calc_rows.empty:
                import re
                from calculations import CALC_REGISTRY

                def _best_formula(spec):
                    # Prefer the short human-readable formula field; fall back to LaTeX if needed.
                    f = (getattr(spec, 'formula', None) or '').strip()
                    if f:
                        return f
                    f = (getattr(spec, 'formula_latex', None) or '').strip()
                    return f or None

                # Map calculation display names (and keys) to formulas for backfilling.
                _calc_formula_map = {}
                try:
                    for _spec in CALC_REGISTRY.values():
                        _f = _best_formula(_spec)
                        if not _f:
                            continue
                        if getattr(_spec, 'name', None):
                            _calc_formula_map[str(_spec.name)] = _f
                        if getattr(_spec, 'key', None):
                            _calc_formula_map[str(_spec.key)] = _f
                except Exception:
                    _calc_formula_map = {}

                def _parse_calc_source(s: str) -> dict:
                    """Parse a calculated-variable Source string.

                    We keep CalcMetadata lean:
                      - Source: calculation name as shown in the Calculation tab dropdown
                      - Parameters: optional parameter/context info (e.g., D=..., unit=...)
                      - Regression model / R2 / Ref: only when a regression fit was performed

                    Source strings typically look like:
                      - calc:<Name>
                      - calc:<Name> (<details; ...>)

                    Regression fits are encoded like:
                      (y=...; R²=...; ref=...)
                    """
                    out = {"Source": None, "Parameters": None, "Regression model": None, "R2": None, "Ref": None}
                    if not isinstance(s, str):
                        return out

                    s2 = s.strip()
                    if not s2.lower().startswith("calc:"):
                        return out

                    # Source strings may contain multiple parenthesis groups, e.g.
                    #   calc:CER (off-gas) (inlet=Assume air)
                    # We interpret the *last* (...) group as parameters/regression info,
                    # while earlier (...) groups are usually descriptors that belong to the
                    # dropdown name (Source column).
                    rest = s2[5:].strip()  # after 'calc:'
                    groups: list[str] = []
                    while rest.endswith(")") and "(" in rest:
                        i = rest.rfind("(")
                        if i < 0:
                            break
                        groups.insert(0, rest[i + 1 : -1].strip())
                        rest = rest[:i].rstrip()

                    calc_name = rest.strip()
                    # Decide if the first parenthesis group is a descriptor (belongs to Source)
                    # or actual parameters. Heuristic: if it contains '=' it's likely parameters.
                    descriptor = None
                    inner = ""
                    if groups:
                        if len(groups) == 1:
                            if "=" not in groups[0]:
                                descriptor = groups[0]
                            else:
                                inner = groups[0]
                        else:
                            # multiple groups: first is descriptor, rest are parameters
                            descriptor = groups[0]
                            inner = "; ".join(g for g in groups[1:] if g)

                    if descriptor:
                        calc_name = f"{calc_name} ({descriptor})".strip()

                    out["Source"] = calc_name or None

                    # Split details by ';'
                    parts = [p.strip() for p in inner.split(";") if p.strip()]

                    # Detect regression model (starts with y=...)
                    reg_part = None
                    for p in parts:
                        if re.match(r"(?i)^y\s*=", p):
                            reg_part = p
                            break
                    if reg_part:
                        out["Regression model"] = reg_part

                    # Parse R² / R2 / R^2, accept decimal comma
                    m_r2 = re.search(r"R\s*(?:\^\s*)?[²2]\s*=\s*([0-9]+(?:[\.,][0-9]+)?)", inner)
                    if m_r2:
                        v = m_r2.group(1).replace(",", ".")
                        try:
                            out["R2"] = float(v)
                        except Exception:
                            out["R2"] = None

                    # Parse ref= (or ref:)
                    m_ref = re.search(r"ref\s*[:=]\s*([^;\)]+)", inner, flags=re.IGNORECASE)
                    if m_ref:
                        out["Ref"] = m_ref.group(1).strip()

                    # Everything else becomes Parameters (exclude regression model / R2 / ref)
                    param_parts = []
                    for p in parts:
                        if reg_part and p == reg_part:
                            continue
                        if re.search(r"R\s*(?:\^\s*)?[²2]\s*=", p):
                            continue
                        if re.match(r"(?i)^ref\s*[:=]", p):
                            continue
                        param_parts.append(p)

                    if param_parts:
                        out["Parameters"] = "; ".join(param_parts)

                    return out


                meta = (
                    calc_rows[["Base Variable", "Source"]]
                    .drop_duplicates()
                    .rename(columns={"Base Variable": "Variable", "Source": "_RawSource"})
                )

                parsed = meta["_RawSource"].apply(_parse_calc_source).apply(pd.Series)
                calc_meta_df = pd.concat([meta[["Variable"]], parsed], axis=1)

                # Fallbacks if parsing fails
                if "Source" in calc_meta_df.columns:
                    calc_meta_df["Source"] = (
                        calc_meta_df["Source"]
                        .fillna(meta["_RawSource"].astype(str).str.replace(r"^calc:", "", regex=True))
                        .fillna(calc_meta_df["Variable"])
                    )
                # Legacy compatibility / normalization:
                # Older datasets stored Source as the *output variable* (e.g., "CER", "TipSpeed", "AbsCal [-]"),
                # not the calculation dropdown name. We try to map these to the CalcSpec.name values so users
                # always see the dropdown label in the exported CalcMetadata.
                try:
                    def _norm_name(x: str) -> str:
                        return re.sub(r"[^a-z0-9]+", "", str(x).lower())

                    _spec_name_map = {}
                    for _spec in CALC_REGISTRY.values():
                        try:
                            _spec_name_map[_norm_name(_spec.name)] = _spec.name
                            _spec_name_map[_norm_name(_spec.key)] = _spec.name
                        except Exception:
                            pass

                    _has_calibrate_name = "calibratesignalusingreference" in _spec_name_map
                    for _i, _row in calc_meta_df.iterrows():
                        _src = _row.get("Source", None)
                        _var = _row.get("Variable", None)
                        _params = str(_row.get("Parameters", "") or "").lower()
                        _reg = _row.get("Regression model", None)

                        # If a regression model exists and Source==Variable, this is almost certainly the calibration tool.
                        if _reg and _src and _var and str(_src).strip() == str(_var).strip() and _has_calibrate_name:
                            calc_meta_df.at[_i, "Source"] = _spec_name_map["calibratesignalusingreference"]
                            continue

                        # Off-gas OUR/CER legacy rows often stored Source as "OUR"/"CER" and Parameters as "off-gas"
                        if _src in ("OUR", "CER") and "off-gas" in _params:
                            _cand = f"{_src} (off-gas)"
                            _mapped = _spec_name_map.get(_norm_name(_cand))
                            if _mapped:
                                calc_meta_df.at[_i, "Source"] = _mapped
                                continue

                        # Generic normalization match against known CalcSpec.name / key
                        if _src:
                            _mapped = _spec_name_map.get(_norm_name(_src))
                            if _mapped:
                                calc_meta_df.at[_i, "Source"] = _mapped
                except Exception:
                    pass

                # Final cleanup / presentation rules
                try:
                    if "Parameters" in calc_meta_df.columns:
                        # Remove stray parentheses artifacts from legacy multi-group strings, e.g. "off-gas) (inlet=..."
                        calc_meta_df["Parameters"] = (
                            calc_meta_df["Parameters"]
                            .astype(str)
                            .replace({"None": ""})
                            .str.replace(r"\)\s*\(", "; ", regex=True)
                            .str.strip()
                            .replace({"": None})
                        )

                    if "Source" in calc_meta_df.columns and "Parameters" in calc_meta_df.columns:
                        # RQ: hide internal alignment / max_gap details
                        rq_mask = calc_meta_df["Source"].astype(str).str.startswith("RQ", na=False)
                        if rq_mask.any():
                            calc_meta_df.loc[rq_mask, "Parameters"] = None

                        # qO2/qCO2: descriptive label is already in Source
                        spec_mask = calc_meta_df["Source"].astype(str).str.match(r"^(qO2|qCO2)\b", na=False)
                        if spec_mask.any():
                            calc_meta_df.loc[spec_mask, "Parameters"] = None

                        # Growthrate: if Source says batch but Parameters indicates fed-batch, fix the label
                        gr_mask = calc_meta_df["Source"].astype(str).str.contains("Specific growth rate", na=False)
                        if gr_mask.any():
                            for _j, _row in calc_meta_df.loc[gr_mask].iterrows():
                                _srcj = str(_row.get("Source") or "")
                                _parj = str(_row.get("Parameters") or "")
                                if "(batch" in _srcj.lower() and "fed-batch" in _parj.lower():
                                    calc_meta_df.at[_j, "Source"] = "Specific growth rate μ (fed-batch; dilution-corrected)"
                                    calc_meta_df.at[_j, "Parameters"] = None

                        # Off-gas: drop redundant "off-gas" token from Parameters if present
                        off_mask = (
                            calc_meta_df["Source"].astype(str).str.contains("off-gas", na=False)
                            & calc_meta_df["Parameters"].notna()
                        )
                        if off_mask.any():
                            calc_meta_df.loc[off_mask, "Parameters"] = (
                                calc_meta_df.loc[off_mask, "Parameters"]
                                .astype(str)
                                .str.replace(r"^off-gas\s*[;,:]?\s*", "", regex=True)
                                .str.replace(r"\boff-gas\b", "", regex=True)
                                .str.strip(" ;,:")
                                .replace({"": None})
                            )
                except Exception:
                    pass


                # Ensure a consistent column order
                cols = [c for c in ["Variable", "Source", "Parameters", "Regression model", "R2", "Ref"] if c in calc_meta_df.columns]
                calc_meta_df = calc_meta_df[cols]


        # Cleanup helper columns (avoid leaking them into any later exports)
        df = df.drop(columns=[c for c in ["_is_frequent"] if c in df.columns])
# Optional run info / metadata sheets
        run_info = self.storage.get_run_info_for_runs(run_ids)
        meta_long = self.storage.get_run_metadata_for_runs(run_ids)
        meta_wide = None
        if not meta_long.empty:
            meta_wide = meta_long.pivot_table(index="RunId", columns="Key", values="Value", aggfunc="first").reset_index()
            # Merge run info for convenience
            if not run_info.empty:
                meta_wide = run_info.merge(meta_wide, on="RunId", how="left")

        with pd.ExcelWriter(opts.path, engine="openpyxl") as writer:
            for sheet_name, wide_df in wide_sheets.items():
                wide_df.to_excel(writer, index=False, sheet_name=sheet_name)
            if calc_meta_df is not None and not calc_meta_df.empty:
                # Keep within Excel sheet name limit
                calc_meta_df.to_excel(writer, index=False, sheet_name="CalcMetadata")
            if opts.include_metadata_sheet:
                if not run_info.empty:
                    run_info.to_excel(writer, index=False, sheet_name="Runs")
                if meta_wide is not None and not meta_wide.empty:
                    meta_wide.to_excel(writer, index=False, sheet_name="RunMetadata")

        QMessageBox.information(self, "Export", f"Exported Excel to:\n{opts.path}")
