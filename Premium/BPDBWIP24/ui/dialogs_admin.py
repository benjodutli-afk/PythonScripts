from __future__ import annotations

import logging

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
    QInputDialog,
)

logger = logging.getLogger(__name__)


class AdminActionsDialog(QDialog):
    """Admin-only destructive actions.

    This dialog intentionally contains ONLY actions that are not available in the
    normal UI (hard deletes). There is no undo.
    """

    def __init__(
        self,
        parent,
        *,
        storage,
        run_provider,
        variable_provider,
        refresh_callback,
        project_provider=None,
        experiment_provider=None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Admin actions")
        self.setModal(True)
        self.resize(760, 520)

        self._storage = storage
        self._run_provider = run_provider
        self._variable_provider = variable_provider
        self._project_provider = project_provider
        self._experiment_provider = experiment_provider
        self._refresh_callback = refresh_callback

        root = QVBoxLayout(self)

        info = QLabel(
            "<b>Warning:</b> Actions in this window permanently delete data from the database. "
            "There is no undo."
        )
        info.setWordWrap(True)
        root.addWidget(info)

        self.tabs = QTabWidget(self)
        root.addWidget(self.tabs)

        self._tab_runs = self._build_runs_tab()
        self._tab_vars = self._build_vars_tab()
        self._tab_exps = self._build_experiments_tab()
        self._tab_projects = self._build_projects_tab()

        self.tabs.addTab(self._tab_projects, "Delete projects")
        self.tabs.addTab(self._tab_exps, "Delete experiments")
        self.tabs.addTab(self._tab_runs, "Delete runs")
        self.tabs.addTab(self._tab_vars, "Delete variables")

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        bb.rejected.connect(self.reject)
        root.addWidget(bb)

        self.reload_context()

    # ---------------- UI builders ----------------

    def _build_runs_tab(self) -> QWidget:
        w = QWidget(self)
        lay = QVBoxLayout(w)

        grp = QGroupBox("Selected runs/processes")
        gl = QVBoxLayout(grp)
        self.run_list = QListWidget()
        self.run_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        gl.addWidget(self.run_list)
        lay.addWidget(grp)

        row = QHBoxLayout()
        self.btn_reload_runs = QPushButton("Reload selection")
        self.btn_reload_runs.clicked.connect(self.reload_context)
        row.addWidget(self.btn_reload_runs)

        self.btn_delete_runs = QPushButton("Permanently delete selected run(s)…")
        self.btn_delete_runs.clicked.connect(self._on_delete_runs)
        row.addWidget(self.btn_delete_runs)
        row.addStretch()
        lay.addLayout(row)

        tip = QLabel("Tip: Select runs in the main Runs/Processes list, then open Admin actions.")
        tip.setWordWrap(True)
        tip.setStyleSheet("QLabel{color:#cfcfcf;}")
        lay.addWidget(tip)

        lay.addStretch()
        return w

    def _build_vars_tab(self) -> QWidget:
        w = QWidget(self)
        lay = QVBoxLayout(w)

        form = QFormLayout()
        self.scope_combo = QComboBox()
        self.scope_combo.addItems(["All sources", "Raw only (online/offline)", "Calculated only (calc:…)"])
        form.addRow("Scope", self.scope_combo)
        lay.addLayout(form)

        grp = QGroupBox("Variables (select one or more)")
        gl = QVBoxLayout(grp)
        self.var_list = QListWidget()
        self.var_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        gl.addWidget(self.var_list)
        lay.addWidget(grp)

        row = QHBoxLayout()
        self.btn_reload_vars = QPushButton("Reload variables")
        self.btn_reload_vars.clicked.connect(self.reload_context)
        row.addWidget(self.btn_reload_vars)

        self.btn_delete_vars = QPushButton("Permanently delete selected variable(s) from selected run(s)…")
        self.btn_delete_vars.clicked.connect(self._on_delete_variables)
        row.addWidget(self.btn_delete_vars)
        row.addStretch()
        lay.addLayout(row)

        tip = QLabel(
            "Deletes the selected variable(s) for the currently selected run(s). "
            "If a variable is missing in a run, nothing happens for that run."
        )
        tip.setWordWrap(True)
        tip.setStyleSheet("QLabel{color:#cfcfcf;}")
        lay.addWidget(tip)

        lay.addStretch()
        return w

    def _build_experiments_tab(self) -> QWidget:
        w = QWidget(self)
        lay = QVBoxLayout(w)

        grp = QGroupBox("Selected experiments")
        gl = QVBoxLayout(grp)
        self.exp_list = QListWidget()
        self.exp_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        gl.addWidget(self.exp_list)
        lay.addWidget(grp)

        row = QHBoxLayout()
        self.btn_reload_exps = QPushButton("Reload selection")
        self.btn_reload_exps.clicked.connect(self.reload_context)
        row.addWidget(self.btn_reload_exps)

        self.btn_delete_exps = QPushButton("Permanently delete selected experiment(s)…")
        self.btn_delete_exps.clicked.connect(self._on_delete_experiments)
        row.addWidget(self.btn_delete_exps)
        row.addStretch()
        lay.addLayout(row)

        tip = QLabel(
            "Deletes experiments and their settings/file records. "
            "Origin runs (runs first imported into the deleted experiment) ARE deleted, including their measurements/variables. "
            "Runs shared with other experiments are only unlinked unless this experiment is their origin."
        )
        tip.setWordWrap(True)
        tip.setStyleSheet("QLabel{color:#cfcfcf;}")
        lay.addWidget(tip)

        lay.addStretch()
        return w

    def _build_projects_tab(self) -> QWidget:
        w = QWidget(self)
        lay = QVBoxLayout(w)

        grp = QGroupBox("Selected projects")
        gl = QVBoxLayout(grp)
        self.project_list = QListWidget()
        self.project_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        gl.addWidget(self.project_list)
        lay.addWidget(grp)

        row = QHBoxLayout()
        self.btn_reload_projects = QPushButton("Reload selection")
        self.btn_reload_projects.clicked.connect(self.reload_context)
        row.addWidget(self.btn_reload_projects)

        self.btn_delete_projects = QPushButton("Permanently delete selected project(s)…")
        self.btn_delete_projects.clicked.connect(self._on_delete_projects)
        row.addWidget(self.btn_delete_projects)
        row.addStretch()
        lay.addLayout(row)

        tip = QLabel(
            "Deletes projects and ALL their data (experiments, runs, measurements, metadata). "
            "There is no undo."
        )
        tip.setWordWrap(True)
        tip.setStyleSheet("QLabel{color:#cfcfcf;}")
        lay.addWidget(tip)

        lay.addStretch()
        return w

    # ---------------- Context reload ----------------

    def reload_context(self):
        """Reload selected runs / vars / experiments / projects from the parent UI."""
        # Runs
        runs = self._run_provider() or []
        self.run_list.clear()
        for rid, label in runs:
            it = QListWidgetItem(label)
            it.setData(Qt.ItemDataRole.UserRole, rid)
            self.run_list.addItem(it)

        # Variables (available for the currently selected runs)
        vars_ = self._variable_provider() or []
        selected = {it.data(Qt.ItemDataRole.UserRole) for it in self.var_list.selectedItems()}
        self.var_list.clear()
        for v in vars_:
            it = QListWidgetItem(str(v))
            it.setData(Qt.ItemDataRole.UserRole, str(v))
            self.var_list.addItem(it)
            if str(v) in selected:
                it.setSelected(True)

        # Experiments
        self.exp_list.clear()
        if callable(self._experiment_provider):
            exps = self._experiment_provider() or []
            for eid, label in exps:
                it = QListWidgetItem(label)
                it.setData(Qt.ItemDataRole.UserRole, eid)
                self.exp_list.addItem(it)

        # Projects
        self.project_list.clear()
        if callable(self._project_provider):
            projs = self._project_provider() or []
            for pid, label in projs:
                it = QListWidgetItem(label)
                it.setData(Qt.ItemDataRole.UserRole, pid)
                self.project_list.addItem(it)

    # ---------------- Helpers ----------------

    def _typed_confirmation(self, *, title: str, message: str) -> bool:
        msg = QMessageBox(self)
        msg.setIcon(QMessageBox.Icon.Warning)
        msg.setWindowTitle(title)
        msg.setText(message)
        msg.setInformativeText("To confirm, type DELETE.")
        msg.setStandardButtons(QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel)
        msg.setDefaultButton(QMessageBox.StandardButton.Cancel)
        if msg.exec() != QMessageBox.StandardButton.Ok:
            return False

        text, ok = QInputDialog.getText(self, title, "Type DELETE to confirm:")
        return bool(ok and (text or "").strip().upper() == "DELETE")

    # ---------------- Actions ----------------

    def _on_delete_runs(self):
        items = self.run_list.selectedItems() or []
        if not items:
            QMessageBox.information(self, "No runs selected", "Select one or more runs in the list.")
            return

        run_ids = [it.data(Qt.ItemDataRole.UserRole) for it in items]
        labels = [it.text() for it in items]

        if not self._typed_confirmation(
            title="Permanently delete runs",
            message=(
                "You are about to permanently delete the following run(s):\n\n"
                + "\n".join(f"• {x}" for x in labels)
                + "\n\nThis will remove measurements and metadata for these runs from the database."
            ),
        ):
            return

        try:
            self._storage.delete_runs(run_ids)
        except Exception as e:
            logger.exception("Admin delete_runs failed")
            QMessageBox.critical(self, "Delete failed", str(e))
            return

        QMessageBox.information(self, "Deleted", f"Deleted {len(run_ids)} run(s) permanently.")
        try:
            self._refresh_callback()
        except Exception:
            pass
        self.reload_context()

    def _on_delete_variables(self):
        runs = self._run_provider() or []
        run_ids = [rid for rid, _ in runs]
        if not run_ids:
            QMessageBox.information(self, "No runs selected", "Select run(s) in the main Runs list first.")
            return

        items = self.var_list.selectedItems() or []
        variables = [it.data(Qt.ItemDataRole.UserRole) for it in items]
        variables = [str(v).strip() for v in variables if str(v).strip()]
        if not variables:
            QMessageBox.information(self, "No variables", "Select one or more variables to delete.")
            return

        scope_map = {0: "all", 1: "raw", 2: "calc"}
        scope = scope_map.get(int(self.scope_combo.currentIndex()), "all")

        # Keep confirmation readable
        preview = "\n".join(f"• {v}" for v in variables[:25])
        if len(variables) > 25:
            preview += f"\n• … (+{len(variables) - 25} more)"

        if not self._typed_confirmation(
            title="Permanently delete variables",
            message=(
                f"You are about to permanently delete {len(variables)} variable(s) "
                f"from {len(run_ids)} selected run(s).\n\n"
                f"Scope: {self.scope_combo.currentText()}\n\n"
                f"Variables:\n{preview}\n\n"
                "This cannot be undone."
            ),
        ):
            return

        try:
            # Bulk delete (fast)
            if hasattr(self._storage, "delete_variables_from_runs"):
                self._storage.delete_variables_from_runs(run_ids, variables, scope=scope)
            else:
                for v in variables:
                    self._storage.delete_variable_from_runs(run_ids, v, scope=scope)
        except Exception as e:
            logger.exception("Admin delete_variables failed")
            QMessageBox.critical(self, "Delete failed", str(e))
            return

        QMessageBox.information(
            self,
            "Deleted",
            f"Deleted {len(variables)} variable(s) for {len(run_ids)} run(s).",
        )
        try:
            self._refresh_callback()
        except Exception:
            pass
        self.reload_context()

    def _on_delete_experiments(self):
        items = self.exp_list.selectedItems() or []
        if not items:
            QMessageBox.information(self, "No experiments selected", "Select one or more experiments in the list.")
            return

        exp_ids = [it.data(Qt.ItemDataRole.UserRole) for it in items]
        labels = [it.text() for it in items]

        if not self._typed_confirmation(
            title="Permanently delete experiments",
            message=(
                "You are about to permanently delete the following experiment(s):\n\n"
                + "\n".join(f"• {x}" for x in labels)
                + "\n\nHierarchy rules:\n"
                + "• The experiment record will be deleted.\n"
                + "• Runs originally imported into this experiment (origin runs) WILL be deleted.\n"
                + "  → Their measurements/variables will be deleted too.\n"
                + "• Runs shared with other experiments will only be unlinked unless this experiment is their origin."
            ),
        ):
            return

        try:
            if hasattr(self._storage, "delete_experiments"):
                self._storage.delete_experiments(exp_ids)
            else:
                for eid in exp_ids:
                    self._storage.delete_experiment(eid)
        except Exception as e:
            logger.exception("Admin delete_experiments failed")
            QMessageBox.critical(self, "Delete failed", str(e))
            return

        QMessageBox.information(self, "Deleted", f"Deleted {len(exp_ids)} experiment(s) permanently.")
        try:
            self._refresh_callback()
        except Exception:
            pass
        self.reload_context()

    def _on_delete_projects(self):
        items = self.project_list.selectedItems() or []
        if not items:
            QMessageBox.information(self, "No projects selected", "Select one or more projects in the list.")
            return

        proj_ids = [it.data(Qt.ItemDataRole.UserRole) for it in items]
        labels = [it.text() for it in items]

        if not self._typed_confirmation(
            title="Permanently delete projects",
            message=(
                "You are about to permanently delete the following project(s):\n\n"
                + "\n".join(f"• {x}" for x in labels)
                + "\n\nThis will delete ALL data within those project(s) (experiments, runs, measurements, metadata)."
            ),
        ):
            return

        try:
            if hasattr(self._storage, "delete_projects"):
                self._storage.delete_projects(proj_ids)
            else:
                for pid in proj_ids:
                    self._storage.delete_project(pid)
        except Exception as e:
            logger.exception("Admin delete_projects failed")
            QMessageBox.critical(self, "Delete failed", str(e))
            return

        QMessageBox.information(self, "Deleted", f"Deleted {len(proj_ids)} project(s) permanently.")
        try:
            self._refresh_callback()
        except Exception:
            pass
        self.reload_context()
