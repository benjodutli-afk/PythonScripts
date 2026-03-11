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
    normal UI (hard deletes).
    """

    def __init__(self, parent, *, storage, run_provider, variable_provider, refresh_callback):
        super().__init__(parent)
        self.setWindowTitle("Admin actions")
        self.setModal(True)
        self.resize(680, 420)

        self._storage = storage
        self._run_provider = run_provider
        self._variable_provider = variable_provider
        self._refresh_callback = refresh_callback

        root = QVBoxLayout(self)

        info = QLabel(
            "<b>Warning:</b> Actions in this window permanently delete data from the database. "
            "There is no undo."  # keep it explicit
        )
        info.setWordWrap(True)
        root.addWidget(info)

        self.tabs = QTabWidget(self)
        root.addWidget(self.tabs)

        self._tab_runs = self._build_runs_tab()
        self._tab_vars = self._build_vars_tab()
        self.tabs.addTab(self._tab_runs, "Delete runs")
        self.tabs.addTab(self._tab_vars, "Delete variable")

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
        self.var_combo = QComboBox()
        self.scope_combo = QComboBox()
        self.scope_combo.addItems(["All sources", "Raw only (online/offline)", "Calculated only (calc:…)"])
        form.addRow("Variable", self.var_combo)
        form.addRow("Scope", self.scope_combo)
        lay.addLayout(form)

        row = QHBoxLayout()
        self.btn_reload_vars = QPushButton("Reload variables")
        self.btn_reload_vars.clicked.connect(self.reload_context)
        row.addWidget(self.btn_reload_vars)

        self.btn_delete_var = QPushButton("Permanently delete variable from selected run(s)…")
        self.btn_delete_var.clicked.connect(self._on_delete_variable)
        row.addWidget(self.btn_delete_var)
        row.addStretch()
        lay.addLayout(row)

        tip = QLabel(
            "Deletes the chosen variable for the currently selected run(s). "
            "If a variable is missing in a run, nothing happens for that run."
        )
        tip.setWordWrap(True)
        tip.setStyleSheet("QLabel{color:#cfcfcf;}")
        lay.addWidget(tip)

        lay.addStretch()
        return w

    # ---------------- Context reload ----------------

    def reload_context(self):
        """Reload selected runs and variables from the parent UI."""
        runs = self._run_provider() or []
        self.run_list.clear()
        for rid, label in runs:
            it = QListWidgetItem(label)
            it.setData(Qt.ItemDataRole.UserRole, rid)
            self.run_list.addItem(it)

        vars_ = self._variable_provider() or []
        current = self.var_combo.currentText()
        self.var_combo.blockSignals(True)
        try:
            self.var_combo.clear()
            self.var_combo.addItems(vars_)
            if current and current in vars_:
                self.var_combo.setCurrentText(current)
        finally:
            self.var_combo.blockSignals(False)

    # ---------------- Actions ----------------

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

    def _on_delete_runs(self):
        # Use the selection *inside the admin dialog* to allow deleting a subset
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

    def _on_delete_variable(self):
        runs = self._run_provider() or []
        run_ids = [rid for rid, _ in runs]
        if not run_ids:
            QMessageBox.information(self, "No runs selected", "Select run(s) in the main Runs list first.")
            return

        var = (self.var_combo.currentText() or "").strip()
        if not var:
            QMessageBox.information(self, "No variable", "Choose a variable to delete.")
            return

        scope_map = {0: "all", 1: "raw", 2: "calc"}
        scope = scope_map.get(int(self.scope_combo.currentIndex()), "all")

        if not self._typed_confirmation(
            title="Permanently delete variable",
            message=(
                f"You are about to permanently delete variable '{var}' "
                f"from {len(run_ids)} selected run(s).\n\n"
                f"Scope: {self.scope_combo.currentText()}\n\n"
                "This cannot be undone."
            ),
        ):
            return

        try:
            self._storage.delete_variable_from_runs(run_ids, var, scope=scope)
        except Exception as e:
            logger.exception("Admin delete_variable_from_runs failed")
            QMessageBox.critical(self, "Delete failed", str(e))
            return

        QMessageBox.information(self, "Deleted", f"Deleted '{var}' for {len(run_ids)} run(s).")
        try:
            self._refresh_callback()
        except Exception:
            pass
