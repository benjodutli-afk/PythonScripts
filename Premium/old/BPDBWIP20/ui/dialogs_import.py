from __future__ import annotations

from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QLineEdit, QTextEdit,
    QTableWidget, QTableWidgetItem, QComboBox, QHeaderView, QCheckBox, QCompleter
)
from PyQt6.QtCore import Qt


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
        window_title: str | None = None,
        ok_text: str | None = None,
        cancel_text: str | None = None,
        info_text: str | None = None,
        vocab: dict[str, list[str]] | None = None,
        strain_suggestions: list[str] | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle(window_title or "Add run metadata (recommended)")
        self.resize(1040, 560)

        self.run_names = list(run_names)
        self.keys = list(keys)
        self.prefill_by_run = prefill_by_run or {}
        self.vocab = vocab or {}
        self.strain_suggestions = list(strain_suggestions or [])

        layout = QVBoxLayout(self)

        info = QLabel(
            info_text
            or (
                "Fill metadata per run/process.\n"
                "Tip: You can fill the first row and then click 'Copy first row → all'.\n"
                "Dropdowns are controlled vocabularies; Strain is free text with suggestions; Comments is multiline."
            )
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

        ok_btn = QPushButton(ok_text or "Continue import")
        ok_btn.clicked.connect(self.accept)
        cancel_btn = QPushButton(cancel_text or "Cancel import")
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
