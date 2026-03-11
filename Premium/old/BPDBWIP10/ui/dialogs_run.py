from __future__ import annotations

from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QLineEdit, QTextEdit,
    QFormLayout
)
from PyQt6.QtCore import Qt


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
