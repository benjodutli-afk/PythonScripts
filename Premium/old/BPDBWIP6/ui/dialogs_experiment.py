from __future__ import annotations

from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QLineEdit, QTextEdit,
    QListWidget, QListWidgetItem, QFormLayout
)
from PyQt6.QtCore import Qt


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
