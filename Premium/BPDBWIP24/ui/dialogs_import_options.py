from __future__ import annotations

from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QGroupBox, QRadioButton,
    QPushButton, QLabel
)


class ImportDataDialog(QDialog):
    """Choose an import mode.

    This is intentionally small and easy to extend later (e.g. server import).
    """

    def __init__(self, parent=None, *, can_append: bool = False, default_mode: str = "new"):
        super().__init__(parent)
        self.setWindowTitle("Import data")
        self.setModal(True)

        self._mode = "new"

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Choose how you want to import data:"))

        box = QGroupBox("Import mode")
        box_l = QVBoxLayout(box)

        self.rb_new = QRadioButton("New experiment")
        self.rb_append = QRadioButton("Append to selected experiment")

        self.rb_append.setEnabled(bool(can_append))

        if default_mode == "append" and can_append:
            self.rb_append.setChecked(True)
            self._mode = "append"
        else:
            self.rb_new.setChecked(True)
            self._mode = "new"

        self.rb_new.toggled.connect(lambda on: self._set_mode("new") if on else None)
        self.rb_append.toggled.connect(lambda on: self._set_mode("append") if on else None)

        box_l.addWidget(self.rb_new)
        box_l.addWidget(self.rb_append)
        layout.addWidget(box)

        btns = QHBoxLayout()
        btns.addStretch()
        ok = QPushButton("Continue")
        ok.clicked.connect(self.accept)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        btns.addWidget(cancel)
        btns.addWidget(ok)
        layout.addLayout(btns)

        self.resize(420, 180)

    def _set_mode(self, mode: str):
        if mode in ("new", "append"):
            self._mode = mode

    @property
    def mode(self) -> str:
        return self._mode
