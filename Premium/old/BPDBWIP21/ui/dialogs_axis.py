from __future__ import annotations

from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QPushButton, QTableWidget, QTableWidgetItem,
    QComboBox, QHeaderView
)
from PyQt6.QtCore import Qt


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
