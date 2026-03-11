from __future__ import annotations

from dataclasses import dataclass
import os

from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QGroupBox, QRadioButton,
    QButtonGroup, QLabel, QComboBox, QLineEdit, QPushButton,
    QFileDialog, QSpinBox, QCheckBox, QMessageBox
)


@dataclass
class PlotExportOptions:
    kind: str  # 'standard' | 'scientific'
    fmt: str   # 'png' | 'svg' | 'pdf'
    path: str
    dpi: int
    global_legend: bool


class ExportPlotDialog(QDialog):
    def __init__(
        self,
        parent=None,
        *,
        default_dir: str = "",
        suggested_basename: str = "plot",
        default_global_legend: bool = False,
    ):
        super().__init__(parent)
        self.setWindowTitle("Export plot")
        self.setModal(True)

        self._opts: PlotExportOptions | None = None
        self._default_dir = default_dir or ""
        self._suggested = suggested_basename or "plot"

        layout = QVBoxLayout(self)

        # Kind
        g_kind = QGroupBox("Export type")
        kind_l = QVBoxLayout(g_kind)
        self.rb_standard = QRadioButton("Standard (current view)")
        self.rb_scientific = QRadioButton("Scientific (journal-style)")
        self.rb_standard.setChecked(True)
        kind_l.addWidget(self.rb_standard)
        kind_l.addWidget(self.rb_scientific)
        layout.addWidget(g_kind)

        self.kind_group = QButtonGroup(self)
        self.kind_group.addButton(self.rb_standard)
        self.kind_group.addButton(self.rb_scientific)

        # Format + DPI
        fmt_row = QHBoxLayout()
        fmt_row.addWidget(QLabel("Format:"))
        self.fmt_combo = QComboBox()
        self.fmt_combo.addItem("PNG (.png)", userData="png")
        self.fmt_combo.addItem("SVG (.svg)", userData="svg")
        self.fmt_combo.addItem("PDF (.pdf)", userData="pdf")
        fmt_row.addWidget(self.fmt_combo, 1)
        fmt_row.addWidget(QLabel("DPI (PNG):"))
        self.dpi_spin = QSpinBox()
        self.dpi_spin.setRange(72, 1200)
        self.dpi_spin.setValue(300)
        fmt_row.addWidget(self.dpi_spin)
        layout.addLayout(fmt_row)

        # Scientific-only toggles
        self.chk_global_legend = QCheckBox("Global legend (scientific)")
        self.chk_global_legend.setChecked(bool(default_global_legend))
        layout.addWidget(self.chk_global_legend)

        # Path
        path_row = QHBoxLayout()
        path_row.addWidget(QLabel("Output file:"))
        self.path_edit = QLineEdit()
        path_row.addWidget(self.path_edit, 1)
        self.browse_btn = QPushButton("Browse…")
        self.browse_btn.clicked.connect(self._browse)
        path_row.addWidget(self.browse_btn)
        layout.addLayout(path_row)

        # Buttons
        btns = QHBoxLayout()
        btns.addStretch()
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.reject)
        self.ok_btn = QPushButton("Export")
        self.ok_btn.clicked.connect(self._on_ok)
        btns.addWidget(self.cancel_btn)
        btns.addWidget(self.ok_btn)
        layout.addLayout(btns)

        # Signals
        self.rb_standard.toggled.connect(self._sync_widgets)
        self.fmt_combo.currentIndexChanged.connect(self._sync_widgets)
        self.path_edit.textChanged.connect(self._sync_ok)

        # Initial suggestion
        self._set_suggested_path()
        self._sync_widgets()
        self._sync_ok()

        self.resize(560, 220)

    def _kind(self) -> str:
        return "scientific" if self.rb_scientific.isChecked() else "standard"

    def _set_suggested_path(self):
        fmt = str(self.fmt_combo.currentData() or "png")
        base = self._suggested
        if self._kind() == "scientific" and not base.lower().endswith("_scientific"):
            base = base + "_Scientific"
        filename = f"{base}.{fmt}"
        if self._default_dir:
            filename = os.path.join(self._default_dir, filename)
        self.path_edit.setText(filename)

    def _sync_widgets(self):
        fmt = str(self.fmt_combo.currentData() or "png")
        self.dpi_spin.setEnabled(fmt == "png")
        self.chk_global_legend.setEnabled(self._kind() == "scientific")

        # Keep the suggested filename extension in sync *only* if user hasn't edited
        p = self.path_edit.text().strip()
        if not p:
            self._set_suggested_path()
            return

    def _sync_ok(self):
        self.ok_btn.setEnabled(bool(self.path_edit.text().strip()))

    def _browse(self):
        fmt = str(self.fmt_combo.currentData() or "png")
        kind = self._kind()
        base = self._suggested
        if kind == "scientific":
            base = base + "_Scientific"
        start = os.path.join(self._default_dir, f"{base}.{fmt}") if self._default_dir else f"{base}.{fmt}"

        if fmt == "png":
            path, _ = QFileDialog.getSaveFileName(self, "Export plot", start, "PNG (*.png)")
        elif fmt == "svg":
            path, _ = QFileDialog.getSaveFileName(self, "Export plot", start, "SVG (*.svg)")
        else:
            path, _ = QFileDialog.getSaveFileName(self, "Export plot", start, "PDF (*.pdf)")
        if path:
            self.path_edit.setText(path)

    def _on_ok(self):
        path = (self.path_edit.text() or "").strip()
        if not path:
            QMessageBox.warning(self, "Export plot", "Please choose an output file.")
            return

        fmt = str(self.fmt_combo.currentData() or "png")
        # Normalize extension
        if not path.lower().endswith(f".{fmt}"):
            # If user typed another extension, replace it
            root, ext = os.path.splitext(path)
            if ext:
                path = root + f".{fmt}"
            else:
                path = path + f".{fmt}"

        self._opts = PlotExportOptions(
            kind=self._kind(),
            fmt=fmt,
            path=path,
            dpi=int(self.dpi_spin.value()),
            global_legend=bool(self.chk_global_legend.isChecked()),
        )
        self.accept()

    @property
    def options(self) -> PlotExportOptions | None:
        return self._opts
