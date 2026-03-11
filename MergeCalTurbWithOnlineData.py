import sys
import pandas as pd
import csv
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QLineEdit,
    QPushButton, QFileDialog, QHBoxLayout, QVBoxLayout, QMessageBox
)

def sniff_sep(path):
    with open(path, 'r', encoding='latin-1', errors='ignore') as f:
        sample = f.read(5000)
    dialect = csv.Sniffer().sniff(sample, delimiters=[',',';','\t'])
    return dialect.delimiter

class MergeApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Merge to Master CSV')
        self.resize(500, 150)
        self._build_ui()

    def _build_ui(self):
        self.master_edit = QLineEdit()
        btn_master = QPushButton('Browse Master')
        btn_master.clicked.connect(self._browse_master)

        self.new_edit = QLineEdit()
        btn_new = QPushButton('Browse New')
        btn_new.clicked.connect(self._browse_new)

        btn_merge = QPushButton('Merge & Save')
        btn_merge.clicked.connect(self._merge)

        lay = QVBoxLayout()
        for label, edit, btn in [
            ('Master CSV:', self.master_edit, btn_master),
            ('New CSV to Add:', self.new_edit, btn_new)
        ]:
            row = QHBoxLayout()
            row.addWidget(QLabel(label))
            row.addWidget(edit)
            row.addWidget(btn)
            lay.addLayout(row)
        lay.addWidget(btn_merge)

        container = QWidget()
        container.setLayout(lay)
        self.setCentralWidget(container)

    def _browse_master(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Select Master CSV', filter='*.csv;*.txt')
        if path:
            self.master_edit.setText(path)

    def _browse_new(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Select New CSV', filter='*.csv;*.txt')
        if path:
            self.new_edit.setText(path)

    def _merge(self):
        master_path = self.master_edit.text().strip()
        new_path    = self.new_edit.text().strip()
        if not master_path or not new_path:
            QMessageBox.warning(self, 'Warning', 'Please select both files.')
            return
        try:
            sep_m = sniff_sep(master_path)
            sep_n = sniff_sep(new_path)

            df_master = pd.read_csv(master_path, sep=sep_m, engine='python', encoding='latin-1', on_bad_lines='skip')
            df_new    = pd.read_csv(new_path,    sep=sep_n, engine='python', encoding='latin-1', on_bad_lines='skip')

            # concatenate, drop exact duplicates, keep original master order first
            df_combined = pd.concat([df_master, df_new], ignore_index=True)
            df_combined.drop_duplicates(inplace=True, ignore_index=True)

            # overwrite master file
            df_combined.to_csv(master_path, index=False)

            QMessageBox.information(self, 'Success',
                f'Merged {len(df_new)} rows into master.\nMaster now has {len(df_combined)} unique rows.')
        except Exception as e:
            QMessageBox.critical(self, 'Error', str(e))


if __name__ == '__main__':
    app = QApplication(sys.argv)
    win = MergeApp()
    win.show()
    sys.exit(app.exec())
