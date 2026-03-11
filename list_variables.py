#!/usr/bin/env python3
# list_variables_gui.py  (process-aware)
from __future__ import annotations
import argparse, re, sys
from pathlib import Path
import pandas as pd

SEP = ";"
ENCODING = "utf-8"

# ---- GUI (PyQt6) ----
def pick_csv_files_via_gui(start_dir: str | None = None) -> list[Path]:
    from PyQt6.QtWidgets import QApplication, QFileDialog
    app = QApplication.instance() or QApplication(sys.argv)
    dlg = QFileDialog()
    dlg.setFileMode(QFileDialog.FileMode.ExistingFiles)
    dlg.setNameFilter("CSV files (*.csv)")
    if start_dir:
        dlg.setDirectory(start_dir)
    paths = [Path(p) for p in dlg.selectedFiles()] if dlg.exec() else []
    # do not force app.quit() to keep it safe in embedded contexts
    return paths

# ---- Helpers ----
PROC_PREFIX_RE = re.compile(r'^\s*([^-]+?)\s*-\s*(.*)\s*$')  # capture "Process - Variable"
def fix_glitches(s: str) -> str:
    if not isinstance(s, str): return s
    return s.replace("Â°C", "°C")

def split_proc_and_variable(variable_raw: str) -> tuple[str | None, str]:
    """
    Return (proc_in_var, variable_clean) by splitting on the first literal ' - '.
    Handles process IDs that contain hyphens (e.g., 'ZHAW2025-CW1808 - Total gas flow [mL/min]').
    If no delimiter is found, returns (None, stripped_input).
    """
    if not isinstance(variable_raw, str):
        return (None, variable_raw)
    s = variable_raw.strip()
    # Fix common encoding glitch first
    s = s.replace("Â°C", "°C")
    sep = " - "
    idx = s.find(sep)
    if idx == -1:
        return (None, s)
    proc = s[:idx].strip()
    var = s[idx + len(sep):].strip()
    return (proc, var)


# ---- Main ----
def main():
    ap = argparse.ArgumentParser(
        description="Extract unique variables (ignoring process prefix) and prepare process-aware display labels."
    )
    ap.add_argument("inputs", nargs="*", help="CSV files, folders, or globs. If empty, a file picker opens.")
    ap.add_argument("--gui", action="store_true", help="Force open a file picker to choose CSV files.")
    ap.add_argument("--start-dir", default=None, help="Initial folder for the picker.")
    ap.add_argument("-o", "--output", default="variables_list.csv",
                    help="Output CSV of unique variables (cleaned; process prefix removed).")
    ap.add_argument("--raw-map", default="variables_raw_map.csv",
                    help="Output CSV mapping variable_clean -> raw variants.")
    ap.add_argument("--labels", default="display_labels.csv",
                    help="Output CSV with Process, variable_clean, display_label = 'Process - variable_clean'.")
    args = ap.parse_args()

    files: list[Path] = []
    if args.gui:
        files = pick_csv_files_via_gui(args.start_dir)
    if not files and args.inputs:
        files = expand_inputs(args.inputs)
    if not files:
        files = pick_csv_files_via_gui(args.start_dir)
    if not files:
        raise SystemExit("No CSV files selected/found.")

    needed = {"Time [h]", "Process", "Variable", "Value", "Source"}
    parts = []
    for f in files:
        try:
            df = pd.read_csv(f, sep=SEP, encoding=ENCODING)
        except Exception as e:
            print(f"⚠️  Skipping {f}: {e}")
            continue
        if not needed.issubset(df.columns):
            print(f"⚠️  Skipping {f}: missing columns {sorted(needed - set(df.columns))}")
            continue

        block = df[["Process", "Variable", "Source"]].copy()
        block["Variable_raw"] = block["Variable"].astype(str).map(fix_glitches)

        # Split "Process - Variable" in the Variable column
        proc_var = block["Variable_raw"].map(split_proc_and_variable)
        block["proc_in_var"] = proc_var.map(lambda t: t[0])
        block["variable_clean"] = proc_var.map(lambda t: t[1])

        block["from_file"] = f.name
        parts.append(block)

    if not parts:
        raise SystemExit("No valid CSVs to process.")

    data = pd.concat(parts, ignore_index=True)

    # -------- A) Unique variable list (ignore process prefix) --------
    summary = (
        data.groupby("variable_clean", as_index=False)
            .agg(total_rows=("variable_clean", "size"),
                 n_processes=("Process", "nunique"),
                 processes=("Process", lambda s: ", ".join(sorted(set(s)))))
            .sort_values("variable_clean")
    )
    summary.to_csv(args.output, index=False, sep=SEP)
    print(f"✅ Wrote unique variable list → {args.output} (rows: {len(summary)})")

    # -------- B) Raw→clean variants (helps you decide renames) --------
    raw_map = (
        data.groupby(["variable_clean", "Variable_raw"], as_index=False)
            .agg(count=("Variable_raw", "size"))
            .sort_values(["variable_clean", "count"], ascending=[True, False])
    )
    raw_map.to_csv(args.raw_map, index=False, sep=SEP)
    print(f"✅ Wrote raw→clean mapping → {args.raw_map} (rows: {len(raw_map)})")

    # -------- C) Per-process display labels you can use later --------
    labels = (
        data.assign(display_label=lambda d: d["Process"].astype(str) + " - " + d["variable_clean"].astype(str))
            .loc[:, ["Process", "variable_clean", "display_label"]]
            .drop_duplicates()
            .sort_values(["Process", "variable_clean"])
    )
    labels.to_csv(args.labels, index=False, sep=SEP)
    print(f"✅ Wrote display labels → {args.labels} (rows: {len(labels)})")

    # Console preview
    print("\nTop variables by frequency (cleaned):")
    print(summary.sort_values("total_rows", ascending=False).head(20).to_string(index=False))

if __name__ == "__main__":
    main()
