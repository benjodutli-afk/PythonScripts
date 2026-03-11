#!/usr/bin/env python3
# audit_raw_vs_rules.py
# Minimal, exact-match auditor to see what the cleaner would do (no changes made).

from __future__ import annotations
import argparse, sys
from pathlib import Path
from typing import Iterable, Optional, Tuple, List, Dict
import pandas as pd
import numpy as np

EXPECTED = ["Time [h]", "Process", "Variable", "Value", "Source"]

def split_proc_and_variable(variable_raw: str) -> Tuple[Optional[str], str]:
    if not isinstance(variable_raw, str):
        return (None, variable_raw)
    s = variable_raw.strip()
    i = s.find(" - ")
    return (s[:i].strip(), s[i+3:].strip()) if i != -1 else (None, s)

def normalize_columns(cols: Iterable[str]) -> List[str]:
    return [c.strip() if isinstance(c, str) else c for c in cols]

def _try_read(path, sep, encoding):
    try:
        df = pd.read_csv(path, sep=sep, encoding=encoding, engine="python")
        df.columns = normalize_columns(df.columns)
        return df
    except Exception:
        return None

def read_one_csv_robust(p: Path) -> pd.DataFrame:
    attempts = [
        (";", "utf-8-sig"), (";", "utf-8"),
        (",", "utf-8-sig"), (",", "utf-8"),
    ]
    last_df = None
    for sep, enc in attempts:
        df = _try_read(p, sep, enc)
        if df is None:
            continue
        last_df = df
        if set(EXPECTED).issubset(df.columns):
            return df[EXPECTED].copy()
        lower = {c.lower().strip(): c for c in df.columns}
        need = {e: lower.get(e.lower()) for e in EXPECTED}
        if all(need.values()):
            df = df.rename(columns=need)
            return df[EXPECTED].copy()
    if last_df is not None:
        raise ValueError(f"{p.name}: missing expected headers; found {list(last_df.columns)[:12]}")
    raise ValueError(f"{p.name}: failed to read with common sep/encodings.")

def load_concat_csvs(paths: Iterable[Path | str]) -> pd.DataFrame:
    frames = []
    for p in map(Path, paths):
        df = read_one_csv_robust(p)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)

def _clean_target(x: object) -> str:
    if x is None:
        return ""
    s = str(x).strip()
    if s == "" or s.lower() in {"nan", "none", "null", "-"}:
        return ""
    return s

def read_rules(rules_csv: Path | str) -> tuple[Dict[str, str], set, set]:
    tried = [
        (";", "utf-8-sig"), (";", "utf-8"),
        (",", "utf-8-sig"), (",", "utf-8"),
    ]
    df = None
    for sep, enc in tried:
        try:
            df = pd.read_csv(rules_csv, sep=sep, encoding=enc, engine="python")
            df.columns = normalize_columns(df.columns)
            break
        except Exception:
            continue
    if df is None:
        raise ValueError("Failed to read rules CSV.")
    lower = {c.lower().strip(): c for c in df.columns}
    def col(*cands):
        for c in cands:
            if c in lower: return lower[c]
        raise KeyError(f"Missing rules column; expected one of: {cands}")
    c_var = col("variable_clean", "variable", "name")
    c_drop = col("can be removed", "drop", "remove")
    c_ren  = col("has to be renamed", "rename to", "new name", "target")

    df[c_var] = df[c_var].astype(str).str.strip()
    df[c_ren] = df[c_ren].map(_clean_target)

    drop_set = set(df.loc[df[c_drop].astype(str).str.strip().str.lower()
                          .isin({"true","1","yes","y","t"}), c_var])
    # only keep non-empty targets
    rename_df = df.loc[df[c_ren] != "", [c_var, c_ren]].copy()
    rename_map = dict(rename_df.itertuples(index=False, name=None))
    known_set = set(df[c_var])

    return rename_map, drop_set, known_set

# ---------- GUI ----------
def pick_files_gui(start_dir: str | None = None) -> List[Path]:
    from PyQt6.QtWidgets import QApplication, QFileDialog
    app = QApplication.instance() or QApplication(sys.argv)
    dlg = QFileDialog()
    dlg.setFileMode(QFileDialog.FileMode.ExistingFiles)
    dlg.setNameFilter("CSV files (*.csv)")
    if start_dir: dlg.setDirectory(start_dir)
    return [Path(p) for p in dlg.selectedFiles()] if dlg.exec() else []

def pick_single_file_gui(caption="Select rules CSV", start_dir: str | None = None) -> Optional[Path]:
    from PyQt6.QtWidgets import QApplication, QFileDialog
    app = QApplication.instance() or QApplication(sys.argv)
    path, _ = QFileDialog.getOpenFileName(None, caption, start_dir or "", "CSV files (*.csv)")
    return Path(path) if path else None

# ---------- Audit ----------
def audit(inputs: List[Path], rules_csv: Path, out_prefix: Path):
    rename_map, drop_set, known_set = read_rules(rules_csv)

    raw = load_concat_csvs(inputs)
    sp = raw["Variable"].astype(str).map(split_proc_and_variable)
    raw["proc_from_var"] = sp.map(lambda t: t[0])
    raw["var_key"] = sp.map(lambda t: t[1].strip() if isinstance(t[1], str) else t[1])
    raw["proc_effective"] = raw["proc_from_var"].where(raw["proc_from_var"].notna(), raw["Process"])

    def classify(k: str) -> str:
        if k in known_set:
            return "drop" if k in drop_set else ("rename" if k in rename_map else "keep-known")
        return "unknown-kept"

    g = raw.groupby("var_key", dropna=False)
    summary = g.size().reset_index(name="rows_total")
    summary["matched"]  = summary["var_key"].isin(known_set)
    summary["in_drop"]  = summary["var_key"].isin(drop_set)
    summary["rename_to"] = summary["var_key"].map(lambda k: rename_map.get(k, ""))
    procs = (raw.groupby("var_key")["proc_effective"]
                .apply(lambda s: ", ".join(sorted(s.dropna().astype(str).unique()[:5])))
                .reset_index(name="processes_sample"))
    summary = summary.merge(procs, on="var_key", how="left")
    summary["action"] = summary.apply(
        lambda r: "drop" if r["in_drop"] else
                  ("rename" if (r["matched"] and r["rename_to"]) else
                   ("keep-known" if r["matched"] else "unknown-kept")),
        axis=1
    )
    summary = summary.sort_values(["action","rows_total"], ascending=[True, False])

    sample = (raw
              .assign(action=raw["var_key"].map(classify),
                      final_if_cleaned=lambda df:
                          np.where(df["var_key"].isin(known_set),
                                   df["proc_effective"].astype(str) + " - " +
                                   df["var_key"].map(lambda k: rename_map.get(k, k) or k),
                                   df["Variable"]))
              .loc[:, ["Process","Variable","var_key","action","final_if_cleaned"]]
              .sample(min(1000, len(raw)), random_state=0))

    out_vars = out_prefix.with_suffix("")
    path_vars = Path(str(out_vars) + "_audit_variables.csv")
    path_rows = Path(str(out_vars) + "_audit_rows_sample.csv")

    summary.rename(columns={"var_key":"variable_key"}, inplace=True)
    sample.rename(columns={"var_key":"variable_key"}, inplace=True)

    summary.to_csv(path_vars, index=False, sep=";")
    sample.to_csv(path_rows, index=False, sep=";")
    print(f"[Audit] Wrote:\n  - {path_vars}\n  - {path_rows}")

def main():
    ap = argparse.ArgumentParser(description="Audit raw variables against rules to see keep/rename/drop decisions.")
    ap.add_argument("--gui", action="store_true", help="Pick inputs & rules via dialogs")
    ap.add_argument("--rules", help="rules.csv path")
    ap.add_argument("--inputs", nargs="*", help="CSV files (files, folders, or globs)")
    ap.add_argument("--out-prefix", default="audit", help="Prefix for audit CSVs (default: audit)")
    ap.add_argument("--start-dir", default=None, help="Initial directory for pickers")
    args = ap.parse_args()

    rules_path = Path(args.rules) if args.rules else None
    if args.gui or rules_path is None:
        rules_path = pick_single_file_gui("Select rules CSV", args.start_dir)
        if not rules_path:
            raise SystemExit("No rules CSV selected.")

    inputs: List[Path] = []
    if args.gui or not args.inputs:
        inputs = pick_files_gui(args.start_dir)
        if not inputs:
            raise SystemExit("No data CSVs selected.")
    else:
        for item in args.inputs:
            p = Path(item)
            if p.is_dir():
                inputs.extend(sorted(p.glob("*.csv")))
            else:
                inputs.extend(sorted(Path().glob(str(p))))
        if not inputs:
            raise SystemExit("No data CSVs found from --inputs.")

    audit(inputs, rules_path, Path(args.out_prefix))

if __name__ == "__main__":
    main()
