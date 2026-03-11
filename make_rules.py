#!/usr/bin/env python3
# make_rules.py
from __future__ import annotations

import argparse, sys, re, unicodedata
from pathlib import Path
from typing import Iterable, Optional, Tuple, List
import pandas as pd

# ========= Settings =========
CSV_SEP_OUT = ";"          # rules file separator
CSV_ENCODING_OUT = "utf-8-sig"
EXPECTED_COLS = ["Time [h]", "Process", "Variable", "Value", "Source"]

# ========= Text normalization helpers =========
def demojibake(s: str) -> str:
    """Repair common mojibake like 'Âµ'→'µ', 'Ã°C'→'°C', strip BOM, etc."""
    if not isinstance(s, str):
        return s
    cands = []
    for enc, dec in (("latin1","utf-8"), ("cp1252","utf-8")):
        try:
            cands.append(s.encode(enc, errors="ignore").decode(dec, errors="ignore"))
        except Exception:
            pass
    cands.append(s)
    for t in cands:
        t = t.replace("\ufeff", "").replace("Ã¯Â»Â¿", "").replace("\xa0", " ")
        t = (t.replace("Â°C", "°C")
               .replace("ÃƒÂ‚Â°C", "°C")
               .replace("Ã‚Â°C", "°C")
               .replace("Ã°C", "°C")
               .replace("Âµ", "µ")
               .replace("Ã‚Âµ", "µ")
               .replace("Ãµ", "µ"))
        t = re.sub(r"Â(?=[°µ])", "", t)
        t = unicodedata.normalize("NFKC", t)
        if "Ã" not in t and "Â" not in t:
            return t
    return unicodedata.normalize("NFKC", cands[-1])

def correct_common_corruptions(s: str) -> str:
    """Fix frequent unit/name corruptions after demojibake."""
    if not isinstance(s, str):
        return s
    t = s
    # Temperature [C] -> [°C]
    t = re.sub(r'(?i)\bTemperature\s*\[\s*C\s*\]', 'Temperature [°C]', t)
    # [Âµm]/[um]/[µ m] -> [µm]
    t = re.sub(r'\[\s*(?:Âµ|µ|u)\s*m\s*\]', '[µm]', t, flags=re.I)
    # stray Âµ
    t = t.replace('Âµ', 'µ')
    # '(Casy)' or 'u (OD)' -> 'µ (Casy/OD)'
    t = re.sub(r'^\s*(?:\(|u\s*\()?(\s*Casy\s*|\s*Cellcount\s*|\s*OD\s*)\)?\s*$',
               lambda m: f"µ ({m.group(1).strip()})", t, flags=re.I)
    # 'µ OD' -> 'µ (OD)'
    t = re.sub(r'(?i)^µ\s*(Casy|Cellcount|OD)\s*$', r'µ (\1)', t)
    # whitespace
    t = re.sub(r'\s+', ' ', t).strip()
    return t

def canonicalize_var(s: str) -> str:
    """Canonical form used for rule keys."""
    if s is None:
        return s
    s = demojibake(str(s))
    s = re.sub(r"\s+", " ", s).strip()
    s = correct_common_corruptions(s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def split_proc_and_variable(variable_raw: str) -> Tuple[Optional[str], str]:
    """
    Split exactly on the first ' - ':
      'PROC123 - Air flow [mL/min]' -> ('PROC123', 'Air flow [mL/min]')
    If not present, returns (None, original_string).
    """
    if not isinstance(variable_raw, str):
        return (None, variable_raw)
    s = demojibake(variable_raw.strip())
    i = s.find(" - ")
    return (s[:i].strip(), s[i+3:].strip()) if i != -1 else (None, s)

def normalize_columns(cols: Iterable[str]) -> List[str]:
    return [demojibake(c).strip() if isinstance(c, str) else c for c in cols]

# ========= Robust CSV reader (handles ; or , and multiple encodings) =========
def try_read(path, sep, encoding):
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
        (";", "cp1252"),    (",", "cp1252"),
        (";", "latin1"),    (",", "latin1"),
        (None, "utf-8-sig"), (None, "utf-8"),
    ]
    last_df, last_sep, last_enc = None, None, None
    for sep, enc in attempts:
        df = try_read(p, sep, enc)
        if df is None:
            continue
        last_df, last_sep, last_enc = df, sep, enc
        # exact header match
        if set(EXPECTED_COLS).issubset(df.columns):
            print(f"[OK] {p.name} → sep='{sep or 'auto'}', enc='{enc}'")
            return df[EXPECTED_COLS].copy()
        # soft match (case/space-insensitive)
        lower = {c.lower().strip(): c for c in df.columns}
        need = {e: lower.get(e.lower()) for e in EXPECTED_COLS}
        if all(need.values()):
            df = df.rename(columns=need)
            print(f"[OK] {p.name} → sep='{sep or 'auto'}', enc='{enc}' (soft header match)")
            return df[EXPECTED_COLS].copy()
    if last_df is not None:
        raise ValueError(f"{p.name}: required headers {EXPECTED_COLS} not found; got {list(last_df.columns)[:10]}")
    raise ValueError(f"{p.name}: failed to read with multiple sep/encoding attempts.")

def load_concat_csvs(paths: Iterable[Path | str]) -> pd.DataFrame:
    frames = []
    for p in map(Path, paths):
        df = read_one_csv_robust(p)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)

# ========= GUI pickers =========
def pick_files_gui(start_dir: str | None = None) -> list[Path]:
    from PyQt6.QtWidgets import QApplication, QFileDialog
    app = QApplication.instance() or QApplication(sys.argv)
    dlg = QFileDialog()
    dlg.setFileMode(QFileDialog.FileMode.ExistingFiles)
    dlg.setNameFilter("CSV files (*.csv)")
    if start_dir:
        dlg.setDirectory(start_dir)
    return [Path(p) for p in dlg.selectedFiles()] if dlg.exec() else []

def pick_save_file_gui(default_name: str = "rules_template.csv", start_dir: str | None = None) -> Optional[Path]:
    from PyQt6.QtWidgets import QApplication, QFileDialog
    app = QApplication.instance() or QApplication(sys.argv)
    path, _ = QFileDialog.getSaveFileName(None, "Save rules CSV as…",
                                          str(Path(start_dir or ".") / default_name),
                                          "CSV files (*.csv)")
    return Path(path) if path else None

# ========= Rules builder =========
def make_rules_template(inputs: Iterable[Path | str], out_csv: Path | str) -> Path:
    """
    Build rules CSV:
      variable_clean, raw_count, raw_examples, can be removed, has to be renamed
    """
    raw = load_concat_csvs(inputs)

    # Extract & canonicalize the VARIABLE PART (without process)
    sp = raw["Variable"].astype(str).map(demojibake).map(split_proc_and_variable)
    raw["variable_part"]  = sp.map(lambda t: t[1])                   # as seen (cleaned text) but not yet canonical
    raw["variable_clean"] = raw["variable_part"].map(canonicalize_var)

    # Count occurrences per canonical variable
    counts = (raw.groupby("variable_clean", dropna=False)
                 .size()
                 .reset_index(name="raw_count"))

    # Collect up to 3 distinct raw examples per canonical variable (post-demojibake, pre-canon)
    def examples_for(group: pd.Series) -> str:
        # keep insertion order & uniqueness
        seen = []
        for v in group.astype(str):
            v = v.strip()
            if v and v not in seen:
                seen.append(v)
            if len(seen) >= 3:
                break
        return "; ".join(seen)

    examples = (raw.groupby("variable_clean")["variable_part"]
                    .apply(examples_for)
                    .reset_index(name="raw_examples"))

    rules = counts.merge(examples, on="variable_clean", how="left")

    # Add editable columns
    rules["can be removed"]   = False
    rules["has to be renamed"] = ""

    # Sort by frequency desc, then name
    rules = rules.sort_values(["raw_count", "variable_clean"], ascending=[False, True])

    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rules.to_csv(out_path, sep=CSV_SEP_OUT, index=False, encoding=CSV_ENCODING_OUT)
    print(f"[Rules] Wrote template → {out_path} ({len(rules)} variables)")
    return out_path

# ========= CLI =========
def main():
    ap = argparse.ArgumentParser(description="Generate a rules CSV from bioprocess CSV files.")
    ap.add_argument("--gui", action="store_true", help="Pick input files (and output path) via dialogs.")
    ap.add_argument("--inputs", nargs="*", help="Input CSV files (files, folders, or globs).")
    ap.add_argument("--out", help="Path to save the rules CSV (default: rules_template.csv).")
    ap.add_argument("--start-dir", default=None, help="Initial directory for pickers.")
    args = ap.parse_args()

    # Gather input files
    if args.gui or not args.inputs:
        inputs = pick_files_gui(args.start_dir)
        if not inputs:
            raise SystemExit("No data CSVs selected.")
    else:
        inputs: List[Path] = []
        for item in args.inputs:
            p = Path(item)
            if p.is_dir():
                inputs.extend(sorted(p.glob("*.csv")))
            else:
                inputs.extend(sorted(Path().glob(str(p))))
        if not inputs:
            raise SystemExit("No data CSVs found from --inputs.")

    # Output path
    out_path = Path(args.out) if args.out else None
    if args.gui and out_path is None:
        out_path = pick_save_file_gui("rules_template.csv", args.start_dir)
        if not out_path:
            raise SystemExit("No output path selected.")
    if out_path is None:
        out_path = Path("rules_template.csv")

    make_rules_template(inputs, out_path)
    print("✅ Done. Open the rules CSV, mark 'can be removed' and fill 'has to be renamed' where needed.")

if __name__ == "__main__":
    main()
