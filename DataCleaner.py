#!/usr/bin/env python3
# clean_bioprocess_gui.py
from __future__ import annotations

import argparse, sys, re, unicodedata
from pathlib import Path
from typing import Iterable, Dict, Optional, Tuple, List
import numpy as np
import pandas as pd

# =================== Defaults ===================
CSV_SEP = ";"
CSV_ENCODING = "utf-8"
EXPECTED = ["Time [h]", "Process", "Variable", "Value", "Source"]

# =================== Text helpers ===================
def demojibake(s: str) -> str:
    """Repair mojibake via round-trips + targeted replacements."""
    if not isinstance(s, str):
        return s
    cands = []
    for enc, dec in (("latin1","utf-8"), ("cp1252","utf-8")):
        try:
            cands.append(s.encode(enc, errors="ignore").decode(dec, errors="ignore"))
        except Exception:
            pass
    cands.append(s)  # original
    for t in cands:
        # strip BOM / non-breaking space
        t = t.replace("\ufeff", "").replace("Ã¯Â»Â¿", "").replace("\xa0", " ")
        # common degree and micro variants
        t = (t.replace("Â°C", "°C")
               .replace("ÃƒÂ‚Â°C", "°C")
               .replace("Ã‚Â°C", "°C")
               .replace("Ã°C", "°C")
               .replace("Âµ", "µ")
               .replace("Ã‚Âµ", "µ")
               .replace("Ãµ", "µ"))
        # occasional stray 'Â' before symbols
        t = re.sub(r"Â(?=[°µ])", "", t)
        t = unicodedata.normalize("NFKC", t)
        if "Ã" not in t and "Â" not in t:
            return t
    return unicodedata.normalize("NFKC", cands[-1])

def correct_common_corruptions(s: str) -> str:
    """
    Fix frequent unit/name corruptions after demojibake.
    Covers: Temperature [C] → [°C]; [Âµm]/[um]/[µ m] → [µm]; (Casy)→µ (Casy) etc.
    """
    if not isinstance(s, str):
        return s
    t = s

    # Temperature: missing degree sign → °C
    t = re.sub(r'(?i)\bTemperature\s*\[\s*C\s*\]', 'Temperature [°C]', t)

    # Diameter units: '[Âµm]' or '[um]' or '[µ m]' → '[µm]'
    t = re.sub(r'\[\s*(?:Âµ|µ|u)\s*m\s*\]', '[µm]', t, flags=re.I)

    # Replace any remaining 'Âµ' with 'µ'
    t = t.replace('Âµ', 'µ')

    # Growth-rate symbols where leading µ vanished or became parentheses
    # e.g., "(Casy)" or "u (Casy)" → "µ (Casy)"
    t = re.sub(r'^\s*(?:\(|u\s*\()?(\s*Casy\s*|\s*Cellcount\s*|\s*OD\s*)\)?\s*$', 
               lambda m: f"µ ({m.group(1).strip()})", t, flags=re.I)

    # Also normalize "µ Casy" → "µ (Casy)"
    t = re.sub(r'(?i)^µ\s*(Casy|Cellcount|OD)\s*$', r'µ (\1)', t)

    # Collapse whitespace
    t = re.sub(r'\s+', ' ', t).strip()
    return t

def canonicalize_var(s: str) -> str:
    """Uniform cleanup used for BOTH rules and data variable names."""
    if s is None:
        return s
    s = demojibake(str(s))
    s = re.sub(r"\s+", " ", s).strip()
    s = correct_common_corruptions(s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def split_proc_and_variable(variable_raw: str) -> Tuple[Optional[str], str]:
    """
    Split literal ' - ' once:
    'ZHAW2025-CW1808 - Total gas flow [mL/min]'
    -> ('ZHAW2025-CW1808','Total gas flow [mL/min]')
    If no delimiter, treat entire string as variable part.
    """
    if not isinstance(variable_raw, str):
        return (None, variable_raw)
    s = demojibake(variable_raw.strip())
    i = s.find(" - ")
    return (s[:i].strip(), s[i+3:].strip()) if i != -1 else (None, s)

def parse_bool(x) -> bool:
    if isinstance(x, bool): return x
    if x is None: return False
    return str(x).strip().lower() in {"true", "yes", "y", "1", "t"}

def normalize_columns(cols: Iterable[str]) -> List[str]:
    """Trim, un-BOM, and glitch-fix column names."""
    out = []
    for c in cols:
        out.append(demojibake(c).strip() if isinstance(c, str) else c)
    return out

# =================== Robust rules reader ===================
def _read_rules_robust(path: Path | str) -> pd.DataFrame:
    attempts = [
        (CSV_SEP, "utf-8-sig"),
        (CSV_SEP, "utf-8"),
        (CSV_SEP, "cp1252"),
        (CSV_SEP, "latin1"),
        (",", "utf-8-sig"),
        (",", "utf-8"),
        (",", "cp1252"),
        (",", "latin1"),
        (None, "utf-8-sig"),
        (None, "cp1252"),
        (None, "latin1"),
    ]
    last_err = None
    for sep, enc in attempts:
        try:
            df = pd.read_csv(path, sep=sep, encoding=enc, engine="python")
            df.columns = normalize_columns(df.columns)
            lower = {c.strip().lower(): c for c in df.columns}
            if any(k in lower for k in ["variable_clean", "variable", "name"]):
                print(f"[Rules] Loaded with sep='{sep or 'auto'}', encoding='{enc}'")
                return df
        except Exception as e:
            last_err = e
    raise ValueError(f"Failed to read rules file with multiple encodings. Last error: {last_err}")

def load_rules(path: Path | str) -> tuple[set[str], Dict[str, str], set[str]]:
    df = _read_rules_robust(path)
    lower = {c.strip().lower(): c for c in df.columns}
    def col(*cands):
        for c in cands:
            if c in lower: return lower[c]
        raise KeyError(f"Missing rules column; expected one of: {cands}")

    c_var = col("variable_clean", "variable", "name")
    c_drop = col("can be removed", "drop", "remove")
    c_ren  = col("has to be renamed", "rename to", "new name", "target")

    df[c_var] = df[c_var].astype(str).map(canonicalize_var)

    known_vars = set(df[c_var].tolist())

    drop_set = set(df.loc[df[c_drop].map(parse_bool), c_var])

    ren_df = df.loc[df[c_ren].astype(str).str.strip() != "", [c_var, c_ren]].copy()
    ren_df[c_var] = ren_df[c_var].astype(str).map(canonicalize_var)
    ren_df[c_ren] = ren_df[c_ren].astype(str).map(canonicalize_var)
    rename_map = dict(zip(ren_df[c_var], ren_df[c_ren]))

    print(f"[Rules] {len(known_vars)} known • drop {len(drop_set)} • rename {len(rename_map)}")
    return drop_set, rename_map, known_vars

# =================== Robust data reader ===================
def try_read(path, sep, encoding):
    try:
        df = pd.read_csv(path, sep=sep, encoding=encoding, engine="python")
        df.columns = normalize_columns(df.columns)
        return df
    except Exception:
        return None

def read_one_csv_robust(p: Path) -> pd.DataFrame:
    attempts = [
        (";", "utf-8-sig"),
        (";", CSV_ENCODING),
        (",", "utf-8-sig"),
        (",", CSV_ENCODING),
        (None, "utf-8-sig"),
        (None, CSV_ENCODING),
    ]
    last_df, last_sep, last_enc = None, None, None
    for sep, enc in attempts:
        df = try_read(p, sep=sep, encoding=enc)
        if df is None:
            continue
        last_df, last_sep, last_enc = df, sep, enc
        if set(EXPECTED).issubset(df.columns):
            print(f"[OK] {p.name} → sep='{sep or 'auto'}', enc='{enc}'")
            return df[EXPECTED].copy()
        lower = {c.lower().strip(): c for c in df.columns}
        need = {e: lower.get(e.lower()) for e in EXPECTED}
        if all(need.values()):
            df = df.rename(columns=need)
            print(f"[OK] {p.name} → sep='{sep or 'auto'}', enc='{enc}' (soft header match)")
            return df[EXPECTED].copy()
    if last_df is not None:
        sample_cols = list(last_df.columns)
        raise ValueError(
            f"{p.name}: could not find required headers {EXPECTED}. "
            f"Tried sep='{last_sep}' enc='{last_enc}'. "
            f"Found columns={sample_cols[:10]}{'...' if len(sample_cols)>10 else ''}"
        )
    else:
        raise ValueError(f"{p.name}: failed to read file with multiple sep/encoding attempts.")

def load_concat_csvs(paths: Iterable[Path | str]) -> pd.DataFrame:
    frames = []
    for p in map(Path, paths):
        df = read_one_csv_robust(p)
        df["Time [h]"] = pd.to_numeric(df["Time [h]"], errors="coerce")
        df["Value"]    = pd.to_numeric(df["Value"], errors="coerce")
        frames.append(df)
    return pd.concat(frames, ignore_index=True)

# =================== Cleaning, auditing & resampling ===================
def audit_counts(df: pd.DataFrame, label_col: str, tag: str) -> pd.DataFrame:
    """Return counts per variable label_col with a stage tag."""
    out = (df.groupby(label_col, dropna=False)
             .size()
             .reset_index(name="rows"))
    out["stage"] = tag
    return out

def apply_rules(df: pd.DataFrame,
                drop_set: set[str],
                rename_map: Dict[str, str],
                known_vars: set[str],
                strict: bool = True,
                dump_unknowns: Optional[Path] = None,
                audit_list: Optional[List[pd.DataFrame]] = None) -> pd.DataFrame:
    """
    - Extract the variable part from 'Variable' (may contain 'Process - Variable').
    - Canonicalize (demojibake + corruption fixes).
    - Enforce rules: drop, rename, whitelist.
    - Rewrite Variable as '{Process} - {standardized_variable}' (no extra column).
    """
    df = df.copy()

    # Pre-audit (raw Variable strings)
    if audit_list is not None:
        audit_list.append(audit_counts(df, "Variable", "raw_in"))

    raw_var = df["Variable"].astype(str).map(demojibake)
    raw_var = raw_var.replace({"nan": np.nan, "NaN": np.nan, "": np.nan})
    sp = raw_var.map(split_proc_and_variable)

    df["proc_in_var"]    = sp.map(lambda t: t[0])
    df["variable_clean"] = sp.map(lambda t: canonicalize_var(t[1]))

    # Audit after canonicalization
    if audit_list is not None:
        tmp = df.copy()
        tmp["canon_var"] = df["variable_clean"]
        audit_list.append(audit_counts(tmp.rename(columns={"canon_var":"Variable"}), "Variable", "canon"))

    before = len(df)
    df = df[df["variable_clean"].notna()].copy()
    if before - len(df) > 0:
        print(f"[Info] Dropped {before - len(df)} rows with empty/missing variable names.")

    # Strict whitelist
    unknown_set = set(df["variable_clean"]) - known_vars
    if unknown_set:
        if dump_unknowns:
            sub = (df[df["variable_clean"].isin(unknown_set)]
                   .groupby("variable_clean", as_index=False)
                   .size()
                   .sort_values("size", ascending=False)
                   .head(400))
            dump_path = Path(dump_unknowns)
            sub.to_csv(dump_path, sep=CSV_SEP, index=False)
            print(f"[Debug] Dumped {len(sub)} unknown variable(s) to {dump_path}")
        if strict:
            preview = ", ".join(sorted(list(unknown_set))[:10])
            raise ValueError(f"[Strict] {len(unknown_set)} variable(s) not found in rules: {preview}"
                             + (" ..." if len(unknown_set) > 10 else ""))

    if not strict and unknown_set:
        mask_known = df["variable_clean"].isin(known_vars)
        print(f"[Warn] Skipping {(~mask_known).sum()} rows with variables not listed in rules.")
        df = df[mask_known].copy()

    # Drop by rules
    if drop_set:
        before = len(df)
        df = df[~df["variable_clean"].isin(drop_set)].copy()
        dropped = before - len(df)
        if dropped > 0:
            print(f"[Rules] Dropped {dropped} rows by drop list.")

    # Rename to standardized names (if target provided); else keep as-is
    df["VarStd"] = df["variable_clean"].map(lambda v: rename_map.get(v, v))

    # Final Variable = '{Process} - {VarStd}'
    df["Variable"] = df["Process"].astype(str) + " - " + df["VarStd"].astype(str)

    # Audit final labels
    if audit_list is not None:
        audit_list.append(audit_counts(df, "Variable", "final"))

    # Clean temp cols
    df.drop(columns=["proc_in_var", "variable_clean", "VarStd"], inplace=True, errors="ignore")
    return df

def resample_online_hourly(df: pd.DataFrame, agg: str = "mean", binning: str = "floor") -> pd.DataFrame:
    """
    Downsample Source=='online' to hourly by Process×Variable (Variable already includes Process+standardized name).
    Keeps offline rows untouched.
    """
    df = df.copy()
    online = df[df["Source"].str.lower() == "online"].copy()
    online = online[np.isfinite(online["Time [h]"]) & np.isfinite(online["Value"])]

    if binning == "ceil":
        online["Hour"] = np.ceil(online["Time [h]"]).astype(int)
    elif binning == "round":
        online["Hour"] = np.round(online["Time [h]"]).astype(int)
    else:
        online["Hour"] = np.floor(online["Time [h]"]).astype(int)

    aggfunc = {"mean": "mean", "median": "median", "first": "first", "last": "last"}[agg]
    grouped = (online.groupby(["Process", "Variable", "Source", "Hour"], as_index=False)
                      .agg(Value=("Value", aggfunc)))
    grouped.rename(columns={"Hour": "Time [h]"}, inplace=True)

    offline = df[df["Source"].str.lower() != "online"].copy()
    out = pd.concat([grouped, offline], ignore_index=True)
    out.sort_values(["Process", "Variable", "Time [h]"], inplace=True, kind="stable")
    out.reset_index(drop=True, inplace=True)
    return out

# =================== Output helpers ===================
_ILLEGAL = re.compile(r'[\\/:*?"<>|\n\r\t]+')
def safe_filename(name: str) -> str:
    s = demojibake(str(name)).strip()
    s = _ILLEGAL.sub("_", s)
    return s or "Unnamed_Process"

def save_per_process(df: pd.DataFrame, out_dir: Path | str) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for proc, block in df.groupby("Process", sort=True):
        fname = safe_filename(proc) + ".csv"
        p = out_dir / fname
        block.to_csv(p, sep=CSV_SEP, index=False, encoding=CSV_ENCODING)
        paths.append(p)
    return sorted(paths)

# =================== GUI (PyQt6) ===================
def pick_files_gui(start_dir: str | None = None) -> list[Path]:
    from PyQt6.QtWidgets import QApplication, QFileDialog
    app = QApplication.instance() or QApplication(sys.argv)
    dlg = QFileDialog()
    dlg.setFileMode(QFileDialog.FileMode.ExistingFiles)
    dlg.setNameFilter("CSV files (*.csv)")
    if start_dir:
        dlg.setDirectory(start_dir)
    return [Path(p) for p in dlg.selectedFiles()] if dlg.exec() else []

def pick_single_file_gui(caption="Select rules CSV", start_dir: str | None = None) -> Optional[Path]:
    from PyQt6.QtWidgets import QApplication, QFileDialog
    app = QApplication.instance() or QApplication(sys.argv)
    path, _ = QFileDialog.getOpenFileName(None, caption, start_dir or "", "CSV files (*.csv)")
    return Path(path) if path else None

def pick_folder_gui(caption="Select output folder", start_dir: str | None = None) -> Optional[Path]:
    from PyQt6.QtWidgets import QApplication, QFileDialog
    app = QApplication.instance() or QApplication(sys.argv)
    folder = QFileDialog.getExistingDirectory(None, caption, start_dir or "")
    return Path(folder) if folder else None

# =================== Pipeline ===================
def clean_and_save(inputs: Iterable[Path | str], rules_csv: Path | str,
                   out_dir: Path | str, agg="mean", binning="floor",
                   drop_offline=False, strict=True, dump_unknowns: Optional[Path]=None,
                   audit_report: Optional[Path]=None) -> list[Path]:
    drop_set, rename_map, known_vars = load_rules(rules_csv)
    raw = load_concat_csvs(inputs)

    # collect audits
    audits: List[pd.DataFrame] = []
    cleaned = apply_rules(raw, drop_set, rename_map, known_vars,
                          strict=strict, dump_unknowns=dump_unknowns, audit_list=audits)

    if audit_report:
        # stitch audits together for inspection (raw_in/canon/final)
        audit_df = pd.concat(audits, ignore_index=True)
        audit_df.to_csv(audit_report, sep=CSV_SEP, index=False)
        print(f"[Audit] Wrote audit report → {audit_report}")

    cleaned = resample_online_hourly(cleaned, agg=agg, binning=binning)
    if drop_offline:
        cleaned = cleaned[cleaned["Source"].str.lower() == "online"].copy()
    return save_per_process(cleaned, out_dir)

# =================== CLI ===================
def main():
    ap = argparse.ArgumentParser(description="GUI-assisted bioprocess cleaner: select rules, CSVs, and output folder.")
    ap.add_argument("--gui", action="store_true", help="Open file pickers (rules, CSVs, output folder).")
    ap.add_argument("--rules", help="Rules CSV path (semicolon-delimited).")
    ap.add_argument("--inputs", nargs="*", help="Data CSVs (files, folders, or globs).")
    ap.add_argument("--out-dir", help="Output folder for per-process cleaned CSVs.")
    ap.add_argument("--agg", choices=["mean", "median", "first", "last"], default="mean")
    ap.add_argument("--bin", choices=["floor", "round", "ceil"], default="floor")
    ap.add_argument("--drop-offline", action="store_true")
    ap.add_argument("--no-strict", action="store_true", help="Do NOT error on unknown variables; skip them with a warning.")
    ap.add_argument("--dump-unknowns", help="Optional path to write a CSV of unknown variable strings (post-canon) for debugging.")
    ap.add_argument("--audit-report", help="Optional path to write counts per variable at raw/canon/final stages.")
    ap.add_argument("--start-dir", default=None, help="Initial directory for pickers.")
    args = ap.parse_args()

    rules_path = Path(args.rules) if args.rules else None
    inputs: list[Path] = []
    out_dir = Path(args.out_dir) if args.out_dir else None

    if args.gui or rules_path is None:
        rules_path = pick_single_file_gui("Select rules CSV", args.start_dir)
        if not rules_path:
            raise SystemExit("No rules CSV selected.")

    if args.gui or not args.inputs:
        selected = pick_files_gui(args.start_dir)
        if not selected:
            raise SystemExit("No data CSVs selected.")
        inputs = selected
    else:
        for item in args.inputs:
            p = Path(item)
            if p.is_dir():
                inputs.extend(sorted(p.glob("*.csv")))
            else:
                inputs.extend(sorted(Path().glob(str(p))))
        if not inputs:
            raise SystemExit("No data CSVs found from --inputs.")

    if args.gui or out_dir is None:
        out_dir = pick_folder_gui("Select output folder for cleaned CSVs", args.start_dir)
        if not out_dir:
            raise SystemExit("No output folder selected.")

    dump_unknowns = Path(args.dump_unknowns) if args.dump_unknowns else None
    audit_report = Path(args.audit_report) if args.audit_report else None

    saved = clean_and_save(
        inputs=inputs,
        rules_csv=rules_path,
        out_dir=out_dir,
        agg=args.agg,
        binning=args.bin,
        drop_offline=args.drop_offline,
        strict=not args.no_strict,
        dump_unknowns=dump_unknowns,
        audit_report=audit_report,
    )
    print("✅ Saved per-process files:")
    for p in saved:
        print(" -", p)

if __name__ == "__main__":
    main()
