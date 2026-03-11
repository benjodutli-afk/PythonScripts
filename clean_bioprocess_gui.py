#!/usr/bin/env python3
# clean_exact_with_rules.py
# Minimal, exact-match cleaner using a prepared rules.csv (no normalization).
from __future__ import annotations

import argparse, sys
from pathlib import Path
from typing import Iterable, Optional, Tuple, List, Dict
import numpy as np
import pandas as pd

CSV_SEP = ";"
CSV_ENCODING = "utf-8"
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
        raise ValueError(f"{p.name}: required headers {EXPECTED} not found; got {list(last_df.columns)[:12]}")
    raise ValueError(f"{p.name}: failed to read with common sep/encoding attempts.")

def load_concat_csvs(paths: Iterable[Path | str]) -> pd.DataFrame:
    frames = []
    for p in map(Path, paths):
        df = read_one_csv_robust(p)
        df["Time [h]"] = pd.to_numeric(df["Time [h]"], errors="coerce")
        if df["Value"].dtype == object and df["Value"].astype(str).str.contains(r",").any():
            s2 = df["Value"].astype(str).str.replace(",", ".", regex=False)
            df["Value"] = pd.to_numeric(s2, errors="coerce")
        else:
            df["Value"] = pd.to_numeric(df["Value"], errors="coerce")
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
        raise ValueError("Failed to read rules CSV with common separators/encodings.")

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
    rename_map = dict(df.loc[df[c_ren] != "", [c_var, c_ren]].itertuples(index=False, name=None))
    known_set = set(df[c_var])

    print(f"[Rules] Loaded: {len(df)} entries • drop {len(drop_set)} • rename {len(rename_map)}")
    return rename_map, drop_set, known_set

def apply_rules_exact(df: pd.DataFrame,
                      rename_map: Dict[str, str],
                      drop_set: set,
                      known_set: set,
                      keep_unknown: bool = True,
                      dump_unknowns: Optional[Path] = None) -> pd.DataFrame:
    df = df.copy()

    sp = df["Variable"].astype(str).map(split_proc_and_variable)
    proc_extracted = sp.map(lambda t: t[0])
    df["__proc"] = proc_extracted.where(proc_extracted.notna(), df["Process"])
    df["__key"] = sp.map(lambda t: t[1].strip() if isinstance(t[1], str) else t[1])

    if dump_unknowns is not None:
        unknown = sorted(set(df["__key"].dropna()) - known_set)
        pd.DataFrame({"variable": unknown}).to_csv(dump_unknowns, sep=CSV_SEP, index=False, encoding="utf-8-sig")
        print(f"[Info] Unknown variables listed → {dump_unknowns}")

    is_known = df["__key"].isin(known_set)
    known_rows = df[is_known].copy()
    unknown_rows = df[~is_known].copy() if keep_unknown else pd.DataFrame(columns=df.columns)

    before = len(known_rows)
    known_rows = known_rows[~known_rows["__key"].isin(drop_set)].copy()
    dropped = before - len(known_rows)
    if dropped:
        print(f"[Rules] Dropped {dropped} rows by drop list.")

    # Use target if present, else fallback to the key (never 'nan')
    known_rows["__std"] = known_rows["__key"].map(lambda k: rename_map.get(k, "") or k)
    known_rows["Variable"] = known_rows["__proc"].astype(str) + " - " + known_rows["__std"].astype(str)

    out = pd.concat([known_rows, unknown_rows], ignore_index=True)
    return out[EXPECTED]

def resample_online_hourly(df: pd.DataFrame,
                           agg: str = "mean",
                           binning: str = "floor") -> pd.DataFrame:
    df = df.copy()
    online = df[df["Source"].str.lower() == "online"].copy()
    online = online[np.isfinite(online["Time [h]"])]
    online = online[online["Process"].notna() & online["Variable"].notna()]

    if binning == "ceil":
        online["Hour"] = np.ceil(online["Time [h]"]).astype(int)
    elif binning == "round":
        online["Hour"] = np.round(online["Time [h]"]).astype(int)
    else:
        online["Hour"] = np.floor(online["Time [h]"]).astype(int)

    aggfunc = {"mean":"mean", "median":"median", "first":"first", "last":"last"}[agg]
    grouped = (online.groupby(["Process","Variable","Source","Hour"], as_index=False)
                    .agg(Value=("Value", aggfunc)))
    grouped.rename(columns={"Hour":"Time [h]"}, inplace=True)

    offline = df[df["Source"].str.lower() != "online"].copy()
    out = pd.concat([grouped, offline], ignore_index=True)
    out.sort_values(["Process","Variable","Time [h]"], inplace=True, kind="stable")
    out.reset_index(drop=True, inplace=True)
    return out

_ILLEGAL = pd.Series(list('\\/:*?"<>|\n\r\t'))
def safe_filename(name: str) -> str:
    s = str(name).strip()
    for ch in _ILLEGAL:
        s = s.replace(ch, "_")
    return s or "Unnamed_Process"

def save_per_process(df: pd.DataFrame, out_dir: Path | str) -> List[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []
    for proc, block in df.groupby("Process", sort=True):
        p = out_dir / f"{safe_filename(proc)}.csv"
        block.to_csv(p, sep=CSV_SEP, index=False, encoding=CSV_ENCODING)
        paths.append(p)
    return sorted(paths)

# -------- GUI --------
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

def pick_folder_gui(caption="Select output folder", start_dir: str | None = None) -> Optional[Path]:
    from PyQt6.QtWidgets import QApplication, QFileDialog
    app = QApplication.instance() or QApplication(sys.argv)
    folder = QFileDialog.getExistingDirectory(None, caption, start_dir or "")
    return Path(folder) if folder else None

# -------- Pipeline --------
def clean_and_save(inputs: Iterable[Path | str],
                   rules_csv: Path | str,
                   out_dir: Path | str,
                   hourly: bool = False,
                   agg="mean",
                   binning="floor",
                   drop_offline=False,
                   dump_unknowns: Optional[Path]=None) -> List[Path]:
    rename_map, drop_set, known_set = read_rules(rules_csv)
    raw = load_concat_csvs(inputs)
    cleaned = apply_rules_exact(raw, rename_map, drop_set, known_set,
                                keep_unknown=True, dump_unknowns=dump_unknowns)
    if hourly:
        cleaned = resample_online_hourly(cleaned, agg=agg, binning=binning)
        if drop_offline:
            cleaned = cleaned[cleaned["Source"].str.lower() == "online"].copy()
    return save_per_process(cleaned, out_dir)

def main():
    ap = argparse.ArgumentParser(description="Exact-match cleaner using a prepared rules CSV (no normalization).")
    ap.add_argument("--gui", action="store_true", help="Pick rules, inputs, and output folder via dialogs.")
    ap.add_argument("--rules", help="Path to rules CSV.")
    ap.add_argument("--inputs", nargs="*", help="Data CSVs (files, folders, or globs).")
    ap.add_argument("--out-dir", help="Output folder for cleaned CSVs.")
    ap.add_argument("--hourly", action="store_true", help="Downsample online data to hourly.")
    ap.add_argument("--agg", choices=["mean","median","first","last"], default="mean")
    ap.add_argument("--bin", choices=["floor","round","ceil"], default="floor")
    ap.add_argument("--drop-offline", action="store_true", help="(Only if --hourly) drop offline rows in outputs.")
    ap.add_argument("--dump-unknowns", help="Optional path to write variables not present in rules.")
    ap.add_argument("--start-dir", default=None, help="Initial directory for pickers.")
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

    out_dir = Path(args.out_dir) if args.out_dir else None
    if args.gui or out_dir is None:
        out_dir = pick_folder_gui("Select output folder for cleaned CSVs", args.start_dir)
        if not out_dir:
            raise SystemExit("No output folder selected.")

    dump_unknowns = Path(args.dump_unknowns) if args.dump_unknowns else None

    saved = clean_and_save(
        inputs=inputs,
        rules_csv=rules_path,
        out_dir=out_dir,
        hourly=args.hourly,
        agg=args.agg,
        binning=args.bin,
        drop_offline=args.drop_offline,
        dump_unknowns=dump_unknowns,
    )
    print("✅ Saved per-process files:")
    for p in saved:
        print(" -", p)

if __name__ == "__main__":
    main()
