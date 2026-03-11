import hashlib
import pandas as pd

# Styles (used by plotter.py)
online_linestyles = ["-", "--", "-.", ":"]
offline_markers = ["o", "s", "^", "D", "v", "x", "*", "p"]


def sha256_file(path: str, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def read_csv_smart(path: str) -> pd.DataFrame:
    """Robust CSV reader that prefers sniffing and rejects 1-col parses."""
    try:
        df = pd.read_csv(path, sep=None, engine="python", low_memory=False)
        if df.shape[1] > 1:
            return df
    except Exception:
        pass

    for sep in [",", ";", "\t", "|"]:
        for enc in ["utf-8", "utf-8-sig", "latin1"]:
            try:
                df = pd.read_csv(path, sep=sep, encoding=enc, low_memory=False)
                if df.shape[1] > 1:
                    return df
            except Exception:
                continue

    raise ValueError("Could not parse CSV with common delimiters/encodings.")


def _canonicalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.astype(str).str.strip()
    lower_map = {c.lower(): c for c in df.columns}
    canon_targets = {
        "time [h]": "Time [h]",
        "process": "Process",
        "variable": "Variable",
        "value": "Value",
        "source": "Source",
    }
    rename = {}
    for key_lower, canon_name in canon_targets.items():
        if key_lower in lower_map:
            rename[lower_map[key_lower]] = canon_name
    if rename:
        df = df.rename(columns=rename)
    return df


def prepare_df(df: pd.DataFrame, filename_hint: str = "") -> pd.DataFrame:
    """
    Expected long format:
    Time [h], Process, Variable, Value, Source
    """
    df = _canonicalize_columns(df)
    required = {"Time [h]", "Process", "Variable", "Value", "Source"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(
            f"Missing required columns {sorted(missing)} in file {filename_hint or ''}."
            f" Required: {sorted(required)}"
        )

    df = df.copy()
    df["Source"] = df["Source"].astype(str).str.strip().str.lower()

    df["Base Variable"] = df["Variable"].apply(
        lambda v: v.split(" - ", 1)[1].strip()
        if isinstance(v, str) and " - " in v
        else v
    )

    df.dropna(subset=["Time [h]"], inplace=True)
    df["Time [h]"] = pd.to_numeric(df["Time [h]"], errors="coerce")
    df.dropna(subset=["Time [h]"], inplace=True)

    df["Value"] = pd.to_numeric(df["Value"], errors="coerce")

    df["Process"] = df["Process"].astype(str)
    df["Base Variable"] = df["Base Variable"].astype(str)
    df["Source"] = df["Source"].astype(str)

    return df
