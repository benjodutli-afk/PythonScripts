import hashlib
import pandas as pd

# Styles (used by plotter.py)
online_linestyles = ["-", "--", "-.", ":"]
offline_markers = ["o", "s", "^", "D", "v", "x", "*", "p"]

# --- Frequency heuristics (used for plotting) ---
# We classify each variable as either:
#   - frequent: looks like a continuously logged signal (plot as a line)
#   - sparse:   looks like occasional lab/at-line measurements (plot as markers)
#
# IMPORTANT: This is *independent* of any 'Source' column. Even if 'Source' is present,
# the plot style is decided purely by sampling frequency.
#
# The criterion is designed to work across very different process durations
# (e.g., 12 h E. coli runs up to multi-week CHO runs) by scaling the acceptable
# median sampling interval with the total run duration.
#
# Tunables:
FREQUENT_MIN_POINTS = 15                 # need at least this many unique time points

# The threshold scales with total run duration.
# With the default below (2.5% of run duration), a 12 h process can be sampled
# about every ~18 min and still count as "frequent", while multi-day/week runs
# tolerate coarser grids like hourly data.
FREQUENT_REL_MEDIAN_DT_FRACTION = 0.025   # (typical dt) <= duration * fraction (2.5% of run time)

# Using the median sampling interval alone can misclassify "bursty" signals
# (e.g., many points during the day but long gaps overnight) as frequent.
# To better capture that behavior we:
#   1) use an upper quantile of dt instead of the median, and
#   2) cap the maximum allowed gap relative to the total run duration.
FREQUENT_DT_QUANTILE = 0.75              # use the 75th percentile of dt as "typical" dt
FREQUENT_MAX_GAP_FRACTION = 0.20         # largest dt must be <= 20% of run duration


def is_frequent_timeseries(time_h: pd.Series) -> bool:
    """Classify a time series as frequent vs sparse based on its time grid.

    The decision is based on **unique** time points only (duplicates don't help).

    Logic (in hours):
      - duration = max(t) - min(t)
      - allowed_dt = duration * FREQUENT_REL_MEDIAN_DT_FRACTION
      - frequent if:
          n_unique_points >= FREQUENT_MIN_POINTS
          AND quantile(diff(t), q=FREQUENT_DT_QUANTILE) <= allowed_dt
          AND max(diff(t)) <= duration * FREQUENT_MAX_GAP_FRACTION
    """
    if time_h is None:
        return False

    t = pd.to_numeric(time_h, errors="coerce").dropna()
    if t.empty:
        return False

    # Use unique time points to avoid duplicates skewing dt statistics.
    t = pd.Series(pd.unique(t)).sort_values(ignore_index=True)
    n = int(t.shape[0])
    if n < FREQUENT_MIN_POINTS:
        return False

    duration = float(t.iloc[-1] - t.iloc[0])
    if duration <= 0:
        return False

    dt = t.diff().dropna()
    if dt.empty:
        return False

    # Quantile is more sensitive to intermittent gaps than the median.
    # Example: frequent daytime sampling + long overnight gaps should be treated as sparse.
    q_dt = float(dt.quantile(FREQUENT_DT_QUANTILE))
    max_dt = float(dt.max())

    allowed = duration * FREQUENT_REL_MEDIAN_DT_FRACTION
    max_allowed_gap = duration * FREQUENT_MAX_GAP_FRACTION

    return (q_dt <= allowed) and (max_dt <= max_allowed_gap)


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
    Time [h], Process, Variable, Value

    "Source" is OPTIONAL.
      - If present, it will be normalized to lowercase (e.g. online/offline/calc:*).
      - If missing, a default Source="data" will be assigned.
    """
    df = _canonicalize_columns(df)
    required = {"Time [h]", "Process", "Variable", "Value"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(
            f"Missing required columns {sorted(missing)} in file {filename_hint or ''}."
            f" Required: {sorted(required)}"
        )

    df = df.copy()

    # Make Source optional for import.
    if "Source" not in df.columns:
        df["Source"] = "data"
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
