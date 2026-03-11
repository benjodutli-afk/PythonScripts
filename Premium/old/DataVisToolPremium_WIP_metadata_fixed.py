import sys
import os
import json
import uuid
import sqlite3
import hashlib
from datetime import datetime

import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import host_subplot
import mpl_toolkits.axisartist as AA

from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QFileDialog,
    QLabel, QLineEdit, QListWidget, QListWidgetItem, QSizePolicy,
    QMessageBox, QCheckBox, QDialog, QTableWidget, QTableWidgetItem, QComboBox,
    QHeaderView, QSplitter, QInputDialog, QFormLayout, QMenu, QTabWidget,
    QToolButton, QFrame
)
from PyQt6.QtCore import Qt, QPoint, QTimer
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas


############################################
# Styles
online_linestyles = ["-", "--", "-.", ":"]
offline_markers = ["o", "s", "^", "D", "v", "x", "*", "p"]

############################################
# Controlled vocabulary (metadata)
CONTROLLED_VOCAB = {
    "System": [
        "Pre-pilot3/UD50",
        "ambr250",
        "MiniFors 1L",
        "MiniFors 2L",
        "MiniFors 4L",
        "Pre-pilot1_2",
        "D-DCU 30L",
        "D-DCU 100L",
        "STR 50L",
        "Shake flask",
        "Biolector I",
        "BioLector XT",
    ],
    "Media": [
        "Chemically defined",
        "Complex",
    ],
    "Feedingstrategy": [
        "Step-wise",
        "Linear",
        "Exponential",
        "Constant",
    ],
    "Processmode": [
        "Batch",
        "Fedbatch",
        "Continuous (chemostat)",
        "Continuous (perfusion)",
    ],
}


############################################
# Helpers
def sha256_file(path: str, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


############################################
# Robust CSV reader with delimiter + encoding fallback
def read_csv_smart(path):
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


def _canonicalize_columns(df):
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


def prepare_df(df, filename_hint=""):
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


############################################
# Storage (SQLite)
############################################
class Storage:
    def __init__(self, db_path: str):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.con = sqlite3.connect(self.db_path)
        self.con.execute("PRAGMA journal_mode=WAL;")
        self.con.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema_and_migrate()

    def set_default_project(self, project_id: str | None):
        if project_id is None:
            self.con.execute("DELETE FROM app_settings WHERE key='default_project_id';")
        else:
            self.con.execute("""
                INSERT INTO app_settings(key, value)
                VALUES ('default_project_id', ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value;
            """, (project_id,))
        self.con.commit()

    def get_default_project(self) -> str | None:
        row = self.con.execute(
            "SELECT value FROM app_settings WHERE key='default_project_id';"
        ).fetchone()
        return row[0] if row and row[0] else None

    def delete_project(self, project_id: str):
        """
        Deletes the project and ALL associated data:
          - experiments (+ experiment_runs, experiment_settings, files)
          - runs (+ run_files, run_metadata, measurements)
        """
        cur = self.con.cursor()
        cur.execute("BEGIN;")
        try:
            # If this project is currently default -> clear it
            row = cur.execute(
                "SELECT value FROM app_settings WHERE key='default_project_id';"
            ).fetchone()
            if row and row[0] == project_id:
                cur.execute("DELETE FROM app_settings WHERE key='default_project_id';")

            # Collect experiment IDs and run IDs for this project
            exp_ids = [r[0] for r in cur.execute(
                "SELECT id FROM experiments WHERE project_id=?;", (project_id,)
            ).fetchall()]

            run_ids = [r[0] for r in cur.execute(
                "SELECT id FROM runs WHERE project_id=?;", (project_id,)
            ).fetchall()]

            # Delete experiment-related tables
            if exp_ids:
                ph = ",".join(["?"] * len(exp_ids))
                cur.execute(f"DELETE FROM experiment_runs WHERE experiment_id IN ({ph});", tuple(exp_ids))
                cur.execute(f"DELETE FROM experiment_settings WHERE experiment_id IN ({ph});", tuple(exp_ids))
                cur.execute(f"DELETE FROM files WHERE experiment_id IN ({ph});", tuple(exp_ids))
                cur.execute(f"DELETE FROM experiments WHERE id IN ({ph});", tuple(exp_ids))

            # Delete run-related tables
            if run_ids:
                ph = ",".join(["?"] * len(run_ids))
                cur.execute(f"DELETE FROM measurements WHERE run_id IN ({ph});", tuple(run_ids))
                cur.execute(f"DELETE FROM run_metadata WHERE run_id IN ({ph});", tuple(run_ids))
                cur.execute(f"DELETE FROM run_files WHERE run_id IN ({ph});", tuple(run_ids))
                cur.execute(f"DELETE FROM experiment_runs WHERE run_id IN ({ph});", tuple(run_ids))  # safety
                cur.execute(f"DELETE FROM runs WHERE id IN ({ph});", tuple(run_ids))

            # Finally delete the project itself
            cur.execute("DELETE FROM projects WHERE id=?;", (project_id,))

            self.con.commit()
        except Exception:
            self.con.rollback()
            raise

    def close(self):
        try:
            self.con.close()
        except Exception:
            pass

    def _table_exists(self, table: str) -> bool:
        row = self.con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?;",
            (table,)
        ).fetchone()
        return bool(row)

    def _table_columns(self, table: str) -> list[str]:
        cur = self.con.cursor()
        return [r[1] for r in cur.execute(f"PRAGMA table_info({table});").fetchall()]


    def _add_column_if_missing(self, table: str, column: str, coltype_sql: str):
        cols = set(self._table_columns(table))
        if column not in cols:
            self.con.execute(f"ALTER TABLE {table} ADD COLUMN {column} {coltype_sql};")
            self.con.commit()

    def _ensure_measurements_schema(self, cur):
        if not self._table_exists("measurements"):
            cur.execute("""
            CREATE TABLE measurements (
                run_id TEXT NOT NULL,
                source TEXT NOT NULL,
                time_h REAL NOT NULL,
                variable TEXT NOT NULL,
                value REAL
            );
            """)
            return

        cols = set(self._table_columns("measurements"))
        if "run_id" in cols:
            return

        required_old = {"dataset_id", "process", "source", "time_h", "variable", "value"}
        if not required_old.issubset(cols):
            raise RuntimeError(
                "Found an existing 'measurements' table but it does not match the expected old schema "
                f"({sorted(required_old)}). Existing columns: {sorted(cols)}."
            )

        cur.execute("ALTER TABLE measurements RENAME TO measurements_old;")
        cur.execute("""
        CREATE TABLE measurements (
            run_id TEXT NOT NULL,
            source TEXT NOT NULL,
            time_h REAL NOT NULL,
            variable TEXT NOT NULL,
            value REAL
        );
        """)

    def _init_schema_and_migrate(self):
        cur = self.con.cursor()

        cur.execute("""
        CREATE TABLE IF NOT EXISTS projects (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL UNIQUE,
            created_at TEXT NOT NULL,
            notes TEXT,
            archived_at TEXT
        );
        """)

        cur.execute("""
        CREATE TABLE IF NOT EXISTS experiments (
            id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            name TEXT NOT NULL,
            created_at TEXT NOT NULL,
            notes TEXT,
            archived_at TEXT
        );
        """)

        cur.execute("""
        CREATE TABLE IF NOT EXISTS runs (
            id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            name TEXT NOT NULL,
            created_at TEXT NOT NULL,
            notes TEXT,
            archived_at TEXT
        );
        """)

        cur.execute("""
        CREATE UNIQUE INDEX IF NOT EXISTS idx_runs_unique_name
        ON runs(project_id, name);
        """)

        cur.execute("""
        CREATE TABLE IF NOT EXISTS experiment_runs (
            experiment_id TEXT NOT NULL,
            run_id TEXT NOT NULL,
            PRIMARY KEY(experiment_id, run_id)
        );
        """)

        self._ensure_measurements_schema(cur)

        cur.execute("""
        CREATE TABLE IF NOT EXISTS run_metadata (
            run_id TEXT NOT NULL,
            key TEXT NOT NULL,
            value TEXT,
            PRIMARY KEY(run_id, key)
        );
        """)

        cur.execute("""
        CREATE TABLE IF NOT EXISTS experiment_settings (
            experiment_id TEXT PRIMARY KEY,
            axis_settings_json TEXT,
            ui_state_json TEXT
        );
        """)

        cur.execute("""
        CREATE TABLE IF NOT EXISTS files (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            experiment_id TEXT NOT NULL,
            original_path TEXT,
            file_sha256 TEXT,
            imported_at TEXT NOT NULL
        );
        """)

        cur.execute("""
        CREATE UNIQUE INDEX IF NOT EXISTS idx_files_unique
        ON files(experiment_id, file_sha256);
        """)

        cur.execute("""
        CREATE TABLE IF NOT EXISTS run_files (
            run_id TEXT NOT NULL,
            file_sha256 TEXT NOT NULL,
            PRIMARY KEY(run_id, file_sha256)
        );
        """)

        cur.execute("""
        CREATE TABLE IF NOT EXISTS app_settings (
            key TEXT PRIMARY KEY,
            value TEXT
        );
        """)

        # --- Soft-delete support (archive) ---
        # Existing DBs: ensure archived_at columns exist
        self._add_column_if_missing("projects", "archived_at", "TEXT")
        self._add_column_if_missing("experiments", "archived_at", "TEXT")
        self._add_column_if_missing("runs", "archived_at", "TEXT")

        # Indices
        cur.execute("CREATE INDEX IF NOT EXISTS idx_experiments_project ON experiments(project_id);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_runs_project ON runs(project_id);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_er_exp ON experiment_runs(experiment_id);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_er_run ON experiment_runs(run_id);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_meas_run ON measurements(run_id);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_meas_run_var ON measurements(run_id, variable);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_meta_run ON run_metadata(run_id);")
        # Helps metadata queries (join + filters)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_meta_key_value ON run_metadata(key, value);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_run_files_run ON run_files(run_id);")
        self.con.commit()


    # ---------------- Projects ----------------
    def ensure_project(self, project_name: str) -> str:
        project_name = (project_name or "").strip()
        if not project_name:
            raise ValueError("Project name cannot be empty.")
        row = self.con.execute("SELECT id FROM projects WHERE name=?;", (project_name,)).fetchone()
        if row:
            return row[0]
        pid = str(uuid.uuid4())
        now = datetime.now().isoformat(timespec="seconds")
        self.con.execute(
            "INSERT INTO projects(id, name, created_at, notes) VALUES (?, ?, ?, ?);",
            (pid, project_name, now, ""),
        )
        self.con.commit()
        return pid

    def list_projects(self, include_archived: bool = False):
        if include_archived:
            return self.con.execute(
                "SELECT id, name, created_at, COALESCE(archived_at,'') FROM projects ORDER BY name;"
            ).fetchall()
        return self.con.execute(
            "SELECT id, name, created_at, COALESCE(archived_at,'') FROM projects WHERE archived_at IS NULL ORDER BY name;"
        ).fetchall()

    

    def archive_project(self, project_id: str):
        now = datetime.now().isoformat(timespec="seconds")
        self.con.execute("UPDATE projects SET archived_at=? WHERE id=?;", (now, project_id))
        # Archive experiments within project as well (recommended)
        self.con.execute("UPDATE experiments SET archived_at=? WHERE project_id=?;", (now, project_id))
        self.con.commit()

        # If archived project is default -> clear it
        if self.get_default_project() == project_id:
            self.set_default_project(None)

    def restore_project(self, project_id: str):
        self.con.execute("UPDATE projects SET archived_at=NULL WHERE id=?;", (project_id,))
        self.con.commit()

    def archive_experiment(self, experiment_id: str):
        now = datetime.now().isoformat(timespec="seconds")
        self.con.execute("UPDATE experiments SET archived_at=? WHERE id=?;", (now, experiment_id))
        self.con.commit()

    def restore_experiment(self, experiment_id: str):
        self.con.execute("UPDATE experiments SET archived_at=NULL WHERE id=?;", (experiment_id,))
        self.con.commit()
# ---------------- Experiments ----------------
    def create_experiment(self, project_id: str, name: str, notes: str = "") -> str:
        exp_id = str(uuid.uuid4())
        now = datetime.now().isoformat(timespec="seconds")
        self.con.execute(
            "INSERT INTO experiments(id, project_id, name, created_at, notes) VALUES (?, ?, ?, ?, ?);",
            (exp_id, project_id, name, now, notes),
        )
        self.con.commit()
        return exp_id

    def get_experiment(self, experiment_id: str):
        return self.con.execute(
            "SELECT id, project_id, name, created_at, COALESCE(notes,'') FROM experiments WHERE id=?;",
            (experiment_id,)
        ).fetchone()

    def list_experiments_for_project(self, project_id: str, include_archived: bool = False):
        if include_archived:
            return self.con.execute(
                "SELECT id, name, created_at, COALESCE(notes,''), COALESCE(archived_at,'') "
                "FROM experiments WHERE project_id=? ORDER BY created_at DESC;",
                (project_id,),
            ).fetchall()
        return self.con.execute(
            "SELECT id, name, created_at, COALESCE(notes,''), COALESCE(archived_at,'') "
            "FROM experiments WHERE project_id=? AND archived_at IS NULL ORDER BY created_at DESC;",
            (project_id,),
        ).fetchall()

    def update_experiment(self, experiment_id: str, name: str, notes: str):
        self.con.execute(
            "UPDATE experiments SET name=?, notes=? WHERE id=?;",
            (name, notes, experiment_id)
        )
        self.con.commit()


    def delete_experiment(self, experiment_id: str):
        """
        Hard-delete an experiment and its file records and settings.
        NOTE: runs & measurements are NOT deleted (runs may belong to other experiments).
        """
        cur = self.con.cursor()
        cur.execute("BEGIN;")
        try:
            cur.execute("DELETE FROM experiment_runs WHERE experiment_id=?;", (experiment_id,))
            cur.execute("DELETE FROM experiment_settings WHERE experiment_id=?;", (experiment_id,))
            cur.execute("DELETE FROM files WHERE experiment_id=?;", (experiment_id,))
            cur.execute("DELETE FROM experiments WHERE id=?;", (experiment_id,))
            self.con.commit()
        except Exception:
            self.con.rollback()
            raise



    # ---------------- Runs ----------------

    def get_run_id_by_name(self, project_id: str, run_name: str) -> str | None:
        row = self.con.execute(
            "SELECT id FROM runs WHERE project_id=? AND name=?;",
            (project_id, run_name)
        ).fetchone()
        return row[0] if row else None

    def assign_run_to_experiment(self, experiment_id: str, run_id: str):
        self.con.execute(
            "INSERT OR IGNORE INTO experiment_runs(experiment_id, run_id) VALUES (?, ?);",
            (experiment_id, run_id)
        )
        self.con.commit()

    def unassign_run_from_experiment(self, experiment_id: str, run_id: str):
        self.con.execute(
            "DELETE FROM experiment_runs WHERE experiment_id=? AND run_id=?;",
            (experiment_id, run_id)
        )
        self.con.commit()

    def list_runs_for_experiment_with_memberships(self, experiment_id: str):
        rows = self.con.execute("""
        SELECT
            r.id,
            r.name,
            COALESCE((
                SELECT group_concat(e2.name, ', ')
                FROM experiment_runs er2
                JOIN experiments e2 ON e2.id = er2.experiment_id
                WHERE er2.run_id = r.id
                ORDER BY e2.name
            ), '') AS exp_names
        FROM runs r
        JOIN experiment_runs er ON er.run_id = r.id
        WHERE er.experiment_id=?
        ORDER BY r.name;
        """, (experiment_id,)).fetchall()
        return rows

    def search_runs_in_project(self, project_id: str, query: str, limit: int = 600):
        """
        Project-wide search with multi-term AND logic.

        Terms (space-separated) are AND'ed.
          - Free term: foo
              matches run name OR any experiment name (membership) OR any metadata key/value
          - Metadata term: Key:Value or Key=Value
              matches metadata only (exists a metadata row with key LIKE Key AND value LIKE Value)

        Returns:
          (run_id, run_name, exp_names, match_info_str)
        """
        q = (query or "").strip()
        if not q:
            return []

        raw_terms = [t.strip() for t in q.split() if t.strip()]

        terms = []
        for t in raw_terms:
            if ":" in t:
                k, v = t.split(":", 1)
                terms.append(("kv", k.strip(), v.strip()))
            elif "=" in t:
                k, v = t.split("=", 1)
                terms.append(("kv", k.strip(), v.strip()))
            else:
                terms.append(("free", t, None))

        # Build AND clauses using EXISTS (critical fix!)
        where_parts = ["r.project_id = ?"]
        params = [project_id]

        for kind, a, b in terms:
            if kind == "free":
                like = f"%{a}%"
                where_parts.append("""
                    (
                        r.name LIKE ?
                        OR EXISTS (
                            SELECT 1
                            FROM experiment_runs erx
                            JOIN experiments ex ON ex.id = erx.experiment_id
                            WHERE erx.run_id = r.id
                              AND ex.name LIKE ?
                        )
                        OR EXISTS (
                            SELECT 1
                            FROM run_metadata rmx
                            WHERE rmx.run_id = r.id
                              AND (rmx.key LIKE ? OR COALESCE(rmx.value,'') LIKE ?)
                        )
                    )
                """)
                params.extend([like, like, like, like])
            else:
                k_like = f"%{a}%"
                v_like = f"%{b}%"
                where_parts.append("""
                    EXISTS (
                        SELECT 1
                        FROM run_metadata rmx
                        WHERE rmx.run_id = r.id
                          AND rmx.key LIKE ?
                          AND COALESCE(rmx.value,'') LIKE ?
                    )
                """)
                params.extend([k_like, v_like])

        where_sql = " AND ".join([p.strip() for p in where_parts])

        # First: find matching runs (fast + correct)
        rows = self.con.execute(f"""
            SELECT r.id, r.name
            FROM runs r
            WHERE {where_sql}
            ORDER BY r.name
            LIMIT {int(limit)};
        """, tuple(params)).fetchall()

        if not rows:
            return []

        run_ids = [rid for rid, _ in rows]
        placeholders = ",".join(["?"] * len(run_ids))

        # Fetch experiment memberships for tooltips + label "(in: ...)"
        exp_rows = self.con.execute(f"""
            SELECT er.run_id, e.name
            FROM experiment_runs er
            JOIN experiments e ON e.id = er.experiment_id
            WHERE er.run_id IN ({placeholders})
            ORDER BY e.name;
        """, tuple(run_ids)).fetchall()

        exp_map = {}
        for rid, ename in exp_rows:
            exp_map.setdefault(rid, []).append(ename)

        # Fetch metadata for tooltips
        meta_rows = self.con.execute(f"""
            SELECT run_id, key, COALESCE(value,'')
            FROM run_metadata
            WHERE run_id IN ({placeholders});
        """, tuple(run_ids)).fetchall()

        meta_map = {}
        for rid, k, v in meta_rows:
            meta_map.setdefault(rid, []).append((k, v))

        # Build final output + accurate "what matched" tooltip
        out = []
        for rid, run_name in rows:
            exp_names_list = exp_map.get(rid, [])
            exp_names = ", ".join(exp_names_list)

            kvs = meta_map.get(rid, [])
            kv_text = " | ".join([f"{k}: {v}" for k, v in kvs]).lower()
            exp_text = " | ".join(exp_names_list).lower()
            name_text = (run_name or "").lower()

            # Determine matches
            parts = [f"Search terms (AND): {', '.join(raw_terms)}"]
            matched_name_terms = []
            matched_exp_terms = []
            matched_meta_terms = []
            matched_meta_pairs = []

            for kind, a, b in terms:
                if kind == "free":
                    t = (a or "").lower()
                    if t and t in name_text:
                        matched_name_terms.append(a)
                    if t and t in exp_text:
                        matched_exp_terms.append(a)
                    if t and t in kv_text:
                        matched_meta_terms.append(a)
                else:
                    k = (a or "").lower()
                    v = (b or "").lower()
                    # check if any metadata row satisfies
                    ok = False
                    for kk, vv in kvs:
                        if k in (kk or "").lower() and v in (vv or "").lower():
                            ok = True
                            matched_meta_pairs.append(f"{a}: {b} -> {kk}: {vv}")
                            break
                    if not ok:
                        # shouldn't happen since SQL filtered it, but keep safe
                        matched_meta_pairs.append(f"{a}: {b} (no matching row found)")

            if matched_name_terms:
                parts.append("Matched run name terms: " + ", ".join(matched_name_terms))
            if matched_exp_terms:
                parts.append("Matched experiment terms: " + ", ".join(matched_exp_terms))
            if matched_meta_terms:
                parts.append("Matched metadata free-terms: " + ", ".join(matched_meta_terms))
            if matched_meta_pairs:
                parts.append("Matched metadata key/value:")
                # cap for readability
                for line in matched_meta_pairs[:8]:
                    parts.append("  - " + line)
                if len(matched_meta_pairs) > 8:
                    parts.append("  - …")

            match_info = "\n".join(parts).strip()

            out.append((rid, run_name, exp_names, match_info))

        return out



    # ---------------- Run metadata ----------------
    
    def get_distinct_metadata_values(self, project_id: str, key: str, limit: int = 200) -> list[str]:
        """Distinct non-empty metadata values for a key within a project (for autocomplete)."""
        rows = self.con.execute(
            """
            SELECT DISTINCT TRIM(COALESCE(rm.value,'')) AS v
            FROM run_metadata rm
            JOIN runs r ON r.id = rm.run_id
            WHERE r.project_id = ?
              AND rm.key = ?
              AND rm.value IS NOT NULL
              AND TRIM(rm.value) <> ''
            ORDER BY v
            LIMIT ?;
            """,
            (project_id, key, int(limit)),
        ).fetchall()
        return [r[0] for r in rows if r and r[0]]


    def get_run_metadata(self, run_id: str) -> dict:
            rows = self.con.execute(
                "SELECT key, COALESCE(value,'') FROM run_metadata WHERE run_id=?;",
                (run_id,)
            ).fetchall()
            return {k: (v or "") for k, v in rows}

    def set_run_metadata(self, run_id: str, kv: dict, overwrite: bool = True):
        existing = self.get_run_metadata(run_id)
        cur = self.con.cursor()
        cur.execute("BEGIN;")
        try:
            for k, v in (kv or {}).items():
                k = str(k)
                v = "" if v is None else str(v)
                if not overwrite:
                    if k in existing and (existing[k] or "").strip() != "":
                        continue
                cur.execute("""
                INSERT INTO run_metadata(run_id, key, value)
                VALUES (?, ?, ?)
                ON CONFLICT(run_id, key) DO UPDATE SET value=excluded.value;
                """, (run_id, k, v))
            self.con.commit()
        except Exception:
            self.con.rollback()
            raise

    # ---------------- Experiment settings ----------------
    def load_settings(self, experiment_id: str):
        row = self.con.execute(
            "SELECT axis_settings_json, ui_state_json FROM experiment_settings WHERE experiment_id=?;",
            (experiment_id,)
        ).fetchone()
        if not row:
            return {}, {}
        axis_json, ui_json = row
        axis = json.loads(axis_json) if axis_json else {}
        ui = json.loads(ui_json) if ui_json else {}
        return axis, ui

    def save_settings(self, experiment_id: str, axis_settings: dict, ui_state: dict | None = None):
        axis_json = json.dumps(axis_settings or {})
        ui_json = json.dumps(ui_state or {})
        self.con.execute("""
        INSERT INTO experiment_settings(experiment_id, axis_settings_json, ui_state_json)
        VALUES (?, ?, ?)
        ON CONFLICT(experiment_id) DO UPDATE SET
            axis_settings_json=excluded.axis_settings_json,
            ui_state_json=excluded.ui_state_json;
        """, (experiment_id, axis_json, ui_json))
        self.con.commit()

    # ---------------- Import / append ----------------
    def import_prepared_files_into_experiment(
        self,
        experiment_id: str,
        project_id: str,
        prepared_files: list[tuple[str, pd.DataFrame]],
        chunk_size: int = 50000
    ):
        inserted_files = 0
        skipped_files_same_experiment = 0
        inserted_rows = 0
        created_runs = 0
        linked_runs = 0
        skipped_measurements_due_to_run_file = 0

        cur = self.con.cursor()
        cur.execute("BEGIN;")
        try:
            for path, df_long in prepared_files:
                fhash = sha256_file(path)

                exists = cur.execute(
                    "SELECT 1 FROM files WHERE experiment_id=? AND file_sha256=? LIMIT 1;",
                    (experiment_id, fhash)
                ).fetchone()
                if exists:
                    skipped_files_same_experiment += 1
                    continue

                now = datetime.now().isoformat(timespec="seconds")
                cur.execute(
                    "INSERT INTO files(experiment_id, original_path, file_sha256, imported_at) VALUES (?, ?, ?, ?);",
                    (experiment_id, path, fhash, now),
                )
                inserted_files += 1

                processes = sorted(df_long["Process"].dropna().astype(str).unique())
                proc_to_run = {}

                for p in processes:
                    rid = self.get_run_id_by_name(project_id, str(p))
                    if not rid:
                        rid = str(uuid.uuid4())
                        cur.execute("""
                        INSERT INTO runs(id, project_id, name, created_at, notes)
                        VALUES (?, ?, ?, ?, ?);
                        """, (rid, project_id, str(p), now, ""))
                        created_runs += 1
                    else:
                        linked_runs += 1

                    cur.execute("""
                    INSERT OR IGNORE INTO experiment_runs(experiment_id, run_id)
                    VALUES (?, ?);
                    """, (experiment_id, rid))
                    proc_to_run[p] = rid

                use = df_long[["Process", "Source", "Time [h]", "Base Variable", "Value"]].copy()
                use.columns = ["process", "source", "time_h", "variable", "value"]

                for proc_name, subdf in use.groupby("process"):
                    rid = proc_to_run.get(str(proc_name))
                    if not rid:
                        continue

                    rf_exists = cur.execute(
                        "SELECT 1 FROM run_files WHERE run_id=? AND file_sha256=? LIMIT 1;",
                        (rid, fhash)
                    ).fetchone()
                    if rf_exists:
                        skipped_measurements_due_to_run_file += 1
                        continue

                    cur.execute(
                        "INSERT OR IGNORE INTO run_files(run_id, file_sha256) VALUES (?, ?);",
                        (rid, fhash)
                    )

                    rows = []
                    for proc, source, time_h, var, val in subdf.itertuples(index=False, name=None):
                        rows.append((rid, str(source), float(time_h), str(var), None if pd.isna(val) else float(val)))

                    for i in range(0, len(rows), chunk_size):
                        cur.executemany(
                            "INSERT INTO measurements(run_id, source, time_h, variable, value) VALUES (?, ?, ?, ?, ?);",
                            rows[i:i + chunk_size]
                        )
                    inserted_rows += len(rows)

            self.con.commit()
        except Exception:
            self.con.rollback()
            raise

        return {
            "inserted_files": inserted_files,
            "skipped_files_same_experiment": skipped_files_same_experiment,
            "inserted_rows": inserted_rows,
            "created_runs": created_runs,
            "linked_runs": linked_runs,
            "skipped_measurements_due_to_run_file": skipped_measurements_due_to_run_file
        }

    # ---------------- Query for plotting ----------------
    def load_measurements_for_runs(self, run_ids: list[str]) -> pd.DataFrame:
        if not run_ids:
            return pd.DataFrame(columns=["Time [h]", "RunId", "RunName", "ExperimentNames", "Base Variable", "Value", "Source"])

        placeholders = ",".join(["?"] * len(run_ids))
        df = pd.read_sql_query(f"""
        SELECT
            m.time_h AS "Time [h]",
            m.run_id AS "RunId",
            r.name AS "RunName",
            m.variable AS "Base Variable",
            m.value AS "Value",
            m.source AS "Source"
        FROM measurements m
        JOIN runs r ON r.id=m.run_id
        WHERE m.run_id IN ({placeholders});
        """, self.con, params=tuple(run_ids))

        exp_map = {}
        rows = self.con.execute(f"""
        SELECT er.run_id, e.name
        FROM experiment_runs er
        JOIN experiments e ON e.id=er.experiment_id
        WHERE er.run_id IN ({placeholders})
        ORDER BY e.name;
        """, tuple(run_ids)).fetchall()
        for rid, ename in rows:
            exp_map.setdefault(rid, []).append(ename)

        df["ExperimentNames"] = df["RunId"].map(lambda rid: ", ".join(exp_map.get(rid, [])))
        return df


############################################
# Dialogs
############################################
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


class ExperimentMetadataDialog(QDialog):
    def __init__(self, parent, name: str, notes: str):
        super().__init__(parent)
        self.setWindowTitle("Edit experiment")
        self.resize(520, 220)

        layout = QVBoxLayout(self)
        form = QFormLayout()

        self.nameEdit = QLineEdit()
        self.nameEdit.setText(name or "")
        form.addRow("Experiment name:", self.nameEdit)

        self.notesEdit = QLineEdit()
        self.notesEdit.setText(notes or "")
        form.addRow("Notes:", self.notesEdit)

        layout.addLayout(form)

        btns = QHBoxLayout()
        btns.addStretch()
        ok_btn = QPushButton("OK")
        ok_btn.clicked.connect(self.accept)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btns.addWidget(ok_btn)
        btns.addWidget(cancel_btn)
        layout.addLayout(btns)

    def get_result(self):
        name = self.nameEdit.text().strip()
        if not name:
            raise ValueError("Experiment name cannot be empty.")
        notes = self.notesEdit.text().strip()
        return name, notes


class ExperimentPickerDialog(QDialog):
    def __init__(self, parent, experiments: list[tuple[str, str]], title="Select experiment(s)"):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(600, 420)

        self.experiments = experiments

        layout = QVBoxLayout(self)
        self.list = QListWidget()
        for exp_id, exp_name in experiments:
            it = QListWidgetItem(exp_name)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Unchecked)
            it.setData(Qt.ItemDataRole.UserRole, exp_id)
            self.list.addItem(it)
        layout.addWidget(self.list)

        btns = QHBoxLayout()
        btns.addStretch()
        ok_btn = QPushButton("OK")
        ok_btn.clicked.connect(self.accept)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btns.addWidget(ok_btn)
        btns.addWidget(cancel_btn)
        layout.addLayout(btns)

    def selected_experiment_ids(self) -> list[str]:
        out = []
        for i in range(self.list.count()):
            it = self.list.item(i)
            if it.checkState() == Qt.CheckState.Checked:
                out.append(it.data(Qt.ItemDataRole.UserRole))
        return out


class RunMetadataDialog(QDialog):
    def __init__(self, parent, run_name: str, keys: list[str], existing: dict,
                 choices_map: dict[str, list[str]] | None = None,
                 strain_suggestions: list[str] | None = None):
        super().__init__(parent)
        self.setWindowTitle(f"Run metadata: {run_name}")
        self.resize(720, 360)

        self.keys = list(keys)
        self.choices_map = choices_map or {}
        self.strain_suggestions = strain_suggestions or []

        self.widgets: dict[str, object] = {}

        layout = QVBoxLayout(self)
        form = QFormLayout()

        existing = existing or {}

        for k in self.keys:
            if k in self.choices_map:
                cb = QComboBox()
                cb.addItem("")  # allow empty
                cb.addItems(self.choices_map[k])
                val = (existing.get(k, "") or "").strip()
                if val and cb.findText(val) < 0:
                    cb.addItem(val)
                cb.setCurrentText(val)
                self.widgets[k] = cb
                form.addRow(k + ":", cb)

            elif k == "Strain":
                cb = QComboBox()
                cb.setEditable(True)
                cb.addItem("")
                # suggestions first, then any existing not in suggestions
                for s in self.strain_suggestions:
                    if s and cb.findText(s) < 0:
                        cb.addItem(s)
                val = (existing.get(k, "") or "").strip()
                if val and cb.findText(val) < 0:
                    cb.addItem(val)
                cb.setEditText(val)
                cb.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
                self.widgets[k] = cb
                form.addRow(k + ":", cb)

            else:
                e = QLineEdit()
                e.setText((existing.get(k, "") or ""))
                self.widgets[k] = e
                form.addRow(k + ":", e)

        layout.addLayout(form)

        btns = QHBoxLayout()
        btns.addStretch()
        ok_btn = QPushButton("OK")
        ok_btn.clicked.connect(self.accept)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btns.addWidget(ok_btn)
        btns.addWidget(cancel_btn)
        layout.addLayout(btns)

    def get_result(self) -> dict:
        out = {}
        for k, w in self.widgets.items():
            if isinstance(w, QComboBox):
                out[k] = (w.currentText() or "").strip()
            elif isinstance(w, QLineEdit):
                out[k] = (w.text() or "").strip()
            else:
                out[k] = ""
        return out


class ImportRunMetadataDialog(QDialog):
    """
    Table-style metadata entry for a list of run/process names.
    Returns:
      - mapping: {run_name: {key: value, ...}, ...}
      - overwrite: bool
    """
    def __init__(self, parent, run_names: list[str], keys: list[str],
                 prefill_by_run: dict[str, dict] | None = None,
                 default_overwrite: bool = True,
                 choices_map: dict[str, list[str]] | None = None,
                 strain_suggestions: list[str] | None = None):
        super().__init__(parent)
        self.setWindowTitle("Add run metadata (recommended)")
        self.resize(1060, 560)

        self.run_names = list(run_names)
        self.keys = list(keys)
        self.prefill_by_run = prefill_by_run or {}
        self.choices_map = choices_map or {}
        self.strain_suggestions = strain_suggestions or []

        layout = QVBoxLayout(self)

        info = QLabel(
            "Fill metadata per run/process. You can leave fields blank.\\n"
            "Tip: enter the first row, then click 'Copy first row → all'.\\n"
            "System/Media/Feedingstrategy/Processmode are dropdowns; Strain is free text with suggestions; Comments is free text."
        )
        info.setWordWrap(True)

        layout.addWidget(info)

        self.overwriteCheck = QCheckBox("Overwrite existing values (if run already has metadata)")
        self.overwriteCheck.setChecked(bool(default_overwrite))
        layout.addWidget(self.overwriteCheck)

        self.table = QTableWidget(len(self.run_names), 1 + len(self.keys), self)
        headers = ["Run / Process"] + self.keys
        self.table.setHorizontalHeaderLabels(headers)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for c in range(1, 1 + len(self.keys)):
            self.table.horizontalHeader().setSectionResizeMode(c, QHeaderView.ResizeMode.Stretch)

        for r, rn in enumerate(self.run_names):
            it = QTableWidgetItem(rn)
            it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(r, 0, it)

            pre = self.prefill_by_run.get(rn, {}) or {}

            for j, k in enumerate(self.keys, start=1):
                val = (pre.get(k, "") or "").strip()

                # Controlled vocab -> dropdown
                if k in self.choices_map:
                    cb = QComboBox()
                    cb.addItem("")
                    cb.addItems(self.choices_map[k])
                    if val and cb.findText(val) < 0:
                        cb.addItem(val)
                    cb.setCurrentText(val)
                    self.table.setCellWidget(r, j, cb)

                # Strain -> editable dropdown with suggestions
                elif k == "Strain":
                    cb = QComboBox()
                    cb.setEditable(True)
                    cb.addItem("")
                    for s in self.strain_suggestions:
                        if s and cb.findText(s) < 0:
                            cb.addItem(s)
                    if val and cb.findText(val) < 0:
                        cb.addItem(val)
                    cb.setEditText(val)
                    cb.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
                    self.table.setCellWidget(r, j, cb)

                # Free text -> line edit
                else:
                    e = QLineEdit()
                    e.setText(val)
                    self.table.setCellWidget(r, j, e)

        layout.addWidget(self.table)

        btns = QHBoxLayout()
        self.btn_copy = QPushButton("Copy first row → all")
        self.btn_copy.clicked.connect(self.copy_first_row_to_all)
        btns.addWidget(self.btn_copy)

        btns.addStretch()

        ok_btn = QPushButton("Continue import")
        ok_btn.clicked.connect(self.accept)
        cancel_btn = QPushButton("Cancel import")
        cancel_btn.clicked.connect(self.reject)
        btns.addWidget(ok_btn)
        btns.addWidget(cancel_btn)
        layout.addLayout(btns)

    def _cell_text(self, r: int, c: int) -> str:
        w = self.table.cellWidget(r, c)
        if isinstance(w, QComboBox):
            return (w.currentText() or "").strip()
        if isinstance(w, QLineEdit):
            return (w.text() or "").strip()
        it = self.table.item(r, c)
        return (it.text() or "").strip() if it else ""

    def _set_cell_text(self, r: int, c: int, txt: str):
        w = self.table.cellWidget(r, c)
        if isinstance(w, QComboBox):
            if txt and w.findText(txt) < 0:
                w.addItem(txt)
            w.setCurrentText(txt)
        elif isinstance(w, QLineEdit):
            w.setText(txt)
        else:
            it = self.table.item(r, c)
            if it is None:
                it = QTableWidgetItem("")
                self.table.setItem(r, c, it)
            it.setText(txt)

    def copy_first_row_to_all(self):
        if self.table.rowCount() < 1:
            return
        for c in range(1, self.table.columnCount()):
            src_txt = self._cell_text(0, c)
            for r in range(1, self.table.rowCount()):
                self._set_cell_text(r, c, src_txt)

    def get_result(self):
        mapping = {}
        for r in range(self.table.rowCount()):
            rn = self.table.item(r, 0).text()
            kv = {}
            for j, k in enumerate(self.keys, start=1):
                kv[k] = self._cell_text(r, j)
            mapping[rn] = kv
        overwrite = self.overwriteCheck.isChecked()
        return mapping, overwrite


############################################
# Main App
############################################
class DataBankApp(QWidget):
    PROCESS_KEYS = ["System", "Media", "Feedingstrategy", "Processmode", "Strain", "Comments"]

    def __init__(self, storage: Storage):
        super().__init__()
        self.storage = storage

        self.current_project_id = None
        self.current_experiment_id = None

        # Highlighting: "pinned" runs via right-click star
        self.pinned_highlight_run_ids = set()
        self.run_map = {}          # run_id -> info
        self.run_check_state = {}  # run_id -> bool

        self.data_df = None
        self.axis_settings = {}
        self.var_check_state = {}

        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.timeout.connect(getattr(self, 'refresh_plot_data', self._refresh_plot_data_fallback))

        self.initUI()
        self.refresh_projects()

    def delete_selected_project(self):
        it = self.projectList.currentItem()
        if not it:
            QMessageBox.information(self, "No selection", "Select a project first.")
            return

        project_id = it.data(Qt.ItemDataRole.UserRole)
        project_name = it.text().replace("★", "").strip()

        # Optional: prevent deleting the last project (you can remove this if you want)
        # projects = self.storage.list_projects()
        # if len(projects) <= 1:
        #     QMessageBox.information(self, "Not allowed", "You cannot delete the last project.")
        #     return

        msg = (
            f"You are about to DELETE the project:\n\n"
            f"  {project_name}\n\n"
            f"This will permanently delete ALL data in this project:\n"
            f"  • experiments\n"
            f"  • runs/processes\n"
            f"  • measurements\n"
            f"  • metadata\n\n"
            f"This cannot be undone.\n\n"
            f"Do you want to continue?"
        )

        if not self.confirm_delete("Delete project", msg):
            return

        try:
            self.storage.delete_project(project_id)
        except Exception as e:
            QMessageBox.critical(self, "Delete failed", str(e))
            return

        # Clear current selections
        self.current_project_id = None
        self.current_experiment_id = None
        self.projectSummaryLabel.setText("Selected project: —")
        self.experimentSummaryLabel.setText("Selected experiment: —")
        self.expList.clear()
        self.runBrowser.clear()
        self.data_df = None
        self.varListWidget.clear()
        self.var_check_state.clear()
        self.fig.clf()
        self.canvas.draw()

        # Refresh UI
        self.refresh_projects()
        self.refresh_experiments()
        self.refresh_run_browser()


    def archive_selected_project(self):
        it = self.projectList.currentItem()
        if not it:
            QMessageBox.information(self, "No selection", "Select a project first.")
            return

        project_id = it.data(Qt.ItemDataRole.UserRole)
        project_name = it.text().replace("★", "").replace("(archived)", "").strip()

        if not self.confirm_delete(
            "Archive project",
            f"Archive project '{project_name}'?\n\n"
            "This will hide the project (and its experiments) from normal lists.\n"
            "Data is NOT deleted and can be restored.\n\nContinue?"
        ):
            return

        try:
            self.storage.archive_project(project_id)
        except Exception as e:
            QMessageBox.critical(self, "Archive failed", str(e))
            return

        if self.current_project_id == project_id:
            self.current_project_id = None
            self.current_experiment_id = None
            self.projectSummaryLabel.setText("Selected project: —")
            self.experimentSummaryLabel.setText("Selected experiment: —")
            self.expList.clear()
            self.runBrowser.clear()
            self.data_df = None
            self.varListWidget.clear()
            self.var_check_state.clear()
            self.fig.clf()
            self.canvas.draw()

        self.refresh_projects()
        self.refresh_experiments()
        self.refresh_run_browser()
        self.schedule_refresh_plot_data(0)

    def restore_selected_project(self):
        it = self.projectList.currentItem()
        if not it:
            QMessageBox.information(self, "No selection", "Select a project first.")
            return

        project_id = it.data(Qt.ItemDataRole.UserRole)
        project_name = it.text().replace("★", "").replace("(archived)", "").strip()

        try:
            self.storage.restore_project(project_id)
        except Exception as e:
            QMessageBox.critical(self, "Restore failed", str(e))
            return

        QMessageBox.information(self, "Restored", f"Project '{project_name}' restored.")
        self.refresh_projects()

    def archive_experiment(self):
        it = self.expList.currentItem()
        if not it:
            return
        exp_id = it.data(Qt.ItemDataRole.UserRole)

        if not self.confirm_delete(
            "Archive experiment",
            "Archive selected experiment?\n\n"
            "This hides it from normal lists. Data is NOT deleted and can be restored.\n\nContinue?"
        ):
            return

        try:
            self.storage.archive_experiment(exp_id)
        except Exception as e:
            QMessageBox.critical(self, "Archive failed", str(e))
            return

        if self.current_experiment_id == exp_id:
            self.current_experiment_id = None
            self.experimentSummaryLabel.setText("Selected experiment: —")

        self.refresh_experiments()
        self.refresh_run_browser()
        self.schedule_refresh_plot_data()

    def restore_experiment(self):
        it = self.expList.currentItem()
        if not it:
            return
        exp_id = it.data(Qt.ItemDataRole.UserRole)

        try:
            self.storage.restore_experiment(exp_id)
        except Exception as e:
            QMessageBox.critical(self, "Restore failed", str(e))
            return

        self.refresh_experiments()

    def confirm_delete(self, title: str, message: str) -> bool:
        resp = QMessageBox.question(
            self,
            title,
            message,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No
        )
        return resp == QMessageBox.StandardButton.Yes

def _choices_map(self) -> dict[str, list[str]]:
    # Central place so we can later extend controlled vocab easily
    return dict(CONTROLLED_VOCAB)

def _strain_suggestions(self) -> list[str]:
    if not self.current_project_id:
        return []
    try:
        return self.storage.get_distinct_metadata_values(self.current_project_id, "Strain", limit=300)
    except Exception:
        return []



    def set_selected_project_as_default(self):
        it = self.projectList.currentItem()
        if not it:
            QMessageBox.information(self, "No selection", "Select a project first.")
            return
        pid = it.data(Qt.ItemDataRole.UserRole)
        self.storage.set_default_project(pid)
        self.refresh_projects()

    def clear_default_project(self):
        self.storage.set_default_project(None)
        self.refresh_projects()


    def initUI(self):
        self.setWindowTitle("Bioprocess DataBank")
        self.setGeometry(100, 100, 1750, 980)

        root = QHBoxLayout(self)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter)

        ########################################
        # LEFT SIDE: Collapsible sections
        ########################################
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(6, 6, 6, 6)
        left_layout.setSpacing(8)

        def make_section(title: str):
            header = QToolButton()
            header.setText(title)
            header.setCheckable(True)
            header.setChecked(True)
            header.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            header.setArrowType(Qt.ArrowType.DownArrow)
            header.setStyleSheet("QToolButton { font-weight: bold; padding: 6px; }")

            content = QFrame()
            content.setFrameShape(QFrame.Shape.StyledPanel)
            content_layout = QVBoxLayout(content)
            content_layout.setContentsMargins(8, 8, 8, 8)
            content_layout.setSpacing(6)

            def toggle(checked: bool):
                content.setVisible(checked)
                header.setArrowType(Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow)

            header.toggled.connect(toggle)
            return header, content, content_layout

        # Projects
        proj_header, proj_content, proj_layout = make_section("Projects")
        left_layout.addWidget(proj_header)

        self.projectSummaryLabel = QLabel("Selected project: —")
        self.projectSummaryLabel.setStyleSheet("QLabel { color: #cfcfcf; padding: 2px 8px; }")
        left_layout.addWidget(self.projectSummaryLabel)

        proj_layout.addWidget(QLabel("Projects:"))
        self.projectList = QListWidget()
        self.projectList.itemSelectionChanged.connect(self.on_project_selected)
        proj_layout.addWidget(self.projectList)

        self.showArchivedProjectsCheck = QCheckBox("Show archived projects")
        self.showArchivedProjectsCheck.setChecked(False)
        self.showArchivedProjectsCheck.stateChanged.connect(self.refresh_projects)
        proj_layout.addWidget(self.showArchivedProjectsCheck)

        # Buttons inside the *content* area (not on the header)
        proj_btns = QHBoxLayout()
        self.btn_new_project = QPushButton("New project")
        self.btn_new_project.clicked.connect(self.create_project)
        proj_btns.addWidget(self.btn_new_project)

        self.btn_set_default_project = QPushButton("Set as default")
        self.btn_set_default_project.clicked.connect(self.set_selected_project_as_default)
        proj_btns.addWidget(self.btn_set_default_project)

        self.btn_clear_default_project = QPushButton("Clear default")
        self.btn_clear_default_project.clicked.connect(self.clear_default_project)
        proj_btns.addWidget(self.btn_clear_default_project)

        self.btn_archive_project = QPushButton("Archive project")
        self.btn_archive_project.clicked.connect(self.archive_selected_project)
        proj_btns.addWidget(self.btn_archive_project)

        self.btn_restore_project = QPushButton("Restore project")
        self.btn_restore_project.clicked.connect(self.restore_selected_project)
        proj_btns.addWidget(self.btn_restore_project)


        proj_btns.addStretch()
        proj_layout.addLayout(proj_btns)

        left_layout.addWidget(proj_content)


        # Experiments
        exp_header, exp_content, exp_layout = make_section("Experiments")
        left_layout.addWidget(exp_header)

        self.experimentSummaryLabel = QLabel("Selected experiment: —")
        self.experimentSummaryLabel.setStyleSheet("QLabel { color: #cfcfcf; padding: 2px 8px; }")
        left_layout.addWidget(self.experimentSummaryLabel)

        exp_layout.addWidget(QLabel("Experiments:"))
        self.expSearch = QLineEdit()
        self.expSearch.setPlaceholderText("Search experiments (name/notes)…")
        self.expSearch.textChanged.connect(self.refresh_experiments)
        exp_layout.addWidget(self.expSearch)

        self.expList = QListWidget()
        self.expList.itemSelectionChanged.connect(self.on_experiment_selected)
        exp_layout.addWidget(self.expList)

        self.showArchivedExperimentsCheck = QCheckBox("Show archived experiments")
        self.showArchivedExperimentsCheck.setChecked(False)
        self.showArchivedExperimentsCheck.stateChanged.connect(self.refresh_experiments)
        exp_layout.addWidget(self.showArchivedExperimentsCheck)

        exp_btns1 = QHBoxLayout()
        self.btn_import_new = QPushButton("Import → New experiment")
        self.btn_import_new.clicked.connect(self.import_new_experiment)
        exp_btns1.addWidget(self.btn_import_new)

        self.btn_append = QPushButton("Append → Selected experiment")
        self.btn_append.clicked.connect(self.append_to_selected_experiment)
        exp_btns1.addWidget(self.btn_append)
        exp_layout.addLayout(exp_btns1)

        exp_btns2 = QHBoxLayout()
        self.btn_edit_exp = QPushButton("Edit experiment")
        self.btn_edit_exp.clicked.connect(self.edit_experiment)
        exp_btns2.addWidget(self.btn_edit_exp)

        self.btn_archive_exp = QPushButton("Archive experiment")
        self.btn_archive_exp.clicked.connect(self.archive_experiment)
        exp_btns2.addWidget(self.btn_archive_exp)

        self.btn_restore_exp = QPushButton("Restore experiment")
        self.btn_restore_exp.clicked.connect(self.restore_experiment)
        exp_btns2.addWidget(self.btn_restore_exp)
        exp_layout.addLayout(exp_btns2)

        left_layout.addWidget(exp_content)

        # Runs
        runs_header, runs_content, runs_layout = make_section("Runs / Processes")
        left_layout.addWidget(runs_header)

        runs_layout.addWidget(QLabel("Runs / Processes (check = plot, select = highlight):"))
        runs_layout.addWidget(QLabel("Tip: use Ctrl/Shift to select multiple runs for highlighting (does not affect plotting)."))
        self.runSearch = QLineEdit()
        self.runSearch.setPlaceholderText("Search runs… (name / experiment / metadata)")
        self.runSearch.textChanged.connect(self.refresh_run_browser)
        runs_layout.addWidget(self.runSearch)

        tip = QLabel("Tip: ☑ = plot run, click/Ctrl/Shift-select = highlight. Right‑click a run to pin ★.")
        tip.setWordWrap(True)
        tip.setStyleSheet("QLabel { color: #bdbdbd; padding: 2px 2px; }")
        runs_layout.addWidget(tip)

        self.runBrowser = QListWidget()
        self.runBrowser.itemChanged.connect(self.on_run_item_changed)
        self.runBrowser.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.runBrowser.itemSelectionChanged.connect(self.schedule_refresh_plot_data)
        self.runBrowser.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.runBrowser.customContextMenuRequested.connect(self.open_run_context_menu)
        runs_layout.addWidget(self.runBrowser)

        run_btns = QHBoxLayout()
        self.btn_clear_run = QPushButton("Clear run selection")
        self.btn_clear_run.clicked.connect(self.clear_run_selection)
        run_btns.addWidget(self.btn_clear_run)

        self.btn_assign = QPushButton("Assign selected run(s)…")
        self.btn_assign.clicked.connect(self.assign_selected_runs)
        run_btns.addWidget(self.btn_assign)

        self.btn_unassign = QPushButton("Unassign selected from selected experiment")
        self.btn_unassign.clicked.connect(self.unassign_selected_runs_from_selected_experiment)
        run_btns.addWidget(self.btn_unassign)
        runs_layout.addLayout(run_btns)

        self.btn_edit_runmeta = QPushButton("Edit metadata of selected run (one)")
        self.btn_edit_runmeta.clicked.connect(self.edit_single_run_metadata)
        runs_layout.addWidget(self.btn_edit_runmeta)

        left_layout.addWidget(runs_content)

        # Default fold state
        proj_header.setChecked(False)
        exp_header.setChecked(False)
        runs_header.setChecked(True)

        splitter.addWidget(left)
        left.setMinimumWidth(520)

        ########################################
        # RIGHT SIDE: Tabs
        ########################################
        right = QWidget()
        right_layout = QVBoxLayout(right)

        self.rightTabs = QTabWidget()
        right_layout.addWidget(self.rightTabs)

        # Visualization
        tab_viz = QWidget()
        mainLayout = QVBoxLayout(tab_viz)

        self.activeLabel = QLabel("Select run(s) in the Runs list.")
        mainLayout.addWidget(self.activeLabel)

        mainLayout.addWidget(QLabel("Select Variables:"))
        self.varSearch = QLineEdit()
        self.varSearch.setPlaceholderText("Search variables...")
        self.varSearch.textChanged.connect(self.filterVarList)
        mainLayout.addWidget(self.varSearch)

        self.varListWidget = QListWidget()
        self.varListWidget.itemChanged.connect(self.onVarItemChanged)
        mainLayout.addWidget(self.varListWidget)

        varBtns = QHBoxLayout()
        b = QPushButton("Select All")
        b.clicked.connect(self.selectAllVars)
        varBtns.addWidget(b)
        b = QPushButton("Clear")
        b.clicked.connect(self.clearVars)
        varBtns.addWidget(b)
        varBtns.addStretch()
        mainLayout.addLayout(varBtns)

        btnLayout = QHBoxLayout()
        self.btn_preview = QPushButton("Update Preview")
        self.btn_preview.clicked.connect(self.updatePreview)
        btnLayout.addWidget(self.btn_preview)

        self.btn_axis = QPushButton("Axis settings…")
        self.btn_axis.clicked.connect(self.openAxisSettings)
        btnLayout.addWidget(self.btn_axis)

        self.btn_full = QPushButton("Create Full Plot")
        self.btn_full.clicked.connect(self.createFullPlot)
        btnLayout.addWidget(self.btn_full)

        btnLayout.addStretch()
        mainLayout.addLayout(btnLayout)

        legendLayout = QHBoxLayout()
        self.showLegendCheck = QCheckBox("Show legend")
        self.showLegendCheck.setChecked(True)

        self.legendOutsideCheck = QCheckBox("Place outside (left)")
        self.legendOutsideCheck.setChecked(False)

        self.showExperimentInLegendCheck = QCheckBox("Show experiment(s) in legend")
        self.showExperimentInLegendCheck.setChecked(False)

        self.highlightSelectedRunsCheck = QCheckBox("Highlight selected runs (from run list)")
        self.highlightSelectedRunsCheck.setChecked(True)

        legendLayout.addWidget(self.showLegendCheck)
        legendLayout.addWidget(self.legendOutsideCheck)
        legendLayout.addWidget(self.showExperimentInLegendCheck)
        legendLayout.addWidget(self.highlightSelectedRunsCheck)
        legendLayout.addStretch()
        mainLayout.addLayout(legendLayout)

        self.fig, self.ax = plt.subplots(figsize=(10, 6))
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        mainLayout.addWidget(self.canvas)

        self.rightTabs.addTab(tab_viz, "Visualization")

        # Placeholders
        tab_calc = QWidget()
        lc = QVBoxLayout(tab_calc)
        lc.addWidget(QLabel("Calculations (coming soon): growth rates, glucose consumption, OUR, etc."))
        lc.addStretch()
        self.rightTabs.addTab(tab_calc, "Calculations")

        tab_stats = QWidget()
        ls = QVBoxLayout(tab_stats)
        ls.addWidget(QLabel("Statistics (coming soon): comparisons, tests, regressions, etc."))
        ls.addStretch()
        self.rightTabs.addTab(tab_stats, "Statistics")

        splitter.addWidget(right)
        splitter.setStretchFactor(1, 1)
        self.setLayout(root)

    ############################################
    # Projects / Experiments
    ############################################
    def refresh_projects(self):
        self.projectList.clear()
        include_archived = bool(getattr(self, "showArchivedProjectsCheck", None) and self.showArchivedProjectsCheck.isChecked())
        projects = self.storage.list_projects(include_archived=include_archived)
        default_pid = self.storage.get_default_project()

        default_row = None
        first_row = None

        for idx, row in enumerate(projects):
            pid, name, created_at, archived_at = row
            label = name
            if archived_at:
                label = f"{label}  (archived)"
            if default_pid and pid == default_pid and not archived_at:
                label = f"{label}  ★"

            it = QListWidgetItem(label)
            it.setData(Qt.ItemDataRole.UserRole, pid)
            self.projectList.addItem(it)

            if first_row is None:
                first_row = idx
            if default_pid and pid == default_pid:
                default_row = idx

        if self.projectList.count() > 0:
            if default_row is not None:
                self.projectList.setCurrentRow(default_row)
            elif self.current_project_id is None:
                self.projectList.setCurrentRow(first_row or 0)
        else:
            self.current_project_id = None
            self.projectSummaryLabel.setText("Selected project: —")
            self.current_experiment_id = None
            self.experimentSummaryLabel.setText("Selected experiment: —")
            self.expList.clear()
            self.runBrowser.clear()

    def on_project_selected(self):
        it = self.projectList.currentItem()
        if not it:
            self.current_project_id = None
            self.projectSummaryLabel.setText("Selected project: —")
            self.experimentSummaryLabel.setText("Selected experiment: —")
            self.expList.clear()
            self.runBrowser.clear()
            return

        self.current_project_id = it.data(Qt.ItemDataRole.UserRole)
        self.projectSummaryLabel.setText(f"Selected project: {it.text()}")

        self.current_experiment_id = None
        self.experimentSummaryLabel.setText("Selected experiment: —")

        self.refresh_experiments()
        self.refresh_run_browser()
        self.schedule_refresh_plot_data()

    def create_project(self):
        name, ok = QInputDialog.getText(self, "New project", "Project name:")
        if not ok or not name.strip():
            return
        pid = self.storage.ensure_project(name.strip())
        self.refresh_projects()
        for i in range(self.projectList.count()):
            it = self.projectList.item(i)
            if it.data(Qt.ItemDataRole.UserRole) == pid:
                self.projectList.setCurrentItem(it)
                break

    def refresh_experiments(self):
        self.expList.clear()
        if not self.current_project_id:
            return

        q = (self.expSearch.text() or "").strip().lower()
        include_archived = bool(getattr(self, "showArchivedExperimentsCheck", None) and self.showArchivedExperimentsCheck.isChecked())

        rows = self.storage.list_experiments_for_project(self.current_project_id, include_archived=include_archived)
        for exp_id, name, created_at, notes, archived_at in rows:
            blob = f"{name} {notes} {created_at}".lower()
            if q and q not in blob:
                continue

            title = name + ("  (archived)" if archived_at else "")
            it = QListWidgetItem(f"{title}\n{created_at}")
            it.setData(Qt.ItemDataRole.UserRole, exp_id)
            self.expList.addItem(it)

    def on_experiment_selected(self):
        it = self.expList.currentItem()
        self.current_experiment_id = it.data(Qt.ItemDataRole.UserRole) if it else None

        if it:
            exp_name = it.text().splitlines()[0].strip()
            self.experimentSummaryLabel.setText(f"Selected experiment: {exp_name}")
        else:
            self.experimentSummaryLabel.setText("Selected experiment: —")

        self.refresh_run_browser()
        self.schedule_refresh_plot_data()

        if self.current_experiment_id:
            axis, _ = self.storage.load_settings(self.current_experiment_id)
            for k, v in (axis or {}).items():
                self.axis_settings.setdefault(k, v)

    ############################################
    # Import / append (with metadata reminder dialog)
    ############################################
    def _collect_processes_from_prepared(self, prepared: list[tuple[str, pd.DataFrame]]) -> list[str]:
        procs = set()
        for _, df in prepared:
            for p in df["Process"].dropna().astype(str).unique():
                procs.add(str(p))
        return sorted(procs)

    def _prefill_metadata_for_processes(self, processes: list[str]) -> dict[str, dict]:
        out = {}
        if not self.current_project_id:
            return out
        for p in processes:
            rid = self.storage.get_run_id_by_name(self.current_project_id, p)
            if rid:
                out[p] = self.storage.get_run_metadata(rid)
        return out

    def _prompt_metadata_for_import(self, processes: list[str], default_overwrite: bool):
        prefill = self._prefill_metadata_for_processes(processes)
        dlg = ImportRunMetadataDialog(self, processes, self.PROCESS_KEYS, prefill_by_run=prefill, default_overwrite=default_overwrite, choices_map=self._choices_map(), strain_suggestions=self._strain_suggestions())
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return None
        mapping, overwrite = dlg.get_result()

        any_filled = False
        for kv in mapping.values():
            for v in kv.values():
                if (v or "").strip():
                    any_filled = True
                    break
            if any_filled:
                break

        if not any_filled:
            resp = QMessageBox.question(
                self,
                "No metadata entered",
                "You did not enter any metadata.\n\nContinue anyway?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            )
            if resp != QMessageBox.StandardButton.Yes:
                return None

        return mapping, overwrite

    def _apply_metadata_mapping_to_project_runs(self, mapping: dict[str, dict], overwrite: bool):
        if not self.current_project_id:
            return
        for run_name, kv in (mapping or {}).items():
            rid = self.storage.get_run_id_by_name(self.current_project_id, run_name)
            if rid:
                self.storage.set_run_metadata(rid, kv, overwrite=overwrite)

    def import_new_experiment(self):
        if not self.current_project_id:
            QMessageBox.information(self, "No project", "Select or create a project first.")
            return

        files, _ = QFileDialog.getOpenFileNames(self, "Select CSV File(s)", "", "CSV Files (*.csv);;All Files (*)")
        if not files:
            return

        name, ok = QInputDialog.getText(self, "Experiment name", "Name this experiment:")
        if not ok or not name.strip():
            return
        notes, _ = QInputDialog.getText(self, "Experiment notes (optional)", "Notes:", text="")

        prepared = []
        errors = []
        for f in files:
            try:
                raw = read_csv_smart(f)
                df = prepare_df(raw, filename_hint=f)
                prepared.append((f, df))
            except Exception as e:
                errors.append(f"{f}: {e}\n")

        if errors:
            QMessageBox.warning(self, "Import warnings", "".join(errors))
        if not prepared:
            return

        processes = self._collect_processes_from_prepared(prepared)
        meta_res = self._prompt_metadata_for_import(processes, default_overwrite=True)
        if meta_res is None:
            return
        meta_mapping, overwrite = meta_res

        exp_id = self.storage.create_experiment(self.current_project_id, name.strip(), notes or "")

        try:
            result = self.storage.import_prepared_files_into_experiment(exp_id, self.current_project_id, prepared)
        except Exception as e:
            self.storage.delete_experiment(exp_id)
            QMessageBox.critical(self, "Import failed", str(e))
            return

        try:
            self._apply_metadata_mapping_to_project_runs(meta_mapping, overwrite=overwrite)
        except Exception as e:
            QMessageBox.warning(self, "Metadata warning", f"Import succeeded, but metadata could not be saved:\n{e}")

        all_vars = sorted(pd.concat([d[1] for d in prepared], ignore_index=True)["Base Variable"].dropna().astype(str).unique())
        axis_settings = {v: {"auto": True, "ymin": None, "ymax": None, "scale": "linear", "force0": False} for v in all_vars}
        self.storage.save_settings(exp_id, axis_settings, ui_state={})

        QMessageBox.information(
            self, "Import complete",
            "Experiment created.\n"
            f"Files imported: {result['inserted_files']}\n"
            f"Skipped (already in this experiment): {result['skipped_files_same_experiment']}\n"
            f"Runs created: {result.get('created_runs', 0)}\n"
            f"Runs linked by name: {result.get('linked_runs', 0)}\n"
            f"Rows inserted: {result['inserted_rows']}\n"
            f"Skipped measurement blocks (file already applied to run): {result.get('skipped_measurements_due_to_run_file', 0)}\n"
        )

        self.refresh_experiments()
        self.refresh_run_browser()

    def append_to_selected_experiment(self):
        it = self.expList.currentItem()
        if not it:
            QMessageBox.information(self, "No selection", "Select an experiment first.")
            return
        exp_id = it.data(Qt.ItemDataRole.UserRole)

        files, _ = QFileDialog.getOpenFileNames(self, "Select CSV File(s) to append", "", "CSV Files (*.csv);;All Files (*)")
        if not files:
            return

        prepared = []
        errors = []
        for f in files:
            try:
                raw = read_csv_smart(f)
                df = prepare_df(raw, filename_hint=f)
                prepared.append((f, df))
            except Exception as e:
                errors.append(f"{f}: {e}\n")

        if errors:
            QMessageBox.warning(self, "Append warnings", "".join(errors))
        if not prepared:
            return

        processes = self._collect_processes_from_prepared(prepared)
        meta_res = self._prompt_metadata_for_import(processes, default_overwrite=False)
        if meta_res is None:
            return
        meta_mapping, overwrite = meta_res

        exp = self.storage.get_experiment(exp_id)
        if not exp:
            return
        project_id = exp[1]

        try:
            result = self.storage.import_prepared_files_into_experiment(exp_id, project_id, prepared)
        except Exception as e:
            QMessageBox.critical(self, "Append failed", str(e))
            return

        try:
            self._apply_metadata_mapping_to_project_runs(meta_mapping, overwrite=overwrite)
        except Exception as e:
            QMessageBox.warning(self, "Metadata warning", f"Append succeeded, but metadata could not be saved:\n{e}")

        axis, _ = self.storage.load_settings(exp_id)
        all_vars = sorted(pd.concat([d[1] for d in prepared], ignore_index=True)["Base Variable"].dropna().astype(str).unique())
        for v in all_vars:
            axis.setdefault(v, {"auto": True, "ymin": None, "ymax": None, "scale": "linear", "force0": False})
        self.storage.save_settings(exp_id, axis, ui_state={})

        QMessageBox.information(
            self, "Append complete",
            f"Files imported: {result['inserted_files']}\n"
            f"Skipped (already in this experiment): {result['skipped_files_same_experiment']}\n"
            f"Runs created: {result.get('created_runs', 0)}\n"
            f"Runs linked by name: {result.get('linked_runs', 0)}\n"
            f"Rows inserted: {result['inserted_rows']}\n"
            f"Skipped measurement blocks (file already applied to run): {result.get('skipped_measurements_due_to_run_file', 0)}\n"
        )

        self.refresh_run_browser()
        self.schedule_refresh_plot_data()

    ############################################
    # Edit / delete experiment
    ############################################
    def edit_experiment(self):
        it = self.expList.currentItem()
        if not it:
            QMessageBox.information(self, "No selection", "Select an experiment first.")
            return
        exp_id = it.data(Qt.ItemDataRole.UserRole)
        row = self.storage.get_experiment(exp_id)
        if not row:
            return
        _, _, name, _, notes = row

        dlg = ExperimentMetadataDialog(self, name, notes)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            new_name, new_notes = dlg.get_result()
        except ValueError as e:
            QMessageBox.warning(self, "Invalid", str(e))
            return

        self.storage.update_experiment(exp_id, new_name, new_notes)
        self.refresh_experiments()
        self.refresh_run_browser()

    def delete_experiment(self):
        it = self.expList.currentItem()
        if not it:
            return
        exp_id = it.data(Qt.ItemDataRole.UserRole)
        resp = QMessageBox.question(
            self, "Delete experiment",
            "Delete selected experiment?\nRuns and measurements are NOT deleted (they may belong to other experiments).",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        if resp != QMessageBox.StandardButton.Yes:
            return

        self.storage.delete_experiment(exp_id)
        self.current_experiment_id = None
        self.experimentSummaryLabel.setText("Selected experiment: —")
        self.refresh_experiments()
        self.refresh_run_browser()
        self.schedule_refresh_plot_data()

    ############################################
    # Runs list (metadata-aware search + tooltip "what matched")
    ############################################
    def refresh_run_browser(self):
        """
        - Empty search box: show runs of selected experiment only
        - Non-empty search box: search across project (run name, exp name(s), metadata)
        Tooltip shows what matched.
        """
        self.runBrowser.blockSignals(True)
        self.runBrowser.clear()
        self.run_map.clear()

        if not self.current_project_id:
            self.runBrowser.blockSignals(False)
            return

        q = (self.runSearch.text() or "").strip()

        if q:
            rows = self.storage.search_runs_in_project(self.current_project_id, q, limit=700)
            # rows: (run_id, run_name, exp_names, match_info)
            for run_id, run_name, exp_names, match_info in rows:
                prefix = "★ " if hasattr(self, "pinned_highlight_run_ids") and run_id in self.pinned_highlight_run_ids else ""
                label = f"{prefix}{run_name} (in: {exp_names})" if exp_names else f"{prefix}{run_name}"
                it = QListWidgetItem(label)
                it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled)
                checked = self.run_check_state.get(run_id, False)
                it.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
                it.setData(Qt.ItemDataRole.UserRole, run_id)

                # NEW (point 1): show what matched
                tip = (match_info.strip() if match_info else "Matched by search.").strip()
                if hasattr(self, "pinned_highlight_run_ids") and run_id in self.pinned_highlight_run_ids:
                    tip = (tip + "★ Pinned highlight").strip()
                it.setToolTip(tip)

                self.runBrowser.addItem(it)
                self.run_map[run_id] = {"run_id": run_id, "run_name": run_name, "exp_names": exp_names, "match_info": match_info}

        else:
            if not self.current_experiment_id:
                self.runBrowser.blockSignals(False)
                return

            rows = self.storage.list_runs_for_experiment_with_memberships(self.current_experiment_id)
            for run_id, run_name, exp_names in rows:
                prefix = "★ " if hasattr(self, "pinned_highlight_run_ids") and run_id in self.pinned_highlight_run_ids else ""
                label = f"{prefix}{run_name} (in: {exp_names})" if exp_names else f"{prefix}{run_name}"
                it = QListWidgetItem(label)
                it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled)
                checked = self.run_check_state.get(run_id, False)
                it.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
                it.setData(Qt.ItemDataRole.UserRole, run_id)
                it.setToolTip("★ Pinned highlight" if hasattr(self, "pinned_highlight_run_ids") and run_id in self.pinned_highlight_run_ids else "")  # tooltipmal browsing
                self.runBrowser.addItem(it)
                self.run_map[run_id] = {"run_id": run_id, "run_name": run_name, "exp_names": exp_names, "match_info": ""}

        self.runBrowser.blockSignals(False)

    def on_run_item_changed(self, item: QListWidgetItem):
        run_id = item.data(Qt.ItemDataRole.UserRole)
        self.run_check_state[run_id] = (item.checkState() == Qt.CheckState.Checked)
        self.schedule_refresh_plot_data()

    def schedule_refresh_plot_data(self, delay_ms: int = 150):
        self._refresh_timer.start(delay_ms)

    def clear_run_selection(self):
        self.run_check_state.clear()
        for i in range(self.runBrowser.count()):
            it = self.runBrowser.item(i)
            it.setCheckState(Qt.CheckState.Unchecked)
        self.schedule_refresh_plot_data(0)

    def _selected_run_ids(self) -> list[str]:
        return sorted([rid for rid, chk in self.run_check_state.items() if chk])

    ############################################
    # Context menu + assign/unassign + metadata
    ############################################
    def open_run_context_menu(self, pos: QPoint):
        item = self.runBrowser.itemAt(pos)
        if item is None:
            return
        run_id = item.data(Qt.ItemDataRole.UserRole)

        menu = QMenu(self)
        act_select_only = menu.addAction("Select only this run")
        act_clear = menu.addAction("Clear selection")
        menu.addSeparator()
        act_pin = menu.addAction("Pin highlight ★" if run_id not in getattr(self, "pinned_highlight_run_ids", set()) else "Unpin highlight ★")
        act_clear_pins = menu.addAction("Clear all pinned highlights")
        act_assign = menu.addAction("Assign selected run(s) to experiment(s)…")
        act_unassign = menu.addAction("Unassign selected run(s) from selected experiment")
        menu.addSeparator()
        act_meta = menu.addAction("Edit metadata (this run)")
        menu.addSeparator()
        act_copy_name = menu.addAction("Copy run name")
        act_copy_id = menu.addAction("Copy run id")

        action = menu.exec(self.runBrowser.mapToGlobal(pos))
        if action is None:
            return

        if action == act_select_only:
            self.run_check_state = {run_id: True}
            for i in range(self.runBrowser.count()):
                it = self.runBrowser.item(i)
                rid = it.data(Qt.ItemDataRole.UserRole)
                it.setCheckState(Qt.CheckState.Checked if rid == run_id else Qt.CheckState.Unchecked)
            self.schedule_refresh_plot_data(0)

        elif action == act_clear:
            self.clear_run_selection()

        elif action == act_pin:
            self.toggle_pinned_highlight(run_id)

        elif action == act_clear_pins:
            self.clear_pinned_highlights()
        elif action == act_assign:
            self.assign_selected_runs()

        elif action == act_unassign:
            self.unassign_selected_runs_from_selected_experiment()

        elif action == act_meta:
            self.edit_run_metadata_for_run_id(run_id)

        elif action == act_copy_name:
            row = self.storage.con.execute("SELECT name FROM runs WHERE id=?;", (run_id,)).fetchone()
            name = row[0] if row else ""
            QApplication.clipboard().setText(name)

        elif action == act_copy_id:
            QApplication.clipboard().setText(run_id)


    def toggle_pinned_highlight(self, run_id: str):
        if not run_id:
            return
        if not hasattr(self, "pinned_highlight_run_ids"):
            self.pinned_highlight_run_ids = set()

        if run_id in self.pinned_highlight_run_ids:
            self.pinned_highlight_run_ids.remove(run_id)
        else:
            self.pinned_highlight_run_ids.add(run_id)

        # Update list labels (★) and redraw plot
        self.refresh_run_browser()
        self.schedule_refresh_plot_data(0)

    def clear_pinned_highlights(self):
        if hasattr(self, "pinned_highlight_run_ids"):
            self.pinned_highlight_run_ids.clear()
        self.refresh_run_browser()
        self.schedule_refresh_plot_data(0)

    def assign_selected_runs(self):
        if not self.current_project_id:
            return
        run_ids = self._selected_run_ids()
        if not run_ids:
            QMessageBox.information(self, "No runs selected", "Select one or more runs first.")
            return

        exps = self.storage.list_experiments_for_project(self.current_project_id)
        experiments = [(eid, name) for eid, name, _, _ in exps]
        if not experiments:
            QMessageBox.information(self, "No experiments", "Create an experiment first.")
            return

        dlg = ExperimentPickerDialog(self, experiments, title="Assign selected runs to experiments")
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        target_ids = dlg.selected_experiment_ids()
        if not target_ids:
            return

        for exp_id in target_ids:
            for rid in run_ids:
                self.storage.assign_run_to_experiment(exp_id, rid)

        self.refresh_run_browser()

    def unassign_selected_runs_from_selected_experiment(self):
        if not self.current_experiment_id:
            QMessageBox.information(self, "No experiment selected", "Select an experiment first.")
            return
        run_ids = self._selected_run_ids()
        if not run_ids:
            QMessageBox.information(self, "No runs selected", "Select one or more runs first.")
            return

        for rid in run_ids:
            self.storage.unassign_run_from_experiment(self.current_experiment_id, rid)

        self.refresh_run_browser()

    def edit_single_run_metadata(self):
        run_ids = self._selected_run_ids()
        if len(run_ids) != 1:
            QMessageBox.information(self, "Select exactly one", "Select exactly one run to edit its metadata.")
            return
        self.edit_run_metadata_for_run_id(run_ids[0])

    def edit_run_metadata_for_run_id(self, run_id: str):
        row = self.storage.con.execute("SELECT name FROM runs WHERE id=?;", (run_id,)).fetchone()
        run_name = row[0] if row else run_id
        existing = self.storage.get_run_metadata(run_id)

        dlg = RunMetadataDialog(self, run_name, self.PROCESS_KEYS, existing, choices_map=self._choices_map(), strain_suggestions=self._strain_suggestions())
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        new_kv = dlg.get_result()
        self.storage.set_run_metadata(run_id, new_kv, overwrite=True)
        self.refresh_run_browser()

    ############################################
    # Variables / plotting
    ############################################
    def refresh_plot_data(self):
        run_ids = self._selected_run_ids()
        if not run_ids:
            self.data_df = None
            self.activeLabel.setText("Select run(s) in the Runs list.")
            self.varListWidget.blockSignals(True)
            self.varListWidget.clear()
            self.var_check_state.clear()
            self.varListWidget.blockSignals(False)
            self.fig.clf()
            self.canvas.draw()
            return

        self.data_df = self.storage.load_measurements_for_runs(run_ids)

        if len(run_ids) == 1 and self.data_df is not None and not self.data_df.empty:
            run_name = self.data_df["RunName"].iloc[0]
            exp_names = self.data_df["ExperimentNames"].iloc[0]
            self.activeLabel.setText(f"Selected: {run_name} (in: {exp_names})" if exp_names else f"Selected: {run_name}")
        else:
            self.activeLabel.setText(f"Selected {len(run_ids)} runs (comparison)")

        prev = dict(self.var_check_state)
        self.varListWidget.blockSignals(True)
        self.varListWidget.clear()
        self.var_check_state.clear()

        if self.data_df is not None and not self.data_df.empty:
            vars_ = sorted(self.data_df["Base Variable"].dropna().astype(str).unique())
            for v in vars_:
                it = QListWidgetItem(v)
                it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                checked = prev.get(v, False)
                it.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
                self.varListWidget.addItem(it)
                self.var_check_state[v] = checked
                self.axis_settings.setdefault(v, {"auto": True, "ymin": None, "ymax": None, "scale": "linear", "force0": False})

        self.varListWidget.blockSignals(False)

    def filterVarList(self):
        txt = (self.varSearch.text() or "").lower()
        for i in range(self.varListWidget.count()):
            item = self.varListWidget.item(i)
            item.setHidden(txt not in item.text().lower())

    def onVarItemChanged(self, item: QListWidgetItem):
        self.var_check_state[item.text()] = (item.checkState() == Qt.CheckState.Checked)

    def selectAllVars(self):
        for i in range(self.varListWidget.count()):
            item = self.varListWidget.item(i)
            item.setCheckState(Qt.CheckState.Checked)
            self.var_check_state[item.text()] = True

    def clearVars(self):
        for i in range(self.varListWidget.count()):
            item = self.varListWidget.item(i)
            item.setCheckState(Qt.CheckState.Unchecked)
            self.var_check_state[item.text()] = False

    def openAxisSettings(self):
        if self.data_df is None or self.data_df.empty:
            QMessageBox.information(self, "No data", "Select run(s) first.")
            return

        sel_vars = sorted(v for v, chk in self.var_check_state.items() if chk)
        vars_for_dialog = sel_vars if sel_vars else sorted(self.data_df["Base Variable"].dropna().astype(str).unique())

        for v in vars_for_dialog:
            self.axis_settings.setdefault(v, {"auto": True, "ymin": None, "ymax": None, "scale": "linear", "force0": False})

        dlg = AxisSettingsDialog(self, vars_for_dialog, self.axis_settings)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            try:
                new_settings = dlg.get_settings()
            except ValueError as e:
                QMessageBox.warning(self, "Invalid axis settings", str(e))
                return
            self.axis_settings.update(new_settings)

            if self.current_experiment_id:
                axis, _ = self.storage.load_settings(self.current_experiment_id)
                axis.update(self.axis_settings)
                self.storage.save_settings(self.current_experiment_id, axis, ui_state={})

    def plotSelectedData(self):
        if self.data_df is None or self.data_df.empty:
            return None

        sel_vars = sorted(v for v, chk in self.var_check_state.items() if chk)
        if not sel_vars:
            return None

        run_ids = self._selected_run_ids()
        if not run_ids:
            return None

        # Highlighting:
        # - Checked runs = plotted
        # - Selected run(s) in the run list = highlighted (others are faded)
        # - If nothing is selected, we also treat the *current* run (clicked item) as highlighted
        highlight_enabled = bool(getattr(self, "highlightSelectedRunsCheck", None) and self.highlightSelectedRunsCheck.isChecked())

        highlighted: set[str] = set()
        if highlight_enabled and hasattr(self, "runBrowser"):
            # 1) multi-selection (Ctrl/Shift)
            for it in self.runBrowser.selectedItems():
                rid = it.data(Qt.ItemDataRole.UserRole)
                if rid:
                    highlighted.add(rid)
            # Include pinned highlights (right-click ★)
            if hasattr(self, "pinned_highlight_run_ids"):
                highlighted |= set(self.pinned_highlight_run_ids)

            # 2) fallback: current item (so simply clicking one run is enough)
            if not highlighted:
                it = self.runBrowser.currentItem()
                if it:
                    rid = it.data(Qt.ItemDataRole.UserRole)
                    if rid:
                        highlighted.add(rid)

        # Fade others only if highlighting is enabled AND we have at least one highlighted run AND
        # we are plotting more than one run.
        fade_others = highlight_enabled and len(highlighted) > 0 and len(run_ids) > 1

        title_txt = f"Process {self.data_df['RunName'].iloc[0]}" if len(run_ids) == 1 else "Process comparison"

        cmap = plt.get_cmap("tab10")
        if len(run_ids) == 1:
            var_color_map = {v: cmap(i % cmap.N) for i, v in enumerate(sel_vars)}
            run_color_map = {}
        else:
            run_names = []
            for rid in run_ids:
                sub = self.data_df[self.data_df["RunId"] == rid]
                run_names.append(sub["RunName"].iloc[0] if not sub.empty else rid)
            run_color_map = {rn: cmap(i % cmap.N) for i, rn in enumerate(run_names)}
            var_color_map = {}

        online_style = lambda i: online_linestyles[i % len(online_linestyles)]
        offline_marker = lambda i: offline_markers[i % len(offline_markers)]

        fig = plt.figure(figsize=(10, 6))
        host = host_subplot(111, axes_class=AA.Axes)
        host.set_title(title_txt, fontsize=14, pad=12)

        left_margin = 0.15
        right_margin = 0.75
        if self.legendOutsideCheck.isChecked():
            left_margin = 0.30
        plt.subplots_adjust(left=left_margin, right=right_margin)

        parasite_axes = []
        for i in range(1, len(sel_vars)):
            par = host.twinx()
            offset = 60 * i
            new_ax = par.get_grid_helper().new_fixed_axis
            par.axis["right"] = new_ax(loc="right", axes=par, offset=(offset, 0))
            par.axis["right"].toggle(all=True)
            parasite_axes.append(par)
        axes = [host] + parasite_axes

        show_exp_in_legend = self.showExperimentInLegendCheck.isChecked()

        for i, var in enumerate(sel_vars):
            ax = axes[i]
            ax.set_ylabel(var, fontsize=12)
            if i == 0:
                ax.set_xlabel("Time [h]", fontsize=12)

            s = self.axis_settings.get(var, {"auto": True, "ymin": None, "ymax": None, "scale": "linear", "force0": False})
            scale = (s.get("scale") or "linear").lower()
            force0 = bool(s.get("force0", False))
            user_auto = bool(s.get("auto", True))
            user_ymin = s.get("ymin", None)
            user_ymax = s.get("ymax", None)
            ax.set_yscale(scale)

            ls = online_style(i)
            mk = offline_marker(i)

            offline_present = False
            min_pos = float("inf")

            for rid in run_ids:
                is_high = (rid in highlighted) if fade_others else True
                # Make the highlight *very* visible:
                alpha = 1.0 if is_high else 0.35
                lw = 2.4 if is_high else 1.4
                zorder = 5 if is_high else 2

                sub_run = self.data_df[(self.data_df["RunId"] == rid) & (self.data_df["Base Variable"] == var)]
                if sub_run.empty:
                    continue

                run_name = sub_run["RunName"].iloc[0]
                exp_names = sub_run["ExperimentNames"].iloc[0] if "ExperimentNames" in sub_run.columns else ""

                if len(run_ids) == 1:
                    color = var_color_map.get(var, "black")
                    label_txt = var
                else:
                    color = run_color_map.get(run_name, "black")
                    if show_exp_in_legend and exp_names:
                        label_txt = f"{var} - {exp_names} | {run_name}"
                    else:
                        label_txt = f"{var} - {run_name}"

                gave_label = False

                sub_on = sub_run[sub_run["Source"] == "online"].sort_values("Time [h]")
                if not sub_on.empty:
                    y = sub_on["Value"]
                    mask = y.notna() & (y != 0)
                    if mask.any():
                        pos = y[mask][y[mask] > 0]
                        if not pos.empty:
                            min_pos = min(min_pos, float(pos.min()))
                    ax.plot(sub_on["Time [h]"][mask], y[mask],
                            linestyle=ls, color=color, label=label_txt,
                            alpha=alpha, linewidth=lw, zorder=zorder)
                    gave_label = True

                sub_off = sub_run[sub_run["Source"] == "offline"].sort_values("Time [h]")
                if not sub_off.empty:
                    y2 = sub_off["Value"]
                    mask2 = y2.notna() & (y2 != 0)
                    if mask2.any():
                        offline_present = True
                        pos2 = y2[mask2][y2[mask2] > 0]
                        if not pos2.empty:
                            min_pos = min(min_pos, float(pos2.min()))
                    ax.plot(sub_off["Time [h]"][mask2], y2[mask2],
                            linestyle="--", marker=mk, color=color,
                            label=(label_txt if not gave_label else "_nolegend_"),
                            alpha=alpha, linewidth=lw, zorder=zorder)

            if not user_auto:
                bottom = user_ymin
                top = user_ymax

                if force0:
                    if scale == "log":
                        bottom = min_pos if min_pos != float("inf") else 1e-6
                    else:
                        bottom = 0.0

                if scale == "log" and bottom is not None and bottom <= 0:
                    bottom = min_pos if min_pos != float("inf") else 1e-6

                if bottom is not None or top is not None:
                    ax.set_ylim(bottom=bottom, top=top)
            else:
                if force0:
                    if scale == "log":
                        bottom = min_pos if min_pos != float("inf") else 1e-6
                        ax.set_ylim(bottom=bottom)
                    else:
                        ymin, ymax = ax.get_ylim()
                        if ymax <= 0:
                            ymax = 1
                        ax.set_ylim(bottom=0, top=ymax)
                else:
                    if offline_present and scale != "log":
                        ymin, ymax = ax.get_ylim()
                        if ymax <= 0:
                            ymax = 1
                        ax.set_ylim(bottom=0, top=ymax)

        handles, labels = host.get_legend_handles_labels()
        if handles and self.showLegendCheck.isChecked():
            if self.legendOutsideCheck.isChecked():
                host.legend(handles, labels, loc="upper right",
                            bbox_to_anchor=(-0.22, 1.0),
                            borderaxespad=0.0, frameon=True)
            else:
                host.legend(handles, labels, loc="best", frameon=True)

        return fig

    def updatePreview(self):
        fig = self.plotSelectedData()
        if fig is not None:
            self.fig.clf()
            self.fig = fig
            self.canvas.figure = self.fig
            self.canvas.draw()

    def createFullPlot(self):
        fig = self.plotSelectedData()
        if fig is not None:
            plt.close("all")
            fig.show()


def default_db_path(app_name="BioprocessDataBank"):
    if os.name == "nt":
        base = os.environ.get("APPDATA", os.path.expanduser("~"))
    else:
        base = os.path.expanduser("~")
    folder = os.path.join(base, app_name)
    return os.path.join(folder, "db.sqlite")


if __name__ == "__main__":
    app = QApplication(sys.argv)

    light_stylesheet = """
    QWidget {
        background-color: #2b2b2b;
        color: #dcdcdc;
    }
    QPushButton {
        background-color: #3c3f41;
        border: 1px solid #555555;
        border-radius: 4px;
        padding: 5px;
    }
    QPushButton:hover {
        background-color: #4c5052;
    }
    QLineEdit, QTableWidget, QListWidget {
        background-color: #3c3f41;
        color: #dcdcdc;
        border: 1px solid #555555;
    }
    QHeaderView::section {
        background-color: #3c3f41;
        color: #dcdcdc;
        padding: 4px;
        border: 1px solid #555555;
    }
    """
    app.setStyleSheet(light_stylesheet)

    store = Storage(default_db_path())
    window = DataBankApp(store)
    window.show()

    exit_code = app.exec()
    store.close()
    sys.exit(exit_code)