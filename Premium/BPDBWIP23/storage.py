import os
import json
import uuid
import sqlite3
import pandas as pd
from datetime import datetime
from io_utils import sha256_file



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
    
    def runs_missing_metadata_in_project(
        self,
        project_id: str,
        required_keys: list[str],
        *,
        specific_key: str | None = None,
        limit: int = 800,
    ):
        """
        Returns run rows in a project where at least one required key is missing/empty.
        If specific_key is provided, only that key is checked.
        """
        keys = [specific_key] if specific_key else list(required_keys)
        keys = [str(k) for k in keys]

        # We treat missing as: no row OR value is NULL/empty/whitespace
        placeholders = ",".join(["?"] * len(keys))

        sql = f"""
        SELECT r.id, r.name
        FROM runs r
        WHERE r.project_id=?
        AND r.archived_at IS NULL
        AND EXISTS (
            SELECT 1
            FROM (
                SELECT ? AS run_id
            ) dummy
        )
        """

        # Build EXISTS conditions (one per key) and OR them
        ors = []
        params = [project_id]
        for k in keys:
            ors.append(
                """
                NOT EXISTS (
                    SELECT 1 FROM run_metadata m
                    WHERE m.run_id = r.id AND m.key = ? AND TRIM(COALESCE(m.value,'')) <> ''
                )
                """
            )
            params.append(k)

        sql = f"""
        SELECT r.id, r.name
        FROM runs r
        WHERE r.project_id=?
        AND ({" OR ".join(ors)})
        ORDER BY r.name COLLATE NOCASE
        LIMIT ?;
        """
        params.append(int(limit))

        return self.con.execute(sql, tuple(params)).fetchall()

    def missing_required_metadata_for_run(self, run_id: str, required_keys: list[str]) -> list[str]:
        present = {
            row[0]
            for row in self.con.execute(
                """
                SELECT key
                FROM run_metadata
                WHERE run_id=? AND TRIM(COALESCE(value,'')) <> '';
                """,
                (run_id,),
            ).fetchall()
        }
        return [k for k in required_keys if k not in present]
   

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


    # ---------------- Hard delete helpers (Admin mode) ----------------

    def delete_runs(self, run_ids: list[str]):
        """Hard-delete runs (processes) and ALL associated data.

        This removes:
          - measurements
          - run_metadata
          - run_files
          - experiment_runs memberships
          - runs

        NOTE: This is destructive and intended to be guarded by an admin-only UI.
        """
        run_ids = [str(r) for r in (run_ids or []) if str(r).strip()]
        if not run_ids:
            return

        cur = self.con.cursor()
        cur.execute("BEGIN;")
        try:
            ph = ",".join(["?"] * len(run_ids))
            cur.execute(f"DELETE FROM measurements WHERE run_id IN ({ph});", tuple(run_ids))
            cur.execute(f"DELETE FROM run_metadata WHERE run_id IN ({ph});", tuple(run_ids))
            cur.execute(f"DELETE FROM run_files WHERE run_id IN ({ph});", tuple(run_ids))
            cur.execute(f"DELETE FROM experiment_runs WHERE run_id IN ({ph});", tuple(run_ids))
            cur.execute(f"DELETE FROM runs WHERE id IN ({ph});", tuple(run_ids))
            self.con.commit()
        except Exception:
            self.con.rollback()
            raise


    def delete_variable_from_runs(
        self,
        run_ids: list[str],
        variable: str,
        *,
        scope: str = "all",
    ):
        """Hard-delete a variable's measurements for selected runs.

        scope:
          - "all": delete all sources
          - "raw": delete only non-calculated (source NOT LIKE 'calc:%')
          - "calc": delete only calculated (source LIKE 'calc:%')
        """
        run_ids = [str(r) for r in (run_ids or []) if str(r).strip()]
        variable = str(variable or "").strip()
        scope = str(scope or "all").strip().lower()

        if not run_ids or not variable:
            return

        cur = self.con.cursor()
        cur.execute("BEGIN;")
        try:
            ph = ",".join(["?"] * len(run_ids))
            params = list(run_ids)
            params.append(variable)

            where = f"run_id IN ({ph}) AND variable = ?"
            if scope == "raw":
                where += " AND source NOT LIKE 'calc:%'"
            elif scope == "calc":
                where += " AND source LIKE 'calc:%'"

            cur.execute(f"DELETE FROM measurements WHERE {where};", tuple(params))
            self.con.commit()
        except Exception:
            self.con.rollback()
            raise



    def delete_variables_from_runs(
        self,
        run_ids: list[str],
        variables: list[str],
        *,
        scope: str = "all",
    ):
        """Hard-delete multiple variables' measurements for selected runs.

        This is a bulk version of delete_variable_from_runs.

        scope:
          - "all": delete all sources
          - "raw": delete only non-calculated (source NOT LIKE 'calc:%')
          - "calc": delete only calculated (source LIKE 'calc:%')
        """
        run_ids = [str(r) for r in (run_ids or []) if str(r).strip()]
        variables = [str(v).strip() for v in (variables or []) if str(v).strip()]
        scope = str(scope or "all").strip().lower()

        if not run_ids or not variables:
            return

        cur = self.con.cursor()
        cur.execute("BEGIN;")
        try:
            ph_runs = ",".join(["?"] * len(run_ids))
            ph_vars = ",".join(["?"] * len(variables))
            params = list(run_ids) + list(variables)

            where = f"run_id IN ({ph_runs}) AND variable IN ({ph_vars})"
            if scope == "raw":
                where += " AND source NOT LIKE 'calc:%'"
            elif scope == "calc":
                where += " AND source LIKE 'calc:%'"

            cur.execute(f"DELETE FROM measurements WHERE {where};", tuple(params))
            self.con.commit()
        except Exception:
            self.con.rollback()
            raise


    
    def delete_experiments(self, experiment_ids: list[str]):
        """Hard-delete experiments and (hierarchically) everything below them.

        Hierarchy rules implemented:
          - Deleting an experiment removes the experiment itself, its settings, and file records.
          - Runs are deleted ONLY if their *origin* (initial import) experiment is being deleted.
            If a run is assigned to multiple experiments, deleting a *non-origin* experiment will
            only unlink that membership, not delete the run.
          - Deleting a run removes all its variables/measurements (handled by delete_runs logic).

        Origin experiment definition:
          - For a given run, the origin is the experiment_id of the earliest imported file linked
            to that run (MIN(files.imported_at)) via run_files → files.
        """
        experiment_ids = [str(e) for e in (experiment_ids or []) if str(e).strip()]
        if not experiment_ids:
            return

        cur = self.con.cursor()
        cur.execute("BEGIN;")
        try:
            ph_exp = ",".join(["?"] * len(experiment_ids))

            # --- Determine runs whose ORIGIN experiment is being deleted ---
            # Note: files.imported_at is stored as ISO text; MIN() works lexicographically for ISO timestamps.
            origin_run_rows = cur.execute(
                f"""
                SELECT DISTINCT rf.run_id
                FROM run_files rf
                JOIN files f ON f.file_sha256 = rf.file_sha256
                WHERE f.experiment_id IN ({ph_exp})
                  AND f.imported_at = (
                        SELECT MIN(f2.imported_at)
                        FROM run_files rf2
                        JOIN files f2 ON f2.file_sha256 = rf2.file_sha256
                        WHERE rf2.run_id = rf.run_id
                  );
                """,
                tuple(experiment_ids),
            ).fetchall()
            origin_run_ids = [r[0] for r in origin_run_rows]

            # --- Collect file shas for these experiments (for cleanup of run_files) ---
            sha_rows = cur.execute(
                f"SELECT DISTINCT file_sha256 FROM files WHERE experiment_id IN ({ph_exp});",
                tuple(experiment_ids),
            ).fetchall()
            exp_shas = [r[0] for r in sha_rows]

            # --- Unlink experiment memberships and delete experiment-related tables ---
            cur.execute(f"DELETE FROM experiment_runs WHERE experiment_id IN ({ph_exp});", tuple(experiment_ids))
            cur.execute(f"DELETE FROM experiment_settings WHERE experiment_id IN ({ph_exp});", tuple(experiment_ids))
            cur.execute(f"DELETE FROM files WHERE experiment_id IN ({ph_exp});", tuple(experiment_ids))
            cur.execute(f"DELETE FROM experiments WHERE id IN ({ph_exp});", tuple(experiment_ids))

            # --- Clean up run_files rows that reference deleted shas that no longer exist anywhere ---
            if exp_shas:
                ph_sha = ",".join(["?"] * len(exp_shas))
                cur.execute(
                    f"""
                    DELETE FROM run_files
                    WHERE file_sha256 IN ({ph_sha})
                      AND NOT EXISTS (SELECT 1 FROM files f WHERE f.file_sha256 = run_files.file_sha256);
                    """,
                    tuple(exp_shas),
                )

            # --- Delete origin runs (and therefore all variables/measurements) ---
            if origin_run_ids:
                ph_run = ",".join(["?"] * len(origin_run_ids))
                cur.execute(f"DELETE FROM measurements WHERE run_id IN ({ph_run});", tuple(origin_run_ids))
                cur.execute(f"DELETE FROM run_metadata WHERE run_id IN ({ph_run});", tuple(origin_run_ids))
                cur.execute(f"DELETE FROM run_files WHERE run_id IN ({ph_run});", tuple(origin_run_ids))
                cur.execute(f"DELETE FROM experiment_runs WHERE run_id IN ({ph_run});", tuple(origin_run_ids))
                cur.execute(f"DELETE FROM runs WHERE id IN ({ph_run});", tuple(origin_run_ids))

            self.con.commit()
        except Exception:
            self.con.rollback()
            raise



    def delete_projects(self, project_ids: list[str]):
        """Hard-delete projects and ALL associated data.

        Equivalent to calling delete_project() for each project, but executed as one
        transaction for safety/consistency.
        """
        project_ids = [str(p) for p in (project_ids or []) if str(p).strip()]
        if not project_ids:
            return

        cur = self.con.cursor()
        cur.execute("BEGIN;")
        try:
            # If any deleted project is default -> clear it
            default_row = cur.execute(
                "SELECT value FROM app_settings WHERE key='default_project_id';"
            ).fetchone()
            if default_row and default_row[0] in set(project_ids):
                cur.execute("DELETE FROM app_settings WHERE key='default_project_id';")

            ph_proj = ",".join(["?"] * len(project_ids))

            # Collect experiment IDs and run IDs across these projects
            exp_ids = [r[0] for r in cur.execute(
                f"SELECT id FROM experiments WHERE project_id IN ({ph_proj});", tuple(project_ids)
            ).fetchall()]

            run_ids = [r[0] for r in cur.execute(
                f"SELECT id FROM runs WHERE project_id IN ({ph_proj});", tuple(project_ids)
            ).fetchall()]

            if exp_ids:
                ph = ",".join(["?"] * len(exp_ids))
                cur.execute(f"DELETE FROM experiment_runs WHERE experiment_id IN ({ph});", tuple(exp_ids))
                cur.execute(f"DELETE FROM experiment_settings WHERE experiment_id IN ({ph});", tuple(exp_ids))
                cur.execute(f"DELETE FROM files WHERE experiment_id IN ({ph});", tuple(exp_ids))
                cur.execute(f"DELETE FROM experiments WHERE id IN ({ph});", tuple(exp_ids))

            if run_ids:
                ph = ",".join(["?"] * len(run_ids))
                cur.execute(f"DELETE FROM measurements WHERE run_id IN ({ph});", tuple(run_ids))
                cur.execute(f"DELETE FROM run_metadata WHERE run_id IN ({ph});", tuple(run_ids))
                cur.execute(f"DELETE FROM run_files WHERE run_id IN ({ph});", tuple(run_ids))
                cur.execute(f"DELETE FROM experiment_runs WHERE run_id IN ({ph});", tuple(run_ids))
                cur.execute(f"DELETE FROM runs WHERE id IN ({ph});", tuple(run_ids))

            # Finally delete the projects themselves
            cur.execute(f"DELETE FROM projects WHERE id IN ({ph_proj});", tuple(project_ids))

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
    def get_run_metadata(self, run_id: str) -> dict:
        rows = self.con.execute(
            "SELECT key, COALESCE(value,'') FROM run_metadata WHERE run_id=?;",
            (run_id,)
        ).fetchall()
        return {k: (v or "") for k, v in rows}

    def distinct_run_metadata_values_in_project(self, project_id: str, key: str) -> list[str]:
        """Return distinct non-empty metadata values for a key within a project (used for autocomplete)."""
        rows = self.con.execute(
            """
            SELECT DISTINCT COALESCE(m.value,'') AS v
            FROM run_metadata m
            JOIN runs r ON r.id = m.run_id
            WHERE r.project_id=? AND m.key=? AND COALESCE(m.value,'') <> ''
            ORDER BY v COLLATE NOCASE;
            """,
            (project_id, str(key)),
        ).fetchall()
        return [r[0] for r in rows if r and r[0] is not None]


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
    def get_variables_for_runs(self, run_ids: list[str]) -> list[str]:
        """Return distinct measurement variable names for the given runs.

        This is intentionally much cheaper than loading all measurements and is
        used to populate the variable checklist UI.
        """
        if not run_ids:
            return []

        placeholders = ",".join(["?"] * len(run_ids))
        rows = self.con.execute(
            f"""
            SELECT DISTINCT m.variable
            FROM measurements m
            WHERE m.run_id IN ({placeholders})
              AND COALESCE(m.variable, '') <> ''
            ORDER BY m.variable COLLATE NOCASE;
            """,
            tuple(run_ids),
        ).fetchall()
        return [r[0] for r in rows if r and r[0] is not None]

    
    def add_measurements(self, df: pd.DataFrame, *, overwrite: bool = True):
        """Insert measurements (long format) into DB.

        Expected columns: run_id, source, time_h, variable, value
        If overwrite=True, existing rows with same (run_id, source, variable) are deleted first.
        """
        required = {"run_id","source","time_h","variable","value"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"add_measurements: missing columns {sorted(missing)}")
        if df.empty:
            return

        cur = self.con.cursor()
        self._ensure_measurements_schema(cur)

        # Ensure types
        ins = df[list(required)].copy()
        # SQLite likes plain python types
        ins["time_h"] = pd.to_numeric(ins["time_h"], errors="coerce")
        ins["value"] = pd.to_numeric(ins["value"], errors="coerce")

        if overwrite:
            # delete by run_id+source+variable
            triples = ins[["run_id","source","variable"]].drop_duplicates().itertuples(index=False, name=None)
            cur.executemany(
                "DELETE FROM measurements WHERE run_id=? AND source=? AND variable=?;",
                list(triples)
            )

        cur.executemany(
            "INSERT INTO measurements(run_id, source, time_h, variable, value) VALUES (?, ?, ?, ?, ?);",
            list(ins[["run_id","source","time_h","variable","value"]].itertuples(index=False, name=None))
        )
        self.con.commit()
    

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



    # ---------------- Export helpers ----------------
    def get_run_info_for_runs(self, run_ids: list[str]) -> pd.DataFrame:
        """Return basic run info incl. experiment membership names."""
        if not run_ids:
            return pd.DataFrame(columns=["RunId", "RunName", "ProjectId", "ExperimentNames"])
        placeholders = ",".join(["?"] * len(run_ids))
        df = pd.read_sql_query(
            f"""
            SELECT r.id AS RunId, r.name AS RunName, r.project_id AS ProjectId
            FROM runs r
            WHERE r.id IN ({placeholders});
            """,
            self.con,
            params=tuple(run_ids),
        )
        rows = self.con.execute(
            f"""
            SELECT er.run_id, e.name
            FROM experiment_runs er
            JOIN experiments e ON e.id = er.experiment_id
            WHERE er.run_id IN ({placeholders})
            ORDER BY e.name;
            """,
            tuple(run_ids),
        ).fetchall()
        exp_map: dict[str, list[str]] = {}
        for rid, ename in rows:
            exp_map.setdefault(rid, []).append(ename)
        df["ExperimentNames"] = df["RunId"].map(lambda rid: ", ".join(exp_map.get(rid, [])))
        return df

    def get_run_metadata_for_runs(self, run_ids: list[str]) -> pd.DataFrame:
        """Return run metadata key/value pairs for the given runs."""
        if not run_ids:
            return pd.DataFrame(columns=["RunId", "Key", "Value"])
        placeholders = ",".join(["?"] * len(run_ids))
        return pd.read_sql_query(
            f"""
            SELECT m.run_id AS RunId, m.key AS Key, m.value AS Value
            FROM run_metadata m
            WHERE m.run_id IN ({placeholders})
            ORDER BY m.run_id, m.key;
            """,
            self.con,
            params=tuple(run_ids),
        )


def default_db_path(app_name="BioprocessDataBank"):
    if os.name == "nt":
        base = os.environ.get("APPDATA", os.path.expanduser("~"))
    else:
        base = os.path.expanduser("~")
    folder = os.path.join(base, app_name)
    return os.path.join(folder, "db.sqlite")
