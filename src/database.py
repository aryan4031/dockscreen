"""Module 4A: SQLite job management, checkpointing, and resume support."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class JobDatabase:
    """Thread-safe SQLite store for screening jobs and checkpointed docking tasks."""

    def __init__(self, db_path: str | Path = "jobs/dockscreen.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    status TEXT NOT NULL,
                    protein_name TEXT NOT NULL,
                    ref_id TEXT,
                    ref_score REAL,
                    screening_mode TEXT NOT NULL,
                    total_uploaded INTEGER NOT NULL,
                    accepted_count INTEGER NOT NULL,
                    rejected_count INTEGER NOT NULL,
                    selected_count INTEGER NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS docking_tasks (
                    job_id TEXT NOT NULL,
                    mol_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    smiles TEXT NOT NULL,
                    mw REAL,
                    logp REAL,
                    hbd INTEGER,
                    hba INTEGER,
                    tpsa REAL,
                    rotatable_bonds INTEGER,
                    lipinski_violations INTEGER,
                    qed REAL,
                    similarity REAL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    docking_score REAL,
                    pose_path TEXT,
                    error_message TEXT,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (job_id, mol_id),
                    FOREIGN KEY (job_id) REFERENCES jobs(job_id)
                )
                """
            )
            conn.commit()

    def create_job(
        self,
        job_id: str,
        protein_name: str,
        ref_id: str | None,
        ref_score: float | None,
        screening_mode: str,
        total_uploaded: int,
        accepted_count: int,
        rejected_count: int,
        selected_count: int,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO jobs (
                    job_id, created_at, status, protein_name, ref_id, ref_score,
                    screening_mode, total_uploaded, accepted_count, rejected_count, selected_count
                ) VALUES (?, ?, 'running', ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    _utc_now(),
                    protein_name,
                    ref_id,
                    ref_score,
                    screening_mode,
                    total_uploaded,
                    accepted_count,
                    rejected_count,
                    selected_count,
                ),
            )
            conn.commit()

    def update_ref_score(self, job_id: str, ref_score: float) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE jobs SET ref_score = ? WHERE job_id = ?",
                (ref_score, job_id),
            )
            conn.commit()

    def mark_job_status(self, job_id: str, status: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE jobs SET status = ? WHERE job_id = ?",
                (status, job_id),
            )
            conn.commit()

    def register_docking_tasks(self, job_id: str, selected_df: pd.DataFrame) -> None:
        """Insert selected candidates as pending docking tasks (idempotent for resume)."""
        if selected_df.empty:
            return
        now = _utc_now()
        rows = []
        for _, row in selected_df.iterrows():
            rows.append(
                (
                    job_id,
                    str(row["mol_id"]),
                    str(row.get("name", row["mol_id"])),
                    str(row["smiles"]),
                    float(row.get("mw", 0.0)),
                    float(row.get("logp", 0.0)),
                    int(row.get("hbd", 0)),
                    int(row.get("hba", 0)),
                    float(row.get("tpsa", 0.0)),
                    int(row.get("rotatable_bonds", 0)),
                    int(row.get("lipinski_violations", 0)),
                    float(row.get("qed", 0.0)),
                    float(row.get("similarity", 0.0)),
                    now,
                )
            )
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR IGNORE INTO docking_tasks (
                    job_id, mol_id, name, smiles, mw, logp, hbd, hba,
                    tpsa, rotatable_bonds, lipinski_violations, qed, similarity,
                    status, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)
                """,
                rows,
            )
            conn.commit()

    def get_pending_tasks(self, job_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT * FROM docking_tasks WHERE job_id = ? AND status = 'pending'",
                (job_id,),
            )
            return [dict(r) for r in cur.fetchall()]

    def update_task_result(
        self,
        job_id: str,
        mol_id: str,
        status: str,
        docking_score: float | None = None,
        pose_path: str | None = None,
        error_message: str | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE docking_tasks
                SET status = ?, docking_score = ?, pose_path = ?, error_message = ?, updated_at = ?
                WHERE job_id = ? AND mol_id = ?
                """,
                (status, docking_score, pose_path, error_message, _utc_now(), job_id, mol_id),
            )
            conn.commit()

    def get_job_progress(self, job_id: str) -> dict[str, int]:
        with self._connect() as conn:
            cur = conn.execute(
                """
                SELECT status, COUNT(*) AS cnt
                FROM docking_tasks
                WHERE job_id = ?
                GROUP BY status
                """,
                (job_id,),
            )
            counts = {"pending": 0, "success": 0, "failed": 0}
            for row in cur.fetchall():
                counts[row["status"]] = int(row["cnt"])
            counts["total"] = counts["pending"] + counts["success"] + counts["failed"]
            return counts

    def get_job_metadata(self, job_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            cur = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,))
            row = cur.fetchone()
            return dict(row) if row else None

    def get_all_results(self, job_id: str) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql_query(
                "SELECT * FROM docking_tasks WHERE job_id = ?",
                conn,
                params=(job_id,),
            )

    def list_jobs(self) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql_query(
                "SELECT * FROM jobs ORDER BY created_at DESC",
                conn,
            )
