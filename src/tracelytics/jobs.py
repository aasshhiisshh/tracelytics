"""Durable job store: SQLite WAL, synchronous=FULL, transactional, leased."""
from __future__ import annotations

import json
import sqlite3
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


class JobState(str, Enum):
    CREATED = "CREATED"
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    CHECKPOINTING = "CHECKPOINTING"
    PAUSED = "PAUSED"
    INTERRUPTED = "INTERRUPTED"
    RECOVERING = "RECOVERING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


@dataclass
class Job:
    id: str
    input_path: str
    fingerprint: str
    file_size: int
    config_hash: str
    config_json: str = ""
    state: str = JobState.CREATED.value
    current_stage: str = ""
    last_committed_packet_number: int = 0
    last_committed_byte_offset: int = 0
    last_committed_batch_id: str = ""
    completed_segments: list[str] = field(default_factory=list)
    pending_segments: list[str] = field(default_factory=list)
    failed_segments: list[str] = field(default_factory=list)
    artifacts: list[str] = field(default_factory=list)
    checkpoint_timestamp: float = 0.0
    error: str = ""
    created_at: float = 0.0
    updated_at: float = 0.0
    total_batches: int = 0


def _now() -> float:
    return time.time()


class JobStore:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=FULL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS jobs(
              id TEXT PRIMARY KEY, input_path TEXT, fingerprint TEXT, file_size INTEGER,
              config_hash TEXT, config_json TEXT, state TEXT, current_stage TEXT,
              last_committed_packet_number INTEGER DEFAULT 0,
              last_committed_byte_offset INTEGER DEFAULT 0,
              last_committed_batch_id TEXT DEFAULT '',
              completed_segments TEXT DEFAULT '[]', pending_segments TEXT DEFAULT '[]',
              failed_segments TEXT DEFAULT '[]', artifacts TEXT DEFAULT '[]',
              checkpoint_timestamp REAL DEFAULT 0, error TEXT DEFAULT '',
              created_at REAL, updated_at REAL, total_batches INTEGER DEFAULT 0,
              lease_owner TEXT DEFAULT '', lease_expires REAL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS stage_batches(
              job_id TEXT, stage TEXT, batch_index INTEGER, batch_id TEXT UNIQUE,
              artifact_path TEXT, artifact_sha256 TEXT, record_count INTEGER DEFAULT 0,
              status TEXT DEFAULT 'COMMITTED', created_at REAL,
              PRIMARY KEY(job_id, stage, batch_index)
            );
            CREATE TABLE IF NOT EXISTS llm_tasks(
              id TEXT PRIMARY KEY, job_id TEXT, agent TEXT, provider TEXT, model TEXT,
              idempotency_key TEXT UNIQUE, input_refs TEXT DEFAULT '[]',
              prompt_version TEXT DEFAULT 'v1', prompt TEXT DEFAULT '',
              status TEXT DEFAULT 'CREATED', retry_count INTEGER DEFAULT 0,
              response TEXT DEFAULT '', usage_json TEXT DEFAULT '{}',
              duration_ms INTEGER DEFAULT 0, validation TEXT DEFAULT '',
              created_at REAL, updated_at REAL
            );
            CREATE TABLE IF NOT EXISTS artifacts(
              id TEXT PRIMARY KEY, job_id TEXT, stage TEXT, path TEXT, sha256 TEXT, kind TEXT,
              UNIQUE(job_id, stage, path)
            );
            CREATE TABLE IF NOT EXISTS findings(
              id TEXT PRIMARY KEY, job_id TEXT, stage TEXT, batch_id TEXT,
              content TEXT, content_hash TEXT,
              UNIQUE(job_id, content_hash)
            );
            """)

    # -- jobs ------------------------------------------------------------
    def create_job(self, input_path: str, fingerprint: str, file_size: int,
                   config_hash: str, config_json: str = "") -> Job:
        job = Job(id=f"job-{uuid.uuid4().hex[:12]}", input_path=input_path,
                  fingerprint=fingerprint, file_size=file_size, config_hash=config_hash,
                  config_json=config_json, state=JobState.CREATED.value,
                  created_at=_now(), updated_at=_now())
        with self._conn:
            self._conn.execute(
                "INSERT INTO jobs(id,input_path,fingerprint,file_size,config_hash,config_json,state,created_at,updated_at) "
                "VALUES(?,?,?,?,?,?,?,?,?)",
                (job.id, job.input_path, job.fingerprint, job.file_size, job.config_hash,
                 job.config_json, job.state, job.created_at, job.updated_at))
        return job

    def get_job(self, job_id: str) -> Job | None:
        row = self._conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        return self._row_to_job(row) if row else None

    def list_jobs(self) -> list[Job]:
        rows = self._conn.execute("SELECT * FROM jobs ORDER BY created_at").fetchall()
        return [self._row_to_job(r) for r in rows]

    @staticmethod
    def _row_to_job(r: sqlite3.Row) -> Job:
        return Job(
            id=r["id"], input_path=r["input_path"], fingerprint=r["fingerprint"],
            file_size=int(r["file_size"]), config_hash=r["config_hash"],
            config_json=r["config_json"] or "", state=r["state"],
            current_stage=r["current_stage"] or "",
            last_committed_packet_number=int(r["last_committed_packet_number"]),
            last_committed_byte_offset=int(r["last_committed_byte_offset"]),
            last_committed_batch_id=r["last_committed_batch_id"] or "",
            completed_segments=json.loads(r["completed_segments"] or "[]"),
            pending_segments=json.loads(r["pending_segments"] or "[]"),
            failed_segments=json.loads(r["failed_segments"] or "[]"),
            artifacts=json.loads(r["artifacts"] or "[]"),
            checkpoint_timestamp=float(r["checkpoint_timestamp"] or 0),
            error=r["error"] or "", created_at=float(r["created_at"] or 0),
            updated_at=float(r["updated_at"] or 0),
            total_batches=int(r["total_batches"] or 0),
        )

    def update_job(self, job: Job) -> None:
        job.updated_at = _now()
        with self._conn:
            self._conn.execute(
                """UPDATE jobs SET state=?, current_stage=?, last_committed_packet_number=?,
                   last_committed_byte_offset=?, last_committed_batch_id=?, completed_segments=?,
                   pending_segments=?, failed_segments=?, artifacts=?, checkpoint_timestamp=?,
                   error=?, config_hash=?, config_json=?, total_batches=?, updated_at=? WHERE id=?""",
                (job.state, job.current_stage, job.last_committed_packet_number,
                 job.last_committed_byte_offset, job.last_committed_batch_id,
                 json.dumps(job.completed_segments), json.dumps(job.pending_segments),
                 json.dumps(job.failed_segments), json.dumps(job.artifacts),
                 job.checkpoint_timestamp, job.error, job.config_hash, job.config_json,
                 job.total_batches, job.updated_at, job.id))

    def set_state(self, job_id: str, state: str, error: str = "") -> None:
        with self._conn:
            self._conn.execute("UPDATE jobs SET state=?, error=?, updated_at=? WHERE id=?",
                               (state, error, _now(), job_id))

    # -- leases (prevent duplicate workers on same job segment) ---------
    def acquire_lease(self, job_id: str, owner: str, ttl_seconds: float = 60.0) -> bool:
        now = _now()
        with self._conn:
            row = self._conn.execute("SELECT lease_owner, lease_expires FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is None:
                return False
            if row["lease_owner"] and row["lease_expires"] > now and row["lease_owner"] != owner:
                return False
            self._conn.execute("UPDATE jobs SET lease_owner=?, lease_expires=? WHERE id=?",
                               (owner, now + ttl_seconds, job_id))
            return True

    def release_lease(self, job_id: str, owner: str) -> None:
        with self._conn:
            self._conn.execute("UPDATE jobs SET lease_owner='', lease_expires=0 WHERE id=? AND lease_owner=?",
                               (job_id, owner))

    # -- stage batches ---------------------------------------------------
    def record_stage_batch(self, job_id: str, stage: str, batch_index: int, batch_id: str,
                           artifact_path: str, artifact_sha256: str, record_count: int) -> bool:
        """INSERT OR IGNORE; returns True if newly recorded, False if already present."""
        with self._conn:
            cur = self._conn.execute(
                "INSERT OR IGNORE INTO stage_batches(job_id,stage,batch_index,batch_id,artifact_path,artifact_sha256,record_count,created_at) "
                "VALUES(?,?,?,?,?,?,?,?)",
                (job_id, stage, batch_index, batch_id, artifact_path, artifact_sha256, record_count, _now()))
            return cur.rowcount == 1

    def is_batch_done(self, job_id: str, stage: str, batch_index: int) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM stage_batches WHERE job_id=? AND stage=? AND batch_index=?",
            (job_id, stage, batch_index)).fetchone()
        return row is not None

    def get_stage_batches(self, job_id: str, stage: str) -> list[dict]:
        rows = self._conn.execute(
            "SELECT * FROM stage_batches WHERE job_id=? AND stage=? ORDER BY batch_index",
            (job_id, stage)).fetchall()
        return [dict(r) for r in rows]

    def get_all_stage_batches(self, job_id: str) -> list[dict]:
        rows = self._conn.execute(
            "SELECT * FROM stage_batches WHERE job_id=? ORDER BY stage, batch_index", (job_id,)).fetchall()
        return [dict(r) for r in rows]

    def delete_stage_batches(self, job_id: str, stages: list[str]) -> None:
        if not stages:
            return
        with self._conn:
            for stage in stages:
                self._conn.execute("DELETE FROM stage_batches WHERE job_id=? AND stage=?", (job_id, stage))

    def delete_stage_batch(self, job_id: str, stage: str, batch_index: int) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM stage_batches WHERE job_id=? AND stage=? AND batch_index=?",
                               (job_id, stage, batch_index))

    def count_stage_batches(self, job_id: str, stage: str) -> int:
        row = self._conn.execute(
            "SELECT COUNT(*) c FROM stage_batches WHERE job_id=? AND stage=?", (job_id, stage)).fetchone()
        return int(row["c"])

    # -- findings (deduplicated) ----------------------------------------
    def record_finding(self, job_id: str, stage: str, batch_id: str, content: str, content_hash: str) -> bool:
        fid = f"finding-{content_hash[:16]}"
        with self._conn:
            cur = self._conn.execute(
                "INSERT OR IGNORE INTO findings(id,job_id,stage,batch_id,content,content_hash) VALUES(?,?,?,?,?,?)",
                (fid, job_id, stage, batch_id, content, content_hash))
            return cur.rowcount == 1

    def count_findings(self, job_id: str) -> int:
        row = self._conn.execute("SELECT COUNT(*) c FROM findings WHERE job_id=?", (job_id,)).fetchone()
        return int(row["c"])

    def list_findings(self, job_id: str) -> list[dict]:
        rows = self._conn.execute("SELECT * FROM findings WHERE job_id=? ORDER BY id", (job_id,)).fetchall()
        return [dict(r) for r in rows]

    def delete_findings_for_stages(self, job_id: str, stages: list[str]) -> None:
        if not stages:
            return
        with self._conn:
            for stage in stages:
                self._conn.execute("DELETE FROM findings WHERE job_id=? AND stage=?", (job_id, stage))

    # -- artifacts -------------------------------------------------------
    def record_artifact(self, job_id: str, stage: str, path: str, sha256: str, kind: str = "file") -> None:
        with self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO artifacts(id,job_id,stage,path,sha256,kind) VALUES(?,?,?,?,?,?)",
                (f"art-{job_id}-{stage}-{abs(hash(path)) % 10**8}", job_id, stage, path, sha256, kind))

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass
