"""High-level API. Recovery does NOT depend on the original object:
a new NetworkTraceAnalyzer from the same data_dir can resume any job.
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Callable

from .checkpoint import CheckpointManager
from .config import AppConfig, default_config, load_config
from .errors import IncompatibleEmbeddingError
from .jobs import Job, JobState, JobStore
from .pipeline import Pipeline
from .recovery import RecoveryManager
from .storage import sha256_file
from .vector_store import SQLiteVectorStore


class NetworkTraceAnalyzer:
    def __init__(self, config: AppConfig, data_dir: str | Path | None = None,
                 parser: str | None = None):
        self.config = config
        self.data_dir = Path(data_dir or config.pipeline.data_dir or "./data")
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.job_store = JobStore(self.data_dir / "jobs.db")
        self.checkpoint = CheckpointManager(self.job_store, self.data_dir)
        self.recovery = RecoveryManager(self.job_store, self.checkpoint)
        self._vector_store: SQLiteVectorStore | None = None
        self.fault_injection: dict | None = None
        # parser: 'auto' or any registered adapter name
        self.parser_name: str = parser or config.parsers.default or "auto"

    @classmethod
    def from_config(cls, path: str | Path, data_dir: str | Path | None = None,
                    parser: str | None = None) -> "NetworkTraceAnalyzer":
        cfg = load_config(path)
        return cls(cfg, data_dir=data_dir or cfg.pipeline.data_dir, parser=parser)

    @classmethod
    def with_default_config(cls, data_dir: str | Path) -> "NetworkTraceAnalyzer":
        return cls(default_config(), data_dir=data_dir)

    # -- vector store ----------------------------------------------------
    def vector_store(self) -> SQLiteVectorStore:
        if self._vector_store is None:
            self._vector_store = SQLiteVectorStore(
                self.data_dir / "vectors.db",
                self.config.ai.embedding_identity(),
                self.config.ai.embedding_dim())
        return self._vector_store

    def _pipeline(self, parser: str | None = None,
                  progress_callback: Callable[[str, int, int, int], None] | None = None) -> Pipeline:
        return Pipeline(self.job_store, self.checkpoint, self.config, self.data_dir,
                        vector_store=self.vector_store(), fault_injection=self.fault_injection,
                        parser_name=parser or self.parser_name, progress_callback=progress_callback)

    def _parser_for_job(self, job: Job) -> str:
        """Parser used for this job, so resume uses the same adapter
        even if the analyzer was recreated with different defaults."""
        stats_path = self.data_dir / "jobs" / job.id / "parser_stats.json"
        if stats_path.exists():
            try:
                return str(json.loads(stats_path.read_text()).get("parser") or self.parser_name)
            except Exception:
                pass
        try:
            raw = json.loads(job.config_json or "{}")
            return str(raw.get("parsers", {}).get("default") or self.parser_name)
        except Exception:
            return self.parser_name

    # -- jobs ------------------------------------------------------------
    def submit(self, input_path: str | Path, config_override: dict | None = None,
               fault_injection: dict | None = None, parser: str | None = None,
               progress_callback: Callable[[str, int, int, int], None] | None = None) -> Job:
        p = Path(input_path)
        if not p.exists():
            raise FileNotFoundError(str(p))
        if config_override:
            # Merge override into a copy of raw config for hashing purposes.
            self.config.raw = {**self.config.raw, **config_override}
        if fault_injection is not None:
            self.fault_injection = fault_injection
        if parser:
            self.parser_name = parser
            raw = dict(self.config.raw)
            parsers_raw = dict(raw.get("parsers") or {})
            parsers_raw["default"] = parser
            raw["parsers"] = parsers_raw
            self.config.raw = raw
        fingerprint = sha256_file(p)
        job = self.job_store.create_job(str(p), fingerprint, p.stat().st_size,
                                        self.config.config_hash(),
                                        json.dumps(self.config.raw, sort_keys=True, default=str))
        job.state = JobState.QUEUED.value
        self.job_store.update_job(job)
        # Run synchronously; SimulatedCrash propagates and leaves INTERRUPTED state.
        result = self._pipeline(progress_callback=progress_callback).run(job)
        return self.job_store.get_job(job.id)  # type: ignore[return-value]

    def resume(self, job_id: str, fault_injection: dict | None = None) -> dict:
        job = self.job_store.get_job(job_id)
        if job is None:
            raise ValueError(f"unknown job {job_id}")
        owner = f"worker-{uuid.uuid4().hex[:8]}"
        if not self.job_store.acquire_lease(job_id, owner):
            raise RuntimeError(f"job {job_id} is already being processed by another worker")
        try:
            # Fault injection is per-run, not persistent: a plain resume must
            # not re-inject the crash that interrupted the job.
            self.fault_injection = fault_injection
            # Config-change invalidation: compare stored config hash / embedding id.
            if job.config_hash and job.config_hash != self.config.config_hash():
                old = {"embedding_id": self._old_embedding_id(job),
                       "parser_version": self.config.pipeline.parser_version,
                       "report_template": self.config.pipeline.report_template,
                       "root_cause_model": self._task_model(job, "root_cause_analysis"),
                       "solution_model": self._task_model(job, "solution_recommendation")}
                # Stored values are in config_json; parse best-effort.
                try:
                    stored_raw = json.loads(job.config_json or "{}")
                    old = self._version_dict_from_raw(stored_raw)
                except Exception:
                    pass
                new = self._version_dict_from_raw(self.config.raw)
                invalid = self.checkpoint.compute_invalidation(old, new)
                if invalid:
                    # If embedding changed, the vector store must be rebuilt, not mixed.
                    if "vector_indexing" in invalid or "embedding_generation" in invalid:
                        try:
                            self.vector_store().delete_by_prefix(job.id)
                        except IncompatibleEmbeddingError:
                            # Store is from the old embedding space: clear it entirely.
                            # This is the safe path - never mix spaces.
                            self._vector_store = None
                            vs_path = self.data_dir / "vectors.db"
                            # Re-create with new identity by deleting the old DB files.
                            for suffix in ("", "-wal", "-shm"):
                                try:
                                    Path(str(vs_path) + suffix).unlink(missing_ok=True)
                                except OSError:
                                    pass
                            self._vector_store = None
                            self.vector_store()
                    self.checkpoint.apply_invalidation(job, invalid)
                    job.config_hash = self.config.config_hash()
                    job.config_json = json.dumps(self.config.raw, sort_keys=True, default=str)
                    self.job_store.update_job(job)
            # Validate artifacts before resuming; only corrupt batches re-run.
            self.recovery.validate_job(job)
            job.state = JobState.INTERRUPTED.value if job.state in (JobState.FAILED.value,) else job.state
            return self._pipeline(parser=self._parser_for_job(job)).run(job)
        finally:
            self.job_store.release_lease(job_id, owner)

    def _old_embedding_id(self, job: Job) -> str:
        return "unknown"

    def _task_model(self, job: Job, task: str) -> str:
        try:
            raw = json.loads(job.config_json or "{}")
            return str(raw.get("ai", {}).get("tasks", {}).get(task, {}).get("model", ""))
        except Exception:
            return ""

    def _version_dict_from_raw(self, raw: dict) -> dict:
        ai = raw.get("ai", {}) or {}
        tasks = ai.get("tasks", {}) or {}
        emb = tasks.get("embeddings", {}) or {}
        dim = emb.get("embedding_dim") or 384
        # Known dim for bge-small if not explicit.
        if emb.get("model") == "BAAI/bge-small-en-v1.5" and not emb.get("embedding_dim"):
            dim = 384
        pipe = raw.get("pipeline", {}) or {}
        return {
            "embedding_id": f"{emb.get('provider', '')}:{emb.get('model', '')}:{dim}",
            "parser_version": str(pipe.get("parser_version", "1")),
            "report_template": str(pipe.get("report_template", "default")),
            "root_cause_model": str(tasks.get("root_cause_analysis", {}).get("model", "")),
            "solution_model": str(tasks.get("solution_recommendation", {}).get("model", "")),
        }

    def recover_interrupted_jobs(self) -> list[dict]:
        return self.recovery.recover_interrupted_jobs()

    def status(self, job_id: str) -> Job | None:
        return self.job_store.get_job(job_id)

    def list_jobs(self) -> list[Job]:
        return self.job_store.list_jobs()

    def cancel(self, job_id: str) -> None:
        job = self.job_store.get_job(job_id)
        if job:
            job.state = JobState.FAILED.value
            job.error = "cancelled by user"
            self.job_store.update_job(job)

    def retry_failed(self, job_id: str) -> dict:
        job = self.job_store.get_job(job_id)
        if job is None:
            raise ValueError(f"unknown job {job_id}")
        job.failed_segments = []
        job.state = JobState.INTERRUPTED.value
        self.job_store.update_job(job)
        return self.resume(job_id)
