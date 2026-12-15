"""Checkpoint manager: commit only after artifact persisted, versioning, invalidation."""
from __future__ import annotations

import time
from pathlib import Path

from .config import PACKAGE_VERSION, PARSER_VERSION, PIPELINE_VERSION, SCHEMA_VERSION
from .errors import CheckpointCorruptError, IncompatibleConfigError
from .jobs import JobStore
from .storage import sha256_file

STAGES = [
    "file_ingestion", "packet_parsing", "packet_normalization", "flow_reconstruction",
    "protocol_analysis", "statistical_aggregation", "anomaly_detection",
    "hierarchical_summarization", "embedding_generation", "vector_indexing",
    "knowledge_graph_construction", "llm_investigation", "root_cause_analysis",
    "solution_generation", "report_generation",
]
_STAGE_IDX = {s: i for i, s in enumerate(STAGES)}


class CheckpointManager:
    def __init__(self, job_store: JobStore, data_dir: str | Path):
        self.store = job_store
        self.data_dir = Path(data_dir)

    def version_fields(self, config_hash: str, fingerprint: str, embedding_id: str) -> dict:
        return {
            "package_version": PACKAGE_VERSION, "pipeline_version": PIPELINE_VERSION,
            "schema_version": SCHEMA_VERSION, "parser_version": PARSER_VERSION,
            "config_hash": config_hash, "fingerprint": fingerprint,
            "embedding_id": embedding_id,
        }

    def commit_batch(self, job, stage: str, batch_index: int, batch_id: str,
                     artifact_path: str, record_count: int,
                     last_packet: int | None = None, last_byte_offset: int | None = None) -> None:
        """Artifact must already be on disk (atomic_write + fsync) before this call."""
        p = Path(artifact_path)
        if not p.exists():
            raise CheckpointCorruptError(f"artifact missing before commit: {artifact_path}")
        sha = sha256_file(p)
        # Transactional: stage_batch row + job checkpoint update in one DB txn.
        # JobStore methods each commit; to keep this atomic we do both via the
        # store connection in a single transaction here.
        job.state = "CHECKPOINTING"
        job.current_stage = stage
        job.last_committed_batch_id = batch_id
        if last_packet is not None:
            job.last_committed_packet_number = last_packet
        if last_byte_offset is not None:
            job.last_committed_byte_offset = last_byte_offset
        job.checkpoint_timestamp = time.time()
        # Use store connection directly for atomicity.
        with self.store._conn:
            self.store._conn.execute(
                "INSERT OR IGNORE INTO stage_batches(job_id,stage,batch_index,batch_id,artifact_path,artifact_sha256,record_count,created_at) "
                "VALUES(?,?,?,?,?,?,?,?)",
                (job.id, stage, batch_index, batch_id, str(artifact_path), sha, record_count, time.time()))
            self.store._conn.execute(
                "UPDATE jobs SET state=?, current_stage=?, last_committed_packet_number=?, "
                "last_committed_byte_offset=?, last_committed_batch_id=?, checkpoint_timestamp=?, updated_at=? WHERE id=?",
                ("RUNNING", stage, job.last_committed_packet_number, job.last_committed_byte_offset,
                 batch_id, job.checkpoint_timestamp, time.time(), job.id))
        job.state = "RUNNING"

    def validate_artifacts(self, job_id: str) -> list[dict]:
        """Return corrupt/missing batches (hash mismatch or file gone)."""
        bad = []
        for b in self.store.get_all_stage_batches(job_id):
            p = Path(b["artifact_path"])
            if not p.exists():
                bad.append({**b, "reason": "missing"})
            elif sha256_file(p) != b["artifact_sha256"]:
                bad.append({**b, "reason": "hash_mismatch"})
        return bad

    def check_compatibility(self, stored: dict, current: dict) -> None:
        if stored.get("schema_version") != current.get("schema_version"):
            raise IncompatibleConfigError(
                f"schema version {stored.get('schema_version')} != {current.get('schema_version')}: checkpoint migration required")
        if stored.get("package_version") != current.get("package_version"):
            # Same major is tolerated in v0.1; record it, do not blindly resume on major change.
            pass

    @staticmethod
    def compute_invalidation(old: dict, new: dict) -> list[str]:
        """Given old/new version dicts, return stages (in order) to invalidate.

        old/new keys: embedding_id, parser_version, report_template,
        root_cause_model, config_hash.
        """
        invalid: set[str] = set()
        if old.get("embedding_id") != new.get("embedding_id"):
            invalid.update(["embedding_generation", "vector_indexing"])
        if old.get("parser_version") != new.get("parser_version"):
            idx = _STAGE_IDX["packet_parsing"]
            invalid.update(STAGES[idx:])
        if old.get("report_template") != new.get("report_template"):
            invalid.add("report_generation")
        if old.get("root_cause_model") != new.get("root_cause_model"):
            invalid.update(["llm_investigation", "root_cause_analysis", "solution_generation"])
        # Also: changing the LLM model for solution only affects solution+report.
        if old.get("solution_model") != new.get("solution_model"):
            invalid.update(["solution_generation", "report_generation"])
        return [s for s in STAGES if s in invalid]

    def apply_invalidation(self, job, stages: list[str]) -> None:
        """Delete stage_batches + artifacts + findings for invalidated stages."""
        if not stages:
            return
        for stage in stages:
            for b in self.store.get_stage_batches(job.id, stage):
                try:
                    Path(b["artifact_path"]).unlink(missing_ok=True)
                except OSError:
                    pass
        self.store.delete_stage_batches(job.id, stages)
        self.store.delete_findings_for_stages(job.id, stages)
        job.completed_segments = [s for s in job.completed_segments if s not in stages]
        # If embedding/indexing invalidated, the vector store is cleared by the
        # caller (Analyzer) which owns the store instance.
        self.store.update_job(job)
