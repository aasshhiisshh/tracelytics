"""Recovery manager: detect interrupted jobs, validate artifacts, requeue only bad batches."""
from __future__ import annotations

from pathlib import Path

from .checkpoint import CheckpointManager
from .jobs import Job, JobState, JobStore
from .llm_tasks import DurableLLMTaskStore


class RecoveryManager:
    def __init__(self, job_store: JobStore, checkpoint: CheckpointManager):
        self.store = job_store
        self.checkpoint = checkpoint
        self.llm_store = DurableLLMTaskStore(job_store)

    def detect_interrupted_jobs(self) -> list[Job]:
        interrupted = []
        for job in self.store.list_jobs():
            if job.state in (JobState.RUNNING.value, JobState.CHECKPOINTING.value,
                             JobState.RECOVERING.value, JobState.INTERRUPTED.value):
                if job.state != JobState.INTERRUPTED.value:
                    job.state = JobState.INTERRUPTED.value
                    job.error = job.error or "interrupted (process/machine stopped)"
                    self.store.update_job(job)
                interrupted.append(job)
        return interrupted

    def validate_job(self, job: Job) -> list[dict]:
        """Return corrupt/missing batches; delete only those rows so they re-run."""
        bad = self.checkpoint.validate_artifacts(job.id)
        for b in bad:
            self.store.delete_stage_batch(job.id, b["stage"], b["batch_index"])
            try:
                Path(b["artifact_path"]).unlink(missing_ok=True)
            except OSError:
                pass
            if b["stage"] in job.completed_segments:
                job.completed_segments.remove(b["stage"])
        if bad:
            self.store.update_job(job)
        return bad

    def recover_interrupted_jobs(self) -> list[dict]:
        results = []
        for job in self.detect_interrupted_jobs():
            job.state = JobState.RECOVERING.value
            self.store.update_job(job)
            bad = self.validate_job(job)
            unknown = self.llm_store.recover_unknown(job.id)
            job.state = JobState.INTERRUPTED.value
            self.store.update_job(job)
            results.append({"job_id": job.id, "corrupt_batches": len(bad),
                            "bad_batches": bad, "recovered_llm_tasks": len(unknown),
                            "state": job.state})
        return results

    def requeue_incomplete_batches(self, job: Job) -> list[dict]:
        return self.validate_job(job)
