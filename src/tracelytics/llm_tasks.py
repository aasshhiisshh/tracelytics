"""Durable LLM tasks: persist BEFORE the call, persist response AFTER.

States: CREATED -> SENT -> COMPLETED | FAILED | UNKNOWN
UNKNOWN = request may have been sent but response was not committed
(power loss / timeout after send). Recovery never assumes success; it
re-queues with the *same* idempotency key so a duplicate call is deduped
by the store, and callers must treat a retried response as possibly different.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass

from .errors import ProviderUnavailableError
from .jobs import JobStore


@dataclass
class LLMTask:
    id: str
    job_id: str
    agent: str
    provider: str
    model: str
    idempotency_key: str
    input_refs: list
    prompt_version: str
    prompt: str
    status: str
    retry_count: int
    response: str = ""
    usage_json: dict | None = None
    duration_ms: int = 0


class DurableLLMTaskStore:
    def __init__(self, job_store: JobStore):
        self.store = job_store
        self.conn = job_store._conn

    def create_task(self, job_id: str, agent: str, provider: str, model: str,
                    input_refs: list, prompt: str, prompt_version: str = "v1",
                    idempotency_key: str | None = None) -> LLMTask:
        key = idempotency_key or f"{job_id}:{agent}:{abs(hash(prompt)) % 10**12}"
        task_id = f"llm-{uuid.uuid5(uuid.NAMESPACE_URL, key).hex[:12]}"
        with self.conn:
            self.conn.execute(
                "INSERT OR IGNORE INTO llm_tasks(id,job_id,agent,provider,model,idempotency_key,input_refs,prompt_version,prompt,status,retry_count,created_at,updated_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,'CREATED',0,?,?)",
                (task_id, job_id, agent, provider, model, key, json.dumps(input_refs),
                 prompt_version, prompt, time.time(), time.time()))
        return self.get_task(task_id)  # type: ignore[return-value]

    def get_task(self, task_id: str) -> LLMTask | None:
        row = self.conn.execute("SELECT * FROM llm_tasks WHERE id=?", (task_id,)).fetchone()
        if not row:
            return None
        return LLMTask(id=row["id"], job_id=row["job_id"], agent=row["agent"], provider=row["provider"],
                       model=row["model"], idempotency_key=row["idempotency_key"],
                       input_refs=json.loads(row["input_refs"] or "[]"),
                       prompt_version=row["prompt_version"], prompt=row["prompt"] or "",
                       status=row["status"], retry_count=int(row["retry_count"]),
                       response=row["response"] or "",
                       usage_json=json.loads(row["usage_json"] or "{}"),
                       duration_ms=int(row["duration_ms"] or 0))

    def get_by_idempotency_key(self, key: str) -> LLMTask | None:
        row = self.conn.execute("SELECT * FROM llm_tasks WHERE idempotency_key=?", (key,)).fetchone()
        return self.get_task(row["id"]) if row else None

    def _set_status(self, task_id: str, status: str, **extra) -> None:
        sets = ["status=?", "updated_at=?"]
        vals: list = [status, time.time()]
        for k, v in extra.items():
            sets.append(f"{k}=?")
            vals.append(v)
        vals.append(task_id)
        with self.conn:
            self.conn.execute(f"UPDATE llm_tasks SET {', '.join(sets)} WHERE id=?", vals)

    def mark_sent(self, task_id: str) -> None:
        self._set_status(task_id, "SENT")

    def mark_unknown(self, task_id: str) -> None:
        self._set_status(task_id, "UNKNOWN")

    def complete(self, task_id: str, response: str, usage: dict, duration_ms: int, validation: str = "ok") -> None:
        self._set_status(task_id, "COMPLETED", response=response,
                         usage_json=json.dumps(usage), duration_ms=duration_ms, validation=validation)

    def fail(self, task_id: str, error: str = "") -> None:
        self._set_status(task_id, "FAILED", validation=error[:500])

    def list_for_job(self, job_id: str, status: str | None = None) -> list[LLMTask]:
        if status:
            rows = self.conn.execute("SELECT * FROM llm_tasks WHERE job_id=? AND status=?", (job_id, status)).fetchall()
        else:
            rows = self.conn.execute("SELECT * FROM llm_tasks WHERE job_id=?", (job_id,)).fetchall()
        return [self.get_task(r["id"]) for r in rows]  # type: ignore[misc]

    def recover_unknown(self, job_id: str) -> list[LLMTask]:
        """Re-queue UNKNOWN tasks for verification/retry with same idempotency key."""
        tasks = self.list_for_job(job_id, status="UNKNOWN")
        for t in tasks:
            self._set_status(t.id, "CREATED", retry_count=t.retry_count + 1)
        return tasks


def execute_llm_task(store: DurableLLMTaskStore, task: LLMTask, provider, timeout_note: str = "") -> LLMTask:
    """Persist-before-call, call, persist-after. Timeout -> UNKNOWN, not FAILED."""
    if task.status == "COMPLETED" and task.response:
        return task  # idempotent: already committed, do not re-call
    store.mark_sent(task.id)
    started = time.time()
    try:
        text, usage = provider.generate(task.prompt)
    except Exception as exc:
        # Timeout / connection drop after send is indistinguishable from
        # never-sent: mark UNKNOWN so recovery can verify/retry safely.
        if "timeout" in str(exc).lower() or "timed out" in str(exc).lower():
            store.mark_unknown(task.id)
        else:
            store.fail(task.id, str(exc))
        raise
    duration_ms = int((time.time() - started) * 1000)
    store.complete(task.id, text,
                   {"prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens,
                    "total_tokens": usage.total_tokens, "cost_usd": usage.cost_usd,
                    "model": usage.model, "provider": usage.provider},
                   duration_ms)
    return store.get_task(task.id)  # type: ignore[return-value]
