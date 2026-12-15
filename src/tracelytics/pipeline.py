"""15-stage durable pipeline. Batch = unit of commit. Crash = SimulatedCrash
raised *after* the batch commit, so resume skips committed batches.

The core here is format-agnostic: it works only with
``parsers.base.ParsedRecord`` (record_id / timestamp / record_type /
source / destination / key_fields / summary / embedding_text /
metadata) and with a parser resolved through ``parsers.registry``.
No format-specific field name, regex or protocol lives in this module.

Counting semantics (consistent across adapters):
last_committed_packet_number is the number of UNIQUE records
(transactions in transaction mode, lines in line mode) ingested,
not raw lines or raw blocks — duplicates removed by the parser do
not count, and neither do noise lines. Vector count therefore
equals packet number for one-chunk-per-record runs.
Format-specific aggregation lives in the adapter (its
``create/update/finalize_stats``); the pipeline only stores the
resulting stats dict under the parser's name in the report.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Callable

from .checkpoint import STAGES, CheckpointManager
from .chunkers import Chunk, TransactionChunker, estimate_tokens
from .config import AppConfig
from .errors import SimulatedCrash
from .jobs import Job, JobStore
from .llm_tasks import DurableLLMTaskStore, execute_llm_task
from .models.registry import get_provider
from .parsers.base import ParsedRecord, RawBlock
from .parsers.registry import auto_detect, get_parser
from .reliability import DiskSpaceMonitor, ShutdownFlag
from .storage import atomic_write_text, sha256_bytes, sha256_file

_IP_RE = re.compile(r"(\d+\.\d+\.\d+\.\d+)")


def _ip(text: str | None) -> str:
    m = _IP_RE.search(text or "")
    return m.group(1) if m else "0.0.0.0"


class Pipeline:
    def __init__(self, job_store: JobStore, checkpoint: CheckpointManager, config: AppConfig,
                 data_dir: str | Path, vector_store=None, fault_injection: dict | None = None,
                 shutdown: ShutdownFlag | None = None, parser_name: str | None = None,
                 progress_callback: Callable[[str, int, int, int], None] | None = None):
        self.store = job_store
        self.checkpoint = checkpoint
        self.config = config
        self.data_dir = Path(data_dir)
        self.vector_store = vector_store
        self.fault_injection = fault_injection or {}
        self.shutdown = shutdown or ShutdownFlag()
        self.disk = DiskSpaceMonitor(str(self.data_dir), min_free_bytes=1 * 1024 * 1024)
        self.llm_store = DurableLLMTaskStore(job_store)
        self._llm_provider_cache: dict[str, object] = {}
        self.parser_name: str | None = parser_name or getattr(config.parsers, "default", "auto")
        self.parser_stats: dict = {}
        self._parser = None
        self.progress_callback = progress_callback

    def _report_progress(self, stage: str, completed: int, total: int, records: int) -> None:
        if self.progress_callback:
            self.progress_callback(stage, completed, total, records)

    # -- parser resolution ------------------------------------------------
    def _resolve_parser(self, job: Job):
        """Return (name, parser instance). 'auto' samples the file head;
        an explicit name is honoured as-is."""
        name = self.parser_name or "auto"
        with open(job.input_path, "rb") as fh:
            sample = fh.read(65536).decode("utf-8", errors="replace")
        if name == "auto":
            name, _conf = auto_detect(sample, config=self.config.parsers.adapter_config("generic-transaction"))
        self.parser_name = name
        adapter_cfg = self.config.parsers.adapter_config(name)
        parser = get_parser(name, config=adapter_cfg)
        self._parser = parser
        return name, parser

    def _parser_stats_path(self, job: Job) -> Path:
        return self.data_dir / "jobs" / job.id / "parser_stats.json"

    # -- helpers ---------------------------------------------------------
    def stage_dir(self, job_id: str, stage: str) -> Path:
        d = self.data_dir / "jobs" / job_id / "stages" / stage
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _batch_path(self, job_id: str, stage: str, idx: int) -> Path:
        return self.stage_dir(job_id, stage) / f"batch_{idx:05d}.jsonl"

    def _write_batch(self, job_id: str, stage: str, idx: int, records: list[dict]) -> tuple[Path, str]:
        path = self._batch_path(job_id, stage, idx)
        text = "".join(json.dumps(r) + "\n" for r in records)
        sha = atomic_write_text(path, text)
        return path, sha

    def _read_batch(self, job_id: str, stage: str, idx: int) -> list[dict]:
        path = self._batch_path(job_id, stage, idx)
        if not path.exists():
            return []
        return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]

    def _maybe_crash(self, stage: str, batch_index: int, committed_count: int) -> None:
        spec = self.fault_injection.get(stage)
        if spec is None:
            return
        if isinstance(spec, dict):
            if "fail_after_batches" in spec and committed_count >= int(spec["fail_after_batches"]):
                raise SimulatedCrash(f"simulated crash in {stage} after {committed_count} batches")
            if "crash_after_batch" in spec and batch_index == int(spec["crash_after_batch"]):
                raise SimulatedCrash(f"simulated crash in {stage} after batch {batch_index}")
        elif isinstance(spec, int) and batch_index == spec:
            raise SimulatedCrash(f"simulated crash in {stage} after batch {batch_index}")

    def _commit(self, job: Job, stage: str, idx: int, records: list[dict],
                last_packet: int | None = None, last_byte_offset: int | None = None) -> None:
        path, _sha = self._write_batch(job.id, stage, idx, records)
        batch_id = f"{job.id}:{stage}:{idx}"
        self.checkpoint.commit_batch(job, stage, idx, batch_id, str(path), len(records),
                                     last_packet=last_packet, last_byte_offset=last_byte_offset)

    def _llm_provider(self, task_name: str):
        if task_name in self._llm_provider_cache:
            return self._llm_provider_cache[task_name]
        task_cfg = self.config.ai.tasks.get(task_name)
        if task_cfg is None:
            task_cfg = self.config.ai.tasks.get("trace_summary")
        if task_cfg is None:
            from .models.providers import EchoLLMProvider
            prov = EchoLLMProvider(model="echo-1")
            self._llm_provider_cache[task_name] = prov
            return prov
        last_exc: Exception | None = None
        candidates = [(task_cfg.provider, task_cfg.model)]
        if self.config.ai.fallback.enabled:
            for fb in self.config.ai.fallback.providers:
                if fb != task_cfg.provider:
                    candidates.append((fb, task_cfg.model))
        for provider_name, model in candidates:
            try:
                prov = get_provider(provider_name, model, "llm", base_url=task_cfg.base_url)
                self._llm_provider_cache[task_name] = prov
                return prov
            except Exception as exc:  # noqa: BLE001 - try next fallback only
                last_exc = exc
                continue
        raise last_exc  # type: ignore[misc]

    def _run_llm_stage(self, job: Job, stage: str, task_name: str, agent: str, idx: int, records: list[dict]) -> list[dict]:
        prompt = f"{agent} for batch {idx}: " + "; ".join(r.get("summary", r.get("raw", ""))[:200] for r in records[:3])
        key = f"{job.id}:{stage}:{idx}"
        existing = self.llm_store.get_by_idempotency_key(key)
        task = existing or self.llm_store.create_task(
            job.id, agent, self.config.ai.tasks.get(task_name).provider if task_name in self.config.ai.tasks else "echo",
            self.config.ai.tasks.get(task_name).model if task_name in self.config.ai.tasks else "echo-1",
            [f"{job.id}:{stage}:{idx}"], prompt, idempotency_key=key)
        if task.status == "COMPLETED" and task.response:
            text = task.response
        else:
            provider = self._llm_provider(task_name)
            try:
                done = execute_llm_task(self.llm_store, task, provider)
                text = done.response
            except Exception:
                raise
        out = []
        for r in records:
            nr = dict(r)
            nr[f"{stage}_result"] = text
            out.append(nr)
        return out

    # -- stage transforms (generic record fields only) -------------------
    def _transform(self, job: Job, stage: str, idx: int, records: list[dict]) -> list[dict]:
        if stage == "packet_parsing":
            return records
        if stage == "packet_normalization":
            out = []
            for r in records:
                nr = dict(r); nr["protocol"] = str(r.get("protocol", "")).upper(); nr["normalized"] = True; out.append(nr)
            return out
        if stage == "flow_reconstruction":
            out = []
            for r in records:
                nr = dict(r)
                nr["flow_id"] = f"{r.get('src')}:{r.get('port', 0)}-{r.get('dst')}-{r.get('protocol')}"
                out.append(nr)
            return out
        if stage == "protocol_analysis":
            out = []
            for r in records:
                nr = dict(r); nr["protocol_category"] = "transport" if r.get("protocol") in ("TCP", "UDP") else "other"; out.append(nr)
            return out
        if stage == "statistical_aggregation":
            counts = Counter(r.get("protocol") for r in records)
            out = []
            for r in records:
                nr = dict(r); nr["batch_protocol_counts"] = dict(counts); nr["batch_bytes"] = sum(x.get("bytes", 0) for x in records); out.append(nr)
            return out
        if stage == "anomaly_detection":
            counts = Counter(r.get("src") for r in records)
            out = []
            for r in records:
                nr = dict(r)
                nr["anomaly"] = bool(r.get("bytes", 0) > 100000 or counts.get(r.get("src"), 0) > 10)
                if nr["anomaly"]:
                    content = f"anomaly packet {r.get('packet_no')} src {r.get('src')} bytes {r.get('bytes')}"
                    self.store.record_finding(job.id, stage, f"{job.id}:{stage}:{idx}", content, sha256_bytes(content.encode()))
                out.append(nr)
            return out
        if stage == "hierarchical_summarization":
            out = []
            for r in records:
                nr = dict(r)
                # Records already carry a summary from their parser; keep
                # it, and always add a flow line for downstream stages.
                nr["flow_summary"] = f"Flow {r.get('flow_id', '?')} {r.get('src')} -> {r.get('dst')} {r.get('protocol')} {r.get('bytes')} bytes"
                if not nr.get("summary"):
                    nr["summary"] = nr["flow_summary"]
                out.append(nr)
            return out
        if stage == "embedding_generation":
            emb_cfg = self.config.ai.tasks.get("embeddings")
            dim = self.config.ai.embedding_dim()
            from .models.registry import get_provider as _gp
            try:
                prov = _gp(emb_cfg.provider if emb_cfg else "local", emb_cfg.model if emb_cfg else "bge-small", "embedding", dim=dim)
            except Exception:
                from .models.providers import LocalEmbeddingProvider
                prov = LocalEmbeddingProvider(model="bge-small", dim=dim)
            texts = [r.get("summary", r.get("raw", "")) for r in records]
            vecs = prov.embed(texts) if texts else []
            out = []
            for r, v in zip(records, vecs):
                nr = dict(r); nr["chunk_id"] = r.get("chunk_id") or f"{job.id}:chunk:{r.get('packet_no')}"; nr["embedding"] = v; nr["embedding_model_id"] = self.config.ai.embedding_identity(); out.append(nr)
            return out
        if stage == "vector_indexing":
            if self.vector_store is not None:
                for r in records:
                    if "embedding" in r:
                        meta = dict(r.get("metadata") or {})
                        meta.setdefault("packet_no", r.get("packet_no"))
                        meta.setdefault("chunk_id", r.get("chunk_id"))
                        self.vector_store.upsert(r.get("chunk_id", f"{job.id}:{r.get('packet_no')}"), r["embedding"],
                                                 r.get("summary", r.get("raw", "")), meta)
            return records
        if stage == "knowledge_graph_construction":
            out = []
            for r in records:
                nr = dict(r); nr["graph_edge"] = [r.get("src"), r.get("dst"), r.get("protocol")]; out.append(nr)
            return out
        if stage in ("llm_investigation", "root_cause_analysis", "solution_generation"):
            mapping = {"llm_investigation": ("llm_investigation", "investigator"),
                       "root_cause_analysis": ("root_cause_analysis", "root-cause-analyst"),
                       "solution_generation": ("solution_recommendation", "solution-advisor")}
            task_name, agent = mapping[stage]
            return self._run_llm_stage(job, stage, task_name, agent, idx, records)
        if stage == "report_generation":
            return records
        return records

    # -- ingestion: transaction records (streaming, bounded memory) ------
    def _record_dict(self, job: Job, ordinal: int, record: ParsedRecord, chunk) -> dict:
        kf = record.key_fields or {}
        src = record.source or str(kf.get("src_ip") or kf.get("src") or "0.0.0.0")
        dst = record.destination or str(kf.get("dst_ip") or kf.get("dst") or "0.0.0.0")
        protocol = str(record.record_type or kf.get("protocol") or "UNKNOWN")
        try:
            port = int(kf.get("port") or 0)
        except (TypeError, ValueError):
            port = 0
        try:
            nbytes = int(kf.get("bytes") or kf.get("total_volume") or len(chunk.text.encode()))
        except (TypeError, ValueError):
            nbytes = len(chunk.text.encode())
        return {
            "packet_no": ordinal,
            "record_id": record.record_id,
            "record_type": record.record_type,
            "timestamp": record.timestamp,
            "summary": chunk.text,
            "raw": chunk.text,
            "src": _ip(src) if _IP_RE.search(str(src)) else str(src),
            "dst": _ip(dst) if _IP_RE.search(str(dst)) else str(dst),
            "protocol": protocol.split("(")[0],
            "port": port,
            "bytes": nbytes,
            "chunk_id": f"{job.id}:{chunk.chunk_id}",
            "part_index": chunk.part_index,
            "total_parts": chunk.total_parts,
            "metadata": chunk.metadata,
            "key_fields": {k: v for k, v in kf.items() if isinstance(v, (str, int, float, bool, list)) or v is None},
            "complete": record.complete,
        }

    def _run_ingestion_transaction(self, job: Job) -> int:
        stage = "file_ingestion"
        name, parser = self._resolve_parser(job)
        adapter_cfg = self.config.parsers.adapter_config(name)
        max_tokens = int(adapter_cfg.get("max_tokens_per_chunk", 2000))
        sensitive = list(adapter_cfg.get("sensitive_fields") or self.config.parsers.sensitive_fields)
        chunker = TransactionChunker(max_tokens=max_tokens, sensitive_fields=sensitive)
        done = {b["batch_index"] for b in self.store.get_stage_batches(job.id, stage)}
        bs = max(1, self.config.pipeline.batch_size)
        stats = parser.create_stats()
        batch: list[dict] = []
        batch_index = 0
        ordinal = 0
        total_batches = 0

        def flush() -> int:
            nonlocal batch, batch_index, total_batches
            if not batch:
                return batch_index
            if batch_index not in done:
                last_packet = batch[-1]["packet_no"] if batch else 0
                self._commit(job, stage, batch_index, batch, last_packet=last_packet,
                             last_byte_offset=job.file_size)
                self._maybe_crash(stage, batch_index, self.store.count_stage_batches(job.id, stage))
            batch = []
            batch_index += 1
            total_batches = max(total_batches, batch_index)
            return batch_index

        with open(job.input_path, "rb") as fh:
            for record in parser.iter_records(fh):
                if self.shutdown.is_set():
                    job.state = "PAUSED"; self.store.update_job(job); return total_batches
                ordinal += 1
                self._report_progress(stage, min(fh.tell(), job.file_size), job.file_size, ordinal)
                parser.update_stats(stats, record)
                for chunk in chunker.chunk(record):
                    batch.append(self._record_dict(job, ordinal, record, chunk))
                    if len(batch) >= bs:
                        flush()
        flush()
        if ordinal == 0:
            return 0  # caller falls back to line ingestion
        self.parser_stats = {"parser": name, **parser.finalize_stats(stats)}
        job.total_batches = total_batches
        job.last_committed_packet_number = ordinal
        if stage not in job.completed_segments:
            job.completed_segments.append(stage)
        self.store.update_job(job)
        atomic_write_text(self._parser_stats_path(job), json.dumps(self.parser_stats, indent=2, default=str))
        return total_batches

    # -- ingestion: plain lines / binary (fallback, no parser needed) ----
    def _run_ingestion_lines(self, job: Job) -> int:
        from .parsers.generic import GenericTransactionParser  # local import: line fallback only
        stage = "file_ingestion"
        done = {b["batch_index"] for b in self.store.get_stage_batches(job.id, stage)}
        total_batches = 0
        contiguous = (not done) or done == set(range(max(done) + 1))
        if contiguous and done:
            offset = job.last_committed_byte_offset
            packet_no = job.last_committed_packet_number
            batch_index = max(done) + 1
        else:
            offset = 0; packet_no = 0; batch_index = 0
            if stage in job.completed_segments:
                job.completed_segments.remove(stage)
        is_binary = Path(job.input_path).suffix.lower() in (".pcap", ".pcapng")
        batch: list[dict] = []
        with open(job.input_path, "rb") as f:
            f.seek(offset)
            while True:
                if self.shutdown.is_set():
                    job.state = "PAUSED"; self.store.update_job(job); return total_batches or batch_index
                if is_binary:
                    chunk = f.read(65536)
                    if not chunk:
                        break
                    packet_no += 1
                    self._report_progress(stage, f.tell(), job.file_size, packet_no)
                    batch.append({"packet_no": packet_no, "raw": f"<binary chunk {len(chunk)} bytes>",
                                  "src": "0.0.0.0", "dst": "0.0.0.0", "protocol": "UNKNOWN",
                                  "port": 0, "bytes": len(chunk),
                                  "record_id": f"binary-{packet_no}", "record_type": "binary",
                                  "summary": f"<binary chunk {len(chunk)} bytes>", "chunk_id": f"{job.id}:binary-{packet_no}"})
                    offset = f.tell()
                    if len(batch) >= self.config.pipeline.batch_size:
                        if batch_index not in done:
                            self._commit(job, stage, batch_index, batch, last_packet=packet_no, last_byte_offset=offset)
                            self._maybe_crash(stage, batch_index, self.store.count_stage_batches(job.id, stage))
                        batch = []; batch_index += 1; total_batches = max(total_batches, batch_index)
                else:
                    line_bytes = f.readline()
                    if not line_bytes:
                        break
                    offset = f.tell()
                    line = line_bytes.decode("utf-8", errors="replace").rstrip("\n")
                    if not line.strip():
                        self._report_progress(stage, offset, job.file_size, packet_no)
                        continue
                    packet_no += 1
                    self._report_progress(stage, offset, job.file_size, packet_no)
                    # Reuse the generic adapter for one line: same fields
                    # as the transaction path, no format-specific code here.
                    rec = GenericTransactionParser().parse_block(
                        RawBlock(text=line, record_id=f"line-{packet_no}", complete=True))
                    batch.append(self._record_dict(job, packet_no, rec,
                                                   Chunk(record_id=f"line-{packet_no}", part_index=0,
                                                         total_parts=1, text=rec.summary_text,
                                                         metadata=dict(rec.metadata))))
                    if len(batch) >= self.config.pipeline.batch_size:
                        if batch_index not in done:
                            self._commit(job, stage, batch_index, batch, last_packet=packet_no, last_byte_offset=offset)
                            self._maybe_crash(stage, batch_index, self.store.count_stage_batches(job.id, stage))
                        batch = []; batch_index += 1; total_batches = max(total_batches, batch_index)
        if batch:
            if batch_index not in done:
                self._commit(job, stage, batch_index, batch, last_packet=packet_no, last_byte_offset=offset)
                self._maybe_crash(stage, batch_index, self.store.count_stage_batches(job.id, stage))
            batch_index += 1; total_batches = max(total_batches, batch_index)
        if total_batches == 0:
            total_batches = self.store.count_stage_batches(job.id, stage)
        self.parser_name = "generic-transaction"
        self.parser_stats = {"parser": "generic-transaction", "unique_records": packet_no,
                             "blocks_found": packet_no, "duplicates_removed": 0, "record_types": []}
        job.total_batches = total_batches
        if stage not in job.completed_segments:
            job.completed_segments.append(stage)
        self.store.update_job(job)
        atomic_write_text(self._parser_stats_path(job), json.dumps(self.parser_stats, indent=2, default=str))
        return total_batches

    def _run_ingestion(self, job: Job) -> int:
        if Path(job.input_path).suffix.lower() in (".pcap", ".pcapng"):
            return self._run_ingestion_lines(job)
        total = self._run_ingestion_transaction(job)
        if total == 0:
            # Parser found no records (e.g. explicit format on a plain
            # log): fall back to line ingestion rather than completing empty.
            return self._run_ingestion_lines(job)
        return total

    # -- generic stage ---------------------------------------------------
    def _run_generic_stage(self, job: Job, stage: str, total_batches: int) -> None:
        if stage in job.completed_segments and self.store.count_stage_batches(job.id, stage) >= total_batches and total_batches > 0:
            self._report_progress(stage, total_batches, total_batches, job.last_committed_packet_number)
            return
        prev_stage = STAGES[STAGES.index(stage) - 1]
        done = {b["batch_index"] for b in self.store.get_stage_batches(job.id, stage)}
        self._report_progress(stage, len(done), total_batches, job.last_committed_packet_number)
        for idx in range(total_batches):
            if idx in done:
                continue
            if self.shutdown.is_set():
                job.state = "PAUSED"; self.store.update_job(job); return
            self.disk.check()
            records = self._read_batch(job.id, prev_stage, idx)
            out = self._transform(job, stage, idx, records)
            self._commit(job, stage, idx, out)
            committed = self.store.count_stage_batches(job.id, stage)
            self._report_progress(stage, committed, total_batches, job.last_committed_packet_number)
            self._maybe_crash(stage, idx, committed)
        if stage not in job.completed_segments:
            job.completed_segments.append(stage)
        self.store.update_job(job)
        if stage == "report_generation":
            self._write_report(job)

    def _write_report(self, job: Job) -> None:
        findings = self.store.list_findings(job.id)
        anomalies = 0
        total = 0
        for b in self.store.get_stage_batches(job.id, "anomaly_detection"):
            recs = self._read_batch(job.id, "anomaly_detection", b["batch_index"])
            total += len(recs); anomalies += sum(1 for r in recs if r.get("anomaly"))
        report = {
            "job_id": job.id, "input": job.input_path, "fingerprint": job.fingerprint,
            "total_packets": job.last_committed_packet_number, "anomalies": anomalies,
            "findings": len(findings), "stages": job.completed_segments,
        }
        md = (f"# Network Trace Report\n\nJob: {job.id}\nInput: {job.input_path}\n"
              f"Packets: {report['total_packets']}\nAnomalies: {anomalies}\nFindings: {len(findings)}\n")
        stats = dict(self.parser_stats)
        stats_path = self._parser_stats_path(job)
        if stats_path.exists():
            try:
                stats = json.loads(stats_path.read_text())
            except Exception:
                pass
        if not stats:
            # Recompute from committed ingestion records (resumed run,
            # new Pipeline object) via the adapter's aggregation.
            recs = []
            for b in self.store.get_stage_batches(job.id, "file_ingestion"):
                recs.extend(self._read_batch(job.id, "file_ingestion", b["batch_index"]))
            if recs:
                try:
                    name, parser = self._resolve_parser(job)
                    parsed = [ParsedRecord(record_id=r.get("record_id", str(r.get("packet_no"))),
                                           timestamp=r.get("timestamp"), record_type=r.get("record_type"),
                                           source=r.get("src"), destination=r.get("dst"),
                                           key_fields=r.get("key_fields") or {},
                                           summary_text=r.get("summary", ""), embedding_text=r.get("summary", ""),
                                           metadata=r.get("metadata") or {}, complete=r.get("complete", True))
                              for r in recs]
                    # Dedup by record_id (oversize records have several chunks).
                    seen: dict[str, ParsedRecord] = {}
                    for p in parsed:
                        seen.setdefault(p.record_id, p)
                    stats = {"parser": name, **parser.aggregate_stats(list(seen.values()))}
                except Exception:
                    stats = {}
        if stats:
            pname = stats.get("parser") or self.parser_name or "generic-transaction"
            report[pname] = stats
            md += (f"\n## Parser: {pname}\n\n"
                   f"Unique records: {stats.get('unique_records', stats.get('unique_transactions', '?'))}\n"
                   f"Blocks found: {stats.get('blocks_found', '?')}\n"
                   f"Duplicates removed: {stats.get('duplicates_removed', '?')}\n")
        out_dir = self.data_dir / "jobs" / job.id
        out_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_text(out_dir / "report.json", json.dumps(report, indent=2, default=str))
        atomic_write_text(out_dir / "report.md", md)
        job.artifacts = [str(out_dir / "report.json"), str(out_dir / "report.md")]
        self.store.update_job(job)

    # -- entry point -----------------------------------------------------
    def run(self, job: Job) -> dict:
        job.state = "RUNNING"
        self.store.update_job(job)
        try:
            self._report_progress(STAGES[0], 0, max(1, job.file_size), 0)
            total = self._run_ingestion(job)
            self._report_progress(STAGES[0], max(1, job.file_size), max(1, job.file_size),
                                  job.last_committed_packet_number)
            if total == 0:
                total = job.total_batches
            for stage in STAGES[1:]:
                self._run_generic_stage(job, stage, total)
            job.state = "COMPLETED"
            job.error = ""
            self.store.update_job(job)
            self._report_progress(STAGES[-1], 1, 1, job.last_committed_packet_number)
            return {"job_id": job.id, "state": job.state, "total_packets": job.last_committed_packet_number,
                    "total_batches": total, "findings": self.store.count_findings(job.id),
                    "vectors": self.vector_store.count() if self.vector_store else 0}
        except SimulatedCrash:
            job.state = "INTERRUPTED"
            job.error = "simulated crash (power failure)"
            self.store.update_job(job)
            raise
        except Exception as exc:  # noqa: BLE001
            job.state = "FAILED"
            job.error = str(exc)[:1000]
            if job.current_stage not in job.failed_segments and job.current_stage:
                job.failed_segments.append(job.current_stage)
            self.store.update_job(job)
            raise
