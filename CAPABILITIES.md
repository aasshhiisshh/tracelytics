# Tracelytics 0.1.0 — Capabilities

Streaming ingestion and transaction-aware chunking for very large logs and
semi-structured datasets, with bounded-memory processing and durable recovery.

## What it does

| Capability | How |
|---|---|
| Generic huge-file ingestion | Streaming readers (64 KB chunks / line streaming), configurable batch size, bounded memory apart from the dedup-key set. |
| Pluggable parsers | Core depends only on `parsers.base.DatasetParser`. The config-driven `generic-transaction` parser supports delimiter logs and line fallback. Register your own in ~10 lines (`register_parser`) — no core change. |
| Auto-detection | `parsers: {default: auto}` samples the file head and picks the best adapter; force one with `--parser <name>` or `analyzer.submit(path, parser="<name>")`. |
| Transaction-boundary chunking | One chunk per parsed record; oversize records split by section, linked by record_id + part index. Never fixed-token/line splits across a record. |
| Dedup / exactly-once | Stable batch IDs, idempotency keys, UNIQUE DB constraints, idempotent vector upserts. A batch may re-execute after a crash; findings and vectors do not duplicate. |
| Crash / power-failure resistant | SQLite WAL (`synchronous=FULL`), atomic tmp + fsync + replace, checkpoint only after the artifact is on disk, 15 independently checkpointed stages, recovery manager that requeues only corrupt/incomplete batches. |
| Model-agnostic AI | Per-task YAML models (LLM, embedding, reranking, vision) for OpenAI, Anthropic, Gemini, Ollama, vLLM, Hugging Face, LM Studio, OpenAI-compatible endpoints, and custom adapters. Fallback only to listed providers, capability/context-window validation, retry with backoff + jitter, circuit breakers, usage tracking. Embedding changes never mix dimensions in one index. |
| Durable LLM tasks | Every LLM call persisted before sending and after responding, with an UNKNOWN state for sent-but-unconfirmed calls. |
| Sensitive-field handling | `parsers.sensitive_fields` (config list) — whatever is listed is hashed in metadata and masked in embedding text, whatever the format calls it. |
| CLI + Python API | `tracelytics submit / jobs list|status|resume|retry-failed|cancel / recover`; `NetworkTraceAnalyzer.from_config(...).submit(...)`, `.resume(...)`, `.recover_interrupted_jobs()`. Recovery does not depend on the original object. |
| Counting semantics | `last_committed_packet_number` = number of **unique records** ingested (transactions in transaction mode, lines in line mode), not raw lines or blocks. Duplicates and noise do not count; vector count equals packet number for one-chunk-per-record runs. |

## Quick start (no API keys — offline echo/local providers)

```bash
pip install -e .
tracelytics --data-dir ./data --parser generic-transaction submit path/to/your.log
tracelytics --data-dir ./data jobs list
```

Python API:

```python
from tracelytics import NetworkTraceAnalyzer
a = NetworkTraceAnalyzer.from_config("config.example.yaml", data_dir="./data")
job = a.submit("path/to/your.log")
print(job.id, job.state, job.last_committed_packet_number)
```

## Intentionally not in v0.1.0

Real cloud adapters need API keys (offline echo/hash providers are the
default). PCAP is binary-chunk ingestion, not full packet dissection.
PostgreSQL, Parquet/DuckDB analytics, and Qdrant are documented
extensions, not implemented; the default vector store is durable SQLite.
