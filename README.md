# Tracelytics

Streaming ingestion and transaction-aware chunking for very large logs and
semi-structured datasets. Bounded-memory processing, durable checkpoints,
exactly-once effects, and optional model-based analysis.

## Install

```bash
pip install tracelytics
```

## Quick start

```bash
tracelytics --data-dir ./data submit path/to/your.log
tracelytics --data-dir ./data jobs list
tracelytics --data-dir ./data jobs status <JOB_ID>
```

`submit` prints the local start time, an overall pipeline progress bar, and
elapsed time while processing.

## Python API

```python
from tracelytics import NetworkTraceAnalyzer

analyzer = NetworkTraceAnalyzer.from_config("config.yaml")
job = analyzer.submit("capture.pcapng")
print(job.id)

# If the machine restarts:
analyzer.recover_interrupted_jobs()
result = analyzer.resume(job.id)
```

See `config.example.yaml` for per-task models, fallback and retry.
See `CAPABILITIES.md` for the feature overview.

## Parsers: bring your own format

This package is format-generic. The core (pipeline, analyzer, chunkers,
vector store) depends only on `parsers.base.DatasetParser` — one parsed
record per block, with `record_id`, `timestamp`, `record_type`, `source`,
`destination`, `key_fields`, `summary_text`, `embedding_text`, and
`metadata`. No format-specific field name lives in the core.

`parsers: {default: auto}` samples the file head and picks the
best-matching registered adapter; force one with `--parser <name>` or
`analyzer.submit(path, parser="<name>")`:

```bash
tracelytics --data-dir ./data --parser auto submit file.log
tracelytics --data-dir ./data submit --parser generic-transaction orders.log
```

### Config-only: the generic adapter

`generic-transaction` needs no code — just patterns in YAML
(`parsers.generic-transaction` in `config.example.yaml`): `delimiter`,
`id_pattern`, `timestamp_pattern`, `type_pattern`,
`header_field_pattern`, `key_field_patterns`, `noise_patterns`, and
`sensitive_fields`. It works for any `--- TRANSACTION <id> ---` style
log and falls back to one record per line for plain line logs. Example:
an order log with `--- TRANSACTION ORD-1001 ---` blocks, `timestamp:`,
`type:`, `customer:` fields is parsed, deduped, chunked, and indexed
with only that config.

### 10-line custom adapter

For a format the generic patterns cannot express, subclass and register:

```python
from tracelytics.parsers.base import DatasetParser, ParsedRecord, RawBlock
from tracelytics.parsers.registry import register_parser

@register_parser("my-format")
class MyParser(DatasetParser):
    name = "my-format"
    def detect(self, sample: str) -> float:
        return 0.95 if "MY-MARKER" in sample else 0.0
    def split_stream(self, fh, chunk_bytes: int = 65536):
        # yield RawBlock(text=..., record_id=..., complete=True), streaming
        ...
    def parse_block(self, block: RawBlock) -> ParsedRecord:
        ...
```

Then `analyzer.submit(path, parser="my-format")` — no core change.

## What is intentionally stubbed

- Real OpenAI / Anthropic / Gemini HTTP adapters are present in
  `models/providers.py` but require API keys and a reachable endpoint.
  Offline runs use the deterministic echo / local hash providers.
- `QdrantAdapter` raises a clear error unless `qdrant-client` is installed
  (`pip install tracelytics[qdrant]`); the default vector store is the
  durable SQLite store in `vector_store.py`.
- PCAP/PCAPNG input is treated as binary 64KB chunks (never crashes on
  binary); full packet dissection is out of scope for v0.1.0.
