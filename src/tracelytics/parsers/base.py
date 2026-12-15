"""Abstract parser interface for transaction-log / semi-structured datasets.

The durable core (pipeline, analyzer, chunkers, vector store) depends
ONLY on this interface. No format-specific field name, regex or
protocol lives outside an adapter module under ``parsers/``.

An adapter is one class implementing :class:`DatasetParser`:

* ``detect(sample)`` -> float confidence in [0, 1] that the sample is
  this format (0 = definitely not, 1 = certain).
* ``split_stream(fh, chunk_bytes)`` -> iterator of :class:`RawBlock`,
  streaming, so a 1 TB file is never loaded into memory. A block may
  straddle a read-chunk boundary; the adapter reassembles it.
* ``parse_block(block)`` -> :class:`ParsedRecord`, one record per block.
* ``dedup_key(record)`` -> stable key; duplicates share a key.
* ``iter_records(fh)`` -> iterator of unique :class:`ParsedRecord`
  (dedup applied). Default implementation is parse_stream + dedup;
  adapters may override with a truly streaming version.
* ``create_stats / update_stats / finalize_stats`` -> incremental,
  bounded-memory aggregation used for the report. ``aggregate_stats``
  is the batch convenience wrapper over those three.

Sensitive identifiers are handled generically: the parser lists the
*names* of sensitive key fields in ``sensitive_fields`` (from config);
the core hashes whatever fields are listed, it never knows what a
field *means*.
"""
from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Iterator


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass
class RawBlock:
    """One raw unit as split from the stream (a transaction, a log
    section, or a single line in line mode)."""

    text: str
    record_id: str | None = None
    complete: bool = True
    byte_offset: int = 0


@dataclass
class ParsedRecord:
    """One parsed unit. This is the only shape the core ever sees."""

    record_id: str
    timestamp: str | None = None
    record_type: str | None = None
    source: str | None = None
    destination: str | None = None
    key_fields: dict = field(default_factory=dict)
    summary_text: str = ""
    embedding_text: str = ""
    metadata: dict = field(default_factory=dict)
    complete: bool = True
    sections: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.embedding_text:
            self.embedding_text = self.summary_text
        if not self.sections and self.summary_text:
            self.sections = [self.summary_text]


@dataclass
class ParseResult:
    records: list[ParsedRecord] = field(default_factory=list)  # unique, first-seen order
    blocks_found: int = 0
    duplicates_removed: int = 0
    duplicate_ids: list[str] = field(default_factory=list)
    incomplete: list[ParsedRecord] = field(default_factory=list)
    noise_lines_removed: int = 0


def mask_sensitive_text(text: str, key_fields: dict, sensitive_fields: list[str]) -> str:
    """Replace raw sensitive values in *text* with ``***``.

    Only values whose field name is listed in ``sensitive_fields`` are
    masked; the core never hardcodes which fields are sensitive.
    """
    out = text
    for name in sensitive_fields:
        val = key_fields.get(name)
        if val:
            out = out.replace(str(val), "***")
    return out


def hash_sensitive_fields(metadata: dict, key_fields: dict,
                          sensitive_fields: list[str]) -> dict:
    """Return a copy of *metadata* where every listed sensitive field
    is replaced by ``<field>_hash`` (sha256). Raw values are dropped."""
    out = dict(metadata)
    for name in sensitive_fields:
        for src in (metadata, key_fields):
            val = src.get(name)
            if val:
                out[f"{name}_hash"] = _sha(str(val))
        out.pop(name, None)
    # Also drop any raw value that happens to be a 15+ digit identifier
    # under a differently-named key is NOT done here: adapters are
    # responsible for listing their sensitive fields in config.
    return out


class DatasetParser(ABC):
    """Base class for every format adapter. Subclass + register."""

    name: str = "base"
    sensitive_fields: list[str] = []

    def __init__(self, config: dict | None = None, dedup: bool = True):
        self.config = dict(config or {})
        self.dedup = bool(self.config.get("dedup", dedup))
        self.sensitive_fields = list(self.config.get("sensitive_fields") or self.sensitive_fields)
        self.blocks_found = 0
        self.duplicates_removed = 0

    # -- detection -------------------------------------------------------
    @abstractmethod
    def detect(self, sample: str) -> float:
        """Confidence in [0, 1] that *sample* is this format."""

    # -- splitting / parsing --------------------------------------------
    @abstractmethod
    def split_stream(self, fh: BinaryIO, chunk_bytes: int = 65536) -> Iterator[RawBlock]:
        """Yield raw blocks, streaming. Must reassemble blocks that
        straddle a read-chunk boundary and must not load the file."""

    @abstractmethod
    def parse_block(self, block: RawBlock) -> ParsedRecord:
        """Parse one raw block into one record."""

    def dedup_key(self, record: ParsedRecord) -> str:
        return f"{record.record_id}:{_sha(record.embedding_text)}"

    def parse_text(self, text: str) -> ParseResult:
        import io
        return self.parse_stream(io.BytesIO(text.encode()))

    def parse_file(self, path: str | Path) -> ParseResult:
        with open(path, "rb") as fh:
            return self.parse_stream(fh)

    def parse_stream(self, fh: BinaryIO, chunk_bytes: int = 65536) -> ParseResult:
        result = ParseResult()
        seen: set[str] = set()
        for block in self.split_stream(fh, chunk_bytes=chunk_bytes):
            result.blocks_found += 1
            rec = self.parse_block(block)
            rec.complete = bool(block.complete and rec.complete)
            if self.dedup:
                key = self.dedup_key(rec)
                if key in seen:
                    result.duplicates_removed += 1
                    if rec.record_id not in result.duplicate_ids:
                        result.duplicate_ids.append(rec.record_id)
                    continue
                seen.add(key)
            result.records.append(rec)
            if not rec.complete:
                result.incomplete.append(rec)
        self.blocks_found = result.blocks_found
        self.duplicates_removed = result.duplicates_removed
        return result

    def iter_records(self, fh: BinaryIO, chunk_bytes: int = 65536) -> Iterator[ParsedRecord]:
        """Streaming unique records. Default: parse_stream then yield;
        adapters with a true streaming split may override."""
        yield from self.parse_stream(fh, chunk_bytes=chunk_bytes).records

    # -- incremental aggregation (bounded memory) ------------------------
    def create_stats(self) -> dict:
        return {"blocks_found": 0, "unique_records": 0, "duplicates_removed": 0,
                "record_types": [], "incomplete_record_ids": [], "_seen": set()}

    def update_stats(self, state: dict, record: ParsedRecord) -> dict:
        state["blocks_found"] = state.get("blocks_found", 0) + 1
        seen = state.setdefault("_seen", set())
        if record.record_id in seen:
            return state
        seen.add(record.record_id)
        state["unique_records"] = state.get("unique_records", 0) + 1
        if record.record_type:
            types = state.setdefault("record_types", [])
            if record.record_type not in types:
                types.append(record.record_type)
        if not record.complete:
            state.setdefault("incomplete_record_ids", []).append(record.record_id)
        return state

    def finalize_stats(self, state: dict) -> dict:
        out = {k: v for k, v in state.items() if not k.startswith("_")}
        out["blocks_found"] = self.blocks_found or out.get("blocks_found", 0)
        out["duplicates_removed"] = self.duplicates_removed or out.get("duplicates_removed", 0)
        out["record_types"] = sorted(set(out.get("record_types") or []))
        return out

    def aggregate_stats(self, records: list[ParsedRecord]) -> dict:
        state = self.create_stats()
        for rec in records:
            self.update_stats(state, rec)
        return self.finalize_stats(state)
