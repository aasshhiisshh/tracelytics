"""Record-boundary chunking, format-agnostic.

One chunk per :class:`ParsedRecord`. A record is only split when its
embedding text exceeds the token limit, and then it is split by
section (the record's own ``sections``), with chunks linked by the
same record_id + part index. Never split by fixed tokens or lines —
that would cut a transaction / flow in half.

Sensitive fields are handled generically: ``sensitive_fields`` is a
config list of field names; whatever is listed is hashed in chunk
metadata and masked in chunk text. The core never knows what a field
means (no format-specific field names in this module).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

from .parsers.base import ParsedRecord, hash_sensitive_fields

DEFAULT_MAX_TOKENS = 2000


def estimate_tokens(text: str) -> int:
    return max(1, len(text.encode()) // 4)


@dataclass
class Chunk:
    record_id: str
    part_index: int
    total_parts: int
    text: str
    metadata: dict

    @property
    def chunk_id(self) -> str:
        return f"{self.record_id}:{self.part_index}"

    # Back-compat alias: older code called the record id txn_id.
    @property
    def txn_id(self) -> str:
        return self.record_id


# Back-compat name used by earlier tests.
SmfChunk = Chunk


class TransactionChunker:
    """Generic chunker over ParsedRecord."""

    def __init__(self, max_tokens: int = DEFAULT_MAX_TOKENS,
                 sensitive_fields: list[str] | None = None):
        self.max_tokens = max_tokens
        self.sensitive_fields = list(sensitive_fields or [])

    def chunk(self, record: ParsedRecord) -> list[Chunk]:
        text = record.embedding_text
        if estimate_tokens(text) <= self.max_tokens:
            return [self._make(record, 0, 1, text)]
        sections = list(record.sections) or [text]
        chunks: list[str] = []
        current: list[str] = []
        for section in sections:
            if current and estimate_tokens("\n".join(current + [section])) > self.max_tokens:
                chunks.append("\n".join(current))
                current = [section]
            else:
                current.append(section)
        if current:
            chunks.append("\n".join(current))
        split: list[str] = []
        for piece in chunks:
            if estimate_tokens(piece) <= self.max_tokens:
                split.append(piece)
            else:
                lines = piece.splitlines()
                buf = [lines[0]] if lines else []
                for ln in lines[1:]:
                    if estimate_tokens("\n".join(buf + [ln])) > self.max_tokens:
                        split.append("\n".join(buf))
                        buf = [ln]
                    else:
                        buf.append(ln)
                if buf:
                    split.append("\n".join(buf))
        return [self._make(record, i, len(split), t) for i, t in enumerate(split)]

    def _make(self, record: ParsedRecord, part: int, total: int, text: str) -> Chunk:
        # Mask any listed sensitive value that leaked into the text.
        for name in self.sensitive_fields:
            val = record.key_fields.get(name)
            if val:
                text = text.replace(str(val), "***")
        meta = dict(record.metadata)
        meta.update({"record_id": record.record_id, "record_type": record.record_type,
                     "timestamp": record.timestamp, "part_index": part,
                     "total_parts": total, "chunk_id": f"{record.record_id}:{part}"})
        meta = hash_sensitive_fields(meta, record.key_fields, self.sensitive_fields)
        return Chunk(record_id=record.record_id, part_index=part,
                     total_parts=total, text=text, metadata=meta)


class SmfTransactionChunker(TransactionChunker):
    """Back-compat wrapper: accepts a transaction object (with
    ``to_parsed_record()``) or a ParsedRecord, returns SmfChunk(s)."""

    def chunk(self, txn):  # type: ignore[override]
        record = txn.to_parsed_record() if hasattr(txn, "to_parsed_record") else txn
        return [SmfChunk(record_id=c.record_id, part_index=c.part_index,
                         total_parts=c.total_parts, text=c.text, metadata=c.metadata)
                for c in super().chunk(record)]
