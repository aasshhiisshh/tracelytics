"""Config-driven generic transaction-log parser (``generic-transaction``).

No domain is hardcoded. Everything that makes a format a format is
supplied in config (YAML ``parsers.generic-transaction`` or a dict):

    delimiter:        regex for the line that starts a new record
                      (default: alphanumeric transaction id)
    id_pattern:       regex with group 1 = record id
    timestamp_pattern: regex with group 1 = timestamp
    type_pattern:     regex with group 1 = record type
    header_field_pattern: regex ``Key: Value`` lines -> key_fields
    key_field_patterns: {name: regex} extra named fields to extract
    noise_patterns:   [regex, ...] lines to strip before parsing/hashing
    sensitive_fields: [field, ...] values hashed in metadata, masked in text
    chunk_by:         transaction | line
    dedup:            true | false

Defaults work for ``--- TRANSACTION <id> ---`` style logs. A file with
no delimiter at all falls back to line mode: one record per non-empty
line, using the same key-field / timestamp extraction. Binary files
are never passed here (the pipeline handles .pcap/.pcapng separately).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import BinaryIO, Iterator

from .base import DatasetParser, ParsedRecord, ParseResult, RawBlock, mask_sensitive_text
from .registry import register_parser

_IP_RE = re.compile(r"(\d{1,3}(?:\.\d{1,3}){3})")
_PROTO_RE = re.compile(r"\b(TCP|UDP|ICMP|HTTP|HTTPS|DNS|TLS)\b", re.I)
_PORT_RE = re.compile(r"(?:port|dstport|dport)[=: ](\d+)", re.I)

DEFAULTS = {
    "delimiter": r"^---+\s*TRANSACTION\s+([A-Za-z0-9][A-Za-z0-9_-]*)\s*---+",
    "id_pattern": r"(?:^|\s)(?:id|txn|transaction|order|record)[-_]?(?:id)?\s*[:=#]\s*([A-Za-z0-9][A-Za-z0-9_-]*)",
    "timestamp_pattern": r"(\d{4}[-/]\d{2}[-/]\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d+)?|\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})",
    "type_pattern": r"(?:type|Txn Type|record_type|event)\s*[:=]\s*([A-Za-z][A-Za-z0-9_.-]*)",
    "header_field_pattern": r"^\s*([A-Za-z][A-Za-z0-9_ .-]{0,40}?)\s*[:=]\s*(.+?)\s*$",
    "key_field_patterns": {},
    "noise_patterns": [],
    "sensitive_fields": [],
    "chunk_by": "transaction",
    "dedup": True,
    "max_tokens_per_chunk": 2000,
}


def _compile(pattern: str | None):
    return re.compile(pattern) if pattern else None


@register_parser("generic-transaction")
class GenericTransactionParser(DatasetParser):
    name = "generic-transaction"

    def __init__(self, config: dict | None = None, dedup: bool = True):
        merged = {**DEFAULTS, **(config or {})}
        # key_field_patterns / noise_patterns may be shared defaults; copy them.
        merged["key_field_patterns"] = dict(merged.get("key_field_patterns") or {})
        merged["noise_patterns"] = list(merged.get("noise_patterns") or [])
        merged["sensitive_fields"] = list(merged.get("sensitive_fields") or [])
        super().__init__(config=merged, dedup=dedup)
        # Delimiter is a start-of-line pattern: compile with MULTILINE
        # so search() finds it on any line (Pattern.search(string, pos)
        # takes pos, not flags, as its 2nd arg — passing re.M there
        # silently starts the search at offset 8).
        self.delimiter_re = re.compile(merged["delimiter"], re.M) if merged.get("delimiter") else None
        self.id_re = _compile(merged.get("id_pattern"))
        self.timestamp_re = _compile(merged.get("timestamp_pattern"))
        self.type_re = _compile(merged.get("type_pattern"))
        self.header_re = _compile(merged.get("header_field_pattern"))
        self.key_res = {k: _compile(v) for k, v in merged["key_field_patterns"].items()}
        self.noise_res = [_compile(p) for p in merged["noise_patterns"] if p]
        self.sensitive_fields = merged["sensitive_fields"]

    # -- detection -------------------------------------------------------
    def detect(self, sample: str) -> float:
        if not sample.strip():
            return 0.0
        if self.delimiter_re and self.delimiter_re.search(sample):
            return 0.9
        hits = 0
        if self.id_re and len(self.id_re.findall(sample)) >= 3:
            hits += 1
        if self.timestamp_re and self.timestamp_re.search(sample):
            hits += 1
        if self.type_re and self.type_re.search(sample):
            hits += 1
        if hits >= 2:
            return 0.6
        if hits == 1:
            return 0.3
        return 0.15  # any text log can be ingested in line mode

    # -- splitting -------------------------------------------------------
    def _is_noise(self, line: str) -> bool:
        return any(rx.search(line) for rx in self.noise_res if rx)

    def split_stream(self, fh: BinaryIO, chunk_bytes: int = 65536) -> Iterator[RawBlock]:
        buf = ""
        current_id: str | None = None
        current_lines: list[str] = []
        line_no = 0
        seen_delimiter = False

        def flush_transaction():
            nonlocal current_id, current_lines
            if current_id is not None:
                yield RawBlock(text="\n".join(current_lines), record_id=current_id, complete=True)
            current_id, current_lines = None, []

        while True:
            data = fh.read(chunk_bytes)
            if not data:
                break
            buf += data.decode("utf-8", errors="replace")
            *lines, buf = buf.split("\n")
            for line in lines:
                line_no += 1
                m = self.delimiter_re.match(line) if self.delimiter_re else None
                if m:
                    seen_delimiter = True
                    yield from flush_transaction()
                    current_id = m.group(1) if m.groups() else f"block-{line_no}"
                    current_lines = [line]
                    continue
                if current_id is not None:
                    current_lines.append(line)
                else:
                    # No delimiter (yet): line mode, one record per line.
                    if line.strip() and not self._is_noise(line):
                        yield RawBlock(text=line, record_id=f"line-{line_no}", complete=True)
        if buf.strip() and not self._is_noise(buf):
            if current_id is not None:
                current_lines.append(buf)
            elif not seen_delimiter:
                yield RawBlock(text=buf, record_id=f"line-{line_no + 1}", complete=True)
        yield from flush_transaction()

    # -- parsing ---------------------------------------------------------
    def parse_block(self, block: RawBlock) -> ParsedRecord:
        raw = block.text
        clean_lines = [ln for ln in raw.splitlines() if not self._is_noise(ln)]
        clean = "\n".join(clean_lines)
        record_id = block.record_id
        if not record_id:
            m = self.id_re.search(clean) if self.id_re else None
            record_id = m.group(1) if m else "unknown"
        ts_m = self.timestamp_re.search(clean) if self.timestamp_re else None
        timestamp = ts_m.group(1) if ts_m else None
        type_m = self.type_re.search(clean) if self.type_re else None
        record_type = type_m.group(1) if type_m else None
        key_fields: dict = {}
        for ln in clean_lines[:40]:
            hm = self.header_re.match(ln) if self.header_re else None
            if hm:
                key = hm.group(1).strip().lower().replace(" ", "_")
                if key not in key_fields:
                    key_fields[key] = hm.group(2).strip()
        for name, rx in self.key_res.items():
            m = rx.search(clean) if rx else None
            if m:
                key_fields[name] = m.group(1)
        # Line-mode enrichment (IPs / protocol / port / length), same
        # fields the old line parser produced, now inside the adapter.
        ips = _IP_RE.findall(clean)
        proto_m = _PROTO_RE.search(clean)
        port_m = _PORT_RE.search(clean)
        if ips:
            key_fields.setdefault("src_ip", ips[0])
            if len(ips) > 1:
                key_fields.setdefault("dst_ip", ips[1])
        if proto_m:
            key_fields.setdefault("protocol", proto_m.group(1).upper())
        if port_m:
            key_fields.setdefault("port", int(port_m.group(1)))
        key_fields.setdefault("bytes", len(raw.encode(errors="ignore")))
        if record_type is None:
            record_type = key_fields.get("protocol") or "record"
        source = key_fields.get("source") or key_fields.get("src_ip") or key_fields.get("from")
        destination = key_fields.get("destination") or key_fields.get("dst_ip") or key_fields.get("to")
        # Summary: header line + key fields + first content lines.
        head = f"Record {record_id}" + (f" {record_type}" if record_type else "") + (f" at {timestamp}" if timestamp else "")
        kf_lines = [f"{k}={v}" for k, v in list(key_fields.items())[:12]]
        body = [ln.strip() for ln in clean_lines if ln.strip()][:5]
        summary = "\n".join([head] + kf_lines + body)
        summary = mask_sensitive_text(summary, key_fields, self.sensitive_fields)
        metadata = {"record_id": record_id, "record_type": record_type,
                    "timestamp": timestamp, "source": source, "destination": destination}
        metadata.update({k: v for k, v in key_fields.items() if k not in metadata})
        # Sensitive values: hash in metadata, never raw.
        from .base import hash_sensitive_fields
        metadata = hash_sensitive_fields(metadata, key_fields, self.sensitive_fields)
        return ParsedRecord(
            record_id=record_id, timestamp=timestamp, record_type=record_type,
            source=str(source) if source else None,
            destination=str(destination) if destination else None,
            key_fields=key_fields, summary_text=summary,
            embedding_text=clean if str(record_id).startswith("line-") else summary,
            metadata=metadata, complete=block.complete,
            sections=[summary],
        )

    def iter_records(self, fh: BinaryIO, chunk_bytes: int = 65536) -> Iterator[ParsedRecord]:
        """True streaming: dedup by key as blocks arrive, bounded memory
        apart from the set of dedup keys (one hash per unique record)."""
        seen: set[str] = set()
        for block in self.split_stream(fh, chunk_bytes=chunk_bytes):
            self.blocks_found += 1
            rec = self.parse_block(block)
            rec.complete = bool(block.complete and rec.complete)
            if self.dedup:
                key = self.dedup_key(rec)
                if key in seen:
                    self.duplicates_removed += 1
                    continue
                seen.add(key)
            yield rec

    def dedup_key(self, record: ParsedRecord) -> str:
        # In line mode, record IDs are line numbers and would otherwise
        # prevent identical lines from deduplicating.  Transaction mode
        # keeps record_id plus content hash for stable duplicate detection.
        if record.record_id.startswith("line-"):
            import hashlib
            content_hash = hashlib.sha256(record.embedding_text.encode()).hexdigest()
            return content_hash
        return super().dedup_key(record)
