"""SMF `monitor subscriber` transaction-log parser.

Format:
  monitor subscriber supi imsi-<masked> namespace smf capture-duration 900
  transaction-logs yes internal-messages yes (identifiers masked here)
  ************* TRANSACTION: <txn_id> *************
  TRANSACTION SUCCESS:
      Start Time           : 2025/10/22 16:21:09.650
      GR Instance ID       : 1
      Txn Type             : N4SessionReleaseReq(530)
      Priority             : 33
      Session Namespace    : smf(1)
      CDL Slice Name       : IDSMFD21
      Subscriber Keys      : imsi-<masked>:1:fast.t-mobile.com (pk)
  INCOMING REQUEST: ... PAYLOAD: <indented structured form>
  OUTGOING RESPONSE: ... PAYLOAD: ...
  LOG MESSAGES: ...
  ***********************************************   (block terminator)

Each block's payload is triple-encoded: the same data appears as an
indented structured form, a JSON ``--body--`` and a protobuf dump with
``\\x12`` escapes. Only the structured form is parsed for key fields;
the JSON/protobuf copies are NOT re-counted (that would triple-count
volumes) and protobuf lines are excluded from embedding text.

Noise: the monitor-start header, curl ``% Total`` progress lines, the
``Command:``/``Result start mon_sub`` lines, ``Defaulted container``
and the capture-stop lines (``command terminated with exit code 124``,
``Stop Response Disabled mon_sub ...``) are repeated inside the file,
including *inside* transaction blocks (between the ``***`` terminator
and the next ``TRANSACTION:`` marker). They are stripped before the
block hash is computed - raw hashing gives 34 "unique" blocks, noise-
stripped hashing gives the true 30 unique transactions.

PII: the raw SUPI/IMSI, MSISDN and IMEI are never stored in vector
metadata or embedding text. Metadata carries only ``supi_hash``
(sha256 of the SUPI). ``to_record()`` masks subscriber keys.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Iterator

from .base import DatasetParser, ParsedRecord, RawBlock, mask_sensitive_text
from .registry import register_parser

_TXN_MARKER = re.compile(r"^\*{10,}\s*TRANSACTION:\s*(\d+)\s*\*{10,}\s*$")
_TERMINATOR = re.compile(r"^\*{40,}\s*$", re.M)
_IP = re.compile(r"(\d{1,3}(?:\.\d{1,3}){3})")

# Lines that are capture-tool noise, not transaction content. The
# "Transaction Log received from Instance:" line is delivery metadata
# (its value varies between protocol1 / rest-ep for the same txn) and
# is also stripped, so it cannot create a false "unique" variant.
_NOISE_RES = [
    re.compile(r"^\s*monitor subscriber\s+supi\s+", re.I),
    re.compile(r"^\s*Wed\s+\w+\s+\d+\s+\d\d:\d\d:\d\d\.\d+\s+UTC"),
    re.compile(r"^\s*supi:\s*imsi-", re.I),
    re.compile(r"^\s*captureDuration:", re.I),
    re.compile(r"^\s*enableInternalMsg:", re.I),
    re.compile(r"^\s*enableTxnLog:", re.I),
    re.compile(r"^\s*namespace\(deprecated", re.I),
    re.compile(r"^\s*nf-service:", re.I),
    re.compile(r"^\s*file-name:", re.I),
    re.compile(r"^\s*gr-instance:", re.I),
    re.compile(r"^\s*% Total"),
    re.compile(r"^\s*Dload\s+Upload"),
    re.compile(r"^\s*\d+(\s+\d+){4,}\s+.*--:--:--"),
    re.compile(r"^\s*0\s+0\s+0\s"),
    re.compile(r"^\s*100\s+\d+\s+100\s+\d+\s+100\s+\d+"),
    re.compile(r"^Command:\s+--header\s+Content-type", re.I),
    re.compile(r"^Result start mon_sub", re.I),
    re.compile(r"^Starting to tail the monsub", re.I),
    re.compile(r"^Defaulted container", re.I),
    re.compile(r"^Transaction Log received from Instance:", re.I),
    re.compile(r"^command terminated with exit code", re.I),
    re.compile(r"^Stop Response Disabled mon_sub", re.I),
    re.compile(r"^\[idcp\d+-smf-data/"),
    re.compile(r"^\s*smf#\s*$"),
]

_IMSI_RE = re.compile(r"imsi-(\d{6})(\d+)(\d{3})")
_PLAIN_IMSI_RE = re.compile(r"\b310310\d{9}\b")


def mask_imsi(text: str) -> str:
    """imsi-310310<9 digits>017 -> imsi-310310****017; bare digits likewise."""
    text = _IMSI_RE.sub(lambda m: f"imsi-{m.group(1)}****{m.group(3)}", text)
    return _PLAIN_IMSI_RE.sub(lambda m: m.group(0)[:6] + "****" + m.group(0)[-3:], text)


def supi_hash(supi: str | None) -> str | None:
    if not supi:
        return None
    return hashlib.sha256(supi.encode()).hexdigest()


def strip_noise_lines(text: str) -> str:
    out = []
    for line in text.splitlines():
        if _TERMINATOR.match(line):
            continue
        if any(rx.search(line) for rx in _NOISE_RES):
            continue
        out.append(line)
    # Drop leading/trailing blank lines left by stripping.
    while out and not out[0].strip():
        out.pop(0)
    while out and not out[-1].strip():
        out.pop()
    return "\n".join(out)


def detect_smf(sample: str) -> bool:
    """True if the sample looks like an SMF monitor-subscriber log."""
    return ("monitor subscriber" in sample
            and "TRANSACTION:" in sample
            and "Session Namespace" in sample
            and "smf" in sample.lower())


def detect_smf_file(path: str | Path) -> bool:
    with open(path, "rb") as f:
        sample = f.read(65536).decode("utf-8", errors="replace")
    return detect_smf(sample)


def _first(pattern: str, text: str, flags: int = 0) -> str | None:
    m = re.search(pattern, text, flags)
    return m.group(1).strip() if m else None


def _int(pattern: str, text: str) -> int | None:
    v = _first(pattern, text)
    try:
        return int(v) if v is not None else None
    except ValueError:
        return None


@dataclass
class SmfTransaction:
    txn_id: str
    start_time: str | None = None
    txn_type: str | None = None
    txn_code: int | None = None
    priority: int | None = None
    gr_instance: int | None = None
    namespace: str | None = None
    slice_name: str | None = None
    subscriber_keys: str | None = None
    subscriber_state: str | None = None
    supi: str | None = None
    dnn: str | None = None
    pdu_session_id: int | None = None
    rat_type: str | None = None
    request_message: str | None = None
    request_description: str | None = None
    request_source: str | None = None
    request_destination: str | None = None
    response_message: str | None = None
    response_description: str | None = None
    response_source: str | None = None
    response_destination: str | None = None
    seid: str | None = None
    seqno: int | None = None
    charging_id: str | None = None
    cmnid: str | None = None  # N4 common id; equals the charging id in this capture
    cause: int | None = None
    # Usage reports from the structured N4 payload (one entry per
    # UsageReport[i]; the JSON/protobuf copies are not re-counted).
    usage_reports: list[dict] = field(default_factory=list)
    # N40 charging usage (MultipleUnitUsage), same dedup rule.
    charging_usage: list[dict] = field(default_factory=list)
    trigger_types: list[str] = field(default_factory=list)
    has_json_body: bool = False
    protobuf_present: bool = False
    protobuf_bytes: int = 0
    complete: bool = True
    block_hash: str = ""
    raw_clean: str = ""

    # -- derived ------------------------------------------------------
    @property
    def total_volume(self) -> int | None:
        """Session total volume. All UsageReports of one N4 release carry
        the *same* session total (one per rating-group/service), so this
        is the distinct value, NOT the sum over reports."""
        vols = {r["total_volume"] for r in self.usage_reports if r.get("total_volume") is not None}
        if vols:
            return max(vols)
        vols = {c["total_volume"] for c in self.charging_usage if c.get("total_volume") is not None}
        return max(vols) if vols else None

    @property
    def uplink_volume(self) -> int | None:
        vols = {r["uplink_volume"] for r in self.usage_reports if r.get("uplink_volume") is not None}
        if vols:
            return max(vols)
        vols = {c["uplink_volume"] for c in self.charging_usage if c.get("uplink_volume") is not None}
        return max(vols) if vols else None

    @property
    def downlink_volume(self) -> int | None:
        vols = {r["downlink_volume"] for r in self.usage_reports if r.get("downlink_volume") is not None}
        if vols:
            return max(vols)
        vols = {c["downlink_volume"] for c in self.charging_usage if c.get("downlink_volume") is not None}
        return max(vols) if vols else None

    @property
    def duration_seconds(self) -> int | None:
        durs = {r["duration"] for r in self.usage_reports if r.get("duration") is not None}
        if durs:
            return max(durs)
        durs = {c["duration"] for c in self.charging_usage if c.get("duration") is not None}
        return max(durs) if durs else None

    @property
    def rating_groups(self) -> list[int]:
        return sorted({r["rating_group"] for r in self.usage_reports if r.get("rating_group") is not None})

    @property
    def service_ids(self) -> list[int]:
        ids = {r["service_id"] for r in self.usage_reports if r.get("service_id") is not None}
        ids |= {c["service_id"] for c in self.charging_usage if c.get("service_id") is not None}
        return sorted(ids)

    def canonical_summary(self) -> str:
        """Compact embedding text: header + request/response + key fields
        + usage totals. NOT the full triple-encoded payload, NOT protobuf."""
        lines = [
            f"SMF transaction {self.txn_id} {self.txn_type or ''} at {self.start_time or 'unknown'}",
            f"Slice {self.slice_name or ''} namespace {self.namespace or ''} priority {self.priority}",
        ]
        if self.subscriber_keys:
            lines.append(f"Subscriber keys (masked): {mask_imsi(self.subscriber_keys)}")
        if self.dnn:
            lines.append(f"DNN {self.dnn} PDU session {self.pdu_session_id} RAT {self.rat_type or ''}")
        if self.request_message:
            lines.append(f"Request: {self.request_message} {self.request_source or ''} -> {self.request_destination or ''}")
        if self.response_message:
            lines.append(f"Response: {self.response_message} {self.response_source or ''} -> {self.response_destination or ''}")
        keys = []
        for label, val in [("SEID", self.seid), ("Seqno", self.seqno),
                           ("ChargingId", self.charging_id), ("Cmnid", self.cmnid),
                           ("Cause", self.cause)]:
            if val is not None:
                keys.append(f"{label}={val}")
        if keys:
            lines.append("Key fields: " + " ".join(str(k) for k in keys))
        if self.total_volume is not None:
            lines.append(
                f"Usage: total_volume={self.total_volume} uplink={self.uplink_volume} "
                f"downlink={self.downlink_volume} duration_s={self.duration_seconds} "
                f"usage_reports={len(self.usage_reports)} "
                f"rating_groups={self.rating_groups} service_ids={self.service_ids}")
        if self.trigger_types:
            lines.append("Triggers: " + ", ".join(sorted(set(self.trigger_types))))
        if self.protobuf_present:
            lines.append(f"Protobuf payload present ({self.protobuf_bytes} bytes, content excluded)")
        if not self.complete:
            lines.append("NOTE: transaction truncated at end of file")
        return "\n".join(lines)

    def embedding_text(self) -> str:
        text = self.canonical_summary()
        # No protobuf escapes and no unmasked 15-digit IMSI in any form.
        assert "\\x" not in text and re.search(r"imsi-\d{15}", text) is None
        assert _PLAIN_IMSI_RE.search(text) is None
        return text

    def metadata(self) -> dict:
        """Vector metadata. Raw IMSI/MSISDN/IMEI are never stored here."""
        return {
            "txn_id": self.txn_id,
            "txn_type": self.txn_type,
            "start_time": self.start_time,
            "supi_hash": supi_hash(self.supi),
            "slice": self.slice_name,
            "dnn": self.dnn,
            "pdu_session_id": self.pdu_session_id,
            "rat_type": self.rat_type,
            "source": self.request_source,
            "destination": self.request_destination,
            "total_volume": self.total_volume,
            "duration_seconds": self.duration_seconds,
            "complete": self.complete,
        }

    @property
    def session_signature(self) -> str | None:
        """Identifies one PDU session's usage, reported twice (N4 usage
        report + N40 charging data). Two txns with the same
        (total_volume, duration) are the same session, not two sessions."""
        if self.total_volume is None or self.duration_seconds is None:
            return None
        return f"{self.total_volume}:{self.duration_seconds}"

    def to_parsed_record(self) -> ParsedRecord:
        """Core-facing record: the only shape the pipeline/chunkers see.
        All SMF-specific field names live in ``key_fields`` / metadata
        here, never in the core."""
        key_fields = {
            "seid": self.seid, "seqno": self.seqno, "charging_id": self.charging_id,
            "cmnid": self.cmnid, "cause": self.cause, "dnn": self.dnn,
            "pdu_session_id": self.pdu_session_id, "rat_type": self.rat_type,
            "total_volume": self.total_volume, "uplink_volume": self.uplink_volume,
            "downlink_volume": self.downlink_volume, "duration_seconds": self.duration_seconds,
            "rating_groups": self.rating_groups, "service_ids": self.service_ids,
            "trigger_types": self.trigger_types, "session_signature": self.session_signature,
            "slice_name": self.slice_name, "priority": self.priority,
            "complete": self.complete, "block_hash": self.block_hash,
            "supi": self.supi,
        }
        key_fields = {k: v for k, v in key_fields.items() if v is not None}
        summary = self.canonical_summary()
        metadata = self.metadata()
        metadata.update({"record_id": self.txn_id, "record_type": self.txn_type,
                         "timestamp": self.start_time, "source": self.request_source,
                         "destination": self.request_destination})
        return ParsedRecord(
            record_id=self.txn_id, timestamp=self.start_time, record_type=self.txn_type,
            source=self.request_source, destination=self.request_destination,
            key_fields=key_fields, summary_text=summary, embedding_text=self.embedding_text(),
            metadata=metadata, complete=self.complete,
            sections=[summary],
        )

    def to_record(self) -> dict:
        """Pipeline record: summary + fields, IMSI masked, no raw payload."""
        src_ip = _IP.search(self.request_source or "")
        dst_ip = _IP.search(self.request_destination or "")
        return {
            "packet_no": 0,  # set by the pipeline to the txn ordinal
            "smf_txn_id": self.txn_id,
            "txn_type": self.txn_type,
            "start_time": self.start_time,
            "summary": self.canonical_summary(),
            "raw": self.canonical_summary(),
            "src": src_ip.group(1) if src_ip else "0.0.0.0",
            "dst": dst_ip.group(1) if dst_ip else "0.0.0.0",
            "protocol": (self.txn_type or "UNKNOWN").split("(")[0],
            "port": 0,
            "bytes": self.total_volume or len(self.canonical_summary().encode()),
            "supi_hash": supi_hash(self.supi),
            "dnn": self.dnn,
            "pdu_session_id": self.pdu_session_id,
            "rat_type": self.rat_type,
            "total_volume": self.total_volume,
            "duration_seconds": self.duration_seconds,
            "rating_groups": self.rating_groups,
            "service_ids": self.service_ids,
            "trigger_types": self.trigger_types,
            "complete": self.complete,
            "block_hash": self.block_hash,
            "session_signature": self.session_signature,
            "metadata": self.metadata(),
        }


@dataclass
class SmfParseResult:
    transactions: list[SmfTransaction] = field(default_factory=list)  # unique, first-seen order
    blocks_found: int = 0
    duplicates_removed: int = 0
    duplicate_txn_ids: list[str] = field(default_factory=list)
    incomplete: list[SmfTransaction] = field(default_factory=list)
    noise_lines_removed: int = 0


def _parse_usage_reports(section: str) -> list[dict]:
    """Parse UsageReport[i] sections of the structured payload only."""
    reports = []
    starts = list(re.finditer(r"UsageReport\[(\d+)\]:", section))
    for i, m in enumerate(starts):
        end = starts[i + 1].start() if i + 1 < len(starts) else len(section)
        chunk = section[m.start():end]
        # Stop at the next top-level section inside the chunk (JSON body
        # starts after the structured payload; UsageReport[ only occurs
        # in the structured form, so this is a safety net).
        reports.append({
            "index": int(m.group(1)),
            "urr_id": _int(r"UrrId:\s*(\d+)", chunk),
            "rating_group": _int(r"RatingGroup:\s*(\d+)", chunk),
            "service_id": _int(r"ServiceId:\s*(\d+)", chunk),
            "total_volume": _int(r"TotalVolume:\s*(\d+)", chunk),
            "uplink_volume": _int(r"UplinkVolume:\s*(\d+)", chunk),
            "downlink_volume": _int(r"DownlinkVolume:\s*(\d+)", chunk),
            "duration": _int(r"DurationMeasurement:\s*(\d+)", chunk),
            "start_time_epoch": _int(r"StartTime:\s*(\d+)", chunk),
            "end_time_epoch": _int(r"EndTime:\s*(\d+)", chunk),
            "first_packet_epoch": _int(r"TimeOfFirstPacket:\s*(\d+)", chunk),
            "last_packet_epoch": _int(r"TimeOfLastPacket:\s*(\d+)", chunk),
            "termr": _first(r"TERMR:\s*(true|false)", chunk) == "true",
        })
    return reports


def _parse_charging_usage(section: str) -> list[dict]:
    usage = []
    starts = list(re.finditer(r"MultipleUnitUsage\[(\d+)\]:", section))
    for i, m in enumerate(starts):
        end = starts[i + 1].start() if i + 1 < len(starts) else len(section)
        chunk = section[m.start():end]
        usage.append({
            "index": int(m.group(1)),
            "total_volume": _int(r"TotalVolume:\s*(\d+)", chunk),
            "uplink_volume": _int(r"UplinkVolume:\s*(\d+)", chunk),
            "downlink_volume": _int(r"DownlinkVolume:\s*(\d+)", chunk),
            "duration": _int(r"\bTime:\s*(\d+)", chunk),
            "service_id": _int(r"ServiceId:\s*(\d+)", chunk),
            "qos_id": _first(r"QosId:\s*(\S+)", chunk),
        })
    return usage


def parse_block(txn_id: str, raw_block: str) -> SmfTransaction:
    clean = strip_noise_lines(raw_block)
    block_hash = hashlib.sha256(clean.encode()).hexdigest()
    # Protobuf / JSON detection on the *raw* block (before stripping).
    proto_lines = [ln for ln in raw_block.splitlines() if "\\x" in ln]
    # Request / response sections (clean block).
    req_m = re.search(r"INCOMING REQUEST:\n(.*?)(?=\nOUTGOING RESPONSE:|\nLOG MESSAGES:|\Z)", clean, re.S)
    resp_m = re.search(r"OUTGOING RESPONSE:\n(.*?)(?=\nLOG MESSAGES:|\Z)", clean, re.S)
    req = req_m.group(1) if req_m else ""
    resp = resp_m.group(1) if resp_m else ""
    header = clean.split("INCOMING REQUEST:")[0]

    txn_type_full = _first(r"Txn Type\s*:\s*([^\n]+)", header)
    txn_type, txn_code = None, None
    if txn_type_full:
        mm = re.match(r"(.+?)\((\d+)\)\s*$", txn_type_full)
        if mm:
            txn_type, txn_code = mm.group(1), int(mm.group(2))
        else:
            txn_type = txn_type_full

    sub_keys = _first(r"Subscriber Keys\s*:\s*([^\n]+)", header)
    supi = None
    dnn = None
    pdu_id = None
    if sub_keys:
        # imsi-<digits>:<pdu>:<dnn> (pk)
        mm = re.search(r"(imsi-\d+):(\d+):([^\s(]+)", sub_keys)
        if mm:
            supi, pdu_id, dnn = mm.group(1), int(mm.group(2)), mm.group(3)
    if supi is None:
        supi = _first(r"Supi:\s*(imsi-\d+)", clean)
    if supi is None:
        bare = _first(r"Supi:\s*(\d{15})", clean)
        supi = f"imsi-{bare}" if bare else None
    if dnn is None:
        dnn = _first(r"Metadata\s*\[\w+\s+\w+\s+([^\s\]]+)", clean)
    if dnn is None:
        dnn = _first(r"(fast\.[\w.-]+)", clean)
    if pdu_id is None:
        pdu_id = _int(r"PduSessionId\s*:?\s*\"?(?:imsi-\d+:)?(\d+)\"?", clean)
    rat = _first(r"RatType:\s*\"?([A-Za-z0-9]+)\"?", clean)
    if rat in (None, "None"):
        mm = re.search(r"Metadata\s*\[(\w+)\s+", clean)
        rat = mm.group(1) if mm else None
    if rat is None and "WLAN" in clean:
        rat = "WLAN"

    # SEID/Seqno/ChargingId: prefer the request section (the response
    # carries a different SEID for the same transaction).
    seid = _first(r"Seid:\s*(\d+)", req) or _first(r"Seid:\s*(\d+)", clean)
    seqno = _int(r"Seqno:\s*(\d+)", req) or _int(r"Seqno:\s*(\d+)", clean)
    charging = _first(r"ChargingId:\s*(\d+)", clean)
    cmnid = _first(r"Cmnid:\s*(\d+)", req) or _first(r"Cmnid:\s*(\d+)", clean)
    cause = _int(r"Cause:\s*(\d+)", resp) or _int(r"Cause:\s*(\d+)", clean)

    # Structured payload only: cut the JSON body / protobuf off before
    # parsing usage reports, so the triple encoding cannot triple-count.
    structured = clean.split("--body--")[0]
    # The protobuf dump is the tail of the structured section in some
    # blocks; UsageReport[ does not occur there, so no extra cut needed.
    usage = _parse_usage_reports(structured)
    charging_usage = _parse_charging_usage(structured)
    triggers = sorted(set(re.findall(r"TriggerType:\s*(\w+)", structured)))

    return SmfTransaction(
        txn_id=txn_id,
        start_time=_first(r"Start Time\s*:\s*([^\n]+)", header),
        txn_type=txn_type, txn_code=txn_code,
        priority=_int(r"Priority\s*:\s*(\d+)", header),
        gr_instance=_int(r"GR Instance ID\s*:\s*(\d+)", header),
        namespace=_first(r"Session Namespace\s*:\s*([^\n]+)", header),
        slice_name=_first(r"CDL Slice Name\s*:\s*([^\n]+)", header),
        subscriber_keys=sub_keys,
        subscriber_state=_first(r"Subscriber State\s*:\s*([^\n]+)", header),
        supi=supi, dnn=dnn, pdu_session_id=pdu_id, rat_type=rat,
        request_message=_first(r"Message:\s*([^\n]+)", req),
        request_description=_first(r"Description:\s*([^\n]+)", req),
        request_source=_first(r"Source:\s*([^\n]+)", req),
        request_destination=_first(r"Destination:\s*([^\n]+)", req),
        response_message=_first(r"Message:\s*([^\n]+)", resp),
        response_description=_first(r"Description:\s*([^\n]+)", resp),
        response_source=_first(r"Source:\s*([^\n]+)", resp),
        response_destination=_first(r"Destination:\s*([^\n]+)", resp),
        seid=seid, seqno=seqno, charging_id=charging, cmnid=cmnid, cause=cause,
        usage_reports=usage, charging_usage=charging_usage,
        trigger_types=triggers,
        has_json_body="--body--" in clean,
        protobuf_present=bool(proto_lines),
        protobuf_bytes=sum(len(ln.encode()) for ln in proto_lines),
        complete=True,  # caller sets False for a truncated final block
        block_hash=block_hash, raw_clean=clean,
    )


@register_parser("smf")
class SmfTransactionParser(DatasetParser):
    """Split an SMF log into transactions, dedup exact duplicates.

    Dedup key is (txn_id, sha256 of the noise-stripped block). A block
    split across chunk boundaries is reassembled by ``parse_stream``;
    a final block with no terminator is returned with
    ``complete=False`` instead of raising.

    This class is ONE adapter implementing :class:`DatasetParser`;
    every SMF-specific regex/field lives in this module only.
    """
    name = "smf"
    sensitive_fields = ["supi", "msisdn", "imei"]

    def __init__(self, config: dict | None = None, dedup: bool = True,
                 strip_protobuf: bool = True):
        cfg = dict(config or {})
        if "sensitive_fields" not in cfg:
            cfg["sensitive_fields"] = list(self.sensitive_fields)
        super().__init__(config=cfg, dedup=cfg.get("dedup", dedup))
        self.strip_protobuf = bool(cfg.get("strip_protobuf", strip_protobuf))  # protobuf never enters embedding text

    # -- DatasetParser interface -----------------------------------------
    def detect(self, sample: str) -> float:
        if detect_smf(sample):
            return 1.0
        if "TRANSACTION:" in sample and "smf" in sample.lower():
            return 0.7
        if "TRANSACTION:" in sample:
            return 0.2
        return 0.0

    def split_stream(self, fh: BinaryIO, chunk_bytes: int = 65536) -> Iterator[RawBlock]:
        """Yield raw transaction blocks, streaming (reassembles blocks
        split across read-chunk boundaries)."""
        buf = ""
        current_id: str | None = None
        current_lines: list[str] = []
        terminated = False

        def _flush():
            nonlocal current_id, current_lines, terminated
            if current_id is not None:
                yield RawBlock(text="\n".join(current_lines), record_id=current_id,
                               complete=terminated)
            current_id, current_lines, terminated = None, [], False

        while True:
            data = fh.read(chunk_bytes)
            if not data:
                break
            buf += data.decode("utf-8", errors="replace")
            *lines, buf = buf.split("\n")
            for line in lines:
                m = _TXN_MARKER.match(line)
                if m:
                    yield from _flush()
                    current_id, current_lines, terminated = m.group(1), [], False
                    continue
                if _TERMINATOR.match(line) and current_id is not None:
                    terminated = True
                    current_lines.append(line)
                    continue
                if current_id is not None:
                    current_lines.append(line)
        if buf.strip() and current_id is not None:
            current_lines.append(buf)
        yield from _flush()

    def parse_block(self, block: RawBlock) -> ParsedRecord:  # type: ignore[override]
        txn = parse_block(block.record_id or "unknown", block.text)
        txn.complete = bool(block.complete)
        return txn.to_parsed_record()

    def dedup_key(self, record: ParsedRecord) -> str:
        block_hash = record.key_fields.get("block_hash") or ""
        return f"{record.record_id}:{block_hash}"

    def iter_records(self, fh: BinaryIO, chunk_bytes: int = 65536) -> Iterator[ParsedRecord]:
        # parse_stream already handles the monitor-header default-SUPI
        # and noise-stripped dedup; yield its unique transactions.
        result = self.parse_stream(fh, chunk_bytes=chunk_bytes)
        self.blocks_found = result.blocks_found
        self.duplicates_removed = result.duplicates_removed
        for txn in result.transactions:
            yield txn.to_parsed_record()

    # -- incremental stats (session totals are an SMF concept, so the
    #    aggregation lives here, in the adapter, not in the core) -------
    def create_stats(self) -> dict:
        state = super().create_stats()
        state.update({"unique_transactions": 0, "sessions": {}, "session_count": 0,
                      "total_volume_bytes": 0, "uplink_bytes": 0, "downlink_bytes": 0})
        return state

    def update_stats(self, state: dict, record: ParsedRecord) -> dict:
        super().update_stats(state, record)
        seen = state.setdefault("_seen", set())
        # super() already added the id; sessions are keyed by the
        # distinct (total_volume, duration) signature in key_fields.
        sig = record.key_fields.get("session_signature")
        if sig and sig not in state["sessions"]:
            state["sessions"][sig] = {
                "total_volume": record.key_fields.get("total_volume"),
                "uplink_volume": record.key_fields.get("uplink_volume"),
                "downlink_volume": record.key_fields.get("downlink_volume"),
                "duration_seconds": record.key_fields.get("duration_seconds"),
                "txn_types": []}
        if sig:
            state["sessions"][sig]["txn_types"].append(record.record_type)
        state["unique_transactions"] = len(seen)
        return state

    def finalize_stats(self, state: dict) -> dict:
        sessions = state.get("sessions", {})
        out = super().finalize_stats(state)
        out.update({
            "unique_transactions": state.get("unique_transactions", 0),
            "txn_types": sorted(set(state.get("record_types") or [])),
            "incomplete_txn_ids": sorted(state.get("incomplete_record_ids") or []),
            "sessions": sessions,
            "session_count": len(sessions),
            "total_volume_bytes": sum(s.get("total_volume") or 0 for s in sessions.values()),
            "uplink_bytes": sum(s.get("uplink_volume") or 0 for s in sessions.values()),
            "downlink_bytes": sum(s.get("downlink_volume") or 0 for s in sessions.values()),
        })
        return out

    def parse_text(self, text: str) -> SmfParseResult:
        default_supi = _first(r"monitor subscriber supi\s+(imsi-\d+)", text, re.I)
        return self._parse_blocks(self._split(text, terminated=True), default_supi=default_supi)

    def parse_file(self, path: str | Path) -> SmfParseResult:
        with open(path, "rb") as f:
            return self.parse_stream(f)

    def parse_stream(self, fh: BinaryIO, chunk_bytes: int = 65536) -> SmfParseResult:
        """Streaming split: a TRANSACTION marker may straddle a chunk
        boundary, so keep an undecoded tail buffer and only split on
        complete marker lines."""
        buf = ""
        pending: list[tuple[str, str, bool]] = []  # (txn_id, block, terminated)
        current_id: str | None = None
        current_lines: list[str] = []
        preamble_lines: list[str] = []
        terminated = False

        def flush() -> None:
            nonlocal current_id, current_lines, terminated
            if current_id is not None:
                pending.append((current_id, "\n".join(current_lines), terminated))
            current_id, current_lines, terminated = None, [], False

        while True:
            data = fh.read(chunk_bytes)
            if not data:
                break
            buf += data.decode("utf-8", errors="replace")
            # Only split on complete lines; the last partial line stays.
            *lines, buf = buf.split("\n")
            for line in lines:
                m = _TXN_MARKER.match(line)
                if m:
                    flush()
                    current_id = m.group(1)
                    current_lines = []
                    terminated = False
                    continue
                if _TERMINATOR.match(line) and current_id is not None:
                    terminated = True
                    current_lines.append(line)
                    continue
                if current_id is not None:
                    current_lines.append(line)
                else:
                    preamble_lines.append(line)
        if buf.strip():
            # Trailing partial line (no newline at EOF).
            if current_id is not None:
                current_lines.append(buf)
            # else: trailing capture-stop noise, ignore
        flush()
        default_supi = _first(r"monitor subscriber supi\s+(imsi-\d+)",
                              "\n".join(preamble_lines), re.I)
        return self._parse_blocks(pending, default_supi=default_supi)

    def _split(self, text: str, terminated: bool) -> list[tuple[str, str, bool]]:
        parts = re.split(r"(?m)^\*{10,}\s*TRANSACTION:\s*(\d+)\s*\*{10,}\s*$", text)
        out = []
        for i in range(1, len(parts), 2):
            block = parts[i + 1]
            term = bool(_TERMINATOR.search(block))
            out.append((parts[i], block, term))
        return out

    def _parse_blocks(self, blocks: list[tuple[str, str, bool]],
                      default_supi: str | None = None) -> SmfParseResult:
        result = SmfParseResult()
        seen: dict[str, SmfTransaction] = {}
        noise_before = 0
        for txn_id, raw, term in blocks:
            result.blocks_found += 1
            txn = parse_block(txn_id, raw)
            txn.complete = bool(term)
            if txn.supi is None and default_supi:
                # The capture monitors a single subscriber (header:
                # `monitor subscriber supi imsi-...`); internal txns
                # that carry no SUPI of their own belong to it.
                txn.supi = default_supi
            noise_before += sum(1 for ln in raw.splitlines()
                                if any(rx.search(ln) for rx in _NOISE_RES) or _TERMINATOR.match(ln))
            if self.dedup:
                key = f"{txn_id}:{txn.block_hash}"
                if key in seen:
                    result.duplicates_removed += 1
                    if txn_id not in result.duplicate_txn_ids:
                        result.duplicate_txn_ids.append(txn_id)
                    continue
                seen[key] = txn
            result.transactions.append(txn)
            if not txn.complete:
                result.incomplete.append(txn)
        result.noise_lines_removed = noise_before
        return result
