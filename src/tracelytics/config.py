"""YAML config: model-agnostic, per-task models, validation, config hash."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .errors import IncompatibleConfigError

PACKAGE_VERSION = "0.1.0"
PIPELINE_VERSION = "1"
SCHEMA_VERSION = "1"
PARSER_VERSION = "1"

# Known models: capability + context window + embedding dim.
# Unknown models are allowed for local / custom providers, but a *known*
# model used for the wrong task is a hard error (never silently switch).
MODEL_CATALOG: dict[str, dict[str, Any]] = {
    "openai:gpt-4o-mini": {"capabilities": {"chat"}, "context_window": 128000},
    "openai:gpt-4o": {"capabilities": {"chat"}, "context_window": 128000},
    "openai:text-embedding-3-small": {"capabilities": {"embedding"}, "context_window": 8192, "embedding_dim": 1536},
    "anthropic:claude-sonnet-4-5": {"capabilities": {"chat"}, "context_window": 200000},
    "anthropic:claude-haiku-4-5": {"capabilities": {"chat"}, "context_window": 200000},
    "google:gemini-2.5-flash": {"capabilities": {"chat", "vision"}, "context_window": 1000000},
    "huggingface:BAAI/bge-small-en-v1.5": {"capabilities": {"embedding"}, "context_window": 512, "embedding_dim": 384},
    "huggingface:BAAI/bge-base-en-v1.5": {"capabilities": {"embedding"}, "context_window": 512, "embedding_dim": 768},
    "ollama:llama3.1:8b": {"capabilities": {"chat"}, "context_window": 128000},
    "ollama:llama3.2:3b": {"capabilities": {"chat"}, "context_window": 128000},
    "local:bge-small": {"capabilities": {"embedding"}, "context_window": 512, "embedding_dim": 384},
    "local:cross-encoder": {"capabilities": {"rerank"}, "context_window": 512},
}

# Which capability each task needs.
TASK_CAPABILITY: dict[str, str] = {
    "trace_summary": "chat",
    "root_cause_analysis": "chat",
    "solution_recommendation": "chat",
    "llm_investigation": "chat",
    "embeddings": "embedding",
    "reranking": "rerank",
    "vision_analysis": "vision",
}

# Providers that can serve each capability (registry names).
PROVIDER_KIND: dict[str, str] = {
    "openai": "chat", "anthropic": "chat", "google": "chat", "gemini": "chat",
    "ollama": "chat", "vllm": "chat", "lm_studio": "chat", "openai-compatible": "chat",
    "echo": "chat", "fake": "chat",
    "huggingface": "embedding", "local": "embedding",
}


@dataclass
class TaskConfig:
    provider: str
    model: str
    context_window: int | None = None
    max_tokens: int | None = None
    temperature: float | None = None
    api_key_env: str | None = None
    base_url: str | None = None
    embedding_dim: int | None = None

    def capability_key(self) -> str:
        return f"{self.provider}:{self.model}"

    def resolved_embedding_dim(self) -> int | None:
        if self.embedding_dim:
            return self.embedding_dim
        entry = MODEL_CATALOG.get(self.capability_key())
        return entry.get("embedding_dim") if entry else None

    def resolved_context_window(self) -> int | None:
        if self.context_window:
            return self.context_window
        entry = MODEL_CATALOG.get(self.capability_key())
        return entry.get("context_window") if entry else None


@dataclass
class FallbackConfig:
    enabled: bool = True
    providers: list[str] = field(default_factory=list)


@dataclass
class RetryConfig:
    max_attempts: int = 5
    exponential_backoff: bool = True
    base_delay: float = 0.1


@dataclass
class AIConfig:
    default_provider: str = "openai"
    tasks: dict[str, TaskConfig] = field(default_factory=dict)
    fallback: FallbackConfig = field(default_factory=FallbackConfig)
    retry: RetryConfig = field(default_factory=RetryConfig)

    def embedding_identity(self) -> str:
        """Stable identity for the embedding space. Changing this invalidates indexes."""
        emb = self.tasks.get("embeddings")
        if emb is None:
            return "none"
        dim = emb.resolved_embedding_dim() or 384
        return f"{emb.provider}:{emb.model}:{dim}"

    def embedding_dim(self) -> int:
        emb = self.tasks.get("embeddings")
        if emb is None:
            return 384
        return emb.resolved_embedding_dim() or 384


@dataclass
class SmfParserConfig:
    dedup: bool = True
    strip_protobuf: bool = True
    chunk_by: str = "transaction"
    max_tokens_per_chunk: int = 2000
    sensitive_fields: list[str] = field(default_factory=lambda: ["supi", "msisdn", "imei"])


@dataclass
class GenericParserConfig:
    delimiter: str = r"^---+\s*TRANSACTION\s+([A-Za-z0-9][A-Za-z0-9_-]*)\s*---+"
    id_pattern: str = r"(?:^|\s)(?:id|txn|transaction|order|record)[-_]?(?:id)?\s*[:=#]\s*([A-Za-z0-9][A-Za-z0-9_-]*)"
    timestamp_pattern: str = r"(\d{4}[-/]\d{2}[-/]\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d+)?|\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})"
    type_pattern: str = r"(?:type|Txn Type|record_type|event)\s*[:=]\s*([A-Za-z][A-Za-z0-9_.-]*)"
    header_field_pattern: str = r"^\s*([A-Za-z][A-Za-z0-9_ .-]{0,40}?)\s*[:=]\s*(.+?)\s*$"
    key_field_patterns: dict[str, str] = field(default_factory=dict)
    noise_patterns: list[str] = field(default_factory=list)
    sensitive_fields: list[str] = field(default_factory=list)
    chunk_by: str = "transaction"
    dedup: bool = True
    max_tokens_per_chunk: int = 2000

    def to_dict(self) -> dict:
        return {"delimiter": self.delimiter, "id_pattern": self.id_pattern,
                "timestamp_pattern": self.timestamp_pattern, "type_pattern": self.type_pattern,
                "header_field_pattern": self.header_field_pattern,
                "key_field_patterns": dict(self.key_field_patterns),
                "noise_patterns": list(self.noise_patterns),
                "sensitive_fields": list(self.sensitive_fields),
                "chunk_by": self.chunk_by, "dedup": self.dedup,
                "max_tokens_per_chunk": self.max_tokens_per_chunk}


@dataclass
class ParsersConfig:
    default: str = "auto"
    sensitive_fields: list[str] = field(default_factory=lambda: ["supi", "msisdn", "imei"])
    smf: SmfParserConfig = field(default_factory=SmfParserConfig)
    generic: GenericParserConfig = field(default_factory=GenericParserConfig)

    def adapter_config(self, name: str) -> dict:
        """Config dict passed to the named adapter (core never reads
        format-specific keys itself)."""
        if name == "smf":
            return {"dedup": self.smf.dedup, "strip_protobuf": self.smf.strip_protobuf,
                    "chunk_by": self.smf.chunk_by, "max_tokens_per_chunk": self.smf.max_tokens_per_chunk,
                    "sensitive_fields": list(self.smf.sensitive_fields or self.sensitive_fields)}
        if name == "generic-transaction":
            d = self.generic.to_dict()
            d["sensitive_fields"] = list(self.generic.sensitive_fields or self.sensitive_fields)
            return d
        return {"sensitive_fields": list(self.sensitive_fields)}


@dataclass
class PipelineConfig:
    batch_size: int = 50
    data_dir: str = "./data"
    report_template: str = "default"
    parser_version: str = PARSER_VERSION


@dataclass
class AppConfig:
    ai: AIConfig = field(default_factory=AIConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
    parsers: ParsersConfig = field(default_factory=ParsersConfig)
    raw: dict[str, Any] = field(default_factory=dict)

    def config_hash(self) -> str:
        canonical = json.dumps(self.raw, sort_keys=True, default=str)
        return hashlib.sha256(canonical.encode()).hexdigest()

    def validate(self) -> None:
        """Validate every task: provider known-ish, capability matches, context window sane."""
        for task_name, task in self.ai.tasks.items():
            needed = TASK_CAPABILITY.get(task_name)
            if needed is None:
                continue  # user-defined task, no catalog check
            entry = MODEL_CATALOG.get(task.capability_key())
            if entry is not None:
                if needed not in entry["capabilities"]:
                    raise IncompatibleConfigError(
                        f"task '{task_name}' needs capability '{needed}' but model "
                        f"'{task.provider}:{task.model}' only offers {sorted(entry['capabilities'])}; "
                        "refusing to silently switch to an incompatible model"
                    )
            # Context window: if caller set max_tokens above window, fail fast.
            window = task.resolved_context_window()
            if window and task.max_tokens and task.max_tokens > window:
                raise IncompatibleConfigError(
                    f"task '{task_name}' max_tokens {task.max_tokens} exceeds context window {window}"
                )
        # Fallback providers must be real provider names, not arbitrary strings.
        known = {"openai", "anthropic", "google", "gemini", "ollama", "vllm",
                 "lm_studio", "openai-compatible", "huggingface", "local", "echo", "fake"}
        for p in self.ai.fallback.providers:
            if p not in known:
                raise IncompatibleConfigError(f"unknown fallback provider '{p}'")
        if self.pipeline.batch_size < 1:
            raise IncompatibleConfigError("pipeline.batch_size must be >= 1")
        if self.parsers.smf.chunk_by not in ("transaction",):
            raise IncompatibleConfigError(f"parsers.smf.chunk_by must be 'transaction', got '{self.parsers.smf.chunk_by}'")
        if self.parsers.smf.max_tokens_per_chunk < 1:
            raise IncompatibleConfigError("parsers.smf.max_tokens_per_chunk must be >= 1")
        if self.parsers.generic.chunk_by not in ("transaction", "line"):
            raise IncompatibleConfigError(f"parsers.generic-transaction.chunk_by must be 'transaction' or 'line', got '{self.parsers.generic.chunk_by}'")
        if self.parsers.generic.max_tokens_per_chunk < 1:
            raise IncompatibleConfigError("parsers.generic-transaction.max_tokens_per_chunk must be >= 1")
        import re as _re
        for label, pat in [("generic delimiter", self.parsers.generic.delimiter),
                           ("generic id_pattern", self.parsers.generic.id_pattern),
                           ("generic timestamp_pattern", self.parsers.generic.timestamp_pattern),
                           ("generic type_pattern", self.parsers.generic.type_pattern)]:
            try:
                _re.compile(pat)
            except Exception as exc:
                raise IncompatibleConfigError(f"parsers.generic-transaction {label} is not a valid regex: {exc}") from exc
            for p in self.parsers.generic.noise_patterns:
                _re.compile(p)


def load_config(path: str | Path) -> AppConfig:
    path = Path(path)
    raw = yaml.safe_load(path.read_text()) or {}
    ai_raw = raw.get("ai", {}) or {}
    tasks: dict[str, TaskConfig] = {}
    for name, t in (ai_raw.get("tasks", {}) or {}).items():
        tasks[name] = TaskConfig(
            provider=t.get("provider", ai_raw.get("default_provider", "openai")),
            model=t.get("model", ""),
            context_window=t.get("context_window"),
            max_tokens=t.get("max_tokens"),
            temperature=t.get("temperature"),
            api_key_env=t.get("api_key_env"),
            base_url=t.get("base_url"),
            embedding_dim=t.get("embedding_dim"),
        )
    fallback_raw = ai_raw.get("fallback", {}) or {}
    retry_raw = ai_raw.get("retry", {}) or {}
    pipe_raw = raw.get("pipeline", {}) or {}
    parsers_raw = raw.get("parsers", {}) or {}
    smf_raw = parsers_raw.get("smf", {}) or {}
    gen_raw = parsers_raw.get("generic-transaction", {}) or parsers_raw.get("generic", {}) or {}
    cfg = AppConfig(
        parsers=ParsersConfig(
            default=str(parsers_raw.get("default", "auto")),
            sensitive_fields=list(parsers_raw.get("sensitive_fields", ["supi", "msisdn", "imei"])),
            smf=SmfParserConfig(
                dedup=bool(smf_raw.get("dedup", True)),
                strip_protobuf=bool(smf_raw.get("strip_protobuf", True)),
                chunk_by=str(smf_raw.get("chunk_by", "transaction")),
                max_tokens_per_chunk=int(smf_raw.get("max_tokens_per_chunk", 2000)),
                sensitive_fields=list(smf_raw.get("sensitive_fields", parsers_raw.get("sensitive_fields", ["supi", "msisdn", "imei"]))),
            ),
            generic=GenericParserConfig(
                delimiter=str(gen_raw.get("delimiter", GenericParserConfig.delimiter)),
                id_pattern=str(gen_raw.get("id_pattern", GenericParserConfig.id_pattern)),
                timestamp_pattern=str(gen_raw.get("timestamp_pattern", GenericParserConfig.timestamp_pattern)),
                type_pattern=str(gen_raw.get("type_pattern", GenericParserConfig.type_pattern)),
                header_field_pattern=str(gen_raw.get("header_field_pattern", GenericParserConfig.header_field_pattern)),
                key_field_patterns=dict(gen_raw.get("key_field_patterns", {})),
                noise_patterns=list(gen_raw.get("noise_patterns", [])),
                sensitive_fields=list(gen_raw.get("sensitive_fields", [])),
                chunk_by=str(gen_raw.get("chunk_by", "transaction")),
                dedup=bool(gen_raw.get("dedup", True)),
                max_tokens_per_chunk=int(gen_raw.get("max_tokens_per_chunk", 2000)),
            ),
        ),
        ai=AIConfig(
            default_provider=ai_raw.get("default_provider", "openai"),
            tasks=tasks,
            fallback=FallbackConfig(enabled=fallback_raw.get("enabled", True),
                                    providers=list(fallback_raw.get("providers", []))),
            retry=RetryConfig(max_attempts=int(retry_raw.get("max_attempts", 5)),
                              exponential_backoff=bool(retry_raw.get("exponential_backoff", True)),
                              base_delay=float(retry_raw.get("base_delay", 0.1))),
        ),
        pipeline=PipelineConfig(
            batch_size=int(pipe_raw.get("batch_size", 50)),
            data_dir=str(pipe_raw.get("data_dir", "./data")),
            report_template=str(pipe_raw.get("report_template", "default")),
            parser_version=str(pipe_raw.get("parser_version", PARSER_VERSION)),
        ),
        raw=raw,
    )
    cfg.validate()
    return cfg


def default_config() -> AppConfig:
    """Offline-safe default: echo LLM + deterministic local embeddings."""
    cfg = AppConfig(
        ai=AIConfig(
            default_provider="echo",
            tasks={
                "trace_summary": TaskConfig(provider="echo", model="echo-1"),
                "root_cause_analysis": TaskConfig(provider="echo", model="echo-1"),
                "solution_recommendation": TaskConfig(provider="echo", model="echo-1"),
                "llm_investigation": TaskConfig(provider="echo", model="echo-1"),
                "embeddings": TaskConfig(provider="local", model="bge-small", embedding_dim=384),
                "reranking": TaskConfig(provider="local", model="cross-encoder"),
            },
            fallback=FallbackConfig(enabled=True, providers=["echo"]),
            retry=RetryConfig(max_attempts=3, exponential_backoff=True),
        ),
        raw={"ai": {"default_provider": "echo"}},
    )
    cfg.validate()
    return cfg
