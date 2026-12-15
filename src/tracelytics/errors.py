"""Typed errors. Never silently swallow these as a generic Exception."""
from __future__ import annotations


class NetworkTraceAIError(Exception):
    pass


class IncompatibleEmbeddingError(NetworkTraceAIError):
    """Embedding model / dimension changed for an existing index."""


class IncompatibleConfigError(NetworkTraceAIError):
    """Config / schema / pipeline version is incompatible with a checkpoint."""


class CheckpointCorruptError(NetworkTraceAIError):
    """Checkpoint artifact missing or hash mismatch."""


class ProviderUnavailableError(NetworkTraceAIError):
    pass


class RateLimitError(NetworkTraceAIError):
    pass


class SimulatedCrash(NetworkTraceAIError):
    """Raised by fault injection to simulate power loss / process kill.

    It is raised *after* the current batch has been committed, exactly
    like a real crash that happens between batches.
    """


class DiskFullError(NetworkTraceAIError):
    pass
