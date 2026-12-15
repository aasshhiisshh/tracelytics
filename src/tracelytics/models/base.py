"""Provider base classes and capability / usage types."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class ModelCapabilities:
    chat: bool = False
    embedding: bool = False
    rerank: bool = False
    vision: bool = False
    context_window: int | None = None
    embedding_dim: int | None = None


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    model: str = ""
    provider: str = ""


class BaseLLMProvider(ABC):
    capabilities = ModelCapabilities(chat=True)
    provider_name = "base"

    def __init__(self, model: str, **kwargs):
        self.model = model
        self.kwargs = kwargs

    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> tuple[str, Usage]:
        raise NotImplementedError


class BaseEmbeddingProvider(ABC):
    capabilities = ModelCapabilities(embedding=True)
    provider_name = "base"

    def __init__(self, model: str, dim: int = 384, **kwargs):
        self.model = model
        self.dim = dim
        self.kwargs = kwargs

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError


class BaseRerankerProvider(ABC):
    capabilities = ModelCapabilities(rerank=True)
    provider_name = "base"

    def __init__(self, model: str, **kwargs):
        self.model = model
        self.kwargs = kwargs

    @abstractmethod
    def rerank(self, query: str, docs: list[str]) -> list[int]:
        """Return doc indices sorted best-first."""
        raise NotImplementedError
