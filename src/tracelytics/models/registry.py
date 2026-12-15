"""Provider registry: builtins + register_custom_adapter decorator."""
from __future__ import annotations

from ..errors import IncompatibleConfigError, ProviderUnavailableError

_REGISTRY: dict[str, type] = {}
_KIND: dict[str, str] = {}  # provider name -> kind: llm | embedding | reranker


def register_custom_adapter(name: str, kind: str = "llm"):
    """Decorator to register a user provider class without editing package code.

    Example:
        @register_custom_adapter("my-llm", kind="llm")
        class MyLLM(BaseLLMProvider): ...
    """
    def deco(cls):
        _REGISTRY[name] = cls
        _KIND[name] = kind
        return cls
    return deco


def register(name: str, cls: type, kind: str) -> None:
    _REGISTRY[name] = cls
    _KIND[name] = kind


def list_providers() -> dict[str, str]:
    return dict(_KIND)


def get_provider(name: str, model: str, kind: str, **kwargs):
    """Return a provider instance. Raises if name unknown or kind mismatches."""
    # Multi-kind aliases: echo/local serve more than one kind via different classes.
    if name == "echo" and kind == "embedding":
        from .providers import EchoEmbeddingProvider
        return EchoEmbeddingProvider(model=model, dim=kwargs.pop("dim", 384), **kwargs)
    if name == "echo" and kind == "reranker":
        from .providers import EchoRerankerProvider
        return EchoRerankerProvider(model=model, **kwargs)
    if name == "local" and kind == "reranker":
        from .providers import LocalRerankerProvider
        return LocalRerankerProvider(model=model, **kwargs)
    cls = _REGISTRY.get(name)
    if cls is None:
        raise ProviderUnavailableError(f"unknown provider '{name}' (registered: {sorted(_REGISTRY)})")
    registered_kind = _KIND.get(name)
    # echo/fake/local are multi-kind in this package; allow them for any kind
    # if their class actually implements the requested interface.
    if registered_kind not in (kind, "multi"):
        # Check the class bases as a second chance before refusing.
        from .base import BaseEmbeddingProvider, BaseLLMProvider, BaseRerankerProvider
        base_map = {"llm": BaseLLMProvider, "embedding": BaseEmbeddingProvider, "reranker": BaseRerankerProvider}
        want = base_map.get(kind)
        if want is None or not issubclass(cls, want):
            raise IncompatibleConfigError(
                f"provider '{name}' is registered as '{registered_kind}', cannot serve '{kind}' task; "
                "refusing to silently switch to an incompatible model"
            )
    return cls(model=model, **kwargs)
