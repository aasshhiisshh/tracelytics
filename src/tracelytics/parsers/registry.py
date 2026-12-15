"""Parser registry: format adapters register by name, the core looks
them up by name. Adding a format never touches the core.

Usage (10 lines, in your own code or a plugin module)::

    from tracelytics.parsers.base import DatasetParser, ParsedRecord, RawBlock
    from tracelytics.parsers.registry import register_parser

    @register_parser("my-format")
    class MyParser(DatasetParser):
        name = "my-format"
        def detect(self, sample): ...
        def split_stream(self, fh, chunk_bytes=65536): ...
        def parse_block(self, block): ...

    # then: analyzer.submit(path, parser="my-format")
    # or: parsers: {default: my-format} in YAML.
"""
from __future__ import annotations

from typing import Type

from .base import DatasetParser

_REGISTRY: dict[str, Type[DatasetParser]] = {}


def register_parser(name: str):
    """Decorator / function to register an adapter class by name."""
    def _wrap(cls: Type[DatasetParser]) -> Type[DatasetParser]:
        _REGISTRY[name] = cls
        cls.name = name
        return cls
    return _wrap


def register_parser_class(name: str, cls: Type[DatasetParser]) -> None:
    _REGISTRY[name] = cls
    cls.name = name


def list_parsers() -> list[str]:
    return sorted(_REGISTRY)


def get_parser(name: str, config: dict | None = None, **kwargs) -> DatasetParser:
    """Instantiate the named adapter. Raises ValueError for unknown names."""
    # Import the bundled adapters on first use, so the registry itself
    # has no import cycle with them.
    if name not in _REGISTRY:
        from . import generic, smf  # noqa: F401  (registers both)
    if name not in _REGISTRY:
        raise ValueError(
            f"unknown parser '{name}'; registered parsers: {list_parsers()}. "
            "Register a custom adapter with register_parser() first.")
    return _REGISTRY[name](config=config, **kwargs)


def auto_detect(sample: str, config: dict | None = None) -> tuple[str, float]:
    """Return (parser_name, confidence) for the best-matching adapter.

    Falls back to ``generic-transaction`` (confidence 0.0) when nothing
    matches: the generic adapter's line mode can ingest any text log.
    """
    if not _REGISTRY:
        from . import generic, smf  # noqa: F401
    best_name, best_conf = "generic-transaction", 0.0
    for name in list(_REGISTRY):
        try:
            conf = _REGISTRY[name](config=config).detect(sample)
        except Exception:
            continue
        if conf > best_conf:
            best_name, best_conf = name, conf
    return best_name, best_conf
