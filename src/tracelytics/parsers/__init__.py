"""Pluggable format adapters. The core depends only on
``parsers.base.DatasetParser``; each format is one registered adapter.

Bundled adapters: ``smf`` (5G SMF monitor-subscriber logs, an example)
and ``generic-transaction`` (config-driven, any delimiter-based log).
Register your own with ``parsers.registry.register_parser``.
"""
from .base import DatasetParser, ParseResult, ParsedRecord, RawBlock
from .generic import GenericTransactionParser
from .registry import auto_detect, get_parser, list_parsers, register_parser
from .smf import SmfTransaction, SmfTransactionParser, detect_smf, detect_smf_file

__all__ = [
    "DatasetParser", "ParsedRecord", "ParseResult", "RawBlock",
    "GenericTransactionParser", "SmfTransactionParser", "SmfTransaction",
    "detect_smf", "detect_smf_file",
    "auto_detect", "get_parser", "list_parsers", "register_parser",
]
