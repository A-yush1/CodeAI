"""Call graph: symbol registry, import resolution, and impact analysis."""

from codeai.codegraph.builder import build_call_graph
from codeai.codegraph.imports import ImportTable, parse_imports
from codeai.codegraph.registry import ModuleMap, SymbolRegistry, build_module_map
from codeai.codegraph.resolver import (
    CallResolver,
    ResolutionStats,
    UnresolvedReason,
)

__all__ = [
    "CallResolver",
    "ImportTable",
    "ModuleMap",
    "ResolutionStats",
    "SymbolRegistry",
    "UnresolvedReason",
    "build_call_graph",
    "build_module_map",
    "parse_imports",
]
