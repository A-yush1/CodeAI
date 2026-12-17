"""Assemble a CallGraph from a repository snapshot.

    files -> module map -> symbol registry -> import tables -> edges -> graph

The order matters: relative imports are resolved against a file's own module
path, so module paths must be established before any import can be read.
"""

from __future__ import annotations

import logging
import time

from codeai.codegraph.registry import SymbolRegistry, build_module_map
from codeai.codegraph.resolver import CallResolver, ResolutionStats
from codeai.domain import CallGraph, RepoSnapshot

logger = logging.getLogger(__name__)


def build_call_graph(
    snapshot: RepoSnapshot,
) -> tuple[CallGraph, ResolutionStats]:
    """Build the call graph for one repository snapshot."""
    started = time.perf_counter()
    files = list(snapshot.files)

    module_map = build_module_map(files)
    symbols = SymbolRegistry().index(files, module_map)
    edges, stats = CallResolver(symbols, module_map).resolve_repository(files)

    graph = CallGraph(
        repo_id=snapshot.repo_id,
        symbols=symbols,
        edges=tuple(edges),
        unresolved=dict(stats.unresolved),
    )

    logger.info(
        "call graph for %s: %d symbols, %d edges in %.2fs",
        snapshot.repo_id,
        graph.symbol_count,
        graph.edge_count,
        time.perf_counter() - started,
    )
    return graph, stats
