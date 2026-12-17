"""Build a repository's call graph and run impact-analysis queries.

Usage:
    python scripts/demo_graph.py                                   # this repo
    python scripts/demo_graph.py https://github.com/psf/requests
    python scripts/demo_graph.py https://github.com/psf/requests requests.utils.super_len

With a symbol name, prints that symbol's callers, callees and blast radius.
Without one, prints the most-depended-on symbols in the repository.
"""

from __future__ import annotations

import collections
import logging
import sys
from pathlib import Path

from codeai.codegraph import build_call_graph
from codeai.ingestion.crawler import RepositoryCrawler
from codeai.ingestion.git_client import GitClient


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")

    source = sys.argv[1] if len(sys.argv) > 1 else "."
    symbol = sys.argv[2] if len(sys.argv) > 2 else None

    snapshot = RepositoryCrawler(git=GitClient(), repos_dir=Path("data/repos")).crawl(source)
    graph, stats = build_call_graph(snapshot)

    print(f"\n{'=' * 74}")
    print(f"repo     : {graph.repo_id}")
    print(f"symbols  : {graph.symbol_count}")
    print(f"edges    : {graph.edge_count}")
    print(f"{'=' * 74}")
    print("call site outcomes")
    print(f"  resolved to a repo symbol : {stats.resolved}")
    print(f"  target outside this repo  : {stats.out_of_scope}  (stdlib, third party)")
    print(f"  needs type inference      : {stats.needs_type_inference}  (obj.method())")
    print(f"  dynamic                   : {stats.dynamic}  (super(), getattr, ...)")
    print(f"  ignored builtins          : {stats.ignored}")
    print(f"  in-scope resolution rate  : {stats.rate:.0%}")

    if symbol:
        _describe(graph, symbol)
    else:
        _overview(graph)


def _describe(graph, symbol: str) -> None:  # type: ignore[no-untyped-def]
    if symbol not in graph.symbols:
        close = [s for s in graph.symbols if symbol.lower() in s.lower()][:8]
        print(f"\n'{symbol}' not found.")
        if close:
            print("did you mean:")
            for name in close:
                print(f"   {name}")
        return

    definition = graph.symbols[symbol]
    callers = graph.callers_of(symbol)
    callees = graph.callees_of(symbol)
    blast = graph.blast_radius(symbol, depth=3)

    print(f"\n{'-' * 74}")
    print(f"{symbol}")
    print(f"  defined at : {definition.location.citation()}")
    print(f"  signature  : {definition.signature}")

    print(f"\n  called by ({len(callers)}):")
    for name in callers or ["   (nothing in this repository)"]:
        print(f"     {name}")

    print(f"\n  calls ({len(callees)}):")
    for name in callees or ["   (nothing in this repository)"]:
        print(f"     {name}")

    print(f"\n  blast radius ({len(blast)} symbols within 3 hops):")
    by_distance: dict[int, list[str]] = collections.defaultdict(list)
    for name, distance in blast.items():
        by_distance[distance].append(name)
    for distance in sorted(by_distance):
        names = sorted(by_distance[distance])
        print(f"     {distance} hop{'s' if distance > 1 else ' '}: {len(names)}")
        for name in names[:6]:
            print(f"        {name}")
        if len(names) > 6:
            print(f"        ... and {len(names) - 6} more")


def _overview(graph) -> None:  # type: ignore[no-untyped-def]
    counts = collections.Counter(edge.callee for edge in graph.edges)

    print("\nmost depended-on symbols (changing these has the widest impact):")
    for name, count in counts.most_common(12):
        location = graph.symbols[name].location.citation()
        print(f"   {count:>3} callers  {name}")
        print(f"                {location}")

    orphans = [
        name
        for name, sym in graph.symbols.items()
        if not graph.callers_of(name) and sym.kind.value != "class"
    ]
    print(f"\nsymbols with no callers in this repo: {len(orphans)}")
    print("   (public API, entry points, or genuinely dead code)")


if __name__ == "__main__":
    main()
