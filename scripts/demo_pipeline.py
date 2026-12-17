"""Run the full ingestion pipeline and show the catalog.

Usage:
    python scripts/demo_pipeline.py https://github.com/psf/requests
    python scripts/demo_pipeline.py . --force        # re-embed everything
    python scripts/demo_pipeline.py --list           # just show the catalog
    python scripts/demo_pipeline.py . --fake --memory

Run it twice on the same repository to see incremental ingestion: the second
run detects the unchanged commit and does no work.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from codeai.indexing import (
    Embedder,
    HashEmbedder,
    QdrantVectorStore,
    TextEmbedder,
)
from codeai.ingestion import GitClient, IngestionPipeline, RepositoryCrawler
from codeai.persistence import (
    RepositoryCatalog,
    create_database_engine,
    create_session_factory,
)
from codeai.settings import settings


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")

    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = {a for a in sys.argv[1:] if a.startswith("--")}

    engine = create_database_engine(settings.database_path)
    catalog = RepositoryCatalog(create_session_factory(engine))

    if "--list" in flags:
        _print_catalog(catalog)
        return

    embedder: TextEmbedder = HashEmbedder() if "--fake" in flags else Embedder()
    store = (
        QdrantVectorStore(location=":memory:")
        if "--memory" in flags
        else QdrantVectorStore(url=settings.qdrant_url)
    )

    pipeline = IngestionPipeline(
        crawler=RepositoryCrawler(
            git=GitClient(timeout_seconds=settings.git_timeout_seconds),
            repos_dir=Path(settings.repos_dir),
        ),
        embedder=embedder,
        vector_store=store,
        catalog=catalog,
        bm25_dir=Path(settings.bm25_dir),
    )

    result = pipeline.ingest(args[0] if args else ".", force="--force" in flags)

    print(f"\n{'=' * 70}")
    print(f"repo    : {result.repo_id}")
    print(f"commit  : {result.commit_sha or 'not a git repository'}")

    if result.skipped:
        print("\nNothing changed since the last ingest. No work done.")
        print(f"elapsed : {result.elapsed_seconds:.2f}s")
        return

    print(
        f"\nfiles   : {result.files_total} total, {result.files_changed} changed, "
        f"{result.files_removed} removed"
    )
    print(
        f"chunks  : {result.chunks_total} total, {result.chunks_embedded} embedded, "
        f"{result.chunks_deleted} deleted"
    )
    print(f"secrets : {result.secrets_redacted} redacted")
    print(f"graph   : {result.symbols} symbols, {result.edges} edges")

    print("\nstage timings")
    for stage, seconds in result.stage_seconds.items():
        share = seconds / result.elapsed_seconds * 100 if result.elapsed_seconds else 0
        bar = "#" * int(share / 3)
        print(f"  {stage:<10} {seconds:>6.2f}s  {share:>4.0f}%  {bar}")
    print(f"  {'total':<10} {result.elapsed_seconds:>6.2f}s")

    print()
    _print_catalog(catalog)


def _print_catalog(catalog: RepositoryCatalog) -> None:
    records = catalog.list_all()
    if not records:
        print("catalog is empty")
        return

    print(
        f"{'repo':<34} {'status':<8} {'commit':<9} "
        f"{'files':>6} {'chunks':>7} {'symbols':>8} {'edges':>6}"
    )
    print("-" * 84)
    for record in records:
        print(
            f"{record.repo_id[:34]:<34} {record.status:<8} "
            f"{(record.commit_sha or '-')[:8]:<9} {record.file_count:>6} "
            f"{record.chunk_count:>7} {record.symbol_count:>8} {record.edge_count:>6}"
        )
        if record.last_error:
            print(f"    error: {record.last_error[:70]}")


if __name__ == "__main__":
    main()
