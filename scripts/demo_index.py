"""Ingest a repository and make it searchable by meaning.

Usage:
    python scripts/demo_index.py                                    # this repo
    python scripts/demo_index.py https://github.com/psf/requests
    python scripts/demo_index.py . --fake        # HashEmbedder, no model download
    python scripts/demo_index.py . --memory      # embedded Qdrant, no server

Pipeline: crawl -> redact -> chunk -> embed -> Qdrant -> search.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

from codeai.indexing import (
    Embedder,
    HashEmbedder,
    QdrantVectorStore,
    TextEmbedder,
    collection_name_for,
)
from codeai.ingestion.chunker import PythonChunker
from codeai.ingestion.crawler import RepositoryCrawler
from codeai.ingestion.git_client import GitClient
from codeai.ingestion.secrets import SecretRedactor

QUESTIONS = [
    "how do we check if a user is allowed to do something",
    "where are HTTP requests retried after a failure",
    "converting a string into a date object",
    "how is authentication handled",
]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")

    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = {a for a in sys.argv[1:] if a.startswith("--")}
    source = args[0] if args else "."

    # A real model gives real semantic matching; the hash stand-in only
    # proves the wiring works and needs no download.
    embedder: TextEmbedder = HashEmbedder() if "--fake" in flags else Embedder()
    store = QdrantVectorStore(location=":memory:") if "--memory" in flags else QdrantVectorStore()

    snapshot = RepositoryCrawler(git=GitClient(), repos_dir=Path("data/repos")).crawl(source)

    redactor, chunker = SecretRedactor(), PythonChunker()
    chunks = []
    for source_file in snapshot.files:
        clean, _ = redactor.redact_file(source_file)
        chunks.extend(chunker.chunk(clean, repo_id=snapshot.repo_id))

    started = time.time()
    vectors = embedder.embed_chunks(chunks, show_progress=True)
    embed_seconds = time.time() - started

    name = collection_name_for(snapshot.repo_id)
    store.ensure_collection(name, embedder.dimension)
    store.upsert(name, chunks, vectors)

    print(f"\n{'=' * 72}")
    print(f"repo       : {snapshot.repo_id}")
    print(f"commit     : {(snapshot.commit_sha or 'n/a')[:12]}")
    print(f"files      : {snapshot.file_count}")
    print(f"chunks     : {len(chunks)}")
    print(f"embedded   : {embed_seconds:.1f}s  (dim={embedder.dimension})")
    print(f"collection : {name}  ({store.count(name)} points)")
    print(f"{'=' * 72}")

    for question in QUESTIONS:
        started = time.time()
        hits = store.search(name, embedder.embed_query(question), limit=3)
        elapsed_ms = (time.time() - started) * 1000

        print(f"\nQ: {question}   ({elapsed_ms:.0f}ms)")
        if not hits:
            print("   no results")
        for hit in hits:
            print(f"   {hit.score:.3f}  {hit.chunk.qualified_name}")
            print(f"          {hit.chunk.citation()}")


if __name__ == "__main__":
    main()
