"""Compare vector-only, keyword-only and hybrid retrieval on one repository.

Usage:
    python scripts/demo_search.py https://github.com/psf/requests
    python scripts/demo_search.py . --fake --memory      # no downloads, no server
    python scripts/demo_search.py . --rerank             # add the cross-encoder

Shows where each retriever wins: semantic search on paraphrased questions,
BM25 on exact identifiers, hybrid on both.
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
    collection_name_for,
)
from codeai.ingestion.chunker import PythonChunker
from codeai.ingestion.crawler import RepositoryCrawler
from codeai.ingestion.git_client import GitClient
from codeai.ingestion.secrets import SecretRedactor
from codeai.retrieval import (
    BM25Index,
    CrossEncoderReranker,
    HybridRetriever,
    RetrievalConfig,
)

QUERIES = [
    # Exact identifiers: BM25 territory.
    "HTTPAdapter",
    "cookiejar_from_dict",
    # Paraphrased intent: the embedder's territory.
    "how do we decide whether to follow a redirect",
    "where is the request body encoded before sending",
]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")

    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = {a for a in sys.argv[1:] if a.startswith("--")}
    source = args[0] if args else "."

    embedder: TextEmbedder = HashEmbedder() if "--fake" in flags else Embedder()
    store = QdrantVectorStore(location=":memory:") if "--memory" in flags else QdrantVectorStore()
    reranker = CrossEncoderReranker() if "--rerank" in flags else None

    snapshot = RepositoryCrawler(git=GitClient(), repos_dir=Path("data/repos")).crawl(source)
    redactor, chunker = SecretRedactor(), PythonChunker()
    chunks = []
    for source_file in snapshot.files:
        clean, _ = redactor.redact_file(source_file)
        chunks.extend(chunker.chunk(clean, repo_id=snapshot.repo_id))

    name = collection_name_for(snapshot.repo_id)
    store.ensure_collection(name, embedder.dimension)
    store.upsert(name, chunks, embedder.embed_chunks(chunks))

    bm25 = BM25Index.build(chunks)
    bm25.save(Path("data/bm25") / f"{snapshot.repo_id.replace('/', '__')}.bm25.json.gz")

    config = RetrievalConfig(final_limit=3)
    # Same pipeline three ways: disabling one retriever isolates its effect.
    modes = {
        "vector only": HybridRetriever(
            embedder=embedder,
            vector_store=store,
            bm25=None,
            reranker=reranker,
            config=config,
        ),
        "hybrid": HybridRetriever(
            embedder=embedder,
            vector_store=store,
            bm25=bm25,
            reranker=reranker,
            config=config,
        ),
    }

    print(
        f"\nrepo: {snapshot.repo_id}   chunks: {len(chunks)}   "
        f"terms: {bm25.term_count}   rerank: {'on' if reranker else 'off'}"
    )

    for query in QUERIES:
        print(f"\n{'=' * 76}\nQ: {query}")

        keyword_only = bm25.search(query, limit=3)
        by_id = {c.id: c for c in chunks}
        print("\n  keyword only (BM25)")
        for hit in keyword_only:
            print(f"    {hit.score:6.2f}  {by_id[hit.chunk_id].qualified_name}")

        for label, retriever in modes.items():
            results, trace = retriever.search(name, query)
            print(f"\n  {label}  ({trace.total_ms:.0f}ms)")
            for result in results:
                marker = {"both": "V+K", "vector": "V  ", "keyword": "  K"}[result.source.value]
                print(f"    {marker}  {result.chunk.qualified_name}")
                print(f"         {result.chunk.citation()}")


if __name__ == "__main__":
    main()
