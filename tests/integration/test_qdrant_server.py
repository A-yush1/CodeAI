"""The vector store against a real Qdrant server.

Everything else in the suite uses embedded Qdrant, which is a different
code path: in-process Python data structures, guarded by our own lock.
Production talks to a server over HTTP, with no lock of ours at all. These
tests run that path, and are skipped unless a server is named:

    CODEAI_TEST_QDRANT_URL=http://localhost:6333 pytest -m qdrant_server

CI starts one as a service container and sets the variable.
"""

from __future__ import annotations

import os
import threading
import uuid

import pytest

from codeai.domain import Chunk, ChunkKind, SourceLocation
from codeai.indexing import HashEmbedder, QdrantVectorStore, collection_name_for
from codeai.ingestion import GitClient, RepositoryCrawler
from codeai.ingestion.pipeline import IngestionPipeline
from codeai.persistence import RepositoryCatalog
from codeai.retrieval import BM25Index, HybridRetriever

URL = os.environ.get("CODEAI_TEST_QDRANT_URL")
pytestmark = [
    pytest.mark.qdrant_server,
    pytest.mark.skipif(not URL, reason="set CODEAI_TEST_QDRANT_URL to run against a server"),
]


@pytest.fixture
def store() -> QdrantVectorStore:
    return QdrantVectorStore(url=URL)


@pytest.fixture
def collection(store: QdrantVectorStore):  # type: ignore[no-untyped-def]
    name = f"test_{uuid.uuid4().hex[:10]}"
    yield name
    store.delete_collection(name)


def test_server_round_trip(store, collection, chunks) -> None:  # type: ignore[no-untyped-def]
    embedder = HashEmbedder()
    store.ensure_collection(collection, embedder.dimension)
    store.upsert(collection, chunks, embedder.embed_chunks(chunks))
    assert store.count(collection) == len(chunks)

    hits = store.search(collection, embedder.embed_query("apply tax"), limit=3)
    assert hits and all(h.chunk.content for h in hits)

    scoped = store.search(
        collection, embedder.embed_query("total"), limit=10, file_path="shop/cart.py"
    )
    assert {h.chunk.location.file_path for h in scoped} == {"shop/cart.py"}

    wanted = [c.id for c in chunks[:3]]
    assert set(store.get_by_ids(collection, wanted)) == set(wanted)

    store.delete_by_ids(collection, wanted)
    assert store.count(collection) == len(chunks) - 3


def test_a_mismatched_dimension_is_refused(store, collection) -> None:  # type: ignore[no-untyped-def]
    store.ensure_collection(collection, 384)
    with pytest.raises(Exception, match="384|dimension|size"):
        store.ensure_collection(collection, 768)


@pytest.mark.concurrency
def test_concurrent_writers_need_no_client_side_lock(store, collection) -> None:  # type: ignore[no-untyped-def]
    """The server serialises writes itself; this is why only embedded mode is locked."""
    embedder = HashEmbedder(dimension=16)
    store.ensure_collection(collection, 16)
    errors: list[BaseException] = []

    def write(worker: int) -> None:
        batch = [
            Chunk.create(
                repo_id="acme/app",
                kind=ChunkKind.FUNCTION,
                name=f"f{i}",
                qualified_name=f"m{worker}.f{i}",
                location=SourceLocation(file_path=f"m{worker}.py", start_line=1, end_line=1),
                content=f"def f{i}(): return {i}",
            )
            for i in range(200)
        ]
        try:
            for start in range(0, 200, 20):
                part = batch[start : start + 20]
                store.upsert(collection, part, embedder.embed_chunks(part))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=write, args=(w,)) for w in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert store.count(collection) == 1_200


def test_incremental_ingest_and_hybrid_search_on_a_server(
    store, fresh_sample_repo, session_factory, tmp_path
) -> None:  # type: ignore[no-untyped-def]
    pipeline = IngestionPipeline(
        crawler=RepositoryCrawler(git=GitClient(), repos_dir=tmp_path / "repos"),
        embedder=HashEmbedder(),
        vector_store=store,
        catalog=RepositoryCatalog(session_factory),
        bm25_dir=tmp_path / "bm25",
    )
    result = pipeline.ingest(str(fresh_sample_repo))
    collection = collection_name_for(result.repo_id)
    try:
        assert store.count(collection) == result.chunks_total
        assert pipeline.ingest(str(fresh_sample_repo)).skipped

        retriever = HybridRetriever(
            embedder=HashEmbedder(),
            vector_store=store,
            bm25=BM25Index.load(
                tmp_path / "bm25" / next(p.name for p in (tmp_path / "bm25").iterdir())
            ),
        )
        results, _ = retriever.search(collection, "apply_tax")
        assert results[0].chunk.qualified_name == "shop.pricing.apply_tax"
    finally:
        store.delete_collection(collection)
