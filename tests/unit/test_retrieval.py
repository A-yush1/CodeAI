"""Tokenizer, BM25, reciprocal rank fusion, metrics, and the hybrid retriever."""

from __future__ import annotations

import pytest

from codeai.evaluation.metrics import ndcg_at_k, recall_at_k, reciprocal_rank
from codeai.indexing import HashEmbedder, QdrantVectorStore, collection_name_for
from codeai.retrieval import BM25Index, HybridRetriever, RetrievalConfig
from codeai.retrieval.fusion import reciprocal_rank_fusion
from codeai.retrieval.tokenizer import split_identifier, tokenize

# ---------- tokenizer ----------


@pytest.mark.parametrize(
    ("identifier", "words"),
    [
        ("super_len", ["super", "len"]),
        ("parseHTTPResponse", ["parse", "http", "response"]),
        ("HTTPAdapter", ["http", "adapter"]),
        ("MAX_RETRIES", ["max", "retries"]),
    ],
)
def test_identifiers_split_into_the_words_people_search_for(
    identifier: str, words: list[str]
) -> None:
    assert split_identifier(identifier) == words


def test_tokenize_keeps_both_the_identifier_and_its_parts() -> None:
    tokens = tokenize("def apply_tax(amount)")
    assert "tax" in tokens
    assert "amount" in tokens


# ---------- BM25 ----------


def test_bm25_finds_the_definition_by_exact_identifier(chunks) -> None:  # type: ignore[no-untyped-def]
    index = BM25Index.build(chunks)
    top = index.search("discount", limit=3)
    by_id = {c.id: c.qualified_name for c in chunks}
    assert "shop.pricing.discount" in [by_id[h.chunk_id] for h in top]


def test_bm25_never_returns_zero_score_padding(chunks) -> None:  # type: ignore[no-untyped-def]
    hits = BM25Index.build(chunks).search("discount", limit=50)
    assert hits and all(h.score > 0 for h in hits)
    assert len(hits) < len(chunks)


def test_bm25_round_trips_through_disk(chunks, tmp_path) -> None:  # type: ignore[no-untyped-def]
    index = BM25Index.build(chunks)
    path = tmp_path / "idx.json.gz"
    index.save(path)
    restored = BM25Index.load(path)
    assert [h.chunk_id for h in restored.search("apply tax")] == [
        h.chunk_id for h in index.search("apply tax")
    ]


# ---------- reciprocal rank fusion ----------


def test_rrf_rewards_agreement_between_retrievers() -> None:
    fused = reciprocal_rank_fusion(["a", "b", "c"], ["c", "d", "a"], k=60)
    order = [h.doc_id for h in fused]
    # a and c appear in both lists, so they outrank b and d, which appear once.
    assert set(order[:2]) == {"a", "c"}
    assert fused[0].found_by_both


def test_rrf_uses_ranks_not_scores_and_is_deterministic() -> None:
    first = reciprocal_rank_fusion(["x", "y"], ["y", "x"])
    second = reciprocal_rank_fusion(["x", "y"], ["y", "x"])
    assert [h.doc_id for h in first] == [h.doc_id for h in second]
    assert first[0].score == pytest.approx(first[1].score)  # symmetric tie
    assert [h.doc_id for h in first] == ["x", "y"]  # broken by id, not luck


def test_rrf_weights_shift_influence() -> None:
    fused = reciprocal_rank_fusion(["v"], ["k"], vector_weight=3.0, keyword_weight=1.0)
    assert fused[0].doc_id == "v"


# ---------- metrics ----------


def test_recall_and_reciprocal_rank() -> None:
    retrieved = ["x", "a", "y", "b"]
    assert recall_at_k(retrieved, {"a", "b"}, k=2) == 0.5
    assert recall_at_k(retrieved, {"a", "b"}, k=4) == 1.0
    assert reciprocal_rank(retrieved, {"a"}) == 0.5
    assert reciprocal_rank(retrieved, {"zzz"}) == 0.0


def test_ndcg_prefers_the_primary_answer_first() -> None:
    grades = {"primary": 2.0, "support": 1.0}
    best = ndcg_at_k(["primary", "support"], grades, k=2)
    worse = ndcg_at_k(["support", "primary"], grades, k=2)
    assert best == pytest.approx(1.0)
    assert worse < best


# ---------- the hybrid retriever, end to end ----------


@pytest.fixture
def retriever(chunks, snapshot):  # type: ignore[no-untyped-def]
    embedder = HashEmbedder()
    store = QdrantVectorStore(location=":memory:")
    collection = collection_name_for(snapshot.repo_id)
    store.ensure_collection(collection, embedder.dimension)
    store.upsert(collection, chunks, embedder.embed_chunks(chunks))
    return (
        HybridRetriever(
            embedder=embedder,
            vector_store=store,
            bm25=BM25Index.build(chunks),
            config=RetrievalConfig(final_limit=5),
        ),
        collection,
    )


def test_hybrid_search_ranks_the_definition_first_for_an_identifier(retriever) -> None:  # type: ignore[no-untyped-def]
    search, collection = retriever
    results, trace = search.search(collection, "apply_tax")
    assert results[0].chunk.qualified_name == "shop.pricing.apply_tax"
    assert trace.returned == len(results) <= 5


def test_keyword_only_hits_are_rescued_with_their_content(retriever) -> None:  # type: ignore[no-untyped-def]
    """The Module 6 bug: BM25-only hits were dropped for lack of a body."""
    search, collection = retriever
    results, _ = search.search(collection, "percent must be between 0 and 100")
    assert any(r.chunk.qualified_name == "shop.pricing.discount" for r in results)
    assert all(r.chunk.content for r in results)


def test_search_can_be_scoped_to_one_file(retriever) -> None:  # type: ignore[no-untyped-def]
    search, collection = retriever
    results, _ = search.search(collection, "total", file_path="shop/cart.py")
    assert results
    assert {r.chunk.location.file_path for r in results} == {"shop/cart.py"}


def test_search_can_be_scoped_to_chunk_kinds(retriever) -> None:  # type: ignore[no-untyped-def]
    """Same leak as file scoping: BM25 ignored the kinds filter."""
    from codeai.domain import ChunkKind

    search, collection = retriever
    wanted = [ChunkKind.FUNCTION, ChunkKind.METHOD]
    results, _ = search.search(collection, "cart total tax", kinds=wanted)
    assert results
    assert {r.chunk.kind for r in results} <= set(wanted)
