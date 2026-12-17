"""The search pipeline: vector + keyword -> RRF -> rerank -> top results.

query
  |-- vector search (Qdrant)   --> ranked list A   semantic, fuzzy on exact names
  |-- keyword search (BM25)    --> ranked list B   exact, weak on paraphrase
  |
  RRF fusion                   --> ~20 candidates
  |
  cross-encoder rerank         --> top 5
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, replace

from codeai.domain import Chunk, ChunkKind, RetrievalSource, SearchResult
from codeai.indexing.embedder import TextEmbedder
from codeai.indexing.vector_store import VectorStore
from codeai.observability import traced
from codeai.retrieval.bm25 import BM25Index
from codeai.retrieval.fusion import (
    DEFAULT_RRF_K,
    FusedHit,
    reciprocal_rank_fusion,
)
from codeai.retrieval.reranker import IdentityReranker, Reranker
from codeai.retrieval.tokenizer import tokenize

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RetrievalConfig:
    # Each retriever returns more than we keep, because a chunk ranked 30th
    # by vectors and 2nd by keywords should still reach fusion.
    vector_candidates: int = 30
    keyword_candidates: int = 30
    fusion_candidates: int = 20  # what the reranker sees
    final_limit: int = 5  # what reaches the model
    rrf_k: int = DEFAULT_RRF_K
    # Relative influence of each retriever during fusion. Equal by default;
    # tune with the evaluation harness, never by intuition.
    vector_weight: float = 1.0
    keyword_weight: float = 1.0
    # Multiplier for a chunk whose own name is one of the query's terms.
    # BM25 normalises by length, so a short test mentioning `super_len`
    # outranks the 68-line function that defines it. Users searching an
    # identifier want the definition, so it gets lifted. 1.0 disables this.
    definition_boost: float = 2.0
    # Below this reranker score, the system says it found nothing rather
    # than handing the model weak context to invent an answer from.
    min_rerank_score: float | None = None


@dataclass(frozen=True, slots=True)
class RetrievalTrace:
    """Per-stage timings and counts, for debugging and the metrics endpoint."""

    vector_hits: int
    keyword_hits: int
    fused_hits: int
    returned: int
    vector_ms: float
    keyword_ms: float
    rerank_ms: float
    total_ms: float


class HybridRetriever:
    """Runs the full retrieval funnel for one repository's collection.

    Depends on protocols (VectorStore, TextEmbedder, Reranker), so tests can
    supply in-memory stand-ins with no server and no model download.
    """

    def __init__(
        self,
        *,
        embedder: TextEmbedder,
        vector_store: VectorStore,
        bm25: BM25Index | None = None,
        reranker: Reranker | None = None,
        config: RetrievalConfig | None = None,
    ) -> None:
        self._embedder = embedder
        self._vector_store = vector_store
        self._bm25 = bm25
        self._reranker = reranker or IdentityReranker()
        self._config = config or RetrievalConfig()

    @traced(run_type="retriever", name="hybrid.search")
    def search(
        self,
        collection: str,
        query: str,
        *,
        limit: int | None = None,
        file_path: str | None = None,
        kinds: list[ChunkKind] | None = None,
    ) -> tuple[list[SearchResult], RetrievalTrace]:
        cfg = self._config
        final_limit = limit or cfg.final_limit
        started = time.perf_counter()

        # --- stage 1: two retrievers, complementary strengths ---

        t0 = time.perf_counter()
        # vector_candidates=0 disables semantic search, mirroring bm25=None.
        # Skipping the call matters: a limit of 0 is not a valid query.
        vector_hits = (
            self._vector_store.search(
                collection,
                self._embedder.embed_query(query),
                limit=cfg.vector_candidates,
                file_path=file_path,
                kinds=kinds,
            )
            if cfg.vector_candidates > 0
            else []
        )
        vector_ms = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        keyword_hits = self._bm25.search(query, limit=cfg.keyword_candidates) if self._bm25 else []
        keyword_ms = (time.perf_counter() - t0) * 1000

        # Vector search returns whole chunks; BM25 returns ids only. Fetch the
        # bodies for keyword hits the vector side missed — those are exactly
        # the exact-identifier matches hybrid search exists to rescue, so
        # dropping them would defeat the purpose.
        by_id: dict[str, Chunk] = {h.chunk.id: h.chunk for h in vector_hits}
        keyword_ids = [h.chunk_id for h in keyword_hits]
        missing = [cid for cid in keyword_ids if cid not in by_id]
        if missing:
            by_id.update(self._vector_store.get_by_ids(collection, missing))

        # Anything still absent was deleted from the store since the BM25
        # index was built; skip it rather than failing the whole query.
        keyword_ids = [cid for cid in keyword_ids if cid in by_id]

        # The vector store applied the file and kind filters itself; BM25
        # has no notion of either, so its hits must be filtered here. Without
        # this, a search scoped to one file returned keyword matches from
        # every other file — found by the test suite, not by a user.
        if file_path is not None or kinds:
            allowed_kinds = set(kinds or [])
            keyword_ids = [
                cid
                for cid in keyword_ids
                if (file_path is None or by_id[cid].location.file_path == file_path)
                and (not allowed_kinds or by_id[cid].kind in allowed_kinds)
            ]

        # --- stage 2: fuse by rank, not by score ---

        fused = reciprocal_rank_fusion(
            [h.chunk.id for h in vector_hits],
            keyword_ids,
            k=cfg.rrf_k,
            limit=cfg.fusion_candidates,
            vector_weight=cfg.vector_weight,
            keyword_weight=cfg.keyword_weight,
        )

        # --- stage 2b: lift definitions above references to them ---
        if cfg.definition_boost != 1.0:
            fused = _boost_definitions(fused, by_id, query, cfg.definition_boost)

        # --- stage 3: rerank the shortlist precisely ---

        candidates = [by_id[f.doc_id] for f in fused]
        t0 = time.perf_counter()
        reranked = self._reranker.rerank(query, candidates, limit=final_limit)
        rerank_ms = (time.perf_counter() - t0) * 1000

        if cfg.min_rerank_score is not None:
            reranked = [(c, s) for c, s in reranked if s >= cfg.min_rerank_score]

        fused_by_id = {f.doc_id: f for f in fused}
        results = [
            SearchResult(
                chunk=chunk,
                score=score,
                source=_source_for(fused_by_id[chunk.id]),
                vector_rank=fused_by_id[chunk.id].vector_rank,
                keyword_rank=fused_by_id[chunk.id].keyword_rank,
                rerank_score=score,
            )
            for chunk, score in reranked
        ]

        trace = RetrievalTrace(
            vector_hits=len(vector_hits),
            keyword_hits=len(keyword_hits),
            fused_hits=len(fused),
            returned=len(results),
            vector_ms=vector_ms,
            keyword_ms=keyword_ms,
            rerank_ms=rerank_ms,
            total_ms=(time.perf_counter() - started) * 1000,
        )
        logger.debug("retrieval %r -> %s", query, trace)
        return results, trace


def _boost_definitions(
    fused: list[FusedHit],
    by_id: dict[str, Chunk],
    query: str,
    boost: float,
) -> list[FusedHit]:
    """Multiply the score of chunks whose own name appears in the query.

    Only an exact match on the chunk's bare name counts, so this lifts the
    definition of `super_len` without lifting everything that merely mentions
    it. Applied after fusion so both retrievers have already had their say.
    """
    terms = set(tokenize(query))
    if not terms:
        return fused

    adjusted = [
        replace(hit, score=hit.score * boost) if by_id[hit.doc_id].name.lower() in terms else hit
        for hit in fused
    ]
    adjusted.sort(key=lambda h: (-h.score, h.doc_id))
    return adjusted


def _source_for(hit: object) -> RetrievalSource:
    vector_rank = getattr(hit, "vector_rank", None)
    keyword_rank = getattr(hit, "keyword_rank", None)
    if vector_rank is not None and keyword_rank is not None:
        return RetrievalSource.BOTH
    if keyword_rank is not None:
        return RetrievalSource.KEYWORD
    return RetrievalSource.VECTOR
