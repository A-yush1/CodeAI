"""Reciprocal Rank Fusion: merge ranked lists that use incomparable scores.

A cosine similarity of 0.83 and a BM25 score of 14.2 measure different
things on different scales, and their distributions shift per query, so
normalising them is unreliable. RRF throws the scores away and uses only
rank position:

    score(d) = sum over lists of  1 / (k + rank_in_that_list)

Documents both retrievers rank highly rise to the top; a document found by
only one still scores, so single-method finds survive.
"""

from __future__ import annotations

from dataclasses import dataclass

# k dampens the head of each list. Without it rank 1 scores 1.0 and rank 2
# scores 0.5 — a gulf that is rarely justified, since the difference between
# the top two results is often noise. k=60 is the value from the original
# Cormack et al. paper and the common default.
DEFAULT_RRF_K = 60


@dataclass(frozen=True, slots=True)
class FusedHit:
    """A document id with its fused score and where each list ranked it."""

    doc_id: str
    score: float
    vector_rank: int | None = None
    keyword_rank: int | None = None

    @property
    def found_by_both(self) -> bool:
        return self.vector_rank is not None and self.keyword_rank is not None


def reciprocal_rank_fusion(
    vector_ids: list[str],
    keyword_ids: list[str],
    *,
    k: int = DEFAULT_RRF_K,
    limit: int | None = None,
    vector_weight: float = 1.0,
    keyword_weight: float = 1.0,
) -> list[FusedHit]:
    """Fuse two ranked id lists, best first.

    Ranks are 1-based, in the order each list was given.

    The weights exist because equal fusion is not always right. RRF gives
    both lists the same say, so fusing a strong retriever with a weak one
    drags the result below the strong one alone — measurable in the
    evaluation harness, and invisible without it. Weights let one side
    contribute more, and the harness is what says by how much.
    """
    # enumerate from 1: rank 0 would make the first result dominate.
    vector_ranks = {doc_id: i for i, doc_id in enumerate(vector_ids, start=1)}
    keyword_ranks = {doc_id: i for i, doc_id in enumerate(keyword_ids, start=1)}

    scores: dict[str, float] = {}
    for ranks, weight in ((vector_ranks, vector_weight), (keyword_ranks, keyword_weight)):
        for doc_id, rank in ranks.items():
            scores[doc_id] = scores.get(doc_id, 0.0) + weight / (k + rank)

    fused = [
        FusedHit(
            doc_id=doc_id,
            score=score,
            vector_rank=vector_ranks.get(doc_id),
            keyword_rank=keyword_ranks.get(doc_id),
        )
        for doc_id, score in scores.items()
    ]

    # Tie-break on doc_id so the ordering is deterministic across runs.
    fused.sort(key=lambda h: (-h.score, h.doc_id))
    return fused[:limit] if limit is not None else fused
