"""Ranking metrics for retrieval quality.

Four metrics, each answering a different question about the same result list:

    Recall@k     did the right code reach the model at all?
    Precision@k  how much of what reached it was worth sending?
    MRR          how far down was the first correct result?
    nDCG@k       is the *best* answer ranked above the merely relevant ones?

Recall@k is the headline for this system. The retriever feeds k chunks into a
prompt, so a correct chunk at rank 5 is just as usable as one at rank 1 —
what matters is whether it made the cut. MRR and nDCG add ordering detail.

All functions take the ranked list of retrieved ids and the set of relevant
ids, and are pure: no I/O, no global state.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence


def recall_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    """Share of relevant items that appear in the top k.

    1.0 means every correct chunk reached the model. Undefined when nothing
    is relevant, which is treated as 0.0 so a malformed question cannot
    silently inflate an average.
    """
    if not relevant:
        return 0.0
    hits = len(set(retrieved[:k]) & relevant)
    return hits / len(relevant)


def precision_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    """Share of the top k that is relevant.

    Divided by k rather than by len(retrieved): returning 2 results with 1
    correct is not the same quality as returning 5 with 1 correct, and
    dividing by the actual length would score the lazy retriever higher.
    """
    if k <= 0:
        return 0.0
    hits = len(set(retrieved[:k]) & relevant)
    return hits / k


def reciprocal_rank(retrieved: Sequence[str], relevant: set[str]) -> float:
    """1 / rank of the first relevant result, or 0 if none appears.

    Ranks are 1-based, so a correct first result scores 1.0, second 0.5,
    third 0.33. The steep drop is the point: it rewards getting the answer
    to the top, not merely into the list.
    """
    for index, item in enumerate(retrieved, start=1):
        if item in relevant:
            return 1.0 / index
    return 0.0


def dcg_at_k(retrieved: Sequence[str], grades: Mapping[str, float], k: int) -> float:
    """Discounted Cumulative Gain.

        DCG@k = sum over i of  grade_i / log2(i + 1)

    Each result contributes its relevance grade, divided by a discount that
    grows with position. log2(i+1) gives rank 1 a divisor of 1, rank 2 about
    1.58, rank 8 exactly 3 — a smooth penalty rather than a cliff.
    """
    total = 0.0
    for index, item in enumerate(retrieved[:k], start=1):
        grade = grades.get(item, 0.0)
        if grade:
            total += grade / math.log2(index + 1)
    return total


def ndcg_at_k(retrieved: Sequence[str], grades: Mapping[str, float], k: int) -> float:
    """DCG divided by the DCG of a perfect ranking, so 1.0 is the ceiling.

    Normalising matters because raw DCG depends on how many relevant items a
    question has: a question with three correct answers can score higher than
    one with a single correct answer, even when both were answered perfectly.
    nDCG makes questions comparable.

    Graded relevance is what nDCG adds over recall: with the primary answer
    graded 2 and supporting chunks graded 1, ranking the primary first scores
    higher than ranking a supporting chunk first, even though recall is the
    same for both.
    """
    ideal_order = sorted(grades.values(), reverse=True)[:k]
    ideal = sum(
        grade / math.log2(index + 1) for index, grade in enumerate(ideal_order, start=1) if grade
    )
    if ideal == 0.0:
        return 0.0
    return dcg_at_k(retrieved, grades, k) / ideal


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0
