"""Run a golden dataset against several retrieval configurations and compare.

The point is not a single score — it is a controlled comparison. Every
configuration sees the same questions, the same index and the same chunks,
so a difference in score can only come from the retrieval strategy.

Configurations evaluated by default:

    vector          semantic search alone
    bm25            keyword search alone
    hybrid          both, fused by Reciprocal Rank Fusion
    hybrid+rerank   fused, then rescored by a cross-encoder

That ladder is what turns "hybrid search improved retrieval" into a number
with a named baseline.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from codeai.evaluation.dataset import GoldenDataset, GoldenQuestion
from codeai.evaluation.metrics import (
    mean,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from codeai.indexing.embedder import TextEmbedder
from codeai.indexing.vector_store import VectorStore
from codeai.retrieval.bm25 import BM25Index
from codeai.retrieval.hybrid import HybridRetriever, RetrievalConfig
from codeai.retrieval.reranker import Reranker

logger = logging.getLogger(__name__)

# Report at several depths: k=1 shows whether the top hit is right, k=5 is
# what the agent actually receives, k=10 shows headroom a reranker could use.
REPORT_K = (1, 3, 5, 10)


@dataclass(frozen=True, slots=True)
class QuestionResult:
    """One configuration's outcome on one question."""

    question_id: str
    category: str
    retrieved: tuple[str, ...]  # qualified names, best first
    recall_at_5: float
    reciprocal_rank: float
    first_hit_rank: int | None
    latency_ms: float


@dataclass(frozen=True, slots=True)
class ConfigurationReport:
    """Aggregate scores for one configuration over the whole dataset."""

    name: str
    recall: dict[int, float] = field(default_factory=dict)
    precision: dict[int, float] = field(default_factory=dict)
    ndcg: dict[int, float] = field(default_factory=dict)
    mrr: float = 0.0
    answered: int = 0  # questions with at least one relevant result in top 5
    total: int = 0
    mean_latency_ms: float = 0.0
    per_question: tuple[QuestionResult, ...] = ()

    def recall_by_category(self) -> dict[str, float]:
        grouped: dict[str, list[float]] = {}
        for result in self.per_question:
            grouped.setdefault(result.category, []).append(result.recall_at_5)
        return {name: mean(values) for name, values in grouped.items()}


class EvaluationRunner:
    """Evaluates retrieval configurations against one golden dataset."""

    def __init__(
        self,
        *,
        collection: str,
        embedder: TextEmbedder,
        vector_store: VectorStore,
        bm25: BM25Index,
        reranker: Reranker | None = None,
        max_k: int = 10,
    ) -> None:
        self._collection = collection
        self._embedder = embedder
        self._vector_store = vector_store
        self._bm25 = bm25
        self._reranker = reranker
        self._max_k = max_k

    def configurations(self) -> dict[str, HybridRetriever]:
        """The ladder of strategies to compare.

        Candidate counts are held constant across configurations so the only
        variable is which retrievers contribute and whether reranking runs.
        """
        base = RetrievalConfig(
            vector_candidates=30,
            keyword_candidates=30,
            fusion_candidates=20,
            final_limit=self._max_k,
        )
        configs: dict[str, HybridRetriever] = {
            "vector": HybridRetriever(
                embedder=self._embedder,
                vector_store=self._vector_store,
                bm25=None,
                config=base,
            ),
            "bm25": HybridRetriever(
                embedder=self._embedder,
                vector_store=self._vector_store,
                bm25=self._bm25,
                config=RetrievalConfig(
                    # Zero vector candidates isolates the keyword side while
                    # leaving the rest of the pipeline identical.
                    vector_candidates=0,
                    keyword_candidates=30,
                    fusion_candidates=20,
                    final_limit=self._max_k,
                ),
            ),
            "hybrid": HybridRetriever(
                embedder=self._embedder,
                vector_store=self._vector_store,
                bm25=self._bm25,
                config=base,
            ),
        }
        if self._reranker is not None:
            configs["hybrid+rerank"] = HybridRetriever(
                embedder=self._embedder,
                vector_store=self._vector_store,
                bm25=self._bm25,
                reranker=self._reranker,
                config=base,
            )
        return configs

    def run(self, dataset: GoldenDataset) -> dict[str, ConfigurationReport]:
        reports: dict[str, ConfigurationReport] = {}
        for name, retriever in self.configurations().items():
            logger.info("evaluating configuration: %s", name)
            reports[name] = self._evaluate(name, retriever, dataset)
        return reports

    def _evaluate(
        self, name: str, retriever: HybridRetriever, dataset: GoldenDataset
    ) -> ConfigurationReport:
        results: list[QuestionResult] = []
        recalls: dict[int, list[float]] = {k: [] for k in REPORT_K}
        precisions: dict[int, list[float]] = {k: [] for k in REPORT_K}
        ndcgs: dict[int, list[float]] = {k: [] for k in REPORT_K}
        rrs: list[float] = []
        latencies: list[float] = []

        for question in dataset.questions:
            retrieved, latency_ms = self._retrieve(retriever, question)
            relevant = question.relevant
            grades = question.grades

            for k in REPORT_K:
                recalls[k].append(recall_at_k(retrieved, relevant, k))
                precisions[k].append(precision_at_k(retrieved, relevant, k))
                ndcgs[k].append(ndcg_at_k(retrieved, grades, k))

            rr = reciprocal_rank(retrieved, relevant)
            rrs.append(rr)
            latencies.append(latency_ms)

            results.append(
                QuestionResult(
                    question_id=question.id,
                    category=question.category,
                    retrieved=tuple(retrieved),
                    recall_at_5=recall_at_k(retrieved, relevant, 5),
                    reciprocal_rank=rr,
                    first_hit_rank=int(round(1 / rr)) if rr else None,
                    latency_ms=latency_ms,
                )
            )

        return ConfigurationReport(
            name=name,
            recall={k: mean(v) for k, v in recalls.items()},
            precision={k: mean(v) for k, v in precisions.items()},
            ndcg={k: mean(v) for k, v in ndcgs.items()},
            mrr=mean(rrs),
            answered=sum(1 for r in results if r.recall_at_5 > 0),
            total=len(results),
            mean_latency_ms=mean(latencies),
            per_question=tuple(results),
        )

    def _retrieve(
        self, retriever: HybridRetriever, question: GoldenQuestion
    ) -> tuple[list[str], float]:
        started = time.perf_counter()
        results, _ = retriever.search(self._collection, question.question, limit=self._max_k)
        latency_ms = (time.perf_counter() - started) * 1000

        # Strip the "#partN" suffix a split chunk carries: the golden set
        # names a function, and any part of it is the same answer.
        names = [_base_name(r.chunk.qualified_name) for r in results]
        # Deduplicate while preserving order, so two parts of one function
        # do not occupy two rank positions and distort precision.
        seen: set[str] = set()
        deduped = [n for n in names if not (n in seen or seen.add(n))]
        return deduped, latency_ms


def _base_name(qualified_name: str) -> str:
    return qualified_name.split("#")[0]


def compare(
    reports: dict[str, ConfigurationReport], baseline: str, candidate: str, k: int = 5
) -> dict[str, float]:
    """Relative improvement of one configuration over another.

    Percentages are relative, not absolute: going from 0.60 to 0.78 recall is
    reported as +30%, not +18 points. Both are defensible, but a resume claim
    has to say which one it means.
    """
    if baseline not in reports or candidate not in reports:
        return {}

    base, cand = reports[baseline], reports[candidate]

    def delta(before: float, after: float) -> float:
        return (after - before) / before * 100 if before else 0.0

    return {
        f"recall@{k}": delta(base.recall.get(k, 0.0), cand.recall.get(k, 0.0)),
        f"precision@{k}": delta(base.precision.get(k, 0.0), cand.precision.get(k, 0.0)),
        f"ndcg@{k}": delta(base.ndcg.get(k, 0.0), cand.ndcg.get(k, 0.0)),
        "mrr": delta(base.mrr, cand.mrr),
    }
