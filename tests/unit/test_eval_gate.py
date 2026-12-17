"""The CI evaluation gate's decisions."""

from __future__ import annotations

from codeai.evaluation.gate import check_invariants, compare


def _metrics(vector: float, bm25: float, hybrid: float, reranked: float) -> dict:  # type: ignore[type-arg]
    def row(mrr: float) -> dict[str, float]:
        return {"mrr": mrr, "recall@5": mrr, "ndcg@5": mrr}

    return {
        "vector": row(vector),
        "bm25": row(bm25),
        "hybrid": row(hybrid),
        "hybrid+rerank": row(reranked),
    }


def test_hybrid_must_beat_each_retriever_alone() -> None:
    assert check_invariants(_metrics(0.40, 0.45, 0.50, 0.55)) == []
    (failure,) = check_invariants(_metrics(0.40, 0.60, 0.50, 0.55))
    assert "below bm25-only" in failure


def test_without_a_baseline_only_invariants_can_fail() -> None:
    result = compare(_metrics(0.40, 0.45, 0.50, 0.55), baseline=None)
    assert result.passed
    assert "no baseline" in result.warnings[0]


def test_a_drop_beyond_tolerance_fails() -> None:
    baseline = _metrics(0.40, 0.45, 0.50, 0.60)
    result = compare(_metrics(0.40, 0.45, 0.50, 0.55), baseline)
    assert not result.passed
    assert any("mrr fell from 0.600 to 0.550" in f for f in result.failures)


def test_noise_within_tolerance_passes() -> None:
    baseline = _metrics(0.40, 0.45, 0.50, 0.60)
    assert compare(_metrics(0.40, 0.45, 0.50, 0.585), baseline).passed


def test_improvements_pass_and_ask_for_a_new_baseline() -> None:
    baseline = _metrics(0.40, 0.45, 0.50, 0.50)
    result = compare(_metrics(0.40, 0.45, 0.50, 0.60), baseline)
    assert result.passed
    assert any("update the baseline" in i for i in result.improvements)


def test_a_run_without_the_reranker_gates_plain_hybrid() -> None:
    metrics = _metrics(0.40, 0.45, 0.50, 0.0)
    del metrics["hybrid+rerank"]
    baseline = _metrics(0.40, 0.45, 0.60, 0.70)
    result = compare(metrics, baseline)
    assert any("hybrid mrr fell from 0.600" in f for f in result.failures)
