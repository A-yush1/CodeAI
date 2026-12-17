"""The evaluation gate: CI fails if retrieval quality gets worse.

Unit tests prove the code does what it says. They cannot say whether a
change to the chunker, the tokenizer or the fusion weights made *answers*
worse — every test can pass while recall quietly drops ten points. The
gate closes that gap: it runs the golden questions (Module 9) on every
change to the retrieval path and compares the scores with a committed
baseline.

Two kinds of check
------------------
**Invariants** need no baseline. They encode the claims the design rests
on — hybrid retrieval must beat vector-only and BM25-only, or there is no
reason to run both. If a change breaks one, the architecture has stopped
paying for itself, whatever the absolute numbers are.

**Regressions** compare each metric with the baseline, within a tolerance.
The tolerance is not zero because the reranker and the ANN index are not
perfectly deterministic across library versions and hardware; a gate that
fails on noise gets disabled, and a disabled gate protects nothing.

Improvements are reported but never fail the build. When a change makes
things better on purpose, the baseline is updated in the same pull request,
so the reviewer sees the new numbers next to the code that earned them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Absolute drops tolerated before the gate fails. Recall@5 over 30
# questions moves in steps of about 0.03 (one question), so anything
# tighter would fail on a single borderline question flipping.
DEFAULT_TOLERANCE: dict[str, float] = {
    "mrr": 0.03,
    "recall@5": 0.04,
    "ndcg@5": 0.03,
}

# The configuration whose numbers are gated: the one production uses.
GATED_CONFIGURATION = "hybrid+rerank"


@dataclass(slots=True)
class GateResult:
    failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    improvements: list[str] = field(default_factory=list)
    compared: dict[str, tuple[float, float]] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return not self.failures


def summarise(reports: dict[str, Any]) -> dict[str, dict[str, float]]:
    """ConfigurationReports -> plain numbers, the shape stored in JSON."""
    out: dict[str, dict[str, float]] = {}
    for name, report in reports.items():
        out[name] = {
            "mrr": round(report.mrr, 4),
            "recall@1": round(report.recall.get(1, 0.0), 4),
            "recall@5": round(report.recall.get(5, 0.0), 4),
            "recall@10": round(report.recall.get(10, 0.0), 4),
            "ndcg@5": round(report.ndcg.get(5, 0.0), 4),
            "answered": float(report.answered),
            "total": float(report.total),
        }
    return out


def check_invariants(metrics: dict[str, dict[str, float]]) -> list[str]:
    """Claims that must hold whatever the baseline says."""
    failures: list[str] = []
    hybrid = metrics.get("hybrid")
    if hybrid is None:
        return ["no 'hybrid' configuration in the results"]

    for rival in ("vector", "bm25"):
        other = metrics.get(rival)
        if other is not None and hybrid["mrr"] < other["mrr"]:
            failures.append(
                f"hybrid MRR {hybrid['mrr']:.3f} is below {rival}-only {other['mrr']:.3f}: "
                "fusion is costing more than it adds"
            )
    return failures


def compare(
    metrics: dict[str, dict[str, float]],
    baseline: dict[str, dict[str, float]] | None,
    *,
    tolerance: dict[str, float] | None = None,
    configuration: str = GATED_CONFIGURATION,
) -> GateResult:
    result = GateResult(failures=check_invariants(metrics))
    tolerance = tolerance or DEFAULT_TOLERANCE

    if configuration not in metrics:
        # e.g. run with --no-rerank: gate the best configuration present.
        configuration = "hybrid"
    current = metrics.get(configuration, {})

    if baseline is None:
        result.warnings.append(
            "no baseline committed: nothing to compare against. Commit this run's "
            "results as evals/baseline.json to turn regression checks on."
        )
        return result

    reference = baseline.get(configuration)
    if reference is None:
        result.warnings.append(f"baseline has no '{configuration}' configuration")
        return result

    for metric, allowed_drop in tolerance.items():
        if metric not in current or metric not in reference:
            continue
        now, before = current[metric], reference[metric]
        result.compared[metric] = (before, now)
        if now < before - allowed_drop:
            result.failures.append(
                f"{configuration} {metric} fell from {before:.3f} to {now:.3f} "
                f"(allowed drop {allowed_drop:.2f})"
            )
        elif now > before + allowed_drop:
            result.improvements.append(
                f"{configuration} {metric} rose from {before:.3f} to {now:.3f}; "
                "update the baseline in this change"
            )
    return result


def render(result: GateResult) -> str:
    lines = ["", "evaluation gate", "-" * 60]
    for metric, (before, now) in result.compared.items():
        lines.append(f"  {metric:<10} baseline {before:.3f}   now {now:.3f}   {now - before:+.3f}")
    for failure in result.failures:
        lines.append(f"  FAIL  {failure}")
    for improvement in result.improvements:
        lines.append(f"  UP    {improvement}")
    for warning in result.warnings:
        lines.append(f"  WARN  {warning}")
    lines.append("-" * 60)
    lines.append("  PASSED" if result.passed else "  FAILED")
    return "\n".join(lines)
