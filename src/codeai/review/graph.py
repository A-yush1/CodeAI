"""The review graph: one prepare step, a fan-out, and a merge.

                         START
                           │
                           ▼
                     ┌───────────┐
                     │  prepare  │   diff -> enriched context (no model)
                     └─────┬─────┘
                           │
              ┌──────┬─────┼─────┬──────┐   Send: one branch per specialist
              ▼      ▼     ▼     ▼      ▼
           correct  sec   perf  conv   docs      ← run concurrently
              └──────┴─────┼─────┴──────┘
                           ▼
                    ┌─────────────┐
                    │  synthesise │   dedup, corroborate, rank, summarise
                    └──────┬──────┘
                           ▼
                          END

This is map-reduce, and LangGraph's `Send` is what makes the map dynamic.
A normal edge is fixed when the graph is compiled: to run five reviewers
you would have to declare five nodes. `Send(node, payload)` instead creates
branches at runtime from a list, so the same compiled graph runs one
specialist or five, over one file or forty, decided by the state.

The concurrency is real rather than notional. Each branch is a network call
that spends almost all of its time waiting for a response, so the fan-out
finishes in about the time of the slowest reviewer rather than the sum of
all of them. That is the classic case where threads help: the GIL is
released while a socket is being waited on, so five waits overlap.

The reduce step is deliberately **not** a model call for the parts that
matter. Deduplication, corroboration and ranking are arithmetic on
findings, and arithmetic belongs in code. The model is used at the end for
one thing only — writing the summary paragraph a human reads first — which
is the one part of the job that is genuinely prose generation.
"""

from __future__ import annotations

import logging
import operator
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from codeai.llm.costs import CostTracker
from codeai.llm.models import LLMClient, Message, ModelTier
from codeai.llm.prompts import INJECTION_WARNING, REVIEW_DIFF
from codeai.llm.resilience import BudgetExceededError, LLMError
from codeai.llm.structured import StructuredLLM, StructuredOutputError
from codeai.review.context import ReviewContext, ReviewContextBuilder
from codeai.review.diff import PullRequestDiff
from codeai.review.models import (
    Finding,
    RawFinding,
    ReviewCategory,
    ReviewerFindings,
    ReviewerRun,
    ReviewReport,
    Severity,
)
from codeai.review.reviewers import ALL_REVIEWERS, ReviewerSpec, select

logger = logging.getLogger(__name__)


def _extend(existing: list[Any], incoming: list[Any]) -> list[Any]:
    """Additive merge, so concurrent branches accumulate instead of racing.

    This reducer is load-bearing here in a way it is not in the agent. Five
    branches finish at unpredictable times and all write `findings`. Without
    a reducer LangGraph replaces the value, so four reviewers' work would be
    silently discarded and the bug would look like "the model found less
    than it used to".
    """
    return [*existing, *incoming]


class ReviewState(TypedDict, total=False):
    """State shared by the whole graph."""

    context: ReviewContext
    # Written by the concurrent branches, so it accumulates.
    findings: Annotated[list[Finding], _extend]
    # Written once by the merge step. No reducer, so the default applies and
    # the value is replaced. Two keys rather than one because a reducer is a
    # property of the field, not of the update: there is no way to say "add
    # here, replace there" on a single key, and trying to fake it produces a
    # list that quietly contains both the raw and the deduplicated findings.
    report: list[Finding]
    runs: Annotated[list[ReviewerRun], _extend]
    rejected: Annotated[int, operator.add]
    cost_usd: Annotated[float, operator.add]
    summary: str
    verdict: str
    error: str | None


class ReviewerTask(TypedDict):
    """The payload one `Send` carries.

    A Send does not merge with the parent state — it becomes the branch's
    entire input — so everything the branch needs travels in here. Keeping
    it a separate, explicit type is what stops that from being a source of
    KeyErrors at runtime.
    """

    spec: ReviewerSpec
    body: str
    commentable: dict[str, set[int]]
    session_id: str


@dataclass(frozen=True, slots=True)
class ReviewConfig:
    session_id: str = "review"
    categories: tuple[ReviewCategory, ...] = ()
    # Caps simultaneous provider calls. Five is fine; a per-file fan-out
    # across a large PR would not be, and every provider rate-limits.
    max_concurrency: int = 5
    summarise: bool = True
    summary_max_tokens: int = 400
    # Below this, the report leads with "looks good" rather than a list.
    max_findings_reported: int = 25


class CodeReviewer:
    """Reviews a pull request with a panel of independent specialists."""

    def __init__(
        self,
        *,
        llm: LLMClient,
        context_builder: ReviewContextBuilder,
        cost_tracker: CostTracker | None = None,
        config: ReviewConfig | None = None,
    ) -> None:
        self._llm = llm
        self._structured = StructuredLLM(llm, cost_tracker=cost_tracker)
        self._builder = context_builder
        self._costs = cost_tracker
        self._config = config or ReviewConfig()
        self._graph = self._build()

    # ---------- graph construction ----------

    def _build(self) -> Any:
        builder = StateGraph(ReviewState)

        builder.add_node("prepare", self._prepare_node)
        builder.add_node("review", self._review_node)
        builder.add_node("synthesise", self._synthesise_node)

        builder.add_edge(START, "prepare")

        # The fan-out. The second argument lists the nodes this edge can
        # reach, which is how the graph stays statically checkable even
        # though the number of branches is decided at runtime.
        builder.add_conditional_edges("prepare", self._fan_out, ["review", "synthesise"])

        builder.add_edge("review", "synthesise")
        builder.add_edge("synthesise", END)

        return builder.compile()

    # ---------- nodes ----------

    def _prepare_node(self, state: ReviewState) -> dict[str, Any]:
        """Nothing to do: context is built before the graph runs.

        Present as a node anyway so the fan-out has something to hang off
        and the diagram matches the code.
        """
        context = state["context"]
        if not context.reviewable:
            return {"verdict": "skipped", "summary": "No reviewable files in this diff."}
        return {}

    def _fan_out(self, state: ReviewState) -> list[Send] | str:
        """One branch per specialist, or straight to the merge if none apply."""
        context = state["context"]
        if not context.reviewable:
            return "synthesise"

        specs = select(list(self._config.categories)) or ALL_REVIEWERS
        body = context.render()
        commentable = context.commentable_lines

        logger.info(
            "fanning out to %d reviewers over %d files (%d chars of context)",
            len(specs),
            len(context.reviewable),
            len(body),
        )

        return [
            Send(
                "review",
                ReviewerTask(
                    spec=spec,
                    body=body,
                    commentable=commentable,
                    session_id=self._config.session_id,
                ),
            )
            for spec in specs
        ]

    def _review_node(self, task: ReviewerTask) -> dict[str, Any]:
        """One specialist's pass. Runs concurrently with its siblings.

        Every failure path here returns rather than raises. One reviewer
        hitting a rate limit must not lose the other four's work, so the
        error is recorded as part of that reviewer's run and the merge
        proceeds with what succeeded. A review that reports four of five
        categories and says so is useful; a crashed review is not.
        """
        spec = task["spec"]
        started = time.perf_counter()

        messages = [
            Message(
                role="system",
                content=spec.system_prompt(INJECTION_WARNING, REVIEW_DIFF),
            ),
            Message(role="user", content=task["body"]),
        ]

        try:
            parsed, response = self._structured.complete_structured(
                messages,
                ReviewerFindings,
                session_id=task["session_id"],
                purpose=f"review:{spec.category.value}",
                tier=spec.tier,
                max_tokens=spec.max_tokens,
            )
        except (StructuredOutputError, LLMError, BudgetExceededError) as exc:
            elapsed = (time.perf_counter() - started) * 1000
            logger.warning("reviewer %s failed: %s", spec.category.value, exc)
            return {
                "runs": [
                    ReviewerRun(
                        category=spec.category,
                        elapsed_ms=elapsed,
                        error=str(exc),
                    )
                ],
            }

        kept, rejected = _verify(parsed.findings, spec, task["commentable"])
        elapsed = (time.perf_counter() - started) * 1000

        logger.info(
            "reviewer %-13s %2d raw -> %2d kept (%d rejected) in %5.0fms",
            spec.category.value,
            len(parsed.findings),
            len(kept),
            rejected,
            elapsed,
        )

        return {
            "findings": kept,
            "rejected": rejected,
            "cost_usd": response.cost_usd,
            "runs": [
                ReviewerRun(
                    category=spec.category,
                    findings_raw=len(parsed.findings),
                    findings_kept=len(kept),
                    summary=parsed.summary,
                    cost_usd=response.cost_usd,
                    elapsed_ms=elapsed,
                    escalated=response.tier is not spec.tier,
                )
            ],
        }

    def _synthesise_node(self, state: ReviewState) -> dict[str, Any]:
        """Merge, rank, and write the human-facing summary."""
        findings = _merge(state.get("findings", []))
        findings = findings[: self._config.max_findings_reported]
        blocking = [f for f in findings if f.severity.blocks_merge]

        verdict = "request_changes" if blocking else "approve" if findings else "clean"

        if not self._config.summarise or not findings:
            return {
                "report": findings,
                "verdict": verdict,
                "summary": _fallback_summary(findings, blocking),
            }

        try:
            response = self._structured.complete(
                [
                    Message(
                        role="system",
                        content=(
                            "Write two or three sentences summarising a code "
                            "review for the author. State the most serious "
                            "issue first and name the file. Do not list every "
                            "finding; they are shown below your summary. Do "
                            "not invent issues that are not listed."
                        ),
                    ),
                    Message(role="user", content=_findings_digest(findings)),
                ],
                session_id=self._config.session_id,
                purpose="review:synthesis",
                tier=ModelTier.CHEAP,
                max_tokens=self._config.summary_max_tokens,
            )
            summary = response.text.strip() or _fallback_summary(findings, blocking)
            cost = response.cost_usd
        except (LLMError, BudgetExceededError) as exc:
            # The findings are the product; the paragraph is a convenience.
            # Losing the whole review because the summary call failed would
            # be letting the least important step decide the outcome.
            logger.warning("synthesis summary failed, using fallback: %s", exc)
            summary, cost = _fallback_summary(findings, blocking), 0.0

        return {
            "report": findings,
            "verdict": verdict,
            "summary": summary,
            "cost_usd": cost,
        }

    # ---------- entry point ----------

    def review(
        self,
        diff: PullRequestDiff,
        *,
        repo: str = "",
        pr_number: int | None = None,
        title: str = "",
        description: str = "",
    ) -> ReviewReport:
        started = time.perf_counter()

        context = self._builder.build(
            diff, repo=repo, pr_number=pr_number, title=title, description=description
        )

        initial: ReviewState = {
            "context": context,
            "findings": [],
            "runs": [],
            "rejected": 0,
            "cost_usd": 0.0,
        }

        final = self._graph.invoke(
            initial,
            config={
                "max_concurrency": self._config.max_concurrency,
                "recursion_limit": 25,
            },
        )

        return ReviewReport(
            repo=repo,
            pr_number=pr_number,
            verdict=final.get("verdict", ""),
            summary=final.get("summary", ""),
            findings=tuple(final.get("report", [])),
            runs=tuple(final.get("runs", [])),
            files_reviewed=len(context.reviewable),
            total_cost_usd=final.get("cost_usd", 0.0),
            elapsed_ms=(time.perf_counter() - started) * 1000,
            findings_rejected=final.get("rejected", 0),
        )

    def review_sequentially(self, diff: PullRequestDiff, **kwargs: Any) -> ReviewReport:
        """The same review, one reviewer at a time.

        Exists to be measured against `review`. A speedup claim with no
        sequential baseline in the same codebase is not a measurement, and
        this is that baseline.

        It matters that this runs the *same* nodes: the same context build,
        the same `_review_node` per specialist, and the same synthesis at
        the end. The only difference is the loop. A baseline that quietly
        skipped the synthesis call would inflate the ratio by making the
        comparison unequal, and a speedup number obtained that way is a
        number about the benchmark rather than about the system.
        """
        started = time.perf_counter()
        context = self._builder.build(diff, **kwargs)

        findings: list[Finding] = []
        runs: list[ReviewerRun] = []
        rejected = 0
        cost = 0.0

        if context.reviewable:
            body = context.render()
            commentable = context.commentable_lines
            for spec in select(list(self._config.categories)) or ALL_REVIEWERS:
                result = self._review_node(
                    ReviewerTask(
                        spec=spec,
                        body=body,
                        commentable=commentable,
                        session_id=self._config.session_id,
                    )
                )
                findings.extend(result.get("findings", []))
                runs.extend(result.get("runs", []))
                rejected += result.get("rejected", 0)
                cost += result.get("cost_usd", 0.0)

        merged = self._synthesise_node({"findings": findings, "context": context})
        cost += merged.get("cost_usd", 0.0)

        return ReviewReport(
            repo=kwargs.get("repo", ""),
            pr_number=kwargs.get("pr_number"),
            verdict=merged.get("verdict", ""),
            summary=merged.get("summary", ""),
            findings=tuple(merged.get("report", [])),
            runs=tuple(runs),
            files_reviewed=len(context.reviewable),
            total_cost_usd=cost,
            elapsed_ms=(time.perf_counter() - started) * 1000,
            findings_rejected=rejected,
        )


# ---------------------------------------------------------------------------
# Verification and merging — deterministic, no model involved
# ---------------------------------------------------------------------------


def _verify(
    raw: list[RawFinding],
    spec: ReviewerSpec,
    commentable: dict[str, set[int]],
) -> tuple[list[Finding], int]:
    """Keep only findings that point at a line the diff actually changed.

    This is the review module's equivalent of citation verification, and it
    exists for the same reason: a model asked for a line number will always
    produce one, and whether that number means anything is a question only
    the diff can answer. A comment posted on an unchanged line is rejected
    outright by GitHub's API, so an unverified finding is not merely
    low-quality, it is unpostable.

    Rejections are counted rather than logged and forgotten. The rate is a
    direct measure of prompt quality, and it is the first thing to move
    when a prompt change makes the reviewers worse.
    """
    kept: list[Finding] = []
    rejected = 0

    for item in raw:
        lines = commentable.get(item.file)
        if lines is None:
            # Try a suffix match: models often return a path relative to the
            # repo root when the diff used a fuller one, or vice versa.
            match = next(
                (
                    path
                    for path in commentable
                    if path.endswith(item.file) or item.file.endswith(path)
                ),
                None,
            )
            if match is None:
                rejected += 1
                continue
            item = item.model_copy(update={"file": match})
            lines = commentable[match]

        if item.line not in lines:
            rejected += 1
            continue

        if item.confidence < spec.min_confidence:
            rejected += 1
            continue

        severity = (
            item.severity if item.severity.rank >= spec.max_severity.rank else spec.max_severity
        )

        kept.append(
            Finding(
                file=item.file,
                line=item.line,
                severity=severity,
                category=spec.category,
                title=item.title.strip(),
                body=item.body.strip(),
                suggestion=item.suggestion.strip(),
                confidence=item.confidence,
            )
        )

    return kept, rejected


def _merge(findings: list[Finding]) -> list[Finding]:
    """Collapse duplicates, record corroboration, and rank.

    Two specialists flagging the same line is the interesting case. It is
    not a duplicate to be silently dropped — it is the strongest quality
    signal the system has, because the reviewers never saw each other's
    output. So the more severe finding survives, carrying a note of who
    else agreed, and that agreement lifts it in the ranking.
    """
    by_location: dict[tuple[str, int], list[Finding]] = {}
    for finding in findings:
        by_location.setdefault((finding.file, finding.line), []).append(finding)

    merged: list[Finding] = []
    for group in by_location.values():
        group.sort(key=lambda f: (f.severity.rank, -f.confidence))
        primary = group[0]
        others = tuple(f.category for f in group[1:])
        merged.append(primary.model_copy(update={"corroborated_by": others}) if others else primary)

    merged.sort(key=lambda f: f.sort_key())
    return merged


def _findings_digest(findings: list[Finding]) -> str:
    """A compact list for the summary call. Not the full bodies.

    The summariser needs to know what was found, not to re-read every
    explanation; sending the full report back would roughly double the cost
    of the review to produce three sentences.
    """
    lines = [
        f"- [{f.severity.value}] {f.location} ({f.category.value}): {f.title}"
        for f in findings[:20]
    ]
    return "Findings:\n" + "\n".join(lines)


def _fallback_summary(findings: list[Finding], blocking: list[Finding]) -> str:
    """A summary assembled from the findings themselves, with no model.

    Every model call in this system has a deterministic path behind it. It
    is what makes the review degrade rather than fail when a provider is
    down, and it is what makes the tests runnable without an API key.
    """
    if not findings:
        return "No issues found in the changed lines."
    if blocking:
        first = blocking[0]
        return (
            f"{len(blocking)} issue(s) should be resolved before merging, "
            f"the most serious in {first.location}: {first.title}. "
            f"{len(findings)} findings in total."
        )
    return (
        f"{len(findings)} minor finding(s); nothing blocking. "
        f"Most serious: {findings[0].title} ({findings[0].location})."
    )


def build_reviewer(
    *,
    llm: LLMClient,
    repo_root: Path,
    call_graph: object | None = None,
    retriever: object | None = None,
    collection: str = "",
    cost_tracker: CostTracker | None = None,
    config: ReviewConfig | None = None,
) -> CodeReviewer:
    """Convenience wiring for the common case."""
    return CodeReviewer(
        llm=llm,
        context_builder=ReviewContextBuilder(
            repo_root=repo_root,
            call_graph=call_graph,
            retriever=retriever,  # type: ignore[arg-type]
            collection=collection,
        ),
        cost_tracker=cost_tracker,
        config=config,
    )


__all__ = [
    "CodeReviewer",
    "ReviewConfig",
    "ReviewState",
    "ReviewerTask",
    "Severity",
    "build_reviewer",
]
