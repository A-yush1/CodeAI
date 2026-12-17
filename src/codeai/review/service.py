"""One pull request review, from webhook to posted comments.

    fetch PR ──► stale? ──► check out head ──► call graph ──► review ──► publish
                   │
                   └─► a newer push exists: stop, spend nothing

This is the code a background job runs. Each stage reports progress, and
each is a place the job can be cancelled.

Two decisions here are worth being able to defend.

**Stale reviews are skipped, not run.** An author who pushes three times in
a minute produces three webhooks and three jobs. By the time the first job
runs, its commit is already out of date — reviewing it costs money and
produces comments on code that no longer exists. So the job re-reads the
PR's current head before doing anything expensive, and if it has moved on,
stops. The newest push has its own job. This is the queue-side version of
debouncing, and it needs no timers.

**Two checkouts, two jobs.** The call graph comes from the PR's *head*,
because a finding's line numbers are new-file line numbers and the graph
must describe the same file. The "similar existing code" comes from the
repository's *existing index* — the base branch — and that is exactly
right: "how does this codebase already do it" is a question about the code
before the change.
"""

from __future__ import annotations

import logging
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from codeai.codegraph import build_call_graph
from codeai.github.client import GitHubClient
from codeai.github.publisher import ReviewPublisher
from codeai.ingestion.crawler import RepositoryCrawler
from codeai.ingestion.git_client import GitClient
from codeai.llm.costs import CostTracker
from codeai.llm.models import LLMClient
from codeai.review.context import ReviewContextBuilder
from codeai.review.fetcher import GitHubPullRequestFetcher, PullRequestRef
from codeai.review.graph import CodeReviewer, ReviewConfig

logger = logging.getLogger(__name__)

# (stage, message). Matches JobContext.progress, without depending on it.
Progress = Callable[[str, str], None]
# repo "owner/name" -> (retriever, collection) for the base branch, or None.
IndexLookup = Callable[[str], tuple[Any, str] | None]


@dataclass(frozen=True, slots=True)
class ReviewServiceConfig:
    budget_usd: float = 0.25
    git_timeout_seconds: int = 300
    keep_checkout: bool = False


class PullRequestReviewService:
    """Runs a complete review of one pull request."""

    def __init__(
        self,
        *,
        llm: LLMClient,
        github: GitHubClient,
        work_dir: Path,
        publisher: ReviewPublisher | None = None,
        cost_tracker: CostTracker | None = None,
        index_lookup: IndexLookup | None = None,
        config: ReviewServiceConfig | None = None,
    ) -> None:
        self._llm = llm
        self._github = github
        self._work_dir = Path(work_dir)
        self._publisher = publisher
        self._costs = cost_tracker
        self._index_lookup = index_lookup
        self._config = config or ReviewServiceConfig()

    def run(
        self,
        *,
        repo: str,
        pr_number: int,
        expected_head_sha: str | None = None,
        installation_id: int | None = None,
        publish: bool = False,
        progress: Progress | None = None,
    ) -> dict[str, Any]:
        report_progress = progress or (lambda _stage, _msg: None)
        owner, name = repo.split("/", 1)
        if installation_id is None:
            installation_id = self._github.installation_for(repo)
        ref = PullRequestRef(owner=owner, repo=name, number=pr_number)

        # --- 1. what does the PR look like right now? ---
        report_progress("fetch", f"reading {repo}#{pr_number}")
        payload = GitHubPullRequestFetcher(client=self._github).fetch(
            ref, installation_id=installation_id
        )

        if expected_head_sha and payload.head_sha != expected_head_sha:
            logger.info(
                "%s#%d moved from %s to %s; skipping the stale review",
                repo,
                pr_number,
                expected_head_sha[:8],
                payload.head_sha[:8],
            )
            return {
                "skipped": "superseded",
                "reason": f"head moved to {payload.head_sha[:12]}; a newer review will run",
                "reviewed_sha": None,
            }

        if not payload.diff.python_files:
            return {
                "skipped": "nothing to review",
                "reason": "no Python files changed",
                "reviewed_sha": payload.head_sha,
            }

        # --- 2. the code exactly as the PR has it ---
        report_progress("checkout", f"fetching {payload.head_sha[:12]}")
        checkout = self._work_dir / f"{owner}__{name}__pr{pr_number}"
        git = GitClient(
            timeout_seconds=self._config.git_timeout_seconds,
            token=self._github.token_for(installation_id),
        )
        head_sha = git.fetch_ref_shallow(payload.clone_url, f"refs/pull/{pr_number}/head", checkout)
        if head_sha != payload.head_sha:
            # A push landed between reading the PR and fetching its ref.
            self._cleanup(checkout)
            return {
                "skipped": "superseded",
                "reason": f"head moved to {head_sha[:12]} during checkout",
                "reviewed_sha": None,
            }

        try:
            # --- 3. structure of the new code ---
            report_progress("graph", "building call graph of the PR head")
            crawler = RepositoryCrawler(git=git, repos_dir=self._work_dir)
            snapshot = crawler.crawl(str(checkout), refresh=False)
            graph, _ = build_call_graph(snapshot)

            retriever, collection = None, ""
            if self._index_lookup is not None:
                found = self._index_lookup(repo)
                if found is not None:
                    retriever, collection = found

            # --- 4. the review itself ---
            report_progress(
                "review",
                f"{len(payload.diff.python_files)} files, "
                f"{'with' if retriever else 'without'} similar-code context",
            )
            session_id = f"review:{repo}#{pr_number}@{head_sha[:12]}"
            if self._costs is not None:
                self._costs.ensure_budget(session_id, max_cost_usd=self._config.budget_usd)

            reviewer = CodeReviewer(
                llm=self._llm,
                context_builder=ReviewContextBuilder(
                    repo_root=checkout,
                    call_graph=graph,
                    retriever=retriever,
                    collection=collection,
                ),
                cost_tracker=self._costs,
                config=ReviewConfig(session_id=session_id),
            )
            report = reviewer.review(
                payload.diff,
                repo=repo,
                pr_number=pr_number,
                title=payload.title,
                description=payload.description,
            )

            # --- 5. post it ---
            published: dict[str, Any] = {"published": False}
            if publish and self._publisher is not None:
                report_progress("publish", f"posting {len(report.findings)} findings")
                result = self._publisher.publish(
                    report,
                    repo=repo,
                    pr_number=pr_number,
                    head_sha=head_sha,
                    installation_id=installation_id,
                )
                published = {
                    "published": result.published,
                    "review_url": result.url,
                    "inline_comments": result.inline_comments,
                    "fell_back_to_body": result.fell_back_to_body,
                    "skipped_reason": result.skipped_reason,
                }

            return {
                "reviewed_sha": head_sha,
                "verdict": report.verdict,
                "findings": len(report.findings),
                "blocking": len(report.blocking),
                "rejected": report.findings_rejected,
                "files_reviewed": report.files_reviewed,
                "cost_usd": round(report.total_cost_usd, 6),
                "elapsed_ms": round(report.elapsed_ms),
                "reviewers": [
                    {
                        "category": run.category.value,
                        "kept": run.findings_kept,
                        "raw": run.findings_raw,
                        "error": run.error,
                    }
                    for run in report.runs
                ],
                "report_markdown": report.to_markdown(),
                **published,
            }
        finally:
            self._cleanup(checkout)

    def _cleanup(self, checkout: Path) -> None:
        """A checkout per PR per push adds up. Remove it once reviewed."""
        if not self._config.keep_checkout and checkout.exists():
            shutil.rmtree(checkout, ignore_errors=True)
