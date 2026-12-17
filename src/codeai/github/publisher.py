"""Post a review to a pull request, exactly once.

One API call creates a whole review: a summary body, a verdict, and every
inline comment, all attached to one commit.

    POST /repos/{owner}/{repo}/pulls/{number}/reviews
    {
      "commit_id": "<head sha the review was computed on>",
      "event": "COMMENT" | "REQUEST_CHANGES",
      "body": "summary...",
      "comments": [{"path": "src/api.py", "line": 42, "side": "RIGHT", "body": "..."}]
    }

`commit_id` pins the comments to the commit that was reviewed. If the author
pushes again while the review is running, the comments still land on the
lines they were written about, and GitHub marks them outdated rather than
moving them onto unrelated code.

`side: RIGHT` means the new version of the file, which is why every finding
carries a new-file line number from the diff parser.

Why "exactly once" needs work
-----------------------------
Jobs run at least once: a worker can post the review and crash before
recording that it did, and the retry will try to post again. GitHub offers
no idempotency key for this endpoint. So the review body carries an
invisible marker naming the commit, and before posting, the publisher reads
the PR's existing reviews and stops if the marker is already there. The
external system's own state is the record of what was done.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from codeai.github.client import GitHubClient, GitHubValidationError
from codeai.review.models import Finding, ReviewReport

logger = logging.getLogger(__name__)

MARKER_PREFIX = "<!-- codeai-review:"


def review_marker(head_sha: str) -> str:
    """An HTML comment: invisible when rendered, present in the API's body."""
    return f"{MARKER_PREFIX}{head_sha} -->"


@dataclass(frozen=True, slots=True)
class PublishResult:
    published: bool
    review_id: int | None = None
    url: str = ""
    inline_comments: int = 0
    # True when GitHub rejected the inline comments and the findings were
    # posted in the summary body instead.
    fell_back_to_body: bool = False
    skipped_reason: str = ""


class ReviewPublisher:
    """Turns a ReviewReport into one GitHub pull request review."""

    def __init__(
        self,
        client: GitHubClient,
        *,
        request_changes: bool = False,
        max_inline_comments: int = 30,
    ) -> None:
        self._client = client
        # Off by default. A bot that requests changes can block merging on a
        # repository with required reviews, and an automated reviewer should
        # earn that power rather than start with it.
        self._request_changes = request_changes
        self._max_inline = max_inline_comments

    def publish(
        self,
        report: ReviewReport,
        *,
        repo: str,
        pr_number: int,
        head_sha: str,
        installation_id: int | None = None,
    ) -> PublishResult:
        if self._already_published(repo, pr_number, head_sha, installation_id):
            logger.info(
                "%s#%d@%s already reviewed; not posting again", repo, pr_number, head_sha[:8]
            )
            return PublishResult(published=False, skipped_reason="already published")

        inline = list(report.findings[: self._max_inline])
        overflow = list(report.findings[self._max_inline :])
        event = (
            "REQUEST_CHANGES"
            if self._request_changes and report.should_request_changes
            else "COMMENT"
        )
        path = f"/repos/{repo}/pulls/{pr_number}/reviews"

        try:
            response = self._client.post_json(
                path,
                {
                    "commit_id": head_sha,
                    "event": event,
                    "body": _summary_body(report, overflow, head_sha),
                    "comments": [_inline_comment(f) for f in inline],
                },
                installation_id=installation_id,
            )
            fell_back = False
        except GitHubValidationError as exc:
            # Should not happen: every finding was verified against the diff.
            # But a diff can change between fetch and post, and a review that
            # fails outright helps nobody, so degrade to a body-only review
            # that cannot be rejected for a line number.
            logger.warning("inline comments rejected (%s); posting findings in the body", exc)
            response = self._client.post_json(
                path,
                {
                    "commit_id": head_sha,
                    "event": "COMMENT",
                    "body": _summary_body(report, list(report.findings), head_sha),
                },
                installation_id=installation_id,
            )
            inline, fell_back = [], True

        return PublishResult(
            published=True,
            review_id=(response or {}).get("id"),
            url=(response or {}).get("html_url", ""),
            inline_comments=len(inline),
            fell_back_to_body=fell_back,
        )

    def _already_published(
        self, repo: str, pr_number: int, head_sha: str, installation_id: int | None
    ) -> bool:
        marker = review_marker(head_sha)
        reviews = self._client.get_json(
            f"/repos/{repo}/pulls/{pr_number}/reviews?per_page=100",
            installation_id=installation_id,
        )
        return any(marker in (review.get("body") or "") for review in reviews or [])


def _inline_comment(finding: Finding) -> dict[str, object]:
    lines = [
        f"**{finding.severity.value.upper()} · {finding.category.value}** — {finding.title}",
        "",
        finding.body,
    ]
    if finding.suggestion:
        lines += ["", f"**Suggested fix:** {finding.suggestion}"]
    if finding.is_corroborated:
        others = ", ".join(c.value for c in finding.corroborated_by)
        lines += ["", f"_Independently flagged by: {others}_"]
    return {
        "path": finding.file,
        "line": finding.line,
        "side": "RIGHT",
        "body": "\n".join(lines),
    }


def _summary_body(report: ReviewReport, extra: list[Finding], head_sha: str) -> str:
    lines = ["### CodeAI review", ""]
    lines.append(report.summary or "No issues found in the changed lines.")

    counts = report.counts()
    if counts:
        tally = ", ".join(f"{n} {s.value}" for s, n in counts.items())
        lines += ["", f"**{len(report.findings)} findings** ({tally})"]

    if extra:
        lines += ["", "#### Findings"]
        for f in extra:
            lines.append(
                f"- **{f.severity.value.upper()}** `{f.location}` [{f.category.value}] {f.title}"
            )

    lines += [
        "",
        f"<sub>{report.files_reviewed} files · {len(report.runs)} reviewers · "
        f"{report.findings_rejected} unciteable findings discarded · "
        f"commit {head_sha[:8]}</sub>",
        review_marker(head_sha),
    ]
    return "\n".join(lines)
