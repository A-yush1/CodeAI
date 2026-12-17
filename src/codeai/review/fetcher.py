"""Fetch a pull request's diff from GitHub.

Two things here are worth more than they look.

**The diff media type.** GitHub returns a PR as JSON by default, with the
changes split per file and each file's patch as an escaped string. Asking
for `application/vnd.github.v3.diff` instead returns the raw unified diff
in one response, which is exactly what the parser already consumes. One
request, no reassembly, no guessing at how GitHub escaped a backslash.

**The base commit.** A review needs the head SHA, and it needs it from the
API rather than from a later `git rev-parse`, because a PR can receive a
new push between the fetch and the review. Pinning the SHA at fetch time
means the review names the commit it actually looked at, and a stale review
is visibly stale rather than quietly wrong.

Every call goes through the shared `GitHubClient`, so the same fetcher works
with a personal token from the command line or a GitHub App installation
token inside a webhook-triggered job.

The clone URL is the *base* repository's, even for a pull request from a
fork: GitHub publishes every PR's commits under `refs/pull/<n>/head` in the
base repository, so one URL works for all of them.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from codeai.domain.errors import IngestionError
from codeai.github.auth import TokenAuth
from codeai.github.client import GitHubClient, GitHubNotFoundError
from codeai.review.diff import PullRequestDiff, parse_unified_diff

logger = logging.getLogger(__name__)

# https://github.com/owner/repo/pull/123  (with or without trailing parts)
PR_URL_RE = re.compile(
    r"^https?://(?:www\.)?github\.com/"
    r"(?P<owner>[A-Za-z0-9_.-]+)/(?P<repo>[A-Za-z0-9_.-]+)"
    r"/pull/(?P<number>\d+)"
)
# owner/repo#123
PR_SHORT_RE = re.compile(r"^(?P<owner>[A-Za-z0-9_.-]+)/(?P<repo>[A-Za-z0-9_.-]+)#(?P<number>\d+)$")


class PullRequestFetchError(IngestionError):
    """The pull request could not be retrieved."""


@dataclass(frozen=True, slots=True)
class PullRequestRef:
    owner: str
    repo: str
    number: int

    @property
    def slug(self) -> str:
        return f"{self.owner}/{self.repo}"


@dataclass(frozen=True, slots=True)
class PullRequestPayload:
    """A pull request, ready to review."""

    ref: PullRequestRef
    title: str
    description: str
    author: str
    head_sha: str
    base_sha: str
    head_ref: str
    base_ref: str
    diff: PullRequestDiff
    clone_url: str

    @property
    def number(self) -> int:
        return self.ref.number


def parse_pr_reference(raw: str) -> PullRequestRef:
    """Accept a browser URL or the `owner/repo#123` shorthand."""
    text = raw.strip()
    for pattern in (PR_URL_RE, PR_SHORT_RE):
        match = pattern.match(text)
        if match:
            return PullRequestRef(
                owner=match.group("owner"),
                repo=match.group("repo").removesuffix(".git"),
                number=int(match.group("number")),
            )
    raise PullRequestFetchError(
        f"not a pull request reference: {raw!r} "
        "(expected https://github.com/owner/repo/pull/123 or owner/repo#123)"
    )


class GitHubPullRequestFetcher:
    """Reads pull requests through the GitHub REST API."""

    def __init__(
        self,
        *,
        token: str | None = None,
        client: GitHubClient | None = None,
        timeout: int = 30,
    ) -> None:
        # A shared client carries App auth; a bare token is the CLI's path.
        self._client = client or GitHubClient(auth=TokenAuth(token), timeout=timeout)

    def fetch(
        self,
        reference: str | PullRequestRef,
        *,
        installation_id: int | None = None,
    ) -> PullRequestPayload:
        ref = reference if isinstance(reference, PullRequestRef) else parse_pr_reference(reference)
        path = f"/repos/{ref.slug}/pulls/{ref.number}"

        try:
            metadata = self._client.get_json(path, installation_id=installation_id)
            raw_diff = self._client.request(
                "GET",
                path,
                accept="application/vnd.github.v3.diff",
                installation_id=installation_id,
            ).body.decode("utf-8", errors="replace")
        except GitHubNotFoundError as exc:
            raise PullRequestFetchError(str(exc)) from exc

        diff = parse_unified_diff(raw_diff)

        logger.info(
            "fetched %s#%d: %d files, +%d -%d",
            ref.slug,
            ref.number,
            len(diff.files),
            diff.total_added,
            diff.total_removed,
        )

        head = metadata.get("head") or {}
        base = metadata.get("base") or {}

        return PullRequestPayload(
            ref=ref,
            title=metadata.get("title") or "",
            description=metadata.get("body") or "",
            author=(metadata.get("user") or {}).get("login", ""),
            head_sha=head.get("sha", ""),
            base_sha=base.get("sha", ""),
            head_ref=head.get("ref", ""),
            base_ref=base.get("ref", ""),
            diff=diff,
            clone_url=(metadata.get("base") or {}).get("repo", {}).get("clone_url", "")
            or f"https://github.com/{ref.slug}.git",
        )


def diff_from_text(text: str) -> PullRequestDiff:
    """Parse a diff the caller already has, e.g. from `git diff`.

    The path that needs no network and no token, which is what makes the
    review pipeline testable and what a pre-commit hook would use.
    """
    return parse_unified_diff(text)
