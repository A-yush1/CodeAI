"""Receiving GitHub webhooks safely.

A webhook endpoint is a public URL that accepts POSTs from anyone on the
internet. Only one thing distinguishes GitHub from an attacker: GitHub knows
a shared secret, and signs every delivery with it.

    X-Hub-Signature-256: sha256=<HMAC-SHA256(secret, raw request body)>

Three details decide whether that check is actually secure.

**Sign the raw bytes.** The HMAC covers the exact bytes GitHub sent. Parsing
the JSON and re-serialising it changes whitespace and key order, so the
signature is computed over `await request.body()` before anything touches
it. A handler that parses first and verifies second cannot verify at all.

**Compare in constant time.** `a == b` on strings stops at the first
differing character, so a wrong signature that shares a longer prefix with
the right one takes measurably longer to reject. Given enough attempts, an
attacker can recover a valid signature one character at a time from those
timings. `hmac.compare_digest` takes the same time whatever the inputs.

**Fail closed.** No secret configured means every delivery is rejected,
not every delivery accepted. A missing environment variable must never turn
the check off.

Beyond authenticity, GitHub expects a response within ten seconds and
delivers at least once. So the handler verifies, records, enqueues a job
and returns 202 — the review itself happens in a worker, and a redelivered
event is recognised by its delivery id and ignored.
"""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass
from typing import Any

SIGNATURE_HEADER = "X-Hub-Signature-256"
EVENT_HEADER = "X-GitHub-Event"
DELIVERY_HEADER = "X-GitHub-Delivery"

# The actions after which the code under review has changed, or become
# reviewable. `synchronize` is a push to the PR branch; `ready_for_review`
# is a draft being taken out of draft.
REVIEWABLE_ACTIONS = frozenset({"opened", "synchronize", "reopened", "ready_for_review"})


def sign(secret: str, body: bytes) -> str:
    """What GitHub puts in the signature header. Used by tests and tools."""
    digest = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def verify_signature(secret: str, body: bytes, header: str | None) -> bool:
    """True only for a delivery signed with our secret."""
    if not secret or not header or not header.startswith("sha256="):
        return False
    return hmac.compare_digest(sign(secret, body), header)


@dataclass(frozen=True, slots=True)
class PullRequestEvent:
    """The parts of a `pull_request` webhook payload a review needs."""

    action: str
    number: int
    repo: str  # base repository, "owner/name"
    head_sha: str
    head_ref: str
    base_ref: str
    head_repo: str  # where the code lives; differs from `repo` for a fork
    clone_url: str
    title: str
    body: str
    draft: bool
    state: str
    sender: str
    installation_id: int | None

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> PullRequestEvent:
        pr = payload.get("pull_request") or {}
        head = pr.get("head") or {}
        base = pr.get("base") or {}
        repository = payload.get("repository") or {}
        return cls(
            action=str(payload.get("action", "")),
            number=int(pr.get("number") or payload.get("number") or 0),
            repo=str(repository.get("full_name", "")),
            head_sha=str(head.get("sha", "")),
            head_ref=str(head.get("ref", "")),
            base_ref=str(base.get("ref", "")),
            head_repo=str((head.get("repo") or {}).get("full_name", "")),
            clone_url=str(repository.get("clone_url", "")),
            title=str(pr.get("title") or ""),
            body=str(pr.get("body") or ""),
            draft=bool(pr.get("draft", False)),
            state=str(pr.get("state", "")),
            sender=str((payload.get("sender") or {}).get("login", "")),
            installation_id=(payload.get("installation") or {}).get("id"),
        )

    @property
    def is_from_fork(self) -> bool:
        return bool(self.head_repo) and self.head_repo != self.repo

    @property
    def dedupe_key(self) -> str:
        """One review per commit. A new push is a new key, hence a new review."""
        return f"review:{self.repo}#{self.number}@{self.head_sha}"

    def should_review(self) -> tuple[bool, str]:
        """Decide, and say why. The reason is returned to GitHub and logged.

        Pull requests from forks ARE reviewed, and that is safe here in a
        way it is not for a CI system. This system never executes the code
        it reviews: Tree-sitter parses it, and parsing is not running. The
        well-known attacks on PR bots come from workflows that check out a
        fork's code and then *run* it — its tests, its build scripts — with
        the base repository's secrets in the environment.
        """
        if self.action not in REVIEWABLE_ACTIONS:
            return False, f"action '{self.action}' does not change the code"
        if self.state and self.state != "open":
            return False, f"pull request is {self.state}"
        if self.draft:
            return False, "draft pull request"
        if not (self.repo and self.number and self.head_sha):
            return False, "payload is missing the repository, number or head commit"
        return True, "reviewable"
