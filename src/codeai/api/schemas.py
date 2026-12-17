"""Request and response bodies.

Pydantic models at the boundary do two jobs at once. Incoming, they
validate: a question of 50,000 characters or a missing field is rejected
with a precise 422 before any handler code runs. Outgoing, they document:
FastAPI turns these classes into the OpenAPI schema served at /docs, so the
API's documentation is generated from the same code that enforces it and
cannot drift from it.

Response models are deliberately separate from internal types. `JobRecord`
has a worker id and a lease expiry; a client needs neither, and exposing
them would make them part of the public contract, impossible to change
without breaking someone.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from codeai.jobs.store import JobRecord
from codeai.persistence.catalog import RepositoryRecord


class IngestRequest(BaseModel):
    source: str = Field(
        min_length=1,
        max_length=500,
        description="GitHub URL (https://github.com/owner/repo) or a local path",
        examples=["https://github.com/psf/requests"],
    )
    force: bool = Field(default=False, description="Re-embed every file, not just changed ones")


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4_000)
    session_id: str | None = Field(
        default=None,
        pattern=r"^[A-Za-z0-9_-]{1,64}$",
        description="Continue a conversation. Omit to start a new one.",
    )


class ReviewRequest(BaseModel):
    pull_request: str = Field(
        min_length=3,
        max_length=300,
        description="https://github.com/owner/repo/pull/123 or owner/repo#123",
        examples=["psf/requests#6731"],
    )
    publish: bool = Field(default=False, description="Post the review to GitHub")


class JobAccepted(BaseModel):
    """Returned with 202 Accepted: where to look for the outcome."""

    job_id: str
    kind: str
    status: str
    deduplicated: bool = Field(description="True if identical work was already queued or running")
    status_url: str
    events_url: str


class JobView(BaseModel):
    id: str
    kind: str
    subject: str | None = Field(
        description="What the job works on: a repository id, or owner/repo#123 for a review"
    )
    status: str
    progress: dict[str, Any]
    attempts: int
    max_attempts: int
    error: str | None
    result: dict[str, Any] | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None

    @classmethod
    def of(cls, job: JobRecord) -> JobView:
        # One readable field, not the payload: that also holds a local folder's
        # path and the id of a GitHub installation.
        subject = job.payload.get("repo_id") or job.payload.get("repo")
        if subject and "pr_number" in job.payload:
            subject = f"{subject}#{job.payload['pr_number']}"
        return cls(
            id=job.id,
            kind=job.kind,
            subject=subject,
            status=job.status,
            progress=job.progress,
            attempts=job.attempts,
            max_attempts=job.max_attempts,
            error=job.error,
            result=job.result,
            created_at=job.created_at,
            started_at=job.started_at,
            finished_at=job.finished_at,
        )


class RepositoryView(BaseModel):
    repo_id: str
    status: str
    source_url: str | None
    commit_sha: str | None
    file_count: int
    chunk_count: int
    symbol_count: int
    edge_count: int
    last_error: str | None
    last_ingest_seconds: float | None

    @classmethod
    def of(cls, record: RepositoryRecord) -> RepositoryView:
        return cls(
            repo_id=record.repo_id,
            status=record.status,
            source_url=record.source_url,
            commit_sha=record.commit_sha,
            file_count=record.file_count,
            chunk_count=record.chunk_count,
            symbol_count=record.symbol_count,
            edge_count=record.edge_count,
            last_error=record.last_error,
            last_ingest_seconds=record.last_ingest_seconds,
        )


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    succeeded: bool
    turns: int
    tools_used: list[str]
    citations_valid: int
    citations_invalid: int
    escalated: bool
    cost_usd: float
    session_spent_usd: float
    session_budget_usd: float
    elapsed_ms: float
    error: str | None = None


class TurnView(BaseModel):
    question: str
    answer: str
    tools_used: list[str]
    cost_usd: float
    created_at: datetime


class SessionView(BaseModel):
    session_id: str
    spent_usd: float
    budget_usd: float
    calls: int
    turns: list[TurnView]
