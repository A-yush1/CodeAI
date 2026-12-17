"""SQLAlchemy ORM models: the catalog of what has been ingested.

Two tables, and the second is what makes incremental re-ingestion possible.

    repositories   one row per repo: where it came from, which commit is
                   indexed, how big it is, and whether the last run succeeded

    ingested_files one row per file: its content hash and the chunk ids it
                   produced. The hash says whether a file changed; the ids
                   say which points to delete when it did.

Without the per-file chunk ids, deleting a function would leave its vector in
the index forever, because nothing would know that point used to exist.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utc_now() -> datetime:
    """Timezone-aware UTC. Naive timestamps become ambiguous the moment a
    process moves between machines or time zones."""
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class IngestStatus(StrEnum):
    """Lifecycle of one repository's ingestion."""

    PENDING = "pending"
    RUNNING = "running"
    READY = "ready"
    FAILED = "failed"


class Repository(Base):
    """One indexed repository."""

    __tablename__ = "repositories"

    # repo_id is the natural key and is already unique and stable
    # ("psf/requests"), so a surrogate integer id would add a join for nothing.
    repo_id: Mapped[str] = mapped_column(String(300), primary_key=True)
    source_url: Mapped[str | None] = mapped_column(String(500))
    kind: Mapped[str] = mapped_column(String(20))  # github | local
    local_path: Mapped[str | None] = mapped_column(String(1000))

    commit_sha: Mapped[str | None] = mapped_column(String(40))
    status: Mapped[str] = mapped_column(String(20), default=IngestStatus.PENDING.value, index=True)
    last_error: Mapped[str | None] = mapped_column(Text)

    file_count: Mapped[int] = mapped_column(Integer, default=0)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0)
    symbol_count: Mapped[int] = mapped_column(Integer, default=0)
    edge_count: Mapped[int] = mapped_column(Integer, default=0)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now
    )
    last_ingest_seconds: Mapped[float | None] = mapped_column()

    files: Mapped[list[IngestedFile]] = relationship(
        back_populates="repository",
        # A repository's file rows are meaningless without it, so removing
        # the repo removes them too rather than orphaning thousands of rows.
        cascade="all, delete-orphan",
        lazy="selectin",
    )

    def __repr__(self) -> str:
        return (
            f"<Repository {self.repo_id} @ {(self.commit_sha or '?')[:8]} "
            f"{self.status} chunks={self.chunk_count}>"
        )


class IngestedFile(Base):
    """One file as it was last ingested: its hash and the chunks it produced."""

    __tablename__ = "ingested_files"

    repo_id: Mapped[str] = mapped_column(
        ForeignKey("repositories.repo_id", ondelete="CASCADE"), primary_key=True
    )
    path: Mapped[str] = mapped_column(String(1000), primary_key=True)

    content_hash: Mapped[str] = mapped_column(String(32))
    # Chunk ids this file produced, as JSON. SQLite has no array type, and a
    # separate chunk table would add a row per chunk (tens of thousands) for
    # data only ever read as a whole set per file.
    chunk_ids: Mapped[list[str]] = mapped_column(JSON, default=list)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now
    )

    repository: Mapped[Repository] = relationship(back_populates="files")

    __table_args__ = (
        # Incremental ingest looks files up by (repo, path), which the
        # composite primary key already covers. This index serves the reverse:
        # "which files in this repo changed", used when reporting a run.
        Index("ix_ingested_files_repo_hash", "repo_id", "content_hash"),
    )

    def __repr__(self) -> str:
        return f"<IngestedFile {self.repo_id}:{self.path} {self.content_hash}>"


class LLMCall(Base):
    """One request to a language model, logged for cost and audit.

    Every call is recorded, including the ones that failed validation and
    triggered an escalation, because a retry that cost money is still money
    spent. Summing only successful calls would understate the true cost.
    """

    __tablename__ = "llm_calls"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(String(100), index=True)
    purpose: Mapped[str] = mapped_column(String(60))  # agent, reviewer:security, ...

    model: Mapped[str] = mapped_column(String(80))
    tier: Mapped[str] = mapped_column(String(10))
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    # Stored rather than recomputed from tokens: provider prices change, and
    # a historical cost should reflect what was actually charged at the time.
    cost_usd: Mapped[float] = mapped_column(default=0.0)

    latency_ms: Mapped[float] = mapped_column(default=0.0)
    attempts: Mapped[int] = mapped_column(Integer, default=1)
    escalated: Mapped[bool] = mapped_column(default=False)
    succeeded: Mapped[bool] = mapped_column(default=True)
    error: Mapped[str | None] = mapped_column(Text)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, index=True
    )

    __table_args__ = (
        # The hot query is "what has this session spent", which scans one
        # session's calls. A composite index keeps that a range scan rather
        # than a filter over every row ever written.
        Index("ix_llm_calls_session_time", "session_id", "created_at"),
    )


class SessionBudget(Base):
    """A spending cap for one session, with a running total.

    The total is maintained incrementally rather than summed on demand. A
    budget check runs before every LLM call, and re-aggregating the whole
    call log each time would make the check cost grow with usage.
    """

    __tablename__ = "session_budgets"

    session_id: Mapped[str] = mapped_column(String(100), primary_key=True)
    max_cost_usd: Mapped[float] = mapped_column(default=0.10)
    spent_usd: Mapped[float] = mapped_column(default=0.0)
    call_count: Mapped[int] = mapped_column(Integer, default=0)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now
    )

    @property
    def remaining_usd(self) -> float:
        return max(0.0, self.max_cost_usd - self.spent_usd)

    @property
    def is_exhausted(self) -> bool:
        return self.spent_usd >= self.max_cost_usd


class ConversationTurn(Base):
    """One question and answer in a session, for multi-turn follow-ups.

    Stored so "what about that function?" can resolve against what was
    discussed before. Only the question and answer are kept, not the full
    tool transcript: replaying every tool result into a later prompt would
    consume the context window without helping the model, which mostly needs
    to know what was already established.
    """

    __tablename__ = "conversation_turns"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(String(100), index=True)
    repo_id: Mapped[str] = mapped_column(String(300))

    question: Mapped[str] = mapped_column(Text)
    answer: Mapped[str] = mapped_column(Text)
    tools_used: Mapped[list[str]] = mapped_column(JSON, default=list)
    citations_valid: Mapped[int] = mapped_column(Integer, default=0)
    citations_invalid: Mapped[int] = mapped_column(Integer, default=0)
    cost_usd: Mapped[float] = mapped_column(default=0.0)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    __table_args__ = (
        # History is always read newest-first for one session.
        Index("ix_turns_session_time", "session_id", "created_at"),
    )


# ---------------------------------------------------------------------------
# Background jobs (Module 13)
# ---------------------------------------------------------------------------


class JobStatus(StrEnum):
    """Lifecycle of one background job.

    QUEUED ──claim──► RUNNING ──► SUCCEEDED
      ▲                  │
      └──retryable fail──┤──► FAILED      (attempts exhausted, or permanent)
                         └──► CANCELLED
    """

    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


ACTIVE_JOB_STATUSES = (JobStatus.QUEUED.value, JobStatus.RUNNING.value)


class Job(Base):
    """One unit of background work: an ingest, a review.

    The table *is* the queue. Workers claim rows with a conditional update,
    so no separate broker is needed and a queued job survives a restart,
    which an in-memory queue would lose.
    """

    __tablename__ = "jobs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    kind: Mapped[str] = mapped_column(String(40))
    status: Mapped[str] = mapped_column(String(20), default=JobStatus.QUEUED.value)

    payload: Mapped[dict[str, object]] = mapped_column(JSON, default=dict)
    result: Mapped[dict[str, object] | None] = mapped_column(JSON)
    error: Mapped[str | None] = mapped_column(Text)
    # {"stage": "embed", "message": "...", "percent": 40}. Read by the
    # progress stream, so a client sees movement rather than a spinner.
    progress: Mapped[dict[str, object]] = mapped_column(JSON, default=dict)

    # Two submissions of the same work share a key; see the partial index.
    dedupe_key: Mapped[str | None] = mapped_column(String(300))

    attempts: Mapped[int] = mapped_column(Integer, default=0)
    max_attempts: Mapped[int] = mapped_column(Integer, default=3)
    worker_id: Mapped[str | None] = mapped_column(String(100))
    cancel_requested: Mapped[bool] = mapped_column(Boolean, default=False)

    # Scheduling times are epoch seconds, not DATETIME. SQLite has no real
    # date type — it stores text — and comparing text timestamps is correct
    # only while every writer formats them identically. Numbers compare as
    # numbers in every database.
    available_at: Mapped[float] = mapped_column(Float, default=0.0)
    lease_expires_at: Mapped[float | None] = mapped_column(Float)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now
    )

    __table_args__ = (
        # The claim query's access path: "the oldest runnable job".
        Index("ix_jobs_claim", "status", "available_at"),
        # At most one *active* job per dedupe key. A partial unique index,
        # so finished jobs do not block the same work being submitted again
        # later. Enforced by the database rather than by a check-then-insert
        # in Python, because two requests can both check, both see nothing,
        # and both insert — the database is the only place that race can be
        # closed.
        Index(
            "uq_jobs_active_dedupe",
            "dedupe_key",
            unique=True,
            sqlite_where=text("status IN ('queued', 'running')"),
            postgresql_where=text("status IN ('queued', 'running')"),
        ),
    )


class WebhookDelivery(Base):
    """Every webhook delivery already accepted, keyed by GitHub's delivery id.

    GitHub delivers at least once: a slow response, a network blip, or a
    manual "redeliver" in the settings page all send the same event again.
    The primary key turns a second insert into an integrity error, which is
    how a duplicate is recognised without a race.
    """

    __tablename__ = "webhook_deliveries"

    delivery_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    event: Mapped[str] = mapped_column(String(60))
    action: Mapped[str | None] = mapped_column(String(60))
    repo: Mapped[str | None] = mapped_column(String(300))
    job_id: Mapped[str | None] = mapped_column(String(32))
    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
