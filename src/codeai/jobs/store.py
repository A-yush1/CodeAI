"""A durable job queue in one database table.

Why a queue at all
------------------
Ingesting a repository takes minutes. An HTTP request cannot wait that long:
load balancers and browsers give up after 30-60 seconds, and a request
thread held for minutes is a thread that cannot serve anyone else. So the
request only *records* the work and returns at once with a job id
(202 Accepted), and a separate worker does the work in the background. The
client then polls, or subscribes to a progress stream.

Why the table is the queue
--------------------------
The usual answer is Redis plus Celery. For this system that is two more
services to run for a queue that sees a handful of jobs an hour, so the
queue lives in the database the application already has. The trade is
stated rather than hidden: this is right for one machine and modest volume,
and `JobStore` is the seam where a Redis-backed queue would slot in when
either stops being true.

The three statements everything rests on
----------------------------------------
**Claim** is a single `UPDATE ... WHERE id = (SELECT ... LIMIT 1) RETURNING`.
Selecting a job and then updating it as two steps lets two workers select
the same row and both run it. One statement runs under the database's
write lock, so exactly one worker gets each job. This is SQLite's version
of Postgres's `SELECT ... FOR UPDATE SKIP LOCKED`.

**Leases** replace "running" with "running until time T". A worker that
dies stops renewing its lease; once T passes, the job is claimable again.
Nothing has to notice the crash. This is what makes delivery
*at-least-once*: a job can run twice (the worker did the work, then died
before recording it), which is why every handler here is idempotent.

**Fencing.** A worker that stalled — a long GC pause, a laptop lid closed —
can wake after its lease expired and another worker has taken the job. It
must not then overwrite the new owner's result. Every write after the claim
is therefore conditional on `attempts` still equalling the value this
worker claimed at. A re-claim increments it, so a stale worker's writes
match zero rows and are discarded. The attempt number is the fencing token.
"""

from __future__ import annotations

import logging
import random
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sqlalchemy import and_, func, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from codeai.persistence.database import session_scope
from codeai.persistence.models import ACTIVE_JOB_STATUSES, Job, JobStatus, utc_now

logger = logging.getLogger(__name__)

TERMINAL_STATUSES = frozenset(
    {JobStatus.SUCCEEDED.value, JobStatus.FAILED.value, JobStatus.CANCELLED.value}
)


@dataclass(frozen=True, slots=True)
class JobRecord:
    """A detached, immutable view of one job.

    Returned instead of the ORM row so nothing outside this module can
    mutate a job by accident, or trigger a lazy database load from a thread
    that no longer has a session.
    """

    id: str
    kind: str
    status: str
    payload: dict[str, Any]
    result: dict[str, Any] | None
    error: str | None
    progress: dict[str, Any]
    dedupe_key: str | None
    attempts: int
    max_attempts: int
    worker_id: str | None
    cancel_requested: bool
    available_at: float
    lease_expires_at: float | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    updated_at: datetime

    @property
    def is_terminal(self) -> bool:
        return self.status in TERMINAL_STATUSES

    @property
    def fence(self) -> int:
        """The token every post-claim write must present."""
        return self.attempts


def _to_record(row: Job) -> JobRecord:
    return JobRecord(
        id=row.id,
        kind=row.kind,
        status=row.status,
        payload=dict(row.payload or {}),
        result=dict(row.result) if row.result is not None else None,
        error=row.error,
        progress=dict(row.progress or {}),
        dedupe_key=row.dedupe_key,
        attempts=row.attempts,
        max_attempts=row.max_attempts,
        worker_id=row.worker_id,
        cancel_requested=bool(row.cancel_requested),
        available_at=row.available_at,
        lease_expires_at=row.lease_expires_at,
        created_at=row.created_at,
        started_at=row.started_at,
        finished_at=row.finished_at,
        updated_at=row.updated_at,
    )


def backoff_seconds(attempt: int, base: float = 5.0, cap: float = 300.0) -> float:
    """Delay before retrying a failed job: exponential, capped, jittered.

    Equal jitter rather than full jitter: half the delay is fixed, so a job
    never retries almost instantly after a failure, which full jitter
    occasionally produces and which would defeat the point of waiting.
    """
    raw = min(base * (2 ** max(attempt - 1, 0)), cap)
    return raw / 2 + random.uniform(0, raw / 2)  # noqa: S311


class JobStore:
    """Enqueue, claim, heartbeat, finish. Safe across threads and processes."""

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._sessions = session_factory
        # Injected so tests can move time forward to expire a lease without
        # actually sleeping for two minutes.
        self._clock = clock

    # ---------- producing ----------

    def enqueue(
        self,
        kind: str,
        payload: dict[str, Any],
        *,
        dedupe_key: str | None = None,
        max_attempts: int = 3,
        delay_seconds: float = 0.0,
    ) -> tuple[JobRecord, bool]:
        """Add a job, or return the active one already doing this work.

        Returns (job, created). `created` is False when an identical job was
        already queued or running — the caller gets that job's id, so a
        double-clicked "ingest" button produces one ingest, not two racing
        to write the same collection.
        """
        job = Job(
            id=uuid.uuid4().hex,
            kind=kind,
            status=JobStatus.QUEUED.value,
            payload=payload,
            progress={"stage": "queued"},
            dedupe_key=dedupe_key,
            max_attempts=max_attempts,
            available_at=self._clock() + delay_seconds,
        )
        try:
            with session_scope(self._sessions) as session:
                session.add(job)
            logger.info("enqueued %s job %s (key=%s)", kind, job.id, dedupe_key)
            return _to_record(job), True
        except IntegrityError:
            # The partial unique index fired: an active job holds this key.
            existing = self.find_active(dedupe_key) if dedupe_key else None
            if existing is None:
                # It finished between our insert and this read. Rare, and
                # the correct response is simply to try again.
                return self.enqueue(
                    kind,
                    payload,
                    dedupe_key=dedupe_key,
                    max_attempts=max_attempts,
                    delay_seconds=delay_seconds,
                )
            logger.info("deduplicated %s onto active job %s", dedupe_key, existing.id)
            return existing, False

    # ---------- consuming ----------

    def claim(
        self,
        worker_id: str,
        *,
        lease_seconds: float,
        kinds: list[str] | None = None,
    ) -> JobRecord | None:
        """Atomically take the oldest runnable job, or return None.

        Runnable means queued and due, or running with an expired lease — a
        job whose worker died. Both are handled by the same statement, so
        crash recovery is not a separate process that can itself fail.
        """
        now = self._clock()
        self._fail_exhausted(now)

        runnable = or_(
            and_(Job.status == JobStatus.QUEUED.value, Job.available_at <= now),
            and_(
                Job.status == JobStatus.RUNNING.value,
                Job.lease_expires_at.is_not(None),
                Job.lease_expires_at < now,
            ),
        )
        if kinds:
            runnable = and_(runnable, Job.kind.in_(kinds))

        candidate = (
            select(Job.id)
            .where(runnable)
            .order_by(Job.available_at, Job.created_at)
            .limit(1)
            .scalar_subquery()
        )

        with session_scope(self._sessions) as session:
            claimed_id = session.execute(
                update(Job)
                # `runnable` is repeated on the outer statement on purpose.
                # It costs nothing and means the update is safe even under
                # an isolation level where the subquery could see a stale row.
                .where(Job.id == candidate, runnable)
                .values(
                    status=JobStatus.RUNNING.value,
                    worker_id=worker_id,
                    attempts=Job.attempts + 1,
                    lease_expires_at=now + lease_seconds,
                    started_at=utc_now(),
                    updated_at=utc_now(),
                )
                .returning(Job.id)
                .execution_options(synchronize_session=False)
            ).scalar_one_or_none()

        if claimed_id is None:
            return None

        record = self.get(claimed_id)
        if record is not None:
            logger.info(
                "%s claimed %s job %s (attempt %d/%d)",
                worker_id,
                record.kind,
                record.id,
                record.attempts,
                record.max_attempts,
            )
        return record

    def _fail_exhausted(self, now: float) -> None:
        """Give up on jobs whose worker died on their final attempt.

        Without this, a job that crashes its worker every time — a poison
        message — would be reclaimed forever, taking a worker down each
        time. After `max_attempts` it is failed permanently instead.
        """
        with session_scope(self._sessions) as session:
            result = session.execute(
                update(Job)
                .where(
                    Job.status == JobStatus.RUNNING.value,
                    Job.lease_expires_at < now,
                    Job.attempts >= Job.max_attempts,
                )
                .values(
                    status=JobStatus.FAILED.value,
                    error="worker lost on final attempt (lease expired)",
                    lease_expires_at=None,
                    finished_at=utc_now(),
                    updated_at=utc_now(),
                )
                .execution_options(synchronize_session=False)
            )
            if result.rowcount:
                logger.warning("failed %d job(s) whose final attempt died", result.rowcount)

    def heartbeat(
        self,
        job: JobRecord,
        *,
        lease_seconds: float,
        progress: dict[str, Any] | None = None,
    ) -> bool:
        """Renew the lease, optionally recording progress.

        Returns False if this worker no longer owns the job — its lease
        lapsed and someone else claimed it — or if cancellation was
        requested. Either way the worker should stop.
        """
        values: dict[str, Any] = {
            "lease_expires_at": self._clock() + lease_seconds,
            "updated_at": utc_now(),
        }
        if progress is not None:
            values["progress"] = progress

        with session_scope(self._sessions) as session:
            row = session.execute(
                update(Job)
                .where(*self._owned(job))
                .values(**values)
                .returning(Job.cancel_requested)
                .execution_options(synchronize_session=False)
            ).first()

        if row is None:
            logger.warning("job %s: lease lost (fence %d)", job.id, job.fence)
            return False
        return not row[0]

    def complete(self, job: JobRecord, result: dict[str, Any]) -> bool:
        """Record success. False if the result was fenced off as stale."""
        return self._finish(
            job,
            status=JobStatus.SUCCEEDED,
            result=result,
            progress={"stage": "done", "percent": 100},
        )

    def mark_cancelled(self, job: JobRecord) -> bool:
        return self._finish(job, status=JobStatus.CANCELLED, error="cancelled")

    def fail(self, job: JobRecord, error: str, *, retryable: bool) -> JobRecord | None:
        """Record a failure: back to the queue with a delay, or failed for good."""
        will_retry = retryable and job.attempts < job.max_attempts
        with session_scope(self._sessions) as session:
            if will_retry:
                delay = backoff_seconds(job.attempts)
                values: dict[str, Any] = {
                    "status": JobStatus.QUEUED.value,
                    "worker_id": None,
                    "lease_expires_at": None,
                    "available_at": self._clock() + delay,
                    "error": error,
                    "progress": {"stage": "retrying", "message": f"retry in {delay:.0f}s"},
                    "updated_at": utc_now(),
                }
            else:
                values = {
                    "status": JobStatus.FAILED.value,
                    "lease_expires_at": None,
                    "error": error,
                    "progress": {"stage": "failed", "message": error[:300]},
                    "finished_at": utc_now(),
                    "updated_at": utc_now(),
                }
            updated = session.execute(
                update(Job)
                .where(*self._owned(job))
                .values(**values)
                .execution_options(synchronize_session=False)
            ).rowcount

        if not updated:
            logger.warning("job %s: failure not recorded, lease lost", job.id)
            return None
        logger.info(
            "job %s %s: %s",
            job.id,
            "will retry" if will_retry else "failed",
            error[:200],
        )
        return self.get(job.id)

    def _finish(
        self,
        job: JobRecord,
        *,
        status: JobStatus,
        result: dict[str, Any] | None = None,
        error: str | None = None,
        progress: dict[str, Any] | None = None,
    ) -> bool:
        values: dict[str, Any] = {
            "status": status.value,
            "lease_expires_at": None,
            "finished_at": utc_now(),
            "updated_at": utc_now(),
        }
        if status is JobStatus.SUCCEEDED:
            # A job that succeeded on its second attempt still carries the
            # first attempt's error. Left in place, a dashboard shows a green
            # job with a red message, and someone loses an afternoon to it.
            values["error"] = None
        if result is not None:
            values["result"] = result
        if error is not None:
            values["error"] = error
        if progress is not None:
            values["progress"] = progress
        else:
            values["progress"] = {"stage": status.value}

        with session_scope(self._sessions) as session:
            updated = session.execute(
                update(Job)
                .where(*self._owned(job))
                .values(**values)
                .execution_options(synchronize_session=False)
            ).rowcount
        if not updated:
            logger.warning(
                "job %s: %s discarded, a newer attempt owns the job",
                job.id,
                status.value,
            )
        return bool(updated)

    @staticmethod
    def _owned(job: JobRecord) -> tuple[Any, ...]:
        """The fencing condition shared by every post-claim write."""
        return (
            Job.id == job.id,
            Job.status == JobStatus.RUNNING.value,
            Job.attempts == job.fence,
        )

    # ---------- control and reads ----------

    def cancel(self, job_id: str) -> JobRecord | None:
        """Cancel a queued job now; ask a running one to stop.

        A running job cannot be stopped from outside — Python has no safe
        way to kill a thread — so cancellation is cooperative: the flag is
        set here, the worker's next heartbeat sees it, and the handler stops
        at its next checkpoint.
        """
        with session_scope(self._sessions) as session:
            row = session.get(Job, job_id)
            if row is None:
                return None
            if row.status == JobStatus.QUEUED.value:
                row.status = JobStatus.CANCELLED.value
                row.finished_at = utc_now()
                row.progress = {"stage": "cancelled"}
            elif row.status == JobStatus.RUNNING.value:
                row.cancel_requested = True
            row.updated_at = utc_now()
            session.flush()
            return _to_record(row)

    def get(self, job_id: str) -> JobRecord | None:
        with session_scope(self._sessions) as session:
            row = session.get(Job, job_id)
            return _to_record(row) if row else None

    def find_active(self, dedupe_key: str) -> JobRecord | None:
        with session_scope(self._sessions) as session:
            row = session.scalars(
                select(Job).where(
                    Job.dedupe_key == dedupe_key,
                    Job.status.in_(ACTIVE_JOB_STATUSES),
                )
            ).first()
            return _to_record(row) if row else None

    def list(
        self,
        *,
        kind: str | None = None,
        status: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[JobRecord]:
        query = select(Job).order_by(Job.created_at.desc()).limit(limit).offset(offset)
        if kind:
            query = query.where(Job.kind == kind)
        if status:
            query = query.where(Job.status == status)
        with session_scope(self._sessions) as session:
            return [_to_record(row) for row in session.scalars(query).all()]

    def counts(self) -> dict[str, int]:
        """Jobs per status. What a queue-depth metric reads."""
        with session_scope(self._sessions) as session:
            rows = session.execute(select(Job.status, func.count()).group_by(Job.status)).all()
            return {status: count for status, count in rows}
