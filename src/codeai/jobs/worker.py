"""Worker threads that pull jobs from the store and run them.

Each worker is a loop: claim a job, run its handler, record the outcome.
Three details make that loop safe to leave running unattended.

**Liveness is separate from progress.** While a handler runs, a small
heartbeat thread renews the job's lease every third of the lease period,
whatever the handler is doing. A handler embedding 5,000 chunks may say
nothing for two minutes; that must not look like a dead worker. So an
expired lease means one thing only — the process stopped — and reclaiming
the job is always the right response.

**Failures are sorted, not all retried.** A timeout from GitHub will likely
succeed in thirty seconds; a malformed repository URL will fail identically
forever. Retrying the second kind wastes three attempts and delays the
error the user needs to see. `is_retryable` makes that decision in one
place.

**Cancellation is cooperative.** A Python thread cannot be killed safely —
it might hold a lock or be halfway through a write. So a cancel request
sets a flag, the heartbeat notices it, and the handler checks at its next
`ctx.progress()` call and raises. The job stops at a boundary it chose,
never in the middle of one.
"""

from __future__ import annotations

import logging
import os
import socket
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from codeai.domain.errors import CodeAIError, RepoFetchError
from codeai.github.client import GitHubRateLimitError
from codeai.jobs.store import JobRecord, JobStore
from codeai.llm.resilience import LLMUnavailableError
from codeai.observability import request_id_var

logger = logging.getLogger(__name__)


class JobCancelledError(CodeAIError):
    """The job was cancelled, or this worker lost ownership of it."""


class RetryableJobError(CodeAIError):
    """Raised by a handler to say "this may work if tried again later"."""


# Errors that describe the world, not the request. Worth another attempt.
_TRANSIENT: tuple[type[BaseException], ...] = (
    RetryableJobError,
    LLMUnavailableError,
    RepoFetchError,
    GitHubRateLimitError,
    TimeoutError,
    ConnectionError,
)


def is_retryable(exc: BaseException) -> bool:
    return isinstance(exc, _TRANSIENT)


@dataclass(slots=True)
class JobContext:
    """What a handler receives: its job, and a way to report progress."""

    job: JobRecord
    _store: JobStore
    _lease_seconds: float
    _stop: threading.Event = field(default_factory=threading.Event)

    @property
    def payload(self) -> dict[str, Any]:
        return self.job.payload

    @property
    def cancelled(self) -> bool:
        return self._stop.is_set()

    def progress(self, stage: str, message: str = "", percent: float | None = None) -> None:
        """Record progress, and stop here if the job should not continue.

        Every call is also a cancellation checkpoint, so a handler that
        reports progress between its stages is automatically cancellable at
        those stages without any extra code.
        """
        if self._stop.is_set():
            raise JobCancelledError(f"job {self.job.id} cancelled")

        body: dict[str, Any] = {"stage": stage}
        if message:
            body["message"] = message
        if percent is not None:
            body["percent"] = round(percent, 1)

        still_ours = self._store.heartbeat(
            self.job, lease_seconds=self._lease_seconds, progress=body
        )
        if not still_ours:
            self._stop.set()
            raise JobCancelledError(f"job {self.job.id} cancelled or lease lost")


Handler = Callable[[JobContext], dict[str, Any]]


class WorkerPool:
    """A fixed number of threads running jobs from one store."""

    def __init__(
        self,
        store: JobStore,
        handlers: dict[str, Handler],
        *,
        workers: int = 2,
        lease_seconds: float = 120.0,
        poll_seconds: float = 1.0,
    ) -> None:
        self._store = store
        self._handlers = handlers
        self._workers = workers
        self._lease = lease_seconds
        self._poll = poll_seconds
        self._stop = threading.Event()
        # Set by `notify()` after an enqueue, so an idle worker starts at once
        # instead of at its next poll. The poll remains as the backstop for
        # jobs enqueued by another process, which cannot reach this event.
        self._wake = threading.Event()
        self._threads: list[threading.Thread] = []
        # Unique per process, so the jobs table says which machine and
        # process ran what — the first question when a job misbehaves.
        self._id_prefix = f"{socket.gethostname()}:{os.getpid()}"

    @property
    def running(self) -> bool:
        return any(t.is_alive() for t in self._threads)

    def start(self) -> None:
        if self.running:
            return
        self._stop.clear()
        for index in range(self._workers):
            worker_id = f"{self._id_prefix}:w{index}"
            thread = threading.Thread(
                target=self._loop, args=(worker_id,), name=worker_id, daemon=True
            )
            thread.start()
            self._threads.append(thread)
        logger.info("started %d workers for %s", self._workers, sorted(self._handlers))

    def stop(self, timeout: float = 10.0) -> None:
        """Stop taking new jobs and wait briefly for running ones.

        A job still running at the deadline is abandoned, not killed. Its
        lease stops being renewed, expires, and the job is picked up again
        after restart — the at-least-once guarantee doing its job.
        """
        self._stop.set()
        self._wake.set()
        for thread in self._threads:
            thread.join(timeout=timeout)
        self._threads = [t for t in self._threads if t.is_alive()]
        if self._threads:
            logger.warning("%d workers still busy at shutdown", len(self._threads))

    def notify(self) -> None:
        self._wake.set()

    # ---------- the loop ----------

    def _loop(self, worker_id: str) -> None:
        while not self._stop.is_set():
            try:
                did_work = self.run_once(worker_id)
            except Exception:  # noqa: BLE001 - the loop must survive anything
                # A bug in the queue itself, not in a handler. Logged and
                # slept on, because a worker that dies silently is a queue
                # that quietly stops draining.
                logger.exception("%s: unexpected error in worker loop", worker_id)
                did_work = False

            if not did_work:
                self._wake.wait(timeout=self._poll)
                self._wake.clear()

    def run_once(self, worker_id: str = "inline") -> bool:
        """Claim and run one job. Returns False if there was nothing to do.

        Public so tests and scripts can drive the queue synchronously, one
        job at a time, with no threads involved.
        """
        job = self._store.claim(worker_id, lease_seconds=self._lease, kinds=list(self._handlers))
        if job is None:
            return False
        self._execute(job)
        return True

    def _execute(self, job: JobRecord) -> None:
        handler = self._handlers.get(job.kind)
        if handler is None:
            self._store.fail(job, f"no handler for job kind {job.kind!r}", retryable=False)
            return

        ctx = JobContext(job=job, _store=self._store, _lease_seconds=self._lease)
        # Every log line written while this job runs carries its id, exactly
        # as a request's lines carry the request id.
        log_token = request_id_var.set(f"job:{job.id[:8]}")
        beat = threading.Thread(
            target=self._heartbeat, args=(ctx,), name=f"hb-{job.id[:8]}", daemon=True
        )
        beat.start()

        try:
            result = handler(ctx)
        except JobCancelledError:
            self._store.mark_cancelled(job)
            logger.info("job %s stopped: cancelled", job.id)
        except Exception as exc:  # noqa: BLE001 - classified, recorded, not swallowed
            retryable = is_retryable(exc)
            if retryable:
                # Expected weather, not a bug: one line, no traceback.
                logger.warning("job %s (%s) transient failure: %s", job.id, job.kind, exc)
            else:
                logger.exception("job %s (%s) failed", job.id, job.kind)
            self._store.fail(job, f"{type(exc).__name__}: {exc}", retryable=retryable)
        else:
            self._store.complete(job, result or {})
        finally:
            ctx._stop.set()
            beat.join(timeout=2.0)
            request_id_var.reset(log_token)

    def _heartbeat(self, ctx: JobContext) -> None:
        """Keep the lease alive until the handler finishes."""
        interval = max(self._lease / 3, 0.05)
        while not ctx._stop.wait(timeout=interval):
            if not self._store.heartbeat(ctx.job, lease_seconds=self._lease):
                # Lease lost or cancel requested. Tell the handler; it will
                # stop at its next progress checkpoint.
                ctx._stop.set()
                return
