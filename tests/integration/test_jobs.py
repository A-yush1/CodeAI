"""The job queue's guarantees, each tested by trying to break it."""

from __future__ import annotations

import collections
import threading
import time

import pytest

from codeai.jobs import JobStore, RetryableJobError, WorkerPool
from codeai.jobs.worker import JobCancelledError


@pytest.fixture
def clock() -> list[float]:
    return [1_000.0]


@pytest.fixture
def store(session_factory, clock) -> JobStore:  # type: ignore[no-untyped-def]
    """A store whose clock the test controls, so leases expire on demand."""
    return JobStore(session_factory, clock=lambda: clock[0])


@pytest.mark.concurrency
def test_racing_workers_never_claim_the_same_job(session_factory) -> None:  # type: ignore[no-untyped-def]
    store = JobStore(session_factory)
    for i in range(100):
        store.enqueue("work", {"i": i})

    claims: collections.Counter[str] = collections.Counter()
    lock = threading.Lock()
    barrier = threading.Barrier(6)

    def worker(n: int) -> None:
        barrier.wait()
        while (job := store.claim(f"w{n}", lease_seconds=60)) is not None:
            with lock:
                claims[job.id] += 1
            store.complete(job, {})

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(claims) == 100
    assert max(claims.values()) == 1
    assert store.counts() == {"succeeded": 100}


@pytest.mark.concurrency
def test_concurrent_identical_submissions_create_one_job(session_factory) -> None:  # type: ignore[no-untyped-def]
    store = JobStore(session_factory)
    results = []
    barrier = threading.Barrier(12)

    def submit() -> None:
        barrier.wait()
        results.append(store.enqueue("ingest", {}, dedupe_key="ingest:acme/app"))

    threads = [threading.Thread(target=submit) for _ in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert sum(created for _, created in results) == 1
    assert len({job.id for job, _ in results}) == 1


def test_a_finished_job_does_not_block_the_same_work_later(store: JobStore) -> None:
    job, _ = store.enqueue("ingest", {}, dedupe_key="k")
    store.complete(store.claim("w", lease_seconds=10), {})  # type: ignore[arg-type]
    again, created = store.enqueue("ingest", {}, dedupe_key="k")
    assert created and again.id != job.id


def test_a_dead_workers_job_is_reclaimed_after_its_lease(store: JobStore, clock) -> None:  # type: ignore[no-untyped-def]
    store.enqueue("work", {})
    first = store.claim("worker-a", lease_seconds=30)
    assert store.claim("worker-b", lease_seconds=30) is None  # still leased

    clock[0] += 31  # worker-a stopped heartbeating
    second = store.claim("worker-b", lease_seconds=30)
    assert second is not None and second.id == first.id  # type: ignore[union-attr]
    assert second.attempts == 2


def test_a_stale_worker_is_fenced_off(store: JobStore, clock) -> None:  # type: ignore[no-untyped-def]
    store.enqueue("work", {})
    stale = store.claim("worker-a", lease_seconds=30)
    clock[0] += 31
    current = store.claim("worker-b", lease_seconds=30)

    assert store.complete(stale, {"by": "a"}) is False  # type: ignore[arg-type]
    assert store.heartbeat(stale, lease_seconds=30) is False  # type: ignore[arg-type]
    assert store.complete(current, {"by": "b"}) is True  # type: ignore[arg-type]
    assert store.get(current.id).result == {"by": "b"}  # type: ignore[union-attr]


def test_a_poison_job_fails_instead_of_looping(store: JobStore, clock) -> None:  # type: ignore[no-untyped-def]
    job, _ = store.enqueue("work", {}, max_attempts=2)
    for _ in range(2):
        store.claim("w", lease_seconds=10)
        clock[0] += 11  # the worker "crashes" on every attempt
    assert store.claim("w", lease_seconds=10) is None
    final = store.get(job.id)
    assert final.status == "failed" and "lease expired" in (final.error or "")  # type: ignore[union-attr]


def test_retryable_failures_wait_before_running_again(store: JobStore, clock) -> None:  # type: ignore[no-untyped-def]
    store.enqueue("work", {}, max_attempts=3)
    job = store.claim("w", lease_seconds=10)
    queued = store.fail(job, "TimeoutError", retryable=True)  # type: ignore[arg-type]
    assert queued.status == "queued"  # type: ignore[union-attr]
    assert store.claim("w", lease_seconds=10) is None  # backoff not yet elapsed
    clock[0] = queued.available_at + 0.01  # type: ignore[union-attr]
    assert store.claim("w", lease_seconds=10).attempts == 2  # type: ignore[union-attr]


def test_permanent_failures_do_not_retry(store: JobStore) -> None:
    store.enqueue("work", {}, max_attempts=3)
    job = store.claim("w", lease_seconds=10)
    assert store.fail(job, "bad input", retryable=False).status == "failed"  # type: ignore[arg-type,union-attr]


def test_cancelling_a_queued_job_is_immediate(store: JobStore) -> None:
    job, _ = store.enqueue("work", {})
    assert store.cancel(job.id).status == "cancelled"  # type: ignore[union-attr]
    assert store.claim("w", lease_seconds=10) is None


def test_the_worker_pool_classifies_outcomes(session_factory) -> None:  # type: ignore[no-untyped-def]
    store = JobStore(session_factory)
    attempts = collections.Counter[str]()

    def flaky(ctx):  # type: ignore[no-untyped-def]
        attempts["flaky"] += 1
        if attempts["flaky"] == 1:
            raise RetryableJobError("transient")
        return {"attempt": ctx.job.attempts}

    def broken(ctx):  # type: ignore[no-untyped-def]
        raise ValueError("bad input")

    def ok(ctx):  # type: ignore[no-untyped-def]
        ctx.progress("step", "halfway", 50)
        return {"answer": 42}

    pool = WorkerPool(store, {"flaky": flaky, "broken": broken, "ok": ok})
    ids = {kind: store.enqueue(kind, {})[0].id for kind in ("flaky", "broken", "ok")}

    import codeai.jobs.store as store_module

    original = store_module.backoff_seconds
    store_module.backoff_seconds = lambda attempt, **kw: 0.0  # no waiting in tests
    try:
        while pool.run_once():
            pass
    finally:
        store_module.backoff_seconds = original

    assert store.get(ids["ok"]).result == {"answer": 42}  # type: ignore[union-attr]
    flaky_job = store.get(ids["flaky"])
    assert (flaky_job.status, flaky_job.attempts, flaky_job.error) == ("succeeded", 2, None)  # type: ignore[union-attr]
    broken_job = store.get(ids["broken"])
    assert (broken_job.status, broken_job.attempts) == ("failed", 1)  # type: ignore[union-attr]


def test_a_running_job_stops_at_its_next_checkpoint_when_cancelled(session_factory) -> None:  # type: ignore[no-untyped-def]
    store = JobStore(session_factory)
    started, stopped = threading.Event(), threading.Event()

    def slow(ctx):  # type: ignore[no-untyped-def]
        started.set()
        try:
            for i in range(200):
                time.sleep(0.02)
                ctx.progress("loop", percent=i / 2)
        except JobCancelledError:
            stopped.set()
            raise
        return {}

    pool = WorkerPool(store, {"slow": slow}, lease_seconds=5)
    job, _ = store.enqueue("slow", {})
    runner = threading.Thread(target=pool.run_once)
    runner.start()
    assert started.wait(5)
    store.cancel(job.id)
    runner.join(10)

    assert stopped.is_set()
    assert store.get(job.id).status == "cancelled"  # type: ignore[union-attr]
