"""Jobs: status, cancellation, and a live progress stream."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sse_starlette.sse import EventSourceResponse
from starlette.concurrency import run_in_threadpool

from codeai.api.container import Container
from codeai.api.deps import get_container, require_api_key
from codeai.api.schemas import JobView
from codeai.api.sse import PING_SECONDS, STREAM_HEADERS, event

router = APIRouter(prefix="/v1/jobs", tags=["jobs"])

POLL_SECONDS = 0.5


@router.get("", response_model=list[JobView])
def list_jobs(
    kind: str | None = None,
    status: str | None = None,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    _: str = Depends(require_api_key),
    container: Container = Depends(get_container),
) -> list[JobView]:
    jobs = container.jobs.list(kind=kind, status=status, limit=limit, offset=offset)
    return [JobView.of(j) for j in jobs]


@router.get("/{job_id}", response_model=JobView, name="get_job")
def get_job(
    job_id: str,
    _: str = Depends(require_api_key),
    container: Container = Depends(get_container),
) -> JobView:
    job = container.jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"no job {job_id}")
    return JobView.of(job)


@router.post("/{job_id}/cancel", response_model=JobView)
def cancel_job(
    job_id: str,
    _: str = Depends(require_api_key),
    container: Container = Depends(get_container),
) -> JobView:
    job = container.jobs.cancel(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"no job {job_id}")
    return JobView.of(job)


@router.get("/{job_id}/events", name="job_events")
async def job_events(
    job_id: str,
    request: Request,
    _: str = Depends(require_api_key),
    container: Container = Depends(get_container),
) -> EventSourceResponse:
    """Stream a job's progress until it finishes.

    Implemented by watching the job's row, not by subscribing to the worker.
    That looks less clever and is more robust: the row is the truth whether
    the worker is a thread in this process, a thread in another process, or
    a process on another machine, and a client that reconnects mid-job just
    receives the current state. Nothing has to replay missed messages,
    because the stream sends *state*, not a log of changes.
    """
    first = await run_in_threadpool(container.jobs.get, job_id)
    if first is None:
        # Checked before the stream opens, so this is a real 404.
        raise HTTPException(status_code=404, detail=f"no job {job_id}")

    async def stream():  # type: ignore[no-untyped-def]
        last: tuple[object, ...] | None = None
        sequence = 0
        while True:
            if await request.is_disconnected():
                return
            job = await run_in_threadpool(container.jobs.get, job_id)
            if job is None:
                return
            snapshot = (job.status, repr(job.progress), job.attempts)
            if snapshot != last:
                sequence += 1
                last = snapshot
                yield event(
                    "job",
                    JobView.of(job).model_dump(mode="json"),
                    event_id=str(sequence),
                )
            if job.is_terminal:
                yield event("end", {"status": job.status})
                return
            # asyncio.sleep, never time.sleep: this function runs on the
            # event loop, and time.sleep would stall every other request.
            await asyncio.sleep(POLL_SECONDS)

    return EventSourceResponse(stream(), ping=PING_SECONDS, headers=STREAM_HEADERS)
