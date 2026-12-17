"""Repositories: submit for ingestion, list, inspect.

Ingestion is the canonical long-running operation, so `POST` does not
ingest. It validates the input, records a job, and answers `202 Accepted`
with the job's URLs — within milliseconds, whatever the repository's size.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from codeai.api.container import Container
from codeai.api.deps import get_container, require_api_key
from codeai.api.schemas import IngestRequest, JobAccepted, RepositoryView
from codeai.domain.errors import RepositoryNotFoundError
from codeai.ingestion.source import parse_repo_source

router = APIRouter(prefix="/v1/repositories", tags=["repositories"])


@router.post("", status_code=202, response_model=JobAccepted)
def ingest_repository(
    body: IngestRequest,
    request: Request,
    _: str = Depends(require_api_key),
    container: Container = Depends(get_container),
) -> JSONResponse:
    # Validate synchronously, before queueing. A malformed URL should be a
    # 422 now, not a failed job the client discovers by polling later.
    # parse_repo_source is offline, so this costs microseconds.
    ref = parse_repo_source(body.source)

    job, created = container.jobs.enqueue(
        "ingest",
        {"source": body.source, "force": body.force, "repo_id": ref.repo_id},
        # One active ingest per repository. Two at once would race to write
        # the same collection and catalog rows.
        dedupe_key=f"ingest:{ref.repo_id}",
        max_attempts=container.settings.job_max_attempts,
    )
    if created:
        container.workers.notify()

    accepted = _accepted(request, job.id, job.kind, job.status, not created)
    return JSONResponse(
        accepted.model_dump(),
        status_code=202,
        # The standard header for "the result will be over there".
        headers={"Location": accepted.status_url},
    )


@router.get("", response_model=list[RepositoryView])
def list_repositories(
    _: str = Depends(require_api_key),
    container: Container = Depends(get_container),
) -> list[RepositoryView]:
    return [RepositoryView.of(r) for r in container.catalog.list_all()]


@router.get("/{owner}/{name}", response_model=RepositoryView)
def get_repository(
    owner: str,
    name: str,
    _: str = Depends(require_api_key),
    container: Container = Depends(get_container),
) -> RepositoryView:
    record = container.catalog.get(f"{owner}/{name}")
    if record is None:
        raise RepositoryNotFoundError(f"repository {owner}/{name} has not been ingested")
    return RepositoryView.of(record)


def _accepted(request: Request, job_id: str, kind: str, status: str, dedup: bool) -> JobAccepted:
    return JobAccepted(
        job_id=job_id,
        kind=kind,
        status=status,
        deduplicated=dedup,
        status_url=str(request.url_for("get_job", job_id=job_id).path),
        events_url=str(request.url_for("job_events", job_id=job_id).path),
    )
