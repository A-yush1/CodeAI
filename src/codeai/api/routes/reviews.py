"""PR reviews: on request, and automatically from GitHub webhooks.

Both routes end the same way — a `review` job in the queue — so the review
itself runs identically whether a person asked for it or GitHub did.
"""

from __future__ import annotations

import json
import logging

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from codeai.api.container import Container
from codeai.api.deps import get_container, require_api_key
from codeai.api.routes.repositories import _accepted
from codeai.api.schemas import JobAccepted, ReviewRequest
from codeai.github.webhooks import (
    DELIVERY_HEADER,
    EVENT_HEADER,
    SIGNATURE_HEADER,
    PullRequestEvent,
    verify_signature,
)
from codeai.review.fetcher import parse_pr_reference

logger = logging.getLogger(__name__)

router = APIRouter(tags=["reviews"])


@router.post("/v1/reviews", status_code=202, response_model=JobAccepted)
def request_review(
    body: ReviewRequest,
    request: Request,
    _: str = Depends(require_api_key),
    container: Container = Depends(get_container),
) -> JSONResponse:
    ref = parse_pr_reference(body.pull_request)
    if body.publish and container.publisher is None:
        raise HTTPException(
            status_code=422,
            detail="publishing needs GitHub credentials (a GitHub App or GITHUB_TOKEN)",
        )
    job, created = container.jobs.enqueue(
        "review",
        {"repo": ref.slug, "pr_number": ref.number, "publish": body.publish},
        # No head sha known yet, so one active review per PR from this route.
        dedupe_key=f"review:{ref.slug}#{ref.number}@manual",
        max_attempts=container.settings.job_max_attempts,
    )
    if created:
        container.workers.notify()
    accepted = _accepted(request, job.id, job.kind, job.status, not created)
    return JSONResponse(
        accepted.model_dump(), status_code=202, headers={"Location": accepted.status_url}
    )


@router.post("/v1/webhooks/github", status_code=202)
async def github_webhook(
    request: Request,
    container: Container = Depends(get_container),
) -> JSONResponse:
    """GitHub's entry point. No API key: the HMAC signature is the auth.

    `async def` because the signature must be computed over the raw body,
    which is only available by awaiting it. The database work is short but
    still blocking, so it is pushed to the thread pool.

    Every branch answers quickly. GitHub waits ten seconds and then records
    the delivery as failed, so nothing slow may happen here — the review
    itself is a job.
    """
    body = await request.body()  # raw bytes: what GitHub signed

    secret = container.settings.github_webhook_secret
    if not verify_signature(secret, body, request.headers.get(SIGNATURE_HEADER)):
        # Fail closed. Identical response whether the secret is unset or the
        # signature is wrong, so a probe learns nothing about which.
        logger.warning("rejected webhook with a missing or invalid signature")
        raise HTTPException(status_code=401, detail="invalid signature")

    event_name = request.headers.get(EVENT_HEADER, "")
    delivery_id = request.headers.get(DELIVERY_HEADER, "")

    if event_name == "ping":
        # Sent once when the webhook is created, to prove the URL works.
        return JSONResponse({"ok": True, "pong": True}, status_code=200)

    if event_name != "pull_request":
        return JSONResponse({"ignored": f"event '{event_name}' is not handled"}, status_code=202)

    try:
        payload = json.loads(body)
    except ValueError:
        raise HTTPException(status_code=400, detail="body is not JSON") from None

    pr = PullRequestEvent.from_payload(payload)

    if not delivery_id:
        raise HTTPException(status_code=400, detail=f"missing {DELIVERY_HEADER} header")

    is_new = await run_in_threadpool(
        container.deliveries.record,
        delivery_id,
        event=event_name,
        action=pr.action,
        repo=pr.repo,
    )
    if not is_new:
        # 200, not an error: GitHub is redelivering something we already
        # have, and "already done" is the correct answer.
        logger.info("duplicate delivery %s ignored", delivery_id)
        return JSONResponse({"duplicate": True, "delivery": delivery_id}, status_code=200)

    should, reason = pr.should_review()
    if not should:
        return JSONResponse({"ignored": reason}, status_code=202)

    try:
        job, created = await run_in_threadpool(
            lambda: container.jobs.enqueue(
                "review",
                {
                    "repo": pr.repo,
                    "pr_number": pr.number,
                    "head_sha": pr.head_sha,
                    "installation_id": pr.installation_id,
                    "publish": True,
                    "delivery_id": delivery_id,
                },
                dedupe_key=pr.dedupe_key,
                max_attempts=container.settings.job_max_attempts,
            )
        )
    except Exception:
        # The delivery was recorded but no job exists. Forget the delivery,
        # so GitHub's automatic retry is processed instead of being ignored
        # as a duplicate of something that never happened.
        await run_in_threadpool(container.deliveries.forget, delivery_id)
        raise

    await run_in_threadpool(container.deliveries.attach_job, delivery_id, job.id)
    if created:
        container.workers.notify()

    logger.info(
        "queued review of %s#%d@%s (job %s%s)",
        pr.repo,
        pr.number,
        pr.head_sha[:8],
        job.id,
        "" if created else ", deduplicated",
    )
    return JSONResponse(
        {"job_id": job.id, "deduplicated": not created, "head_sha": pr.head_sha},
        status_code=202,
    )
