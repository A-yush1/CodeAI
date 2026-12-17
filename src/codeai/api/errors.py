"""Every error the API returns has the same shape: RFC 9457 problem details.

    HTTP/1.1 409 Conflict
    Content-Type: application/problem+json

    {
      "type": "https://codeai.dev/problems/repository-not-ready",
      "title": "Repository not ready",
      "status": 409,
      "detail": "repository psf/requests is running, not ready",
      "instance": "/v1/repositories/psf/requests/chat",
      "request_id": "3f9a1c0e8b2d4a71"
    }

One shape means a client writes its error handling once. `type` is a
stable machine-readable code to branch on; `detail` is for humans and may
change; `request_id` is the key to the server's logs for this exact failure.

The mapping from domain errors to status codes lives here and only here.
The core raises `RepositoryNotReadyError`; it has no idea HTTP exists. The
API layer decides that means 409. Keep that knowledge out of the core and
the same code serves a CLI, a job worker and a web server unchanged.

Unexpected errors return 500 with a generic message and the request id,
and never the exception text or a stack trace — those describe the
server's internals to whoever sent the request.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from codeai.domain.errors import (
    CodeAIError,
    InvalidRepoSourceError,
    RepoFetchError,
    RepositoryNotFoundError,
    RepositoryNotReadyError,
    RepoTooLargeError,
)
from codeai.github.client import GitHubAPIError, GitHubNotFoundError, GitHubRateLimitError
from codeai.llm.resilience import BudgetExceededError, LLMUnavailableError
from codeai.observability import current_request_id
from codeai.review.fetcher import PullRequestFetchError

logger = logging.getLogger(__name__)

PROBLEM_BASE = "https://codeai.dev/problems/"
PROBLEM_MEDIA_TYPE = "application/problem+json"

# Most specific first: the first isinstance match wins.
_MAPPING: list[tuple[type[BaseException], int, str, str]] = [
    (RepositoryNotFoundError, 404, "repository-not-found", "Repository not found"),
    (RepositoryNotReadyError, 409, "repository-not-ready", "Repository not ready"),
    (InvalidRepoSourceError, 422, "invalid-repository-source", "Invalid repository source"),
    (RepoTooLargeError, 413, "repository-too-large", "Repository too large"),
    (PullRequestFetchError, 404, "pull-request-not-found", "Pull request not found"),
    (GitHubNotFoundError, 404, "github-not-found", "Not found on GitHub"),
    (GitHubRateLimitError, 503, "github-unavailable", "GitHub unavailable"),
    (GitHubAPIError, 502, "github-error", "GitHub request failed"),
    # 402 Payment Required: the session's spending cap is reached. Not 429,
    # which means "slow down" — waiting will not help a spent budget.
    (BudgetExceededError, 402, "budget-exceeded", "Session budget exhausted"),
    (LLMUnavailableError, 503, "llm-unavailable", "Language model unavailable"),
    (RepoFetchError, 502, "repository-fetch-failed", "Could not fetch repository"),
]


def problem(
    status: int,
    code: str,
    title: str,
    detail: str,
    *,
    instance: str = "",
    headers: dict[str, str] | None = None,
    **extra: Any,
) -> JSONResponse:
    body: dict[str, Any] = {
        "type": f"{PROBLEM_BASE}{code}",
        "title": title,
        "status": status,
        "detail": detail,
        "instance": instance,
        "request_id": current_request_id(),
        **extra,
    }
    return JSONResponse(body, status_code=status, media_type=PROBLEM_MEDIA_TYPE, headers=headers)


def problem_for(exc: BaseException) -> tuple[int, str, str]:
    for error_type, status, code, title in _MAPPING:
        if isinstance(exc, error_type):
            return status, code, title
    return 500, "internal-error", "Internal server error"


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(CodeAIError)
    async def _domain(request: Request, exc: CodeAIError) -> JSONResponse:
        status, code, title = problem_for(exc)
        headers = {"Retry-After": "30"} if status == 503 else None
        if status >= 500:
            logger.warning("%s on %s: %s", title, request.url.path, exc)
        extra: dict[str, Any] = {}
        if isinstance(exc, RepositoryNotReadyError):
            extra["repository_status"] = exc.status
        return problem(
            status, code, title, str(exc), instance=request.url.path, headers=headers, **extra
        )

    @app.exception_handler(HTTPException)
    async def _http(request: Request, exc: HTTPException) -> JSONResponse:
        code = {
            401: "unauthorized",
            403: "forbidden",
            404: "not-found",
            405: "method-not-allowed",
            429: "rate-limited",
        }.get(exc.status_code, "http-error")
        return problem(
            exc.status_code,
            code,
            code.replace("-", " ").capitalize(),
            str(exc.detail),
            instance=request.url.path,
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError) -> JSONResponse:
        errors = [
            {"field": ".".join(str(p) for p in e.get("loc", ())), "message": e.get("msg", "")}
            for e in exc.errors()
        ]
        return problem(
            422,
            "validation-error",
            "Request validation failed",
            f"{len(errors)} field(s) failed validation",
            instance=request.url.path,
            errors=errors,
        )

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, exc: Exception) -> JSONResponse:
        # Full detail goes to the log, keyed by request id. None of it goes
        # to the client.
        logger.exception("unhandled error on %s %s", request.method, request.url.path)
        return problem(
            500,
            "internal-error",
            "Internal server error",
            "An unexpected error occurred. Quote the request_id when reporting it.",
            instance=request.url.path,
        )
