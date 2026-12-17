"""Request correlation and tracing.

Two questions come up the moment a system has users, and this module is
how they get answered.

**"What happened on my request?"** Every request gets an id — taken from
the caller's `X-Request-ID` header if it sent one, generated otherwise —
held in a context variable, and stamped on every log line written while
that request is being served. The id is returned in the response headers
and in every error body, so a user's bug report carries the key to the
exact log lines. Background jobs set the same variable to `job:<id>`, so
their logs are just as searchable.

A context variable rather than a thread-local because the server mixes
threads and async tasks. A context variable follows an async task across
`await`s and is copied into worker threads by `run_in_threadpool`; a
thread-local does neither, and would stamp one request's id onto another's
log lines.

**"Why was that answer wrong?"** Logs say what the code did; a trace says
what the *model* saw. LangSmith records each LLM call with its full prompt
and response, each tool call with its arguments and output, and each
retrieval with the chunks it returned, nested under the agent run that made
them. LangGraph reports its own graph runs automatically once tracing is
switched on; the `traced` decorator adds the calls LangGraph cannot see —
our own Groq client, tools and retriever.

Switched on with environment variables only, so no code path differs
between traced and untraced runs:

    LANGSMITH_TRACING=true
    LANGSMITH_API_KEY=...
    LANGSMITH_PROJECT=codeai

Off, the decorator costs about 28 microseconds per call (measured), which
against a one-second model call is nothing.
"""

from __future__ import annotations

import contextvars
import logging
import uuid
from collections.abc import Callable
from typing import Any, TypeVar

F = TypeVar("F", bound=Callable[..., Any])

request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")

REQUEST_ID_HEADER = "X-Request-ID"


def new_request_id() -> str:
    return uuid.uuid4().hex[:16]


def current_request_id() -> str:
    return request_id_var.get()


class RequestIdFilter(logging.Filter):
    """Adds `request_id` to every log record, so formats can print it."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        return True


def configure_logging(level: str = "INFO") -> None:
    """One log format for the server: level, request id, logger, message."""
    handler = logging.StreamHandler()
    handler.addFilter(RequestIdFilter())
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)-7s [%(request_id)s] %(name)s: %(message)s")
    )
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level.upper())
    # Third-party request logs are noise at INFO; ours carry the same facts.
    for noisy in ("httpx", "httpcore", "urllib3", "uvicorn.access"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def traced(*, run_type: str, name: str | None = None) -> Callable[[F], F]:
    """Record the decorated call as a LangSmith run, when tracing is on.

    Falls back to a no-op if the langsmith package is missing, so tracing is
    an optional capability rather than a hard dependency of the core.
    """
    try:
        from langsmith import traceable
    except ImportError:  # pragma: no cover - langsmith ships with langgraph

        def passthrough(fn: F) -> F:
            return fn

        return passthrough

    def decorate(fn: F) -> F:
        return traceable(run_type=run_type, name=name or fn.__qualname__)(fn)  # type: ignore[return-value]

    return decorate
