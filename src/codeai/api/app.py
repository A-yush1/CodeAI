"""The FastAPI application.

    uvicorn codeai.api.app:app --port 8000

`create_app` takes an already-built container, so tests and demos pass one
wired with fakes and exercise every real route. The module-level `app` is
built lazily from settings, for uvicorn.

Startup and shutdown live in the lifespan function: workers start after
the app is built and stop before the process exits, and nothing is left
half-running if startup fails.

Routes are versioned under /v1. The day a response shape has to change
incompatibly, /v2 can ship beside it and existing clients keep working.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI

from codeai.api.container import Container, build_container
from codeai.api.errors import install_error_handlers
from codeai.api.middleware import RequestContextMiddleware
from codeai.api.routes import chat, health, jobs, repositories, reviews
from codeai.observability import configure_logging

logger = logging.getLogger(__name__)


def create_app(container: Container, *, start_workers: bool = True) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        settings = container.settings
        if not settings.api_key:
            logger.warning("API_KEY is not set: the API accepts unauthenticated requests")
        if not settings.github_webhook_secret:
            logger.warning("GITHUB_WEBHOOK_SECRET is not set: every webhook will be rejected")
        if start_workers:
            container.start()
        logger.info("CodeAI API ready")
        try:
            yield
        finally:
            container.stop()
            logger.info("CodeAI API stopped")

    app = FastAPI(
        title="CodeAI",
        version="1.0.0",
        summary="Chat with a codebase, and multi-agent pull request review.",
        lifespan=lifespan,
    )
    app.state.container = container

    app.add_middleware(RequestContextMiddleware)
    install_error_handlers(app)

    for module in (health, repositories, jobs, chat, reviews):
        app.include_router(module.router)

    return app


_app: FastAPI | None = None


def __getattr__(name: str) -> Any:
    """Build `app` on first access, so importing this module stays cheap.

    Tests import `create_app` and never touch `app`; building it at import
    time would read settings, open the database and construct Groq and
    Qdrant clients just to be thrown away.
    """
    global _app
    if name == "app":
        if _app is None:
            from codeai.settings import settings

            configure_logging(settings.log_level)
            _app = create_app(build_container(settings))
        return _app
    raise AttributeError(name)
