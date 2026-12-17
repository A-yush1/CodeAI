"""Liveness and readiness: two different questions, two endpoints.

`/health` (liveness) asks "is this process alive?". It checks nothing
external and always answers 200 if the process can answer at all. An
orchestrator restarts the process when it fails.

`/ready` (readiness) asks "can this process serve traffic right now?". It
checks the database, the vector store and the workers, and answers 503 if
any is down. An orchestrator stops sending traffic when it fails, and does
**not** restart anything.

Mixing them up causes outages. Put the database check in liveness and a
thirty-second database blip makes every replica fail its liveness probe at
once, so every replica is restarted at once, and the service goes from
degraded to completely down — while restarting fixes nothing, because the
database was the problem all along.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from codeai.api.container import Container
from codeai.api.deps import get_container

router = APIRouter(tags=["health"])


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/ready")
def ready(container: Container = Depends(get_container)) -> JSONResponse:
    checks: dict[str, Any] = {}
    healthy = True

    try:
        checks["database"] = {"ok": True, "jobs": container.jobs.counts()}
    except Exception as exc:  # noqa: BLE001 - a readiness check reports, never raises
        checks["database"] = {"ok": False, "error": type(exc).__name__}
        healthy = False

    try:
        ping = getattr(container.vector_store, "ping", None)
        checks["vector_store"] = {"ok": bool(ping()) if ping else True}
    except Exception as exc:  # noqa: BLE001
        checks["vector_store"] = {"ok": False, "error": type(exc).__name__}
        healthy = False

    workers_ok = container.workers.running
    checks["workers"] = {"ok": workers_ok}
    healthy = healthy and workers_ok

    # Reported but not failed on: with the model provider down the server
    # can still list repositories and report jobs, so pulling it out of
    # rotation would take down more than the outage did.
    checks["llm"] = {"circuit": getattr(container.llm, "circuit_state", "n/a")}
    checks["workspaces"] = container.workspaces.stats()

    return JSONResponse(
        {"status": "ready" if healthy else "not_ready", "checks": checks},
        status_code=200 if healthy else 503,
    )
