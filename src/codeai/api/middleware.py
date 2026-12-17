"""Request id and timing, as raw ASGI middleware.

Written against the ASGI interface directly rather than with Starlette's
`BaseHTTPMiddleware`, and the reason is streaming. `BaseHTTPMiddleware`
wraps the response body in its own machinery, which has historically broken
context variables for streamed responses and interfered with detecting a
client disconnect. This API streams (Server-Sent Events), so it uses the
plain ASGI form: a callable that sees the request scope, and wraps `send`
to add headers to the response on its way out. It never touches the body,
so a stream passes through untouched.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any

from codeai.observability import REQUEST_ID_HEADER, new_request_id, request_id_var

logger = logging.getLogger("codeai.api.access")

# A caller-supplied id is accepted only if it looks like an id. Anything
# else is replaced: a request id ends up in log lines, and logging an
# attacker's arbitrary string is how log injection happens.
_SAFE_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


class RequestContextMiddleware:
    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        incoming = _header(scope, REQUEST_ID_HEADER.lower())
        request_id = incoming if incoming and _SAFE_ID.match(incoming) else new_request_id()
        token = request_id_var.set(request_id)
        started = time.perf_counter()
        status_holder = {"status": 0}

        async def send_with_headers(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                status_holder["status"] = message["status"]
                headers = list(message.get("headers", []))
                headers.append((REQUEST_ID_HEADER.lower().encode(), request_id.encode()))
                # Time to first byte. For a stream, that is how long until
                # the client saw anything, which is the number users feel.
                elapsed = (time.perf_counter() - started) * 1000
                headers.append((b"server-timing", f"app;dur={elapsed:.1f}".encode()))
                message["headers"] = headers
            await send(message)

        try:
            await self.app(scope, receive, send_with_headers)
        finally:
            elapsed = (time.perf_counter() - started) * 1000
            logger.info(
                "%s %s -> %s in %.0fms",
                scope.get("method"),
                scope.get("path"),
                status_holder["status"],
                elapsed,
            )
            request_id_var.reset(token)


def _header(scope: dict[str, Any], name: str) -> str | None:
    for key, value in scope.get("headers", []):
        if key.decode("latin-1").lower() == name:
            return value.decode("latin-1")
    return None
