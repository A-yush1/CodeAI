"""FastAPI dependencies: the container, authentication, rate limiting.

A dependency is a function FastAPI calls before the route, passing its
result in as a parameter. They are how cross-cutting rules are applied
without repeating them in every handler — a route that declares
`Depends(rate_limited)` is rate limited, and one that does not, is not.
Reading a route's signature tells you every rule that applies to it.
"""

from __future__ import annotations

import logging
import secrets

from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from codeai.api.container import Container

logger = logging.getLogger(__name__)

_bearer = HTTPBearer(auto_error=False)


def get_container(request: Request) -> Container:
    return request.app.state.container  # type: ignore[no-any-return]


def require_api_key(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    container: Container = Depends(get_container),
) -> str:
    """Bearer-token auth. Returns an identity for the rate limiter.

    `secrets.compare_digest`, not `==`, for the same timing reason as the
    webhook signature: `==` returns sooner the earlier two strings differ.
    """
    expected = container.settings.api_key
    if not expected:
        return "anonymous"  # auth disabled; the startup log says so
    if credentials is None or not secrets.compare_digest(credentials.credentials, expected):
        raise HTTPException(
            status_code=401,
            detail="missing or invalid API key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    # Identify by a prefix of the key, never the key itself: this string
    # is used as a dictionary key and may reach a log line.
    return f"key:{credentials.credentials[:6]}"


def rate_limited(
    request: Request,
    identity: str = Depends(require_api_key),
    container: Container = Depends(get_container),
) -> str:
    """Spend one token from this client's bucket, or refuse with 429.

    Keyed by API identity when auth is on, by client address when it is
    off — otherwise every anonymous user would share one bucket.
    """
    key = identity
    if identity == "anonymous":
        key = f"ip:{request.client.host if request.client else 'unknown'}"

    decision = container.limiter.check(key)
    if not decision.allowed:
        raise HTTPException(
            status_code=429,
            detail=f"rate limit exceeded; retry in {decision.retry_after_seconds}s",
            headers={"Retry-After": str(decision.retry_after_seconds)},
        )
    request.state.rate_remaining = decision.remaining
    return identity
