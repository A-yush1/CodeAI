"""Two ways to authenticate to GitHub: a personal token, or a GitHub App.

A personal access token is the quick option: fine on a laptop, wrong for a
service. It acts as a person, carries every permission that person has, on
every repository they can reach, and it lives until someone remembers to
revoke it.

A **GitHub App** is how review bots are actually built:

    - It is its own identity. Comments appear from `codeai[bot]`, not
      from whichever engineer set it up.
    - It gets only the permissions it asks for (read code, write pull
      request reviews) and only on repositories where it was installed.
    - Its tokens last one hour. A leaked token is a one-hour problem.
    - Its rate limit scales with the number of installations.

App auth is a two-step exchange, and it is worth being able to draw:

    1. Sign a short-lived JWT with the App's private key.
       It proves "I am App 12345". It cannot touch any repository.
    2. POST that JWT to /app/installations/{id}/access_tokens.
       GitHub returns an *installation token*, valid one hour, scoped to
       the repositories of that one installation. This is what API calls
       and `git clone` actually use.

The installation id arrives in every webhook payload, which is how the
system knows which token to mint for which event.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import jwt

from codeai.github.client import API_VERSION, DEFAULT_API_ROOT, GitHubAuthError

logger = logging.getLogger(__name__)

# Tokens are refreshed this long before they actually expire. A token that
# expires between being read from the cache and reaching GitHub produces a
# 401 that looks like a permissions problem and is very hard to reproduce.
REFRESH_MARGIN_SECONDS = 300


@dataclass(frozen=True, slots=True)
class TokenAuth:
    """A fixed token: a personal access token, or none at all."""

    token: str | None = None

    def authorization(self, installation_id: int | None = None) -> str | None:
        return f"Bearer {self.token}" if self.token else None


@dataclass(slots=True)
class _CachedToken:
    token: str
    expires_at: float


class GitHubAppAuth:
    """Mints and caches installation tokens for a GitHub App."""

    def __init__(
        self,
        *,
        app_id: str,
        private_key: str,
        api_root: str = DEFAULT_API_ROOT,
        timeout: float = 30.0,
    ) -> None:
        if not app_id or not private_key:
            raise GitHubAuthError("GitHub App auth needs both an app id and a private key")
        self._app_id = str(app_id)
        self._key = private_key
        self._root = api_root.rstrip("/")
        self._timeout = timeout
        self._cache: dict[int, _CachedToken] = {}
        # One lock for the cache. Without it, a burst of webhooks for the
        # same installation each mint their own token — harmless, but it is
        # N network calls where one would do, on the path GitHub is timing.
        self._lock = threading.Lock()

    @property
    def is_app(self) -> bool:
        return True

    @classmethod
    def from_key_file(cls, *, app_id: str, key_path: str | Path, **kwargs: object) -> GitHubAppAuth:
        return cls(app_id=app_id, private_key=Path(key_path).read_text(), **kwargs)  # type: ignore[arg-type]

    def app_jwt(self, now: float | None = None) -> str:
        """Step 1: the App's own credential, signed with its private key.

        `iat` is backdated sixty seconds because GitHub rejects a token
        "issued in the future", and this machine's clock and GitHub's are
        never exactly in step. `exp` is nine minutes out, under GitHub's
        ten-minute ceiling for the same reason.
        """
        issued = int(now if now is not None else time.time())
        return jwt.encode(
            {"iat": issued - 60, "exp": issued + 540, "iss": self._app_id},
            self._key,
            algorithm="RS256",
        )

    def authorization(self, installation_id: int | None) -> str | None:
        if installation_id is None:
            # App-level calls (e.g. listing installations) use the JWT itself.
            return f"Bearer {self.app_jwt()}"
        return f"Bearer {self.installation_token(installation_id)}"

    def installation_token(self, installation_id: int) -> str:
        """Step 2: a one-hour token for one installation, cached until near expiry."""
        now = time.time()
        with self._lock:
            cached = self._cache.get(installation_id)
            if cached and cached.expires_at - REFRESH_MARGIN_SECONDS > now:
                return cached.token

            token, expires_at = self._exchange(installation_id)
            self._cache[installation_id] = _CachedToken(token, expires_at)
            logger.info(
                "minted installation token for %s (valid %.0f min)",
                installation_id,
                (expires_at - now) / 60,
            )
            return token

    def _exchange(self, installation_id: int) -> tuple[str, float]:
        url = f"{self._root}/app/installations/{installation_id}/access_tokens"
        request = urllib.request.Request(  # noqa: S310
            url,
            data=b"{}",
            method="POST",
            headers={
                "Authorization": f"Bearer {self.app_jwt()}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": API_VERSION,
                "User-Agent": "codeai",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:  # noqa: S310
                body = json.loads(response.read())
        except urllib.error.HTTPError as exc:
            raise GitHubAuthError(
                f"could not mint installation token for {installation_id}: HTTP {exc.code}",
                status=exc.code,
            ) from exc

        expires_at = _parse_expiry(body.get("expires_at"), fallback=time.time() + 3600)
        return body["token"], expires_at


def _parse_expiry(value: str | None, *, fallback: float) -> float:
    """GitHub returns e.g. '2026-09-26T10:00:00Z'."""
    if not value:
        return fallback
    from datetime import datetime

    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return fallback
