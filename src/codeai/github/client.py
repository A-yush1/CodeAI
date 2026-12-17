"""A small GitHub REST client: one place for auth, errors and headers.

Every GitHub call in the system goes through `GitHubClient.request`, so the
three things every call needs are written once: the right auth header for
the right installation, the API version header, and a translation from HTTP
status codes into errors that say what to do.

No third-party GitHub library. The system uses five endpoints, and a
dependency whose surface is a hundred times larger is more to audit and
upgrade than the fifty lines it would save.
"""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol

from codeai.domain.errors import CodeAIError

logger = logging.getLogger(__name__)

DEFAULT_API_ROOT = "https://api.github.com"
API_VERSION = "2022-11-28"


class GitHubAPIError(CodeAIError):
    """A GitHub API call failed."""

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class GitHubNotFoundError(GitHubAPIError):
    """404. On GitHub this also means "exists, but you may not see it"."""


class GitHubAuthError(GitHubAPIError):
    """401/403 for a reason other than rate limiting."""


class GitHubRateLimitError(GitHubAPIError):
    """Rate limit exhausted. Transient: worth retrying after the reset."""


class GitHubValidationError(GitHubAPIError):
    """422: the request was well-formed but GitHub rejected its content.

    For reviews this almost always means an inline comment named a line
    that is not part of the diff.
    """


class GitHubAuth(Protocol):
    """Supplies the Authorization header for a call."""

    def authorization(self, installation_id: int | None) -> str | None: ...


@dataclass(frozen=True, slots=True)
class HTTPResponse:
    status: int
    headers: dict[str, str]
    body: bytes

    def json(self) -> Any:
        return json.loads(self.body) if self.body else None


class GitHubClient:
    """Authenticated access to the GitHub REST API."""

    def __init__(
        self,
        *,
        auth: GitHubAuth | None = None,
        api_root: str = DEFAULT_API_ROOT,
        timeout: float = 30.0,
    ) -> None:
        self._auth = auth
        self._root = api_root.rstrip("/")
        self._timeout = timeout

    @property
    def api_root(self) -> str:
        return self._root

    def token_for(self, installation_id: int | None) -> str | None:
        """The bare token, for `git` over HTTPS. None when unauthenticated."""
        header = self._auth.authorization(installation_id) if self._auth else None
        if header is None:
            return None
        return header.split(" ", 1)[1] if " " in header else header

    def request(
        self,
        method: str,
        path: str,
        *,
        body: dict[str, Any] | None = None,
        accept: str = "application/vnd.github+json",
        installation_id: int | None = None,
    ) -> HTTPResponse:
        url = path if path.startswith("http") else f"{self._root}{path}"
        headers = {
            "Accept": accept,
            "User-Agent": "codeai",
            "X-GitHub-Api-Version": API_VERSION,
        }
        authorization = self._auth.authorization(installation_id) if self._auth else None
        if authorization:
            headers["Authorization"] = authorization

        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"

        request = urllib.request.Request(  # noqa: S310 - URL built from a fixed root
            url, data=data, headers=headers, method=method
        )
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:  # noqa: S310
                return HTTPResponse(
                    status=response.status,
                    headers={k.lower(): v for k, v in response.headers.items()},
                    body=response.read(),
                )
        except urllib.error.HTTPError as exc:
            raise _translate(exc, method, url) from exc
        except urllib.error.URLError as exc:
            # A network failure, not a GitHub answer. Transient by nature.
            raise GitHubRateLimitError(
                f"could not reach GitHub: {exc.reason}", status=None
            ) from exc

    def installation_for(self, repo: str) -> int | None:
        """Which installation of our App covers this repository.

        A webhook carries its installation id; a review requested through
        the API does not. An installation token is what reads a repository —
        the App's own JWT can only call /app endpoints — so the id has to be
        looked up, which the JWT *is* allowed to do. With a personal token
        there is no installation, and None is the right answer.
        """
        if not getattr(self._auth, "is_app", False):
            return None
        body = self.get_json(f"/repos/{repo}/installation", installation_id=None)
        return int(body["id"]) if body and "id" in body else None

    def get_json(self, path: str, *, installation_id: int | None = None) -> Any:
        return self.request("GET", path, installation_id=installation_id).json()

    def post_json(
        self, path: str, body: dict[str, Any], *, installation_id: int | None = None
    ) -> Any:
        return self.request("POST", path, body=body, installation_id=installation_id).json()


def _translate(exc: urllib.error.HTTPError, method: str, url: str) -> GitHubAPIError:
    """Turn a status code into an error that names its fix."""
    try:
        detail = json.loads(exc.read() or b"{}").get("message", "")
    except (ValueError, AttributeError):
        detail = ""
    where = f"{method} {url}"
    status = exc.code

    if status == 404:
        return GitHubNotFoundError(
            f"not found: {where} (private, or the app is not installed there?)",
            status=status,
        )
    if status in (401, 403):
        # GitHub signals rate limiting with 403 (or 429) plus this header.
        # Treating it as an auth failure would stop retrying something that
        # will simply work again in a few minutes.
        if exc.headers.get("X-RateLimit-Remaining") == "0":
            reset = exc.headers.get("X-RateLimit-Reset", "?")
            return GitHubRateLimitError(
                f"GitHub rate limit exhausted (resets at {reset})", status=status
            )
        return GitHubAuthError(f"not authorised: {where}: {detail}", status=status)
    if status == 429:
        return GitHubRateLimitError(f"rate limited: {where}", status=status)
    if status == 422:
        return GitHubValidationError(f"rejected by GitHub: {detail}", status=status)
    if status >= 500:
        return GitHubRateLimitError(f"GitHub error {status}: {where}", status=status)
    return GitHubAPIError(f"GitHub returned {status} for {where}: {detail}", status=status)
