"""A small client for the CodeAI HTTP API.

The UI talks to the server only through this, over HTTP, and imports
nothing from the `codeai` package. That boundary is deliberate: the UI's
container needs no PyTorch, no model weights and no database, and every
rule — auth, rate limits, budgets, validation — is enforced in exactly one
place, the API, whoever the client is.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

import httpx


# Not frozen: Python sets __traceback__ on an exception as it passes through a
# `with` block, and a frozen one turned every streaming error into a TypeError.
@dataclass(eq=False)
class APIError(Exception):
    """An RFC 9457 problem, as the server described it."""

    status: int
    title: str
    detail: str
    request_id: str = ""

    def __str__(self) -> str:
        suffix = f" (request {self.request_id})" if self.request_id else ""
        return f"{self.title}: {self.detail}{suffix}"


class CodeAIClient:
    def __init__(self, base_url: str, api_key: str = "", timeout: float = 120.0) -> None:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        try:
            self._http = httpx.Client(
                base_url=base_url.rstrip("/"), headers=headers, timeout=timeout
            )
        except (httpx.InvalidURL, ValueError) as exc:  # a typing mistake, or a masked key
            raise APIError(0, "The API address or key is not valid", str(exc)) from exc

    # ---------- plain requests ----------

    def _json(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            response = self._http.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise APIError(0, "API unreachable", str(exc)) from exc
        if response.status_code >= 400:
            raise _problem(response)
        try:
            return response.json()
        except ValueError as exc:
            raise APIError(
                0, "Not a CodeAI API", "The address answered, but not with data"
            ) from exc

    def health(self) -> bool:
        """Whether a CodeAI API answers here. Any web page can answer 200."""
        try:
            return bool(self._http.get("/health", timeout=5).json()["status"] == "ok")
        except (httpx.HTTPError, httpx.InvalidURL, ValueError, KeyError, TypeError):
            return False

    def repositories(self) -> list[dict[str, Any]]:
        return self._json("GET", "/v1/repositories")  # type: ignore[no-any-return]

    def repository(self, repo_id: str) -> dict[str, Any]:
        return self._json("GET", f"/v1/repositories/{quote(repo_id)}")  # type: ignore[no-any-return]

    def ingest(self, source: str, force: bool = False) -> dict[str, Any]:
        return self._json("POST", "/v1/repositories", json={"source": source, "force": force})  # type: ignore[no-any-return]

    def job(self, job_id: str) -> dict[str, Any]:
        return self._json("GET", f"/v1/jobs/{job_id}")  # type: ignore[no-any-return]

    def jobs(
        self, kind: str | None = None, status: str | None = None, limit: int = 50
    ) -> list[dict[str, Any]]:
        wanted = {"kind": kind, "status": status, "limit": limit}
        params = {name: value for name, value in wanted.items() if value is not None}
        return self._json("GET", "/v1/jobs", params=params)  # type: ignore[no-any-return]

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        return self._json("POST", f"/v1/jobs/{job_id}/cancel")  # type: ignore[no-any-return]

    def readiness(self) -> dict[str, Any]:
        """The server's own checks. A 503 still carries them, so it is not an error."""
        try:
            return self._http.get("/ready", timeout=10).json()  # type: ignore[no-any-return]
        except (httpx.HTTPError, ValueError) as exc:
            raise APIError(0, "API unreachable", str(exc)) from exc

    def review(self, pull_request: str, publish: bool = False) -> dict[str, Any]:
        return self._json(  # type: ignore[no-any-return]
            "POST", "/v1/reviews", json={"pull_request": pull_request, "publish": publish}
        )

    def session(self, session_id: str) -> dict[str, Any]:
        return self._json("GET", f"/v1/sessions/{session_id}")  # type: ignore[no-any-return]

    # ---------- streams ----------

    def job_events(self, job_id: str) -> Iterator[tuple[str, dict[str, Any]]]:
        yield from self._stream("GET", f"/v1/jobs/{job_id}/events")

    def chat_stream(
        self, repo_id: str, question: str, session_id: str | None = None
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        body: dict[str, Any] = {"question": question}
        if session_id:
            body["session_id"] = session_id
        yield from self._stream("POST", f"/v1/repositories/{quote(repo_id)}/chat/stream", json=body)

    def _stream(
        self, method: str, path: str, **kwargs: Any
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Read Server-Sent Events: `event:` names the next `data:` line."""
        try:
            with self._http.stream(method, path, **kwargs) as response:
                if response.status_code >= 400:
                    response.read()
                    raise _problem(response)
                name = "message"
                for line in response.iter_lines():
                    if line.startswith("event:"):
                        name = line.split(":", 1)[1].strip()
                    elif line.startswith("data:"):
                        yield name, json.loads(line.split(":", 1)[1])
                        name = "message"
        except httpx.HTTPError as exc:
            raise APIError(0, "API unreachable", str(exc)) from exc


def _problem(response: httpx.Response) -> APIError:
    try:
        body = response.json()
    except ValueError:
        body = {}
    return APIError(
        status=response.status_code,
        title=body.get("title", f"HTTP {response.status_code}"),
        detail=body.get("detail", response.text[:300]),
        request_id=body.get("request_id", response.headers.get("x-request-id", "")),
    )
