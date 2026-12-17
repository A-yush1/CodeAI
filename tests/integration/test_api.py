"""The HTTP API: every route, through the real app, middleware and handlers."""

from __future__ import annotations

import json
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from codeai.api import create_app
from codeai.api.ratelimit import RateLimiter
from codeai.github.webhooks import sign

from ..conftest import API_KEY, WEBHOOK_SECRET, drain  # noqa: TID252


def sse_events(response) -> Iterator[tuple[str, dict]]:  # type: ignore[no-untyped-def,type-arg]
    name = None
    for line in response.iter_lines():
        if line.startswith("event:"):
            name = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            yield name, json.loads(line.split(":", 1)[1])  # type: ignore[misc]


def _chat_url(repo_id: str, stream: bool = False) -> str:
    return f"/v1/repositories/{repo_id}/chat" + ("/stream" if stream else "")


# ---------- health, auth, request ids ----------


def test_liveness_and_readiness(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}
    ready = client.get("/ready")
    # Workers are deliberately not started in tests, so readiness says so.
    assert ready.status_code == 503
    assert ready.json()["checks"]["workers"] == {"ok": False}
    assert ready.json()["checks"]["database"]["ok"] is True


def test_requests_without_a_valid_key_are_refused(client: TestClient) -> None:
    for headers in ({"Authorization": ""}, {"Authorization": "Bearer wrong"}):
        response = client.get("/v1/repositories", headers=headers)
        assert response.status_code == 401
        assert response.headers["content-type"] == "application/problem+json"
        assert response.json()["request_id"] == response.headers["x-request-id"]


def test_request_ids_are_propagated_only_when_safe(client: TestClient) -> None:
    kept = client.get("/health", headers={"X-Request-ID": "trace-42"})
    assert kept.headers["x-request-id"] == "trace-42"
    replaced = client.get("/health", headers={"X-Request-ID": "<script>alert(1)</script>"})
    assert replaced.headers["x-request-id"] != "<script>alert(1)</script>"


def test_unexpected_errors_hide_internals(container, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    def explode() -> None:
        raise RuntimeError("database password is hunter2")

    monkeypatch.setattr(container.catalog, "list_all", explode)
    with TestClient(
        create_app(container, start_workers=False),
        raise_server_exceptions=False,
        headers={"Authorization": f"Bearer {API_KEY}"},
    ) as raw:
        response = raw.get("/v1/repositories")
    assert response.status_code == 500
    assert "hunter2" not in response.text
    assert response.json()["request_id"]


# ---------- ingestion and jobs ----------


def test_ingest_is_accepted_at_once_and_deduplicated(client, sample_repo) -> None:  # type: ignore[no-untyped-def]
    first = client.post("/v1/repositories", json={"source": str(sample_repo)})
    second = client.post("/v1/repositories", json={"source": str(sample_repo)})
    assert first.status_code == second.status_code == 202
    assert first.headers["location"] == f"/v1/jobs/{first.json()['job_id']}"
    assert second.json()["job_id"] == first.json()["job_id"]
    assert second.json()["deduplicated"] is True


def test_an_invalid_source_is_rejected_before_queueing(client: TestClient) -> None:
    response = client.post("/v1/repositories", json={"source": "https://gitlab.com/x/y"})
    assert response.status_code == 422
    assert response.json()["type"].endswith("invalid-repository-source")
    assert client.get("/v1/jobs").json() == []


def test_a_job_runs_and_its_events_stream_to_the_end(client, container, sample_repo) -> None:  # type: ignore[no-untyped-def]
    job_id = client.post("/v1/repositories", json={"source": str(sample_repo)}).json()["job_id"]
    assert drain(container) == 1
    with client.stream("GET", f"/v1/jobs/{job_id}/events") as response:
        events = list(sse_events(response))
    assert events[0][0] == "job" and events[0][1]["status"] == "succeeded"
    assert events[-1] == ("end", {"status": "succeeded"})
    repo = client.get(f"/v1/repositories/{events[0][1]['result']['repo_id']}").json()
    assert repo["status"] == "ready" and repo["chunk_count"] > 0


def test_a_job_says_what_it_is_about_from_the_start(client, sample_repo) -> None:  # type: ignore[no-untyped-def]
    client.post("/v1/repositories", json={"source": str(sample_repo)})
    client.post("/v1/reviews", json={"pull_request": "https://github.com/psf/requests/pull/6731"})
    jobs = client.get("/v1/jobs").json()
    subjects = {job["kind"]: job["subject"] for job in jobs}
    assert subjects["ingest"].startswith("local/sample-")
    assert subjects["review"] == "psf/requests#6731"
    assert not any("payload" in job for job in jobs)  # holds a local path; not for clients


def test_unknown_jobs_are_404(client: TestClient) -> None:
    assert client.get("/v1/jobs/nope").status_code == 404
    assert client.get("/v1/jobs/nope/events").status_code == 404


# ---------- chat ----------


def test_chat_answers_with_verified_citations_and_remembers(client, ingested) -> None:  # type: ignore[no-untyped-def]
    first = client.post(_chat_url(ingested), json={"question": "how is tax applied?"}).json()
    assert first["succeeded"] and first["citations_valid"] >= 1 and first["citations_invalid"] == 0
    assert first["tools_used"] == ["search_code"]

    session = first["session_id"]
    client.post(_chat_url(ingested), json={"question": "and discounts?", "session_id": session})
    view = client.get(f"/v1/sessions/{session}").json()
    assert [t["question"] for t in view["turns"]] == ["how is tax applied?", "and discounts?"]
    assert view["spent_usd"] > 0


def test_chat_streams_steps_then_the_verified_answer(client, ingested) -> None:  # type: ignore[no-untyped-def]
    with client.stream(
        "POST", _chat_url(ingested, stream=True), json={"question": "cart total"}
    ) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        names = [name for name, _ in sse_events(r)]
    assert names == ["session", "tool_call", "tool_result", "verification", "answer", "end"]


@pytest.mark.parametrize(
    ("setup", "status", "problem"),
    [
        ("unknown", 404, "repository-not-found"),
        ("busy", 409, "repository-not-ready"),
    ],
)
def test_chat_errors_are_problem_details(client, container, setup, status, problem) -> None:  # type: ignore[no-untyped-def]
    if setup == "busy":
        container.catalog.begin_ingest(
            repo_id="acme/busy", source_url=None, kind="local", local_path="/x"
        )
    repo = "acme/busy" if setup == "busy" else "nobody/nothing"
    response = client.post(_chat_url(repo), json={"question": "q"})
    assert response.status_code == status
    assert response.json()["type"].endswith(problem)


def test_streaming_errors_happen_before_the_stream_opens(client) -> None:  # type: ignore[no-untyped-def]
    """A 404 must be a real 404, not a 200 followed by an error event."""
    response = client.post(_chat_url("nobody/nothing", stream=True), json={"question": "q"})
    assert response.status_code == 404


def test_validation_errors_name_the_field(client, ingested) -> None:  # type: ignore[no-untyped-def]
    response = client.post(_chat_url(ingested), json={"question": ""})
    assert response.status_code == 422
    assert response.json()["errors"][0]["field"] == "body.question"


def test_an_unaffordable_question_is_402_before_any_model_call(client, container, ingested) -> None:  # type: ignore[no-untyped-def]
    """402, not 429 (waiting will not refill a budget), and not a 200 whose body gives up."""
    container.costs.ensure_budget("broke", max_cost_usd=0.000001)
    calls_before = container.llm.calls
    response = client.post(_chat_url(ingested), json={"question": "q", "session_id": "broke"})
    assert response.status_code == 402
    assert response.json()["type"].endswith("budget-exceeded")
    assert container.llm.calls == calls_before


def test_an_operators_lowered_cap_is_not_refilled_by_the_next_request(
    client, container, ingested
) -> None:  # type: ignore[no-untyped-def]
    container.costs.ensure_budget("capped", max_cost_usd=0.000001)
    client.post(_chat_url(ingested), json={"question": "q", "session_id": "capped"})
    assert container.costs.spend("capped").max_cost_usd == 0.000001


def test_rate_limiting_answers_429_with_retry_after(client, container, ingested) -> None:  # type: ignore[no-untyped-def]
    container.limiter = RateLimiter(rate_per_minute=60, burst=2)
    codes = [client.post(_chat_url(ingested), json={"question": "q"}).status_code for _ in range(4)]
    assert codes == [200, 200, 429, 429]
    limited = client.post(_chat_url(ingested), json={"question": "q"})
    assert int(limited.headers["retry-after"]) >= 1


# ---------- webhooks ----------


def _pr_payload(**pr: object) -> bytes:
    return json.dumps(
        {
            "action": "opened",
            "pull_request": {
                "number": 7,
                "state": "open",
                "draft": False,
                "head": {"sha": "b" * 40, "repo": {"full_name": "acme/calc"}},
                **pr,
            },
            "repository": {"full_name": "acme/calc"},
            "installation": {"id": 99},
        }
    ).encode()


def _hook(
    client: TestClient,
    body: bytes,
    *,
    event: str = "pull_request",
    delivery: str = "d1",
    secret: str | None = WEBHOOK_SECRET,
):  # type: ignore[no-untyped-def]
    headers = {
        "X-GitHub-Event": event,
        "X-GitHub-Delivery": delivery,
        "Content-Type": "application/json",
        "Authorization": "",
    }
    if secret is not None:
        headers["X-Hub-Signature-256"] = sign(secret, body)
    return client.post("/v1/webhooks/github", content=body, headers=headers)


def test_webhooks_need_a_valid_signature_not_an_api_key(client: TestClient) -> None:
    body = _pr_payload()
    assert _hook(client, body, secret=None).status_code == 401
    assert _hook(client, body, secret="guess").status_code == 401
    assert _hook(client, b"{}", event="ping", delivery="p").json() == {"ok": True, "pong": True}


def test_a_signed_pr_event_queues_one_review_even_if_redelivered(client, container) -> None:  # type: ignore[no-untyped-def]
    body = _pr_payload()
    accepted = _hook(client, body, delivery="d-1")
    assert accepted.status_code == 202
    job = container.jobs.get(accepted.json()["job_id"])
    assert (job.kind, job.payload["repo"], job.payload["head_sha"]) == (
        "review",
        "acme/calc",
        "b" * 40,
    )

    redelivered = _hook(client, body, delivery="d-1")
    assert redelivered.status_code == 200 and redelivered.json()["duplicate"] is True
    assert len(container.jobs.list(kind="review")) == 1


def test_draft_prs_are_acknowledged_but_not_reviewed(client, container) -> None:  # type: ignore[no-untyped-def]
    response = _hook(client, _pr_payload(draft=True), delivery="d-draft")
    assert response.status_code == 202 and "draft" in response.json()["ignored"]
    assert container.jobs.list(kind="review") == []
