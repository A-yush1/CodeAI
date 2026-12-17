"""Chat with a repository: one JSON answer, or a stream of steps.

Both routes share the same preparation — load the workspace, resolve the
session, fetch history, check the budget — and differ only in delivery.

Note which routes are `def` and which `async def`, because it is the most
consequential line in each. FastAPI runs a plain `def` route on a thread
pool; it may block, and the agent blocks on every model call. An `async
def` route runs on the event loop itself, where blocking for even one
second freezes every other request on the server. So the JSON route is
`def`. The streaming route has to be `async` (it yields to the loop between
events), and pushes the blocking agent onto threads explicitly.
"""

from __future__ import annotations

import contextlib
import logging
import uuid
from dataclasses import dataclass

from fastapi import APIRouter, Depends, Request
from sse_starlette.sse import EventSourceResponse
from starlette.concurrency import run_in_threadpool

from codeai.agent import AgentResult, CodeAgent
from codeai.api.container import Container
from codeai.api.deps import get_container, rate_limited, require_api_key
from codeai.api.schemas import ChatRequest, ChatResponse, SessionView, TurnView
from codeai.api.sse import PING_SECONDS, STREAM_HEADERS, event, from_blocking
from codeai.llm.models import Message, ModelTier, estimate_cost
from codeai.llm.prompts import ANSWER_QUESTION
from codeai.observability import current_request_id

logger = logging.getLogger(__name__)

router = APIRouter(tags=["chat"])


@dataclass(slots=True)
class _Prepared:
    agent: CodeAgent
    repo_id: str
    session_id: str
    history: list[Message]


def _prepare(container: Container, repo_id: str, body: ChatRequest) -> _Prepared:
    """Everything that can fail, done before any response is started.

    Raises the domain errors (not found, not ready, budget spent) that the
    error handlers turn into the right status codes. After this returns,
    the only failures left are ones that happen mid-answer.
    """
    workspace = container.workspaces.get(repo_id)
    session_id = body.session_id or uuid.uuid4().hex[:16]
    # No amount: "make sure this session has a budget", which creates one at
    # the configured default. Passing the default here on every request
    # silently *raised* any cap an operator had lowered, because
    # ensure_budget treats a larger amount as a deliberate increase. The test
    # suite caught it: a spent session kept being refilled.
    container.costs.ensure_budget(session_id)
    history = container.memory.as_messages(session_id)

    # Refuse up front if the session cannot afford even the first model
    # call, so the client gets a real 402 instead of a 200 whose body says
    # the agent gave up. The estimate is the same pessimistic one the agent
    # uses (Module 10): the whole first prompt, and a full-length reply.
    # Checking with an estimate of zero only caught sessions already over
    # the cap; one short of it slipped through.
    first_prompt_chars = (
        len(ANSWER_QUESTION.template) + len(body.question) + sum(len(m.content) for m in history)
    )
    container.costs.check_budget(
        session_id,
        estimate_cost(
            container.llm.model_for(ModelTier.CHEAP),
            first_prompt_chars,
            container.settings.agent_max_tokens,
        ),
    )
    return _Prepared(
        agent=container.agent_for(workspace),
        repo_id=repo_id,
        session_id=session_id,
        history=history,
    )


def _remember(
    container: Container, prepared: _Prepared, question: str, result: AgentResult
) -> None:
    if result.succeeded:
        container.memory.record(
            session_id=prepared.session_id,
            repo_id=prepared.repo_id,
            question=question,
            answer=result.answer,
            tools_used=result.tools_used,
            citations_valid=result.citations_valid,
            citations_invalid=result.citations_invalid,
            cost_usd=result.cost_usd,
        )


@router.post("/v1/repositories/{owner}/{name}/chat", response_model=ChatResponse)
def chat(
    owner: str,
    name: str,
    body: ChatRequest,
    _: str = Depends(rate_limited),
    container: Container = Depends(get_container),
) -> ChatResponse:
    prepared = _prepare(container, f"{owner}/{name}", body)
    result = prepared.agent.ask(
        body.question,
        history=prepared.history,
        session_id=prepared.session_id,
        metadata={"request_id": current_request_id(), "repo_id": prepared.repo_id},
    )
    _remember(container, prepared, body.question, result)
    spend = container.costs.spend(prepared.session_id)
    return ChatResponse(
        session_id=prepared.session_id,
        answer=result.answer,
        succeeded=result.succeeded,
        turns=result.turns,
        tools_used=result.tools_used,
        citations_valid=result.citations_valid,
        citations_invalid=result.citations_invalid,
        escalated=result.escalated,
        cost_usd=result.cost_usd,
        session_spent_usd=spend.spent_usd,
        session_budget_usd=spend.max_cost_usd,
        elapsed_ms=result.elapsed_ms,
        error=result.error,
    )


@router.post("/v1/repositories/{owner}/{name}/chat/stream")
async def chat_stream(
    owner: str,
    name: str,
    body: ChatRequest,
    request: Request,
    _: str = Depends(rate_limited),
    container: Container = Depends(get_container),
) -> EventSourceResponse:
    """The same answer, streamed as the agent works.

    A POST, not a GET, although browsers' built-in EventSource can only
    GET. A question does not belong in a URL — URLs end up in proxy logs
    and browser history — and every client that matters here (fetch with a
    stream reader, httpx, the Streamlit UI) reads a streamed POST happily.
    """
    prepared = await run_in_threadpool(_prepare, container, f"{owner}/{name}", body)
    request_id = current_request_id()

    async def stream():  # type: ignore[no-untyped-def]
        yield event("session", {"session_id": prepared.session_id, "repo_id": prepared.repo_id})
        steps = prepared.agent.stream(
            body.question,
            history=prepared.history,
            session_id=prepared.session_id,
            metadata={"request_id": request_id, "repo_id": prepared.repo_id},
        )
        try:
            async for step in from_blocking(steps):
                if await request.is_disconnected():
                    # Stop pulling steps. The one already in flight on a
                    # worker thread finishes — a Python thread cannot be
                    # interrupted — but no further model call is started.
                    logger.info("client left; abandoning answer for %s", prepared.session_id)
                    return
                if step.type == "answer":
                    result = AgentResult(**{k: v for k, v in step.data.items() if k != "succeeded"})
                    await run_in_threadpool(_remember, container, prepared, body.question, result)
                yield event(step.type, step.data)
        except Exception as exc:  # noqa: BLE001 - the 200 is already sent
            # Too late for a status code; report in-band and end cleanly.
            logger.exception("stream failed for %s", prepared.session_id)
            yield event(
                "error",
                {"message": f"{type(exc).__name__}: {exc}", "request_id": request_id},
            )
        finally:
            # If the client vanished mid-step, a worker thread may still be
            # inside the generator; closing it then raises. The generator is
            # released when that thread finishes, which ends the graph run.
            with contextlib.suppress(ValueError):
                steps.close()
        yield event("end", {})

    return EventSourceResponse(stream(), ping=PING_SECONDS, headers=STREAM_HEADERS)


@router.get("/v1/sessions/{session_id}", response_model=SessionView)
def get_session(
    session_id: str,
    _: str = Depends(require_api_key),
    container: Container = Depends(get_container),
) -> SessionView:
    spend = container.costs.spend(session_id)
    turns = container.memory.history(session_id)
    return SessionView(
        session_id=session_id,
        spent_usd=spend.spent_usd,
        budget_usd=spend.max_cost_usd,
        calls=spend.call_count,
        turns=[
            TurnView(
                question=t.question,
                answer=t.answer,
                tools_used=list(t.tools_used or []),
                cost_usd=t.cost_usd,
                created_at=t.created_at,
            )
            for t in turns
        ],
    )
