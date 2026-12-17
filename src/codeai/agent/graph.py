"""The ReAct agent, built as an explicit LangGraph state machine.

                        START
                          │
                          ▼
                    ┌───────────┐
                    │   agent   │ ◄──────────────┐
                    └─────┬─────┘                │
                          │                      │
                  tools requested?               │
                    ╱          ╲                 │
                  yes           no               │
                   │             │               │
                   ▼             ▼               │
            ┌───────────┐  ┌──────────┐          │
            │   tools   │  │  verify  │          │
            └─────┬─────┘  └────┬─────┘          │
                  │             │                │
                  └─────────────┼────────────────┘
                                │  citations bad and retries left
                                ▼
                               END

Written as a graph rather than a while loop on purpose. Retries, budget
checks, verification and error paths turn a loop into nested conditionals
very quickly; as a state machine each concern is a node, the transitions are
explicit, and the whole thing can be drawn on a whiteboard.

Loops are bounded twice over: a maximum number of agent turns, and a budget
check before every model call. An agent that can call tools can also call
them forever.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from codeai.agent.tools import ToolContext, run_tool, tool_specs
from codeai.agent.verification import (
    CitationVerifier,
    VerificationResult,
    strip_invalid_citations,
)
from codeai.llm.costs import CostTracker
from codeai.llm.models import LLMClient, Message, ModelTier, estimate_cost
from codeai.llm.prompts import ANSWER_QUESTION, INJECTION_WARNING
from codeai.llm.resilience import BudgetExceededError, LLMError

logger = logging.getLogger(__name__)


def _extend(existing: list[Any], incoming: list[Any]) -> list[Any]:
    """Reducer for accumulating state.

    LangGraph merges each node's returned dict into the state. Without a
    reducer the default is replacement, so a node returning one message
    would wipe the conversation. Annotating the field with this makes
    returns additive.
    """
    return [*existing, *incoming]


class AgentState(TypedDict, total=False):
    """Everything flowing through the graph.

    Explicit and typed rather than a bag of locals: any node can read the
    whole state, and a trace of the state at each step is a complete record
    of what the agent did.
    """

    question: str
    # Whose budget pays for this question. The API passes the chat session;
    # the CLI falls back to the repository's collection name.
    session_id: str
    messages: Annotated[list[Message], _extend]
    turns: int
    tool_calls_made: Annotated[list[str], _extend]
    answer: str
    verification: VerificationResult | None
    verify_attempts: int
    # Set by the verify node, read by its conditional edge. Keeping the
    # decision in the node and the routing in the edge means the two cannot
    # disagree about whether a retry is happening.
    should_retry: bool
    error: str | None
    cost_usd: float
    escalated: bool


@dataclass(frozen=True, slots=True)
class AgentConfig:
    # Each turn is one model call plus its tools. Five is enough for
    # search -> read -> callers -> read -> answer, and stops a confused
    # model looping on the provider's bill.
    max_turns: int = 5
    # How many times a bad-citation answer is sent back for correction.
    max_verify_attempts: int = 1
    max_tokens: int = 1024
    tier: ModelTier = ModelTier.CHEAP
    # Escalate to the strong model when the cheap one cannot cite correctly.
    escalate_on_bad_citations: bool = True


@dataclass(slots=True)
class AgentResult:
    """What one question produced, including how it got there."""

    answer: str
    question: str
    turns: int = 0
    tools_used: list[str] = field(default_factory=list)
    citations_valid: int = 0
    citations_invalid: int = 0
    cost_usd: float = 0.0
    escalated: bool = False
    elapsed_ms: float = 0.0
    error: str | None = None

    @property
    def succeeded(self) -> bool:
        return self.error is None and bool(self.answer)

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "succeeded": self.succeeded}


@dataclass(frozen=True, slots=True)
class AgentEvent:
    """One observable step, for streaming to a client as it happens.

    type is one of: tool_call, tool_result, verification, answer, error.
    """

    type: str
    data: dict[str, Any]


class CodeAgent:
    """A ReAct agent over one repository's index and call graph."""

    def __init__(
        self,
        *,
        llm: LLMClient,
        context: ToolContext,
        verifier: CitationVerifier,
        cost_tracker: CostTracker | None = None,
        config: AgentConfig | None = None,
    ) -> None:
        self._llm = llm
        self._ctx = context
        self._verifier = verifier
        self._costs = cost_tracker
        self._config = config or AgentConfig()
        self._graph = self._build()

    # ---------- graph construction ----------

    def _build(self) -> Any:
        builder = StateGraph(AgentState)

        builder.add_node("agent", self._agent_node)
        builder.add_node("tools", self._tools_node)
        builder.add_node("verify", self._verify_node)

        builder.add_edge(START, "agent")

        # The model decides: run tools, or answer. This conditional edge is
        # what makes it an agent rather than a pipeline — the sequence is
        # chosen at runtime from what each result revealed.
        builder.add_conditional_edges(
            "agent",
            self._after_agent,
            {"tools": "tools", "verify": "verify", "end": END},
        )

        # Tool results always go back to the model, which then decides again.
        builder.add_edge("tools", "agent")

        # Verification either finishes or sends the answer back for correction.
        builder.add_conditional_edges("verify", self._after_verify, {"agent": "agent", "end": END})

        return builder.compile()

    # ---------- nodes ----------

    def _agent_node(self, state: AgentState) -> dict[str, Any]:
        """One model call, with tools available."""
        turns = state.get("turns", 0) + 1
        session_id = state.get("session_id") or self._ctx.collection

        if self._costs is not None:
            try:
                # Estimated, not zero: a check with no estimate always passes
                # on the first call, so the cap is crossed before it is felt.
                prompt_chars = sum(len(m.content) for m in state["messages"])
                self._costs.check_budget(
                    session_id,
                    estimate_cost(
                        self._llm.model_for(self._config.tier),
                        prompt_chars,
                        self._config.max_tokens,
                    ),
                )
            except BudgetExceededError as exc:
                return {"turns": turns, "error": str(exc), "answer": ""}

        # On the final allowed turn the tools are withheld, which forces an
        # answer from what has already been gathered. Otherwise a model that
        # keeps searching would hit the turn limit with nothing to show.
        last_turn = turns >= self._config.max_turns
        tier = ModelTier.STRONG if state.get("escalated") else self._config.tier

        try:
            response = self._llm.complete(
                list(state["messages"]),
                tier=tier,
                max_tokens=self._config.max_tokens,
                tools=None if last_turn else tool_specs(),
            )
        except (LLMError, BudgetExceededError) as exc:
            return {"turns": turns, "error": str(exc), "answer": ""}

        if self._costs is not None:
            self._costs.record(session_id, "agent", response)

        assistant = Message(
            role="assistant",
            content=response.text,
            tool_calls=response.tool_calls,
        )

        return {
            "turns": turns,
            "messages": [assistant],
            "answer": response.text,
            "cost_usd": state.get("cost_usd", 0.0) + response.cost_usd,
        }

    def _tools_node(self, state: AgentState) -> dict[str, Any]:
        """Run every tool the model asked for, in order."""
        last = state["messages"][-1]
        results: list[Message] = []
        names: list[str] = []

        for call in last.tool_calls:
            started = time.perf_counter()
            output = run_tool(call.name, self._ctx, call.arguments)
            elapsed = (time.perf_counter() - started) * 1000

            logger.info(
                "tool %s(%s) -> %d chars in %.0fms",
                call.name,
                ", ".join(f"{k}={v!r}" for k, v in call.arguments.items())[:80],
                len(output),
                elapsed,
            )
            names.append(call.name)
            results.append(
                Message(
                    role="tool",
                    content=output,
                    # The id ties this result to the request. With several
                    # tools called in one turn it is the only thing that does.
                    tool_call_id=call.call_id,
                    name=call.name,
                )
            )

        return {"messages": results, "tool_calls_made": names}

    def _verify_node(self, state: AgentState) -> dict[str, Any]:
        """Check every citation, and set up a correction if any failed."""
        answer = state.get("answer", "")
        result = self._verifier.verify(answer)
        attempts = state.get("verify_attempts", 0)

        if not result.invalid:
            return {
                "verification": result,
                "verify_attempts": attempts,
                "should_retry": False,
            }

        logger.warning(
            "%d invalid citation(s): %s",
            len(result.invalid),
            [c.raw for c in result.invalid],
        )

        will_retry = (
            attempts < self._config.max_verify_attempts
            and state.get("turns", 0) < self._config.max_turns
        )
        if not will_retry:
            return {
                "verification": result,
                "verify_attempts": attempts,
                "should_retry": False,
            }

        # The correction has to enter the conversation, naming exactly which
        # citations failed and why. Re-running the agent on the unchanged
        # messages would reproduce the same answer.
        update: dict[str, Any] = {
            "verification": result,
            "verify_attempts": attempts + 1,
            "should_retry": True,
            "messages": [Message(role="user", content=result.feedback())],
        }

        # A model that cannot cite correctly after being shown the error is
        # not going to improve with another attempt at the same tier, so the
        # retry goes to the stronger model.
        if self._config.escalate_on_bad_citations and not state.get("escalated"):
            logger.info("escalating to the strong model after bad citations")
            update["escalated"] = True

        return update

    # ---------- conditional edges ----------

    def _after_agent(self, state: AgentState) -> str:
        if state.get("error"):
            return "end"
        last = state["messages"][-1]
        if last.tool_calls and state.get("turns", 0) < self._config.max_turns:
            return "tools"
        return "verify"

    def _after_verify(self, state: AgentState) -> str:
        """Route on the decision the verify node already made."""
        return "agent" if state.get("should_retry") else "end"

    # ---------- entry point ----------

    def ask(
        self,
        question: str,
        *,
        history: list[Message] | None = None,
        session_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AgentResult:
        """Answer a question and return only the final result."""
        result: AgentResult | None = None
        for kind, value in self._execute(question, history, session_id, metadata):
            if kind == "result":
                result = value
        assert result is not None  # _execute always ends with a result
        return result

    def stream(
        self,
        question: str,
        *,
        history: list[Message] | None = None,
        session_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[AgentEvent]:
        """Answer a question, yielding each step as it happens.

        What is streamed is *steps*, not tokens, and that is a deliberate
        choice. Token streaming would show the answer as the model writes
        it — including citations that verification has not checked yet and
        may reject a second later. Streaming steps shows real progress
        ("searching", "reading callers") while the answer itself is only
        sent once it has been verified. The user never sees a citation this
        system is about to withdraw.
        """
        for kind, value in self._execute(question, history, session_id, metadata):
            if kind == "result":
                yield AgentEvent("answer", value.to_dict())
            else:
                yield value

    def _execute(
        self,
        question: str,
        history: list[Message] | None,
        session_id: str | None,
        metadata: dict[str, Any] | None,
    ) -> Iterator[tuple[str, Any]]:
        """The one real code path. `ask` and `stream` are views of it."""
        started = time.perf_counter()

        system = Message(
            role="system",
            content=ANSWER_QUESTION.render(injection_warning=INJECTION_WARNING),
        )
        initial: AgentState = {
            "question": question,
            "session_id": session_id or self._ctx.collection,
            # Earlier turns sit between the instructions and the new
            # question, so "what about its callers?" can resolve "its".
            "messages": [system, *(history or []), Message(role="user", content=question)],
            "turns": 0,
            "tool_calls_made": [],
            "verify_attempts": 0,
            "should_retry": False,
            "cost_usd": 0.0,
            "escalated": False,
        }

        # recursion_limit counts node visits, not agent turns. Each turn is
        # up to three nodes, plus the verify loop, so this is set well above
        # max_turns and acts as a backstop rather than the real bound.
        config: dict[str, Any] = {
            "recursion_limit": self._config.max_turns * 4 + 10,
            # Picked up by LangSmith when tracing is on: every run is then
            # searchable by request, session and repository.
            "run_name": "code_agent",
            "tags": ["agent"],
            "metadata": {"collection": self._ctx.collection, **(metadata or {})},
        }

        final: dict[str, Any] = dict(initial)
        # Two stream modes at once: "updates" says what each node just did
        # (the events), "values" is the whole state after each step (the
        # last one is the final state, so no second invoke is needed).
        for mode, chunk in self._graph.stream(
            initial, config=config, stream_mode=["updates", "values"]
        ):
            if mode == "values":
                final = chunk
                continue
            for node, update in (chunk or {}).items():
                yield from (("event", e) for e in _events_for(node, update or {}))

        verification = final.get("verification")
        answer = final.get("answer", "")

        # Last resort: an answer that still cites lines that do not exist has
        # those citations marked rather than being presented as evidence.
        if verification is not None and verification.invalid:
            answer = strip_invalid_citations(answer, verification)

        if final.get("error"):
            yield ("event", AgentEvent("error", {"message": final["error"]}))

        yield (
            "result",
            AgentResult(
                answer=answer,
                question=question,
                turns=final.get("turns", 0),
                tools_used=list(final.get("tool_calls_made", [])),
                citations_valid=len(verification.valid) if verification else 0,
                citations_invalid=len(verification.invalid) if verification else 0,
                cost_usd=final.get("cost_usd", 0.0),
                escalated=bool(final.get("escalated")),
                elapsed_ms=(time.perf_counter() - started) * 1000,
                error=final.get("error"),
            ),
        )


def _events_for(node: str, update: dict[str, Any]) -> list[AgentEvent]:
    """Translate one node's state update into client-facing events."""
    events: list[AgentEvent] = []

    if node == "agent":
        messages = update.get("messages") or []
        last = messages[-1] if messages else None
        if last is not None and last.tool_calls:
            for call in last.tool_calls:
                events.append(
                    AgentEvent(
                        "tool_call",
                        {
                            "turn": update.get("turns"),
                            "name": call.name,
                            "arguments": call.arguments,
                        },
                    )
                )

    elif node == "tools":
        for message in update.get("messages") or []:
            events.append(
                AgentEvent(
                    "tool_result",
                    {
                        "name": message.name,
                        "chars": len(message.content),
                        # A preview, not the payload: the client needs to
                        # see that something came back, not 8 KB of code.
                        "preview": message.content[:240],
                    },
                )
            )

    elif node == "verify":
        result = update.get("verification")
        if result is not None:
            events.append(
                AgentEvent(
                    "verification",
                    {
                        "valid": len(result.valid),
                        "invalid": [c.raw for c in result.invalid],
                        "retrying": bool(update.get("should_retry")),
                        "escalated": bool(update.get("escalated")),
                    },
                )
            )

    return events
