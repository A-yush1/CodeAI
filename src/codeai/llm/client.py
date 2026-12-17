"""Groq-backed LLM client, plus a scripted fake for tests and CI.

The client owns three concerns the rest of the system should never see:
which model each tier maps to, how failures are retried, and how tokens
become dollars. Everything above it calls `complete()` and gets a response
that already knows what it cost.
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import TYPE_CHECKING, Any

from codeai.llm.models import (
    LLMResponse,
    Message,
    ModelTier,
    ToolCall,
    ToolSpec,
    price_for,
)
from codeai.llm.resilience import (
    CircuitBreaker,
    LLMError,
    RetryPolicy,
    with_retry,
)
from codeai.observability import traced

if TYPE_CHECKING:  # the SDK pulls in httpx; kept out of import time
    from groq import Groq

logger = logging.getLogger(__name__)

# Errors worth retrying: the request never produced an answer, but a later
# one might. A 400 for a malformed prompt is not here — retrying it would
# fail identically three times and just waste the user's latency budget.
_RETRYABLE_NAMES = (
    "APITimeoutError",
    "APIConnectionError",
    "InternalServerError",
    "RateLimitError",
)


class GroqClient:
    """Calls Groq, with retries, circuit breaking and cost accounting."""

    def __init__(
        self,
        api_key: str,
        *,
        cheap_model: str = "llama-3.1-8b-instant",
        strong_model: str = "llama-3.3-70b-versatile",
        timeout_seconds: float = 60.0,
        retry_policy: RetryPolicy | None = None,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        self._api_key = api_key
        self._models = {
            ModelTier.CHEAP: cheap_model,
            ModelTier.STRONG: strong_model,
        }
        self._timeout = timeout_seconds
        self._retry = retry_policy or RetryPolicy()
        self._breaker = breaker or CircuitBreaker()
        self._client: Groq | None = None

    @property
    def client(self) -> Groq:
        if self._client is None:
            from groq import Groq

            # max_retries=0: retries are handled here, with jitter and a
            # circuit breaker. Letting the SDK also retry would multiply the
            # attempt count and hide failures from the breaker.
            self._client = Groq(api_key=self._api_key, timeout=self._timeout, max_retries=0)
        return self._client

    def model_for(self, tier: ModelTier) -> str:
        return self._models[tier]

    @property
    def circuit_state(self) -> str:
        """For the readiness check: is the provider being treated as down?"""
        return self._breaker.state.value

    @traced(run_type="llm", name="groq.complete")
    def complete(
        self,
        messages: list[Message],
        *,
        tier: ModelTier = ModelTier.CHEAP,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        json_mode: bool = False,
        tools: list[ToolSpec] | None = None,
    ) -> LLMResponse:
        model = self._models[tier]
        payload: dict[str, Any] = {
            "model": model,
            "messages": [m.to_api() for m in messages],
            "max_tokens": max_tokens,
            # Temperature 0 for everything: this system answers questions
            # about code, where the same question should give the same
            # answer, and evaluation depends on runs being comparable.
            "temperature": temperature,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if tools:
            payload["tools"] = [t.to_api() for t in tools]
            # "auto" lets the model answer directly when it already can.
            # Forcing a tool call would make it search even for a follow-up
            # it could answer from the conversation so far.
            payload["tool_choice"] = "auto"

        started = time.perf_counter()
        attempts = 0

        def _call() -> Any:
            nonlocal attempts
            attempts += 1
            return self.client.chat.completions.create(**payload)

        completion = with_retry(
            _call,
            policy=self._retry,
            breaker=self._breaker,
            retry_on=(Exception,),
        )
        latency_ms = (time.perf_counter() - started) * 1000

        usage = getattr(completion, "usage", None)
        # Token counts come from the provider's usage report. Estimating from
        # character counts would be wrong by 10-30% and the budget would drift.
        input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        choice = completion.choices[0]

        return LLMResponse(
            text=choice.message.content or "",
            tool_calls=_parse_tool_calls(choice.message),
            model=model,
            tier=tier,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=price_for(model).cost_usd(input_tokens, output_tokens),
            latency_ms=latency_ms,
            attempts=attempts,
            finish_reason=getattr(choice, "finish_reason", None),
        )


def _parse_tool_calls(message: Any) -> tuple[ToolCall, ...]:
    """Turn the provider's tool_calls into our own type.

    Arguments arrive as a JSON *string*, and a model can emit malformed JSON
    here just as easily as anywhere else. A bad payload becomes an empty
    argument dict rather than an exception, so the tool runner can report a
    usable error back to the model instead of crashing the request.
    """
    raw = getattr(message, "tool_calls", None) or []
    calls: list[ToolCall] = []

    for item in raw:
        function = getattr(item, "function", None)
        if function is None:
            continue
        try:
            arguments = json.loads(function.arguments or "{}")
        except json.JSONDecodeError:
            logger.warning("tool call %s had unparseable arguments", function.name)
            arguments = {}
        calls.append(ToolCall(call_id=item.id, name=function.name, arguments=arguments))

    return tuple(calls)


class FakeLLM:
    """A scripted LLM for tests, CI and offline development.

    Responses are supplied per tier, so a test can make the cheap model fail
    and the strong model succeed — which is the only way to exercise the
    escalation path without spending money or needing a key.
    """

    def __init__(
        self,
        responses: list[str] | None = None,
        *,
        by_tier: dict[ModelTier, list[str] | str] | None = None,
        tool_calls: list[tuple[ToolCall, ...]] | None = None,
        fail_times: int = 0,
        input_tokens: int = 100,
        output_tokens: int = 50,
        latency_ms: float = 0.0,
    ) -> None:
        self._queues: dict[ModelTier, list[str]] = {
            ModelTier.CHEAP: list(responses or []),
            ModelTier.STRONG: [],
        }
        if by_tier:
            for tier, items in by_tier.items():
                # A bare string is one scripted reply. Without this, list()
                # would split it into characters and the failure would look
                # like a parsing bug rather than a typo in the test.
                self._queues[tier] = [items] if isinstance(items, str) else list(items)

        # Scripted tool calls, one tuple per turn. Lets a test drive a whole
        # ReAct loop deterministically: search, then read, then answer.
        self._tool_calls = list(tool_calls or [])
        self._fail_times = fail_times
        self._input_tokens = input_tokens
        self._output_tokens = output_tokens
        # Simulated network wait. A real completion spends almost all of its
        # time blocked on a socket, and a fake that returns instantly makes
        # any concurrency measurement meaningless: five instant calls take
        # the same time in series as in parallel. Sleeping here restores the
        # only property of a real call that concurrency actually exploits.
        self._latency_s = latency_ms / 1000.0
        self.calls: list[tuple[ModelTier, list[Message]]] = []

    def model_for(self, tier: ModelTier) -> str:
        return f"fake-{tier.value}"

    def complete(
        self,
        messages: list[Message],
        *,
        tier: ModelTier = ModelTier.CHEAP,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        json_mode: bool = False,
        tools: list[ToolSpec] | None = None,
    ) -> LLMResponse:
        self.calls.append((tier, messages))

        if self._latency_s:
            time.sleep(self._latency_s)

        if self._fail_times > 0:
            self._fail_times -= 1
            raise LLMError("simulated provider failure")

        queue = self._queues.get(tier) or []
        # The last scripted response repeats rather than running out, so a
        # test does not have to predict exactly how many retries will happen.
        text = queue.pop(0) if len(queue) > 1 else (queue[0] if queue else "")

        turn_tools = self._tool_calls.pop(0) if self._tool_calls else ()

        model = f"fake-{tier.value}"
        return LLMResponse(
            text=text,
            tool_calls=turn_tools,
            model=model,
            tier=tier,
            input_tokens=self._input_tokens,
            output_tokens=self._output_tokens,
            cost_usd=price_for(model).cost_usd(self._input_tokens, self._output_tokens),
            latency_ms=self._latency_s * 1000 or 1.0,
            finish_reason="stop",
        )


class RetrievalEchoLLM:
    """A deterministic stand-in that behaves like a minimal agent.

    `FakeLLM` replays a fixed script, which suits a unit test and breaks on a
    server: the second request finds the script used up. This one decides
    from the conversation instead, so it answers any question about any
    repository, indefinitely:

        no tool results yet   -> call search_code with the question
        tool results present  -> answer, citing the top result's location
        JSON requested        -> an empty, valid review ("no findings")

    Its citations are copied from real search results, so they pass
    verification. That makes it the right fake for exercising the whole
    platform — routes, streaming, jobs, budgets — with no API key, while
    being honest that it demonstrates plumbing, not intelligence.
    """

    def __init__(self, *, latency_ms: float = 0.0) -> None:
        self._latency_s = latency_ms / 1000.0
        self.calls = 0

    def model_for(self, tier: ModelTier) -> str:
        return f"echo-{tier.value}"

    def complete(
        self,
        messages: list[Message],
        *,
        tier: ModelTier = ModelTier.CHEAP,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        json_mode: bool = False,
        tools: list[ToolSpec] | None = None,
    ) -> LLMResponse:
        self.calls += 1
        if self._latency_s:
            time.sleep(self._latency_s)

        text, calls = "", ()
        tool_results = [m for m in messages if m.role == "tool"]
        question = next((m.content for m in reversed(messages) if m.role == "user"), "")

        if json_mode:
            text = json.dumps({"findings": [], "summary": "No issues found."})
        elif tools and not tool_results:
            calls = (
                ToolCall(
                    f"echo-{self.calls}", "search_code", {"query": question[:200], "limit": 3}
                ),
            )
        elif tool_results:
            match = _CITATION_IN_RESULT.search(tool_results[-1].content)
            if match:
                name, where = match.group(1), match.group(2)
                text = f"The most relevant code is `{name}` ({where})."
            else:
                text = "I could not find code relevant to that question."
        else:
            text = "No issues stand out in the findings listed."

        model = self.model_for(tier)
        return LLMResponse(
            text=text,
            tool_calls=calls,
            model=model,
            tier=tier,
            input_tokens=200,
            output_tokens=40,
            cost_usd=price_for(model).cost_usd(200, 40),
            latency_ms=self._latency_s * 1000 or 1.0,
            finish_reason="stop",
        )


# "[1] pkg.mod.func  (src/pkg/mod.py:10-42)" as produced by search_code.
_CITATION_IN_RESULT = re.compile(r"^\[\d+\]\s+(\S+)\s+\(([^()\s]+:\d+(?:-\d+)?)\)", re.MULTILINE)
