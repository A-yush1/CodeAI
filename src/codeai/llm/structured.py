"""Schema-validated completions, with retry and automatic escalation.

Free-text parsing is the single most common source of breakage in an LLM
application: the model wraps JSON in prose, emits a trailing comma, renames
a field, or returns a string where a list was expected. Each of those is a
crash or, worse, a silently wrong value.

This module makes the schema the contract. The model is asked for JSON
matching a Pydantic model; the response is parsed and validated; and a
failure is fed back to the model as a correction rather than raised.

Escalation is evidence-driven. A call starts on the cheap tier and only
moves to the strong one after the cheap model has demonstrably failed —
invalid JSON, or output that did not satisfy the schema. Nothing guesses in
advance which prompts are "hard", because that guess is usually wrong and
always expensive.
"""

from __future__ import annotations

import json
import logging
import re
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from codeai.llm.costs import CostTracker
from codeai.llm.models import (
    LLMClient,
    LLMResponse,
    Message,
    ModelTier,
    estimate_cost,
)
from codeai.llm.resilience import LLMError

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

# Models often wrap JSON in a markdown fence despite being told not to.
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


class StructuredOutputError(LLMError):
    """The model could not produce output matching the schema."""


def extract_json(text: str) -> str:
    """Pull the JSON object out of a response that may be wrapped in prose.

    Three fallbacks, cheapest first: the text as-is, the contents of a
    markdown fence, then the span between the first '{' and last '}'.
    Tolerating this costs a few lines and removes a whole class of failure.
    """
    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        return stripped

    fenced = _FENCE_RE.search(stripped)
    if fenced:
        return fenced.group(1).strip()

    start, end = stripped.find("{"), stripped.rfind("}")
    if start != -1 and end > start:
        return stripped[start : end + 1]

    return stripped


def schema_instruction(model: type[BaseModel]) -> str:
    """The instruction appended to a prompt describing the required shape.

    Generated from the Pydantic model rather than hand-written, so the
    prompt and the validator can never drift apart.
    """
    schema = json.dumps(model.model_json_schema(), indent=2)
    return (
        "Respond with a single JSON object and nothing else. "
        "No markdown fences, no explanation before or after.\n\n"
        f"The object must satisfy this JSON Schema:\n{schema}"
    )


class StructuredLLM:
    """Wraps a client to return validated Pydantic models instead of text."""

    def __init__(
        self,
        client: LLMClient,
        *,
        cost_tracker: CostTracker | None = None,
        max_validation_attempts: int = 2,
        escalate_on_failure: bool = True,
    ) -> None:
        self._client = client
        self._costs = cost_tracker
        self._max_attempts = max_validation_attempts
        self._escalate = escalate_on_failure

    def _estimate(self, messages: list[Message], tier: ModelTier, max_tokens: int) -> float:
        return _estimate_for(self._client, messages, tier, max_tokens)

    def complete(
        self,
        messages: list[Message],
        *,
        session_id: str,
        purpose: str = "llm",
        tier: ModelTier = ModelTier.CHEAP,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        """A plain text completion, budgeted and logged."""
        if self._costs is not None:
            self._costs.check_budget(session_id, self._estimate(messages, tier, max_tokens))

        response = self._client.complete(messages, tier=tier, max_tokens=max_tokens)
        if self._costs is not None:
            self._costs.record(session_id, purpose, response)
        return response

    def complete_structured(
        self,
        messages: list[Message],
        schema: type[T],
        *,
        session_id: str,
        purpose: str = "llm",
        tier: ModelTier = ModelTier.CHEAP,
        max_tokens: int = 1024,
    ) -> tuple[T, LLMResponse]:
        """Return a validated instance of `schema`, escalating if needed.

        Raises StructuredOutputError if every attempt on every tier fails.
        """
        conversation = [
            *messages,
            Message(role="system", content=schema_instruction(schema)),
        ]

        tiers = [tier]
        if self._escalate and tier is ModelTier.CHEAP:
            tiers.append(ModelTier.STRONG)

        last_error = ""
        total_attempts = 0

        for current_tier in tiers:
            escalated = current_tier is not tier

            for attempt in range(1, self._max_attempts + 1):
                if self._costs is not None:
                    # Estimated per attempt, because the conversation grows
                    # with each correction round: attempt three carries the
                    # original prompt plus two failed answers.
                    self._costs.check_budget(
                        session_id,
                        self._estimate(conversation, current_tier, max_tokens),
                    )

                total_attempts += 1
                response = self._client.complete(
                    conversation,
                    tier=current_tier,
                    max_tokens=max_tokens,
                    # json_mode constrains the decoder itself where the
                    # provider supports it, which removes most malformed
                    # output before validation ever runs.
                    json_mode=True,
                )

                parsed, error = _parse(response.text, schema)

                # Recorded whether or not it validated: a failed attempt
                # still consumed tokens, and a budget that ignores retries
                # is not a budget.
                if self._costs is not None:
                    self._costs.record(
                        session_id,
                        purpose,
                        response,
                        succeeded=parsed is not None,
                        error=error,
                    )

                if parsed is not None:
                    return parsed, LLMResponse(
                        text=response.text,
                        model=response.model,
                        tier=current_tier,
                        input_tokens=response.input_tokens,
                        output_tokens=response.output_tokens,
                        cost_usd=response.cost_usd,
                        latency_ms=response.latency_ms,
                        attempts=total_attempts,
                        escalated=escalated,
                        finish_reason=response.finish_reason,
                    )

                last_error = error or "unknown validation failure"
                logger.warning(
                    "structured output failed (tier=%s attempt=%d): %s",
                    current_tier.value,
                    attempt,
                    last_error[:200],
                )

                # Feed the failure back. Showing the model its own output
                # alongside the specific error is far more effective than
                # repeating the original prompt and hoping.
                conversation = [
                    *conversation,
                    Message(role="assistant", content=response.text),
                    Message(
                        role="user",
                        content=(
                            f"That response was not valid. Error:\n{last_error}\n\n"
                            "Return only a corrected JSON object."
                        ),
                    ),
                ]

            if escalated:
                break
            logger.info("escalating to the strong model after repeated failures")

        raise StructuredOutputError(
            f"no valid {schema.__name__} after {total_attempts} attempts: {last_error}"
        )


def _estimate_for(
    client: LLMClient, messages: list[Message], tier: ModelTier, max_tokens: int
) -> float:
    prompt_chars = sum(len(m.content) for m in messages)
    return estimate_cost(client.model_for(tier), prompt_chars, max_tokens)


def _parse(text: str, schema: type[T]) -> tuple[T | None, str | None]:
    """Parse and validate, returning the error message rather than raising.

    The message is handed back to the model, so it has to name the offending
    fields — which is exactly what Pydantic's error output does.
    """
    try:
        payload = json.loads(extract_json(text))
    except json.JSONDecodeError as exc:
        return None, f"invalid JSON: {exc}"

    try:
        return schema.model_validate(payload), None
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()[:5]
        )
        return None, f"schema validation failed: {problems}"
