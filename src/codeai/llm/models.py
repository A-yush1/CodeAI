"""Core LLM types: model tiers, pricing, responses, and the client protocol.

Two tiers, not a free choice of model. Every call starts on the cheap tier
and only escalates when the cheap model demonstrably failed — produced
invalid JSON, or a citation that did not check out. Escalation is driven by
evidence, never by guessing which prompt "looks hard".

Pricing is per million tokens, verified against Groq's published rates on
2026-09-25. Token counts come from the provider's own usage report rather
than an estimate, so the cost figure is real money, not an approximation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol


class ModelTier(StrEnum):
    """Which model a call should use."""

    CHEAP = "cheap"  # first attempt, and the vast majority of calls
    STRONG = "strong"  # only after the cheap model failed a check


@dataclass(frozen=True, slots=True)
class ModelPricing:
    """Cost per million tokens, split by direction.

    Input and output are priced differently — output is typically 1.3x to
    1.6x input — so a single blended rate would misprice any workload whose
    mix differs from the assumed one.
    """

    model_id: str
    input_per_million: float
    output_per_million: float

    def cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        return (
            input_tokens * self.input_per_million + output_tokens * self.output_per_million
        ) / 1_000_000


# Groq rates as of 2026-09-25. Kept as data rather than scattered constants
# so a price change is a one-line edit with no code to re-read.
PRICING: dict[str, ModelPricing] = {
    "llama-3.1-8b-instant": ModelPricing("llama-3.1-8b-instant", 0.05, 0.08),
    "llama-3.3-70b-versatile": ModelPricing("llama-3.3-70b-versatile", 0.59, 0.79),
    "openai/gpt-oss-20b": ModelPricing("openai/gpt-oss-20b", 0.075, 0.30),
    "openai/gpt-oss-120b": ModelPricing("openai/gpt-oss-120b", 0.15, 0.60),
}

# An unknown model must not silently cost nothing: a zero price would make
# budget enforcement pass forever. Falling back to the most expensive known
# rate over-estimates, which fails safe.
FALLBACK_PRICING = ModelPricing("unknown", 0.59, 0.79)


def price_for(model_id: str) -> ModelPricing:
    return PRICING.get(model_id, FALLBACK_PRICING)


# Rough characters-per-token for English and code. Real tokenisers vary by
# model, but this is only used for a pre-call upper bound, where being
# approximately right in the safe direction is the whole requirement.
CHARS_PER_TOKEN = 3.5


def estimate_cost(model_id: str, prompt_chars: int, max_output_tokens: int) -> float:
    """A conservative upper bound on what a call will cost, before making it.

    Deliberately pessimistic in both directions: input tokens are estimated
    with a low chars-per-token ratio, and output is assumed to hit the limit.
    A budget check needs to over-estimate — under-estimating lets a single
    large call blow straight past the cap, which is the one failure a budget
    exists to prevent.
    """
    input_tokens = int(prompt_chars / CHARS_PER_TOKEN)
    return price_for(model_id).cost_usd(input_tokens, max_output_tokens)


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """A tool offered to the model, in OpenAI function-calling form.

    `parameters` is a JSON Schema. The model sees only this description and
    schema, never the implementation — so the description is the interface,
    and a vague one produces a tool the model never picks or misuses.
    """

    name: str
    description: str
    parameters: dict[str, object]

    def to_api(self) -> dict[str, object]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass(frozen=True, slots=True)
class ToolCall:
    """A tool the model asked us to run.

    `call_id` matters: the reply must carry the same id so the model can
    match a result to the request it made. With several tools called in one
    turn, the ids are the only thing distinguishing the replies.
    """

    call_id: str
    name: str
    arguments: dict[str, object]


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """One completion, with everything needed to audit what it cost."""

    text: str
    model: str
    tier: ModelTier
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float
    attempts: int = 1  # includes retries; >1 means something went wrong
    escalated: bool = False
    finish_reason: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()

    @property
    def wants_tools(self) -> bool:
        """The model asked to run tools rather than answering."""
        return bool(self.tool_calls)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def was_truncated(self) -> bool:
        """The model hit the output limit mid-answer.

        Worth checking explicitly: truncated JSON fails to parse, and
        truncated prose reads as a confident but incomplete answer.
        """
        return self.finish_reason == "length"


@dataclass(frozen=True, slots=True)
class Message:
    """One turn in a conversation.

    `role` is system, user, assistant or tool. A tool message carries the
    result of one call and must reference the id the model issued.
    """

    role: str
    content: str
    tool_calls: tuple[ToolCall, ...] = ()  # assistant turns that called tools
    tool_call_id: str | None = None  # tool turns answering a specific call
    name: str | None = None  # the tool's name, on tool turns

    def to_api(self) -> dict[str, object]:
        payload: dict[str, object] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            payload["tool_calls"] = [
                {
                    "id": c.call_id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                }
                for c in self.tool_calls
            ]
        if self.tool_call_id:
            payload["tool_call_id"] = self.tool_call_id
        if self.name:
            payload["name"] = self.name
        return payload


class LLMClient(Protocol):
    """What the rest of the system needs from a language model.

    Typing against this rather than the Groq SDK lets the agent, the
    reviewers and every test run against a scripted fake, with no API key
    and no network.
    """

    def complete(
        self,
        messages: list[Message],
        *,
        tier: ModelTier = ModelTier.CHEAP,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        json_mode: bool = False,
        tools: list[ToolSpec] | None = None,
    ) -> LLMResponse: ...

    def model_for(self, tier: ModelTier) -> str: ...
