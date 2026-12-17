"""LLM layer: client, cost control, resilience, and structured output."""

from codeai.llm.client import FakeLLM, GroqClient, RetrievalEchoLLM
from codeai.llm.costs import CostTracker, SessionSpend
from codeai.llm.models import (
    PRICING,
    LLMClient,
    LLMResponse,
    Message,
    ModelPricing,
    ModelTier,
    estimate_cost,
    price_for,
)
from codeai.llm.prompts import (
    ALL_TEMPLATES,
    INJECTION_WARNING,
    PromptTemplate,
    wrap_untrusted,
)
from codeai.llm.resilience import (
    BudgetExceededError,
    CircuitBreaker,
    CircuitState,
    LLMError,
    LLMUnavailableError,
    RetryPolicy,
    with_retry,
)
from codeai.llm.structured import (
    StructuredLLM,
    StructuredOutputError,
    extract_json,
)

__all__ = [
    "ALL_TEMPLATES",
    "INJECTION_WARNING",
    "PRICING",
    "BudgetExceededError",
    "CircuitBreaker",
    "CircuitState",
    "CostTracker",
    "FakeLLM",
    "GroqClient",
    "LLMClient",
    "LLMError",
    "LLMResponse",
    "LLMUnavailableError",
    "Message",
    "ModelPricing",
    "ModelTier",
    "PromptTemplate",
    "RetrievalEchoLLM",
    "RetryPolicy",
    "SessionSpend",
    "StructuredLLM",
    "StructuredOutputError",
    "extract_json",
    "estimate_cost",
    "price_for",
    "with_retry",
    "wrap_untrusted",
]
