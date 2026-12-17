"""Exercise the LLM layer: structured output, escalation, budgets, resilience.

Usage:
    python scripts/demo_llm.py            # scripted fake, no API key needed
    python scripts/demo_llm.py --live     # real Groq call, needs GROQ_API_KEY

The fake path proves every control works — including the failure paths a
live call cannot be made to produce on demand.
"""

from __future__ import annotations

import logging
import sys
import tempfile
from pathlib import Path

from pydantic import BaseModel, Field

from codeai.llm import (
    BudgetExceededError,
    CircuitBreaker,
    CostTracker,
    FakeLLM,
    GroqClient,
    LLMError,
    LLMUnavailableError,
    Message,
    ModelTier,
    RetryPolicy,
    StructuredLLM,
    StructuredOutputError,
    price_for,
    with_retry,
)
from codeai.persistence import create_database_engine, create_session_factory
from codeai.settings import settings


class Finding(BaseModel):
    """A schema the model must satisfy exactly."""

    severity: str = Field(description="blocker, major, minor or nit")
    message: str
    file_path: str
    line: int = Field(ge=1)


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)-7s %(message)s")
    live = "--live" in sys.argv

    work = Path(tempfile.mkdtemp())
    tracker = CostTracker(create_session_factory(create_database_engine(work / "demo.db")))

    if live:
        _live(tracker)
        return

    _pricing()
    _structured(tracker)
    _escalation(tracker)
    _budget(tracker)
    _resilience()


def _pricing() -> None:
    print("=" * 70)
    print("pricing  (Groq rates, per million tokens)")
    print("=" * 70)
    for model in ("llama-3.1-8b-instant", "llama-3.3-70b-versatile"):
        p = price_for(model)
        cost = p.cost_usd(2000, 800)
        print(
            f"  {model:26} ${p.input_per_million:.2f} in / "
            f"${p.output_per_million:.2f} out   "
            f"a 2k+800 call costs ${cost:.6f}"
        )
    cheap = price_for("llama-3.1-8b-instant").cost_usd(2000, 800)
    strong = price_for("llama-3.3-70b-versatile").cost_usd(2000, 800)
    print(f"\n  the strong model costs {strong / cheap:.0f}x the cheap one")
    print("  which is why escalation is evidence-driven, not precautionary\n")


def _structured(tracker: CostTracker) -> None:
    print("=" * 70)
    print("structured output: the model wraps JSON in prose, we recover")
    print("=" * 70)
    messy = (
        "Sure! Here is the finding you asked for:\n"
        '```json\n{"severity":"major","message":"unchecked index",'
        '"file_path":"src/api.py","line":42}\n```\n'
        "Let me know if you need anything else."
    )
    llm = FakeLLM([messy])
    tracker.ensure_budget("demo-structured", max_cost_usd=1.0)
    finding, response = StructuredLLM(llm, cost_tracker=tracker).complete_structured(
        [Message("user", "review this")], Finding, session_id="demo-structured"
    )
    print(f"  parsed   : {finding.severity} at {finding.file_path}:{finding.line}")
    print(f"  message  : {finding.message}")
    print(f"  attempts : {response.attempts}\n")


def _escalation(tracker: CostTracker) -> None:
    print("=" * 70)
    print("escalation: cheap model keeps failing validation, strong succeeds")
    print("=" * 70)
    llm = FakeLLM(
        by_tier={
            ModelTier.CHEAP: ['{"severity": "major"}'],  # missing required fields
            ModelTier.STRONG: [
                '{"severity":"blocker","message":"race condition",'
                '"file_path":"src/pool.py","line":88}'
            ],
        }
    )
    tracker.ensure_budget("demo-escalate", max_cost_usd=1.0)
    finding, response = StructuredLLM(llm, cost_tracker=tracker).complete_structured(
        [Message("user", "review this")], Finding, session_id="demo-escalate"
    )
    print(f"  tiers called : {[t.value for t, _ in llm.calls]}")
    print(f"  final tier   : {response.tier.value}  escalated={response.escalated}")
    print(f"  total attempts: {response.attempts}")
    print(f"  parsed       : {finding.message}")

    spend = tracker.spend("demo-escalate")
    print(f"  logged calls : {spend.call_count}  (failures cost money too)\n")


def _budget(tracker: CostTracker) -> None:
    print("=" * 70)
    print("budget: refused before the call, not after")
    print("=" * 70)
    tracker.ensure_budget("demo-budget", max_cost_usd=0.003)
    llm = FakeLLM(
        ['{"severity":"minor","message":"ok","file_path":"a.py","line":1}'],
        input_tokens=800,
        output_tokens=300,
    )
    structured = StructuredLLM(llm, cost_tracker=tracker)

    for attempt in range(1, 8):
        try:
            structured.complete_structured(
                [Message("user", "short prompt")],
                Finding,
                session_id="demo-budget",
                purpose="review",
                max_tokens=256,
            )
            spend = tracker.spend("demo-budget")
            print(
                f"  call {attempt}: allowed   "
                f"${spend.spent_usd:.6f} / ${spend.max_cost_usd:.6f} "
                f"({spend.percent_used:.0f}%)"
            )
        except BudgetExceededError:
            spend = tracker.spend("demo-budget")
            print(f"  call {attempt}: REFUSED   cap never exceeded")
            print(f"           final spend ${spend.spent_usd:.6f} of ${spend.max_cost_usd:.6f}\n")
            return


def _resilience() -> None:
    print("=" * 70)
    print("resilience: retry with backoff, then the circuit opens")
    print("=" * 70)

    delays: list[float] = []
    attempts = {"n": 0}

    def flaky() -> str:
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise LLMError("connection reset")
        return "recovered"

    result = with_retry(
        flaky,
        policy=RetryPolicy(max_attempts=4, base_delay=1.0, jitter=False),
        sleep=delays.append,
    )
    print(f"  retry    : {result!r} after {attempts['n']} attempts")
    print(f"  backoff  : {delays} seconds (doubling; jitter off for the demo)")

    breaker = CircuitBreaker(failure_threshold=3, recovery_seconds=0.2)
    for _ in range(3):
        breaker.before_call()
        breaker.record_failure()
    print(f"\n  after 3 consecutive failures: circuit is {breaker.state.value}")
    try:
        breaker.before_call()
    except LLMUnavailableError:
        print("  next call rejected instantly, without touching the provider")

    import time

    time.sleep(0.25)
    breaker.before_call()
    print(f"  after cooldown: {breaker.state.value} (one probe allowed through)")
    breaker.record_success()
    print(f"  probe succeeded: {breaker.state.value}\n")


def _live(tracker: CostTracker) -> None:
    print("=" * 70)
    print("live Groq call")
    print("=" * 70)
    client = GroqClient(
        api_key=settings.groq_api_key,
        cheap_model=settings.cheap_model,
        strong_model=settings.strong_model,
    )
    tracker.ensure_budget("demo-live", max_cost_usd=0.01)
    structured = StructuredLLM(client, cost_tracker=tracker)

    try:
        finding, response = structured.complete_structured(
            [
                Message(
                    "user",
                    "Review this code and report one finding:\n\n"
                    "def get(items, i):\n    return items[i]\n",
                )
            ],
            Finding,
            session_id="demo-live",
            purpose="demo",
        )
    except (StructuredOutputError, LLMError) as exc:
        print(f"  failed: {exc}")
        return

    print(f"  model    : {response.model}")
    print(f"  finding  : {finding.severity} - {finding.message}")
    print(f"  location : {finding.file_path}:{finding.line}")
    print(f"  tokens   : {response.input_tokens} in, {response.output_tokens} out")
    print(f"  cost     : ${response.cost_usd:.6f}")
    print(f"  latency  : {response.latency_ms:.0f}ms")
    print(f"  attempts : {response.attempts}  escalated={response.escalated}")


if __name__ == "__main__":
    main()
