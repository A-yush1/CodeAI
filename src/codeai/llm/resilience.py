"""Retry and circuit-breaking for calls to an external provider.

Two separate protections, solving two different failures.

Retry with exponential backoff handles a *transient* problem: one request
timed out, or hit a rate limit. Waiting and trying again usually works.

A circuit breaker handles a *sustained* problem: the provider is down. Retry
alone makes this worse — every request burns its full retry budget before
failing, so users wait 30 seconds for an error that was knowable after the
first attempt, and the flood of retries delays the provider's recovery.
"""

from __future__ import annotations

import logging
import random
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TypeVar

from codeai.domain.errors import CodeAIError

logger = logging.getLogger(__name__)

T = TypeVar("T")


class LLMError(CodeAIError):
    """A call to the language model failed."""


class LLMUnavailableError(LLMError):
    """The provider is failing and the circuit is open."""


class BudgetExceededError(CodeAIError):
    """This session has spent its allowance."""


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    max_attempts: int = 3
    base_delay: float = 0.5  # seconds before the first retry
    max_delay: float = 8.0
    # Full jitter: the delay is a random value in [0, computed]. Without it,
    # every client that failed at the same moment retries at the same moment,
    # producing a synchronised spike that keeps the provider down. This is
    # the "thundering herd" problem.
    jitter: bool = True

    def delay_for(self, attempt: int) -> float:
        """Delay before `attempt` (1-based). Doubles each time, then jitters."""
        raw = min(self.base_delay * (2 ** (attempt - 1)), self.max_delay)
        return random.uniform(0, raw) if self.jitter else raw  # noqa: S311


class CircuitState(StrEnum):
    CLOSED = "closed"  # normal: calls pass through
    OPEN = "open"  # failing: calls are rejected immediately
    HALF_OPEN = "half_open"  # probing: one call allowed to test recovery


@dataclass
class CircuitBreaker:
    """Stops hammering a provider that is clearly down.

    CLOSED -> OPEN        after `failure_threshold` consecutive failures
    OPEN -> HALF_OPEN     after `recovery_seconds` have passed
    HALF_OPEN -> CLOSED   if the probe call succeeds
    HALF_OPEN -> OPEN     if the probe call fails

    The half-open state is what makes recovery safe: exactly one request is
    allowed through to test the water. Reopening to full traffic immediately
    would re-overwhelm a provider that has only just come back.

    Thread-safe, and it has to be. One breaker is shared by every request a
    server is handling, and without the lock the "exactly one probe" rule is
    false: twenty requests arriving together all read HALF_OPEN, all pass,
    and the recovering provider receives the full burst the breaker exists
    to prevent. Measured before the fix: 20 of 20 concurrent calls let
    through. After: 1.
    """

    failure_threshold: int = 5
    recovery_seconds: float = 30.0

    state: CircuitState = CircuitState.CLOSED
    _consecutive_failures: int = field(default=0, repr=False)
    _opened_at: float = field(default=0.0, repr=False)
    # Set while the single half-open probe is in flight. Every other caller
    # is rejected until that probe reports back.
    _probe_in_flight: bool = field(default=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def before_call(self) -> None:
        """Raise if the circuit is open. Called before every request.

        The whole check-then-transition runs under the lock. Reading the
        state and changing it as two separate steps is exactly the gap two
        threads slip through together.
        """
        with self._lock:
            if self.state is CircuitState.CLOSED:
                return

            if self.state is CircuitState.HALF_OPEN:
                if self._probe_in_flight:
                    raise LLMUnavailableError(
                        "LLM provider recovering; a probe request is in flight"
                    )
                self._probe_in_flight = True
                return

            elapsed = time.monotonic() - self._opened_at
            if elapsed < self.recovery_seconds:
                raise LLMUnavailableError(
                    f"LLM provider unavailable; retrying in {self.recovery_seconds - elapsed:.0f}s"
                )
            # Cooldown has passed: this caller becomes the one probe.
            self.state = CircuitState.HALF_OPEN
            self._probe_in_flight = True
            logger.info("circuit half-open: probing provider")

    def record_success(self) -> None:
        with self._lock:
            if self.state is CircuitState.HALF_OPEN:
                logger.info("circuit closed: provider recovered")
            self.state = CircuitState.CLOSED
            self._consecutive_failures = 0
            self._probe_in_flight = False

    def record_failure(self) -> None:
        with self._lock:
            self._consecutive_failures += 1
            self._probe_in_flight = False
            # A failed probe reopens immediately, without waiting for the
            # full threshold again — one failure is enough evidence the wait
            # was too short.
            if (
                self.state is CircuitState.HALF_OPEN
                or self._consecutive_failures >= self.failure_threshold
            ):
                self.state = CircuitState.OPEN
                self._opened_at = time.monotonic()
                logger.warning(
                    "circuit opened after %d failures; pausing %.0fs",
                    self._consecutive_failures,
                    self.recovery_seconds,
                )


def with_retry(
    operation: Callable[[], T],
    *,
    policy: RetryPolicy,
    breaker: CircuitBreaker | None = None,
    retry_on: tuple[type[Exception], ...] = (Exception,),
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Run an operation, retrying transient failures with backoff.

    `sleep` is injectable so tests can verify backoff without waiting.
    """
    last_error: Exception | None = None

    for attempt in range(1, policy.max_attempts + 1):
        if breaker is not None:
            breaker.before_call()  # raises if open

        try:
            result = operation()
        except retry_on as exc:
            last_error = exc
            if breaker is not None:
                breaker.record_failure()

            if attempt == policy.max_attempts:
                break

            delay = policy.delay_for(attempt)
            logger.warning(
                "attempt %d/%d failed (%s); retrying in %.2fs",
                attempt,
                policy.max_attempts,
                type(exc).__name__,
                delay,
            )
            sleep(delay)
        else:
            if breaker is not None:
                breaker.record_success()
            return result

    raise LLMError(f"failed after {policy.max_attempts} attempts: {last_error}") from last_error
