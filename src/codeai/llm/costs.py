"""Per-session spend tracking and budget enforcement.

Every LLM call is logged with its real token counts and cost. Before each
call, the session's remaining budget is checked; a session that has spent
its allowance is refused with a clear error rather than being quietly cut
short or allowed to keep spending.

The check happens *before* the call, not after. Checking afterwards means
the budget is always overspent by exactly one call, and one call against a
70B model on a long prompt is not a rounding error.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from codeai.llm.models import LLMResponse
from codeai.llm.resilience import BudgetExceededError
from codeai.persistence.database import session_scope
from codeai.persistence.models import LLMCall, SessionBudget, utc_now

logger = logging.getLogger(__name__)

DEFAULT_BUDGET_USD = 0.10


@dataclass(frozen=True, slots=True)
class SessionSpend:
    """A snapshot of one session's usage."""

    session_id: str
    max_cost_usd: float
    spent_usd: float
    call_count: int
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def remaining_usd(self) -> float:
        return max(0.0, self.max_cost_usd - self.spent_usd)

    @property
    def percent_used(self) -> float:
        return self.spent_usd / self.max_cost_usd * 100 if self.max_cost_usd else 0.0


class CostTracker:
    """Records LLM spend and refuses calls beyond a session's budget."""

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        default_budget_usd: float = DEFAULT_BUDGET_USD,
    ) -> None:
        self._sessions = session_factory
        self._default_budget = default_budget_usd

    # ---------- budgets ----------

    def ensure_budget(self, session_id: str, max_cost_usd: float | None = None) -> None:
        """Create the budget row if absent. Never lowers an existing cap."""
        with session_scope(self._sessions) as session:
            row = session.get(SessionBudget, session_id)
            if row is None:
                session.add(
                    SessionBudget(
                        session_id=session_id,
                        max_cost_usd=max_cost_usd or self._default_budget,
                    )
                )
            elif max_cost_usd is not None and max_cost_usd > row.max_cost_usd:
                # Raising a cap mid-session is a deliberate act; silently
                # lowering one would strand work already in flight.
                row.max_cost_usd = max_cost_usd
                row.updated_at = utc_now()

    def check_budget(self, session_id: str, estimated_cost_usd: float = 0.0) -> None:
        """Raise BudgetExceededError if this session cannot afford a call.

        The estimate is deliberately crude — an exact figure needs the
        response, which is what we are deciding whether to request. Its job
        is to stop a session already at 99% from starting a large call.
        """
        with session_scope(self._sessions) as session:
            row = session.get(SessionBudget, session_id)
            if row is None:
                return  # no budget set means unlimited

            if row.spent_usd + estimated_cost_usd > row.max_cost_usd:
                raise BudgetExceededError(
                    f"session {session_id} has spent ${row.spent_usd:.4f} of "
                    f"${row.max_cost_usd:.4f}; this call would exceed it"
                )

    # ---------- recording ----------

    def record(
        self,
        session_id: str,
        purpose: str,
        response: LLMResponse,
        *,
        succeeded: bool = True,
        error: str | None = None,
    ) -> None:
        """Log a call and add its cost to the session total.

        Both writes happen in one transaction: a logged call whose cost was
        not counted would let a session spend past its cap.
        """
        with session_scope(self._sessions) as session:
            session.add(
                LLMCall(
                    session_id=session_id,
                    purpose=purpose,
                    model=response.model,
                    tier=response.tier.value,
                    input_tokens=response.input_tokens,
                    output_tokens=response.output_tokens,
                    cost_usd=response.cost_usd,
                    latency_ms=response.latency_ms,
                    attempts=response.attempts,
                    escalated=response.escalated,
                    succeeded=succeeded,
                    error=error[:1000] if error else None,
                )
            )

            budget = session.get(SessionBudget, session_id)
            if budget is not None:
                budget.spent_usd += response.cost_usd
                budget.call_count += 1
                budget.updated_at = utc_now()

    # ---------- reads ----------

    def spend(self, session_id: str) -> SessionSpend:
        with session_scope(self._sessions) as session:
            budget = session.get(SessionBudget, session_id)
            totals = session.execute(
                select(
                    func.coalesce(func.sum(LLMCall.input_tokens), 0),
                    func.coalesce(func.sum(LLMCall.output_tokens), 0),
                    func.count(LLMCall.id),
                    func.coalesce(func.sum(LLMCall.cost_usd), 0.0),
                ).where(LLMCall.session_id == session_id)
            ).one()

            input_tokens, output_tokens, call_count, summed_cost = totals
            return SessionSpend(
                session_id=session_id,
                max_cost_usd=budget.max_cost_usd if budget else 0.0,
                # Prefer the running total, but fall back to the sum so a
                # session with calls and no budget row still reports honestly.
                spent_usd=budget.spent_usd if budget else float(summed_cost),
                call_count=budget.call_count if budget else int(call_count),
                input_tokens=int(input_tokens),
                output_tokens=int(output_tokens),
            )

    def calls(self, session_id: str, limit: int = 50) -> list[LLMCall]:
        with session_scope(self._sessions) as session:
            return list(
                session.scalars(
                    select(LLMCall)
                    .where(LLMCall.session_id == session_id)
                    .order_by(LLMCall.created_at.desc())
                    .limit(limit)
                ).all()
            )
