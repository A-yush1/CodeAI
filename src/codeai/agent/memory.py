"""Conversation memory: what was already asked and answered in a session.

A follow-up like "what calls it?" only makes sense against the previous
turn. Prior turns are replayed into the prompt as a compact summary rather
than a full transcript: tool results can run to thousands of characters and
add little the answer did not already capture.
"""

from __future__ import annotations

import logging

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from codeai.llm.models import Message
from codeai.persistence.database import session_scope
from codeai.persistence.models import ConversationTurn

logger = logging.getLogger(__name__)

# How many prior turns are replayed. Each costs input tokens on every
# subsequent call, and a question rarely depends on more than the last few.
DEFAULT_HISTORY_TURNS = 3
# Prior answers are trimmed: enough to establish what was found, not the
# whole thing again.
MAX_REPLAYED_ANSWER_CHARS = 600


class ConversationMemory:
    """Stores and replays the question/answer history of a session."""

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        history_turns: int = DEFAULT_HISTORY_TURNS,
    ) -> None:
        self._sessions = session_factory
        self._history_turns = history_turns

    def record(
        self,
        *,
        session_id: str,
        repo_id: str,
        question: str,
        answer: str,
        tools_used: list[str],
        citations_valid: int = 0,
        citations_invalid: int = 0,
        cost_usd: float = 0.0,
    ) -> None:
        with session_scope(self._sessions) as session:
            session.add(
                ConversationTurn(
                    session_id=session_id,
                    repo_id=repo_id,
                    question=question,
                    answer=answer,
                    tools_used=tools_used,
                    citations_valid=citations_valid,
                    citations_invalid=citations_invalid,
                    cost_usd=cost_usd,
                )
            )

    def history(self, session_id: str) -> list[ConversationTurn]:
        """The most recent turns, oldest first."""
        with session_scope(self._sessions) as session:
            rows = session.scalars(
                select(ConversationTurn)
                .where(ConversationTurn.session_id == session_id)
                .order_by(ConversationTurn.created_at.desc())
                .limit(self._history_turns)
            ).all()
            # Queried newest-first to get the *latest* N, then reversed so
            # the conversation reads in the order it happened.
            return list(reversed(rows))

    def as_messages(self, session_id: str) -> list[Message]:
        """Prior turns as conversation messages to prepend to a new question."""
        messages: list[Message] = []
        for turn in self.history(session_id):
            messages.append(Message(role="user", content=turn.question))
            answer = turn.answer[:MAX_REPLAYED_ANSWER_CHARS]
            if len(turn.answer) > MAX_REPLAYED_ANSWER_CHARS:
                answer += " ..."
            messages.append(Message(role="assistant", content=answer))
        return messages

    def clear(self, session_id: str) -> int:
        with session_scope(self._sessions) as session:
            rows = session.scalars(
                select(ConversationTurn).where(ConversationTurn.session_id == session_id)
            ).all()
            for row in rows:
                session.delete(row)
            return len(rows)
