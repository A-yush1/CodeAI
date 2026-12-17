"""Remembering which webhook deliveries have already been accepted.

`record` inserts and lets the primary key decide. Checking first ("is this
id in the table?") and inserting second has a gap two concurrent
redeliveries can both pass through; an insert that fails on a duplicate
key has no gap, because the database performs the check and the write as
one step.
"""

from __future__ import annotations

from sqlalchemy import delete, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from codeai.persistence.database import session_scope
from codeai.persistence.models import WebhookDelivery


class WebhookDeliveryLog:
    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._sessions = session_factory

    def record(self, delivery_id: str, *, event: str, action: str | None, repo: str | None) -> bool:
        """True if this delivery is new; False if it was already accepted."""
        try:
            with session_scope(self._sessions) as session:
                session.add(
                    WebhookDelivery(delivery_id=delivery_id, event=event, action=action, repo=repo)
                )
            return True
        except IntegrityError:
            return False

    def attach_job(self, delivery_id: str, job_id: str) -> None:
        with session_scope(self._sessions) as session:
            session.execute(
                update(WebhookDelivery)
                .where(WebhookDelivery.delivery_id == delivery_id)
                .values(job_id=job_id)
            )

    def forget(self, delivery_id: str) -> None:
        """Undo a record whose follow-up failed, so a redelivery is not ignored."""
        with session_scope(self._sessions) as session:
            session.execute(
                delete(WebhookDelivery).where(WebhookDelivery.delivery_id == delivery_id)
            )
