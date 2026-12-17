"""Database engine and session management.

SQLite needs two settings that are not its defaults and that matter here:

  WAL journal mode   readers no longer block the writer, so a long ingest
                     does not freeze every query against the catalog
  foreign keys ON    SQLite ships with FK enforcement *disabled*, so the
                     CASCADE on ingested_files silently does nothing until
                     it is switched on per connection
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from codeai.persistence.migrate import upgrade_database

logger = logging.getLogger(__name__)


def create_database_engine(db_path: str | Path, echo: bool = False) -> Engine:
    """Build an engine for a SQLite file, creating tables if absent."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    engine = create_engine(
        f"sqlite:///{path}",
        echo=echo,
        # SQLite connections are bound to the thread that made them. The API
        # layer serves requests from a pool of threads, so this check has to
        # be relaxed; correctness then rests on one session per unit of work.
        connect_args={"check_same_thread": False},
    )

    @event.listens_for(engine, "connect")
    def _configure_connection(dbapi_connection, _record) -> None:  # type: ignore[no-untyped-def]
        cursor = dbapi_connection.cursor()
        # Both settings are per-connection, which is why this runs on every
        # connect rather than once at startup.
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA foreign_keys=ON")
        # Wait rather than failing instantly if another writer holds the lock.
        cursor.execute("PRAGMA busy_timeout=5000")
        cursor.close()

    # Migrations, not create_all: create_all never alters a table that
    # already exists, so a new column would silently never reach an existing
    # database. See migrate.py.
    upgrade_database(engine)
    logger.debug("database ready at %s", path)
    return engine


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(
        bind=engine,
        # Objects stay usable after commit. Without this, reading any
        # attribute post-commit triggers a refresh query, and a detached
        # object raises instead.
        expire_on_commit=False,
    )


@contextmanager
def session_scope(factory: sessionmaker[Session]) -> Iterator[Session]:
    """A transaction that commits on success and rolls back on any error.

    Catching BaseException means a Ctrl+C mid-write rolls back too, rather
    than leaving a half-applied transaction holding a lock.
    """
    session = factory()
    try:
        yield session
        session.commit()
    except BaseException:
        session.rollback()
        raise
    finally:
        session.close()
