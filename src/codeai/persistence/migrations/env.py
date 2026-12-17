"""Alembic environment: how migrations find the database and the models.

Two ways in. The application calls `upgrade_database(engine)`, which hands
over a live connection through `config.attributes`. The `alembic` command
line (for writing a new migration) has no connection, so one is built from
the URL in alembic.ini.
"""

from __future__ import annotations

from alembic import context
from sqlalchemy import engine_from_config, pool

from codeai.persistence.models import Base

config = context.config
target_metadata = Base.metadata


def _run(connection) -> None:  # type: ignore[no-untyped-def]
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        # SQLite cannot ALTER most things in place (drop a column, change a
        # type). Batch mode rebuilds the table — create new, copy rows,
        # swap — so the same migration runs on SQLite and on Postgres.
        render_as_batch=True,
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()


connection = config.attributes.get("connection")
if connection is not None:
    _run(connection)
else:
    engine = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    with engine.connect() as conn:
        _run(conn)
