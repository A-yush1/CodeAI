"""Bring a database's schema up to date, safely, on every startup.

Why migrations at all
---------------------
`Base.metadata.create_all()` creates tables that are missing and does
nothing else. It will never add a column to a table that exists, change a
type, or add an index. So the first time a model gains a field, every
existing database silently keeps the old shape, and the code fails on it at
runtime — in production, on the one database that matters.

Alembic records each schema change as a numbered script, and writes the
number the database has reached into a table of its own (`alembic_version`).
Upgrading runs every script after that number, in order. The schema's
history becomes code: reviewed, versioned, and repeatable on any copy of
the database.

Three cases, all handled here
-----------------------------
    brand-new database        run every migration from the start
    managed database          run the ones it has not seen yet
    legacy database           created by the old create_all() code, so it
                              has tables but no version. Stamp it with the
                              revision its tables match, then upgrade.
                              Rebuilding it would throw its data away.
"""

from __future__ import annotations

import logging
from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from sqlalchemy import Engine, inspect

logger = logging.getLogger(__name__)

MIGRATIONS_DIR = Path(__file__).parent / "migrations"

# The newest revision whose tables a legacy database may already have, keyed
# by a table that revision introduced. Checked newest first.
_LEGACY_MARKERS: tuple[tuple[str, str], ...] = (
    ("jobs", "0002_jobs_and_webhooks"),
    ("repositories", "0001_baseline"),
)


def alembic_config() -> Config:
    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS_DIR))
    return config


def current_revision(engine: Engine) -> str | None:
    with engine.connect() as connection:
        return MigrationContext.configure(connection).get_current_revision()


def upgrade_database(engine: Engine) -> None:
    """Apply every pending migration. Safe to call on every startup."""
    config = alembic_config()

    with engine.begin() as connection:
        config.attributes["connection"] = connection

        tables = set(inspect(connection).get_table_names())
        if "alembic_version" not in tables:
            legacy = next((rev for table, rev in _LEGACY_MARKERS if table in tables), None)
            if legacy is not None:
                logger.info("existing unversioned schema matches %s; stamping it", legacy)
                command.stamp(config, legacy)

        command.upgrade(config, "head")
