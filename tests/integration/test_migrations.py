"""Migrations: they build the schema the models describe, and keep old data."""

from __future__ import annotations

from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.runtime.migration import MigrationContext
from sqlalchemy import create_engine, inspect, text

from codeai.persistence import create_database_engine
from codeai.persistence.migrate import alembic_config, current_revision, upgrade_database
from codeai.persistence.models import Base

HEAD = "0002_jobs_and_webhooks"
MODULE_13_TABLES = {"jobs", "webhook_deliveries"}


def test_models_and_migrations_agree(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """The drift test.

    Change a model without writing a migration and this fails, naming the
    difference — at review time, instead of in production when the code
    reads a column the database does not have.
    """
    engine = create_database_engine(tmp_path / "fresh.db")
    with engine.connect() as connection:
        diff = compare_metadata(MigrationContext.configure(connection), Base.metadata)
    assert diff == [], f"models and migrations disagree: {diff}"
    assert current_revision(engine) == HEAD


def test_upgrading_twice_is_harmless(tmp_path) -> None:  # type: ignore[no-untyped-def]
    engine = create_database_engine(tmp_path / "twice.db")
    upgrade_database(engine)
    assert current_revision(engine) == HEAD


def _legacy_database(path, *, without: set[str]):  # type: ignore[no-untyped-def]
    """What the old create_all() code left behind: tables, no version."""
    engine = create_engine(f"sqlite:///{path}")
    tables = [t for t in Base.metadata.sorted_tables if t.name not in without]
    Base.metadata.create_all(engine, tables=tables)
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO repositories (repo_id, kind, status, file_count, chunk_count,"
                " symbol_count, edge_count, created_at, updated_at)"
                " VALUES ('psf/requests', 'github', 'ready', 36, 757, 665, 451,"
                " '2026-01-01', '2026-01-01')"
            )
        )
    return engine


def test_a_pre_jobs_database_is_upgraded_in_place(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = tmp_path / "module8.db"
    _legacy_database(path, without=MODULE_13_TABLES)

    engine = create_database_engine(path)

    tables = set(inspect(engine).get_table_names())
    assert tables >= MODULE_13_TABLES
    assert current_revision(engine) == HEAD
    with engine.connect() as connection:
        kept = connection.execute(text("SELECT chunk_count FROM repositories")).scalar_one()
    assert kept == 757  # the data survived


def test_a_database_that_already_has_every_table_is_only_stamped(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = tmp_path / "module13.db"
    _legacy_database(path, without=set())
    engine = create_database_engine(path)
    assert current_revision(engine) == HEAD


def test_every_migration_can_be_rolled_back_and_replayed(tmp_path) -> None:  # type: ignore[no-untyped-def]
    engine = create_database_engine(tmp_path / "roundtrip.db")
    config = alembic_config()
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.downgrade(config, "0001_baseline")
        assert not MODULE_13_TABLES & set(inspect(connection).get_table_names())
        command.downgrade(config, "base")
        command.upgrade(config, "head")
    assert current_revision(engine) == HEAD
