"""Baseline: the catalog, LLM accounting and conversation tables.

The schema as it stood before background jobs existed (Modules 8-11).
A database created by the older `create_all` code is stamped at this
revision rather than rebuilt, so its data is kept.

Revision ID: 0001_baseline
Revises:
Create Date: 2026-09-26
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0001_baseline"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "repositories",
        sa.Column("repo_id", sa.String(length=300), nullable=False),
        sa.Column("source_url", sa.String(length=500), nullable=True),
        sa.Column("kind", sa.String(length=20), nullable=False),
        sa.Column("local_path", sa.String(length=1000), nullable=True),
        sa.Column("commit_sha", sa.String(length=40), nullable=True),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column("file_count", sa.Integer(), nullable=False),
        sa.Column("chunk_count", sa.Integer(), nullable=False),
        sa.Column("symbol_count", sa.Integer(), nullable=False),
        sa.Column("edge_count", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_ingest_seconds", sa.Double(), nullable=True),
        sa.PrimaryKeyConstraint("repo_id"),
    )
    with op.batch_alter_table("repositories") as batch:
        batch.create_index("ix_repositories_status", ["status"])

    op.create_table(
        "ingested_files",
        sa.Column("repo_id", sa.String(length=300), nullable=False),
        sa.Column("path", sa.String(length=1000), nullable=False),
        sa.Column("content_hash", sa.String(length=32), nullable=False),
        sa.Column("chunk_ids", sa.JSON(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["repo_id"], ["repositories.repo_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("repo_id", "path"),
    )
    with op.batch_alter_table("ingested_files") as batch:
        batch.create_index("ix_ingested_files_repo_hash", ["repo_id", "content_hash"])

    op.create_table(
        "llm_calls",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("session_id", sa.String(length=100), nullable=False),
        sa.Column("purpose", sa.String(length=60), nullable=False),
        sa.Column("model", sa.String(length=80), nullable=False),
        sa.Column("tier", sa.String(length=10), nullable=False),
        sa.Column("input_tokens", sa.Integer(), nullable=False),
        sa.Column("output_tokens", sa.Integer(), nullable=False),
        sa.Column("cost_usd", sa.Double(), nullable=False),
        sa.Column("latency_ms", sa.Double(), nullable=False),
        sa.Column("attempts", sa.Integer(), nullable=False),
        sa.Column("escalated", sa.Boolean(), nullable=False),
        sa.Column("succeeded", sa.Boolean(), nullable=False),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    with op.batch_alter_table("llm_calls") as batch:
        batch.create_index("ix_llm_calls_created_at", ["created_at"])
        batch.create_index("ix_llm_calls_session_id", ["session_id"])
        batch.create_index("ix_llm_calls_session_time", ["session_id", "created_at"])

    op.create_table(
        "session_budgets",
        sa.Column("session_id", sa.String(length=100), nullable=False),
        sa.Column("max_cost_usd", sa.Double(), nullable=False),
        sa.Column("spent_usd", sa.Double(), nullable=False),
        sa.Column("call_count", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("session_id"),
    )

    op.create_table(
        "conversation_turns",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("session_id", sa.String(length=100), nullable=False),
        sa.Column("repo_id", sa.String(length=300), nullable=False),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column("answer", sa.Text(), nullable=False),
        sa.Column("tools_used", sa.JSON(), nullable=False),
        sa.Column("citations_valid", sa.Integer(), nullable=False),
        sa.Column("citations_invalid", sa.Integer(), nullable=False),
        sa.Column("cost_usd", sa.Double(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    with op.batch_alter_table("conversation_turns") as batch:
        batch.create_index("ix_conversation_turns_session_id", ["session_id"])
        batch.create_index("ix_turns_session_time", ["session_id", "created_at"])


def downgrade() -> None:
    op.drop_table("conversation_turns")
    op.drop_table("session_budgets")
    op.drop_table("llm_calls")
    op.drop_table("ingested_files")
    op.drop_table("repositories")
