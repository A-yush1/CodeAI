"""The repository catalog: what is indexed, at which commit, and from which files.

Every database access for ingestion state goes through this class. That is
the repository pattern: the pipeline asks for "the files I last ingested"
rather than writing SQL, so the storage choice stays swappable and the
pipeline stays testable.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from sqlalchemy import delete, select
from sqlalchemy.orm import Session, sessionmaker

from codeai.persistence.database import session_scope
from codeai.persistence.models import IngestedFile, IngestStatus, Repository, utc_now

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class FileRecord:
    """What we know about a file from the last ingest."""

    path: str
    content_hash: str
    chunk_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RepositoryRecord:
    """A repository's catalog entry, detached from the ORM session.

    Returned instead of the ORM object so callers cannot accidentally depend
    on a live session or trigger lazy loads after it closes.
    """

    repo_id: str
    source_url: str | None
    kind: str
    local_path: str | None
    commit_sha: str | None
    status: str
    file_count: int
    chunk_count: int
    symbol_count: int
    edge_count: int
    last_error: str | None = None
    last_ingest_seconds: float | None = None


class RepositoryCatalog:
    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._sessions = session_factory

    # ---------- reads ----------

    def get(self, repo_id: str) -> RepositoryRecord | None:
        with session_scope(self._sessions) as session:
            row = session.get(Repository, repo_id)
            return _to_record(row) if row else None

    def list_all(self) -> list[RepositoryRecord]:
        with session_scope(self._sessions) as session:
            rows = session.scalars(select(Repository).order_by(Repository.updated_at.desc())).all()
            return [_to_record(r) for r in rows]

    def file_records(self, repo_id: str) -> dict[str, FileRecord]:
        """Every file from the last ingest, keyed by path.

        This is the input to change detection: comparing these hashes against
        a fresh crawl says exactly which files need re-embedding.
        """
        with session_scope(self._sessions) as session:
            rows = session.scalars(
                select(IngestedFile).where(IngestedFile.repo_id == repo_id)
            ).all()
            return {
                row.path: FileRecord(
                    path=row.path,
                    content_hash=row.content_hash,
                    chunk_ids=tuple(row.chunk_ids or ()),
                )
                for row in rows
            }

    # ---------- writes ----------

    def begin_ingest(
        self,
        *,
        repo_id: str,
        source_url: str | None,
        kind: str,
        local_path: str | None,
    ) -> None:
        """Mark a repository as being ingested right now.

        Writing RUNNING before any work starts is what makes a crash visible:
        a row left in RUNNING means the process died mid-ingest, which is
        otherwise indistinguishable from a repo that was never ingested.
        """
        with session_scope(self._sessions) as session:
            row = session.get(Repository, repo_id)
            if row is None:
                row = Repository(repo_id=repo_id)
                session.add(row)

            row.source_url = source_url
            row.kind = kind
            row.local_path = local_path
            row.status = IngestStatus.RUNNING.value
            row.last_error = None
            row.updated_at = utc_now()

    def complete_ingest(
        self,
        *,
        repo_id: str,
        commit_sha: str | None,
        file_records: list[FileRecord],
        chunk_count: int,
        symbol_count: int,
        edge_count: int,
        elapsed_seconds: float,
    ) -> None:
        """Record a successful ingest and replace the file manifest."""
        with session_scope(self._sessions) as session:
            row = session.get(Repository, repo_id)
            if row is None:
                raise ValueError(f"begin_ingest was never called for {repo_id}")

            row.commit_sha = commit_sha
            row.status = IngestStatus.READY.value
            row.file_count = len(file_records)
            row.chunk_count = chunk_count
            row.symbol_count = symbol_count
            row.edge_count = edge_count
            row.last_error = None
            row.last_ingest_seconds = elapsed_seconds
            row.updated_at = utc_now()

            # Replace wholesale rather than merging row by row. The manifest
            # must end up matching the crawl exactly, and a deleted file has
            # to disappear from it — a per-row upsert would leave it behind.
            session.execute(delete(IngestedFile).where(IngestedFile.repo_id == repo_id))
            session.add_all(
                IngestedFile(
                    repo_id=repo_id,
                    path=record.path,
                    content_hash=record.content_hash,
                    chunk_ids=list(record.chunk_ids),
                )
                for record in file_records
            )

    def fail_ingest(self, repo_id: str, error: str) -> None:
        with session_scope(self._sessions) as session:
            row = session.get(Repository, repo_id)
            if row is None:
                return
            row.status = IngestStatus.FAILED.value
            # Truncated: an error message is for a human reading a status
            # page, not a place to store a full traceback.
            row.last_error = error[:2000]
            row.updated_at = utc_now()

    def delete(self, repo_id: str) -> bool:
        """Remove a repository and its file manifest. Returns whether it existed."""
        with session_scope(self._sessions) as session:
            row = session.get(Repository, repo_id)
            if row is None:
                return False
            session.delete(row)  # cascade removes ingested_files
            return True


def _to_record(row: Repository) -> RepositoryRecord:
    return RepositoryRecord(
        repo_id=row.repo_id,
        source_url=row.source_url,
        kind=row.kind,
        local_path=row.local_path,
        commit_sha=row.commit_sha,
        status=row.status,
        file_count=row.file_count,
        chunk_count=row.chunk_count,
        symbol_count=row.symbol_count,
        edge_count=row.edge_count,
        last_error=row.last_error,
        last_ingest_seconds=row.last_ingest_seconds,
    )
