"""End-to-end ingestion: crawl, redact, chunk, embed, index, graph, record.

    crawl ──► redact ──► chunk ──► embed ──► Qdrant
                            │
                            ├──► BM25 index
                            └──► call graph
                                      │
                                   catalog (SQLite)

Incremental re-ingestion skips the expensive step, not every step. Chunking
is cheap and deterministic — 0.4s for 795 chunks — so every file is always
re-chunked, which keeps the BM25 index and call graph correct without any
incremental bookkeeping. Embedding is 50x more expensive, so only chunks
from files whose content hash changed are sent to the model.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from codeai.codegraph import build_call_graph
from codeai.domain import CallGraph, Chunk, RepoSnapshot
from codeai.indexing.embedder import TextEmbedder
from codeai.indexing.vector_store import VectorStore, collection_name_for
from codeai.ingestion.chunker import ChunkerConfig, PythonChunker
from codeai.ingestion.crawler import RepositoryCrawler
from codeai.ingestion.secrets import SecretRedactor
from codeai.ingestion.source import parse_repo_source
from codeai.persistence.catalog import FileRecord, RepositoryCatalog
from codeai.retrieval.bm25 import BM25Index, bm25_path_for

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _Decision:
    """What to do with a repository whose catalog entry already exists."""

    skip: bool  # nothing changed and the store agrees; do nothing
    force_full: bool  # the manifest is untrustworthy; re-embed everything


@dataclass(frozen=True, slots=True)
class IngestionResult:
    """What one ingest run did. Every number is reported, not summarised."""

    repo_id: str
    commit_sha: str | None
    skipped: bool  # nothing changed; no work was done
    files_total: int = 0
    files_changed: int = 0
    files_removed: int = 0
    chunks_total: int = 0
    chunks_embedded: int = 0  # only changed files
    chunks_deleted: int = 0  # points for code that no longer exists
    secrets_redacted: int = 0
    # Files that could not be chunked. Skipped, reported, and not recorded
    # in the catalog, so the next ingest tries them again.
    files_failed: int = 0
    symbols: int = 0
    edges: int = 0
    elapsed_seconds: float = 0.0
    stage_seconds: dict[str, float] = field(default_factory=dict)


class IngestionPipeline:
    """Runs a repository through every index it feeds.

    Dependencies are injected so the whole pipeline can run against an
    in-memory vector store and a deterministic embedder, with no server and
    no model download.
    """

    def __init__(
        self,
        *,
        crawler: RepositoryCrawler,
        embedder: TextEmbedder,
        vector_store: VectorStore,
        catalog: RepositoryCatalog,
        bm25_dir: Path,
        chunker_config: ChunkerConfig | None = None,
    ) -> None:
        self._crawler = crawler
        self._embedder = embedder
        self._vector_store = vector_store
        self._catalog = catalog
        self._bm25_dir = bm25_dir
        self._redactor = SecretRedactor()
        self._chunker = PythonChunker(chunker_config)

    def ingest(
        self,
        source: str,
        *,
        force: bool = False,
        on_stage: Callable[[str], None] | None = None,
    ) -> IngestionResult:
        """Run a repository through every index.

        `on_stage` is called with each stage's name as it begins. The
        pipeline does not know or care who is listening; the job worker
        uses it to report progress and to check for cancellation, and the
        CLI passes nothing. Keeping it a plain callback is what stops the
        pipeline from depending on the queue.
        """
        started = time.perf_counter()
        stages: dict[str, float] = {}
        report = on_stage or _ignore

        # Identify the repository before doing anything that can fail or take
        # time. parse_repo_source is pure and offline, so the RUNNING row is
        # written first — a clone that fails then leaves a FAILED row with the
        # reason, instead of no record at all.
        ref = parse_repo_source(source)
        repo_id = ref.repo_id
        collection = collection_name_for(repo_id)

        previous = self._catalog.get(repo_id)
        self._catalog.begin_ingest(
            repo_id=repo_id,
            source_url=ref.clone_url,
            kind=ref.kind.value,
            local_path=str(ref.local_path) if ref.local_path else None,
        )

        try:
            snapshot = _timed(stages, "crawl", lambda: self._crawler.crawl(source), report)
            decision = self._decide(previous, snapshot, collection)
            # An explicit force, or a store that disagrees with the catalog,
            # both mean "treat every file as changed".
            full_rebuild = force or decision.force_full

            if not force and decision.skip:
                logger.info("%s unchanged at %s; skipping", repo_id, snapshot.commit_sha)
                self._catalog.complete_ingest(
                    repo_id=repo_id,
                    commit_sha=snapshot.commit_sha,
                    file_records=list(self._catalog.file_records(repo_id).values()),
                    chunk_count=previous.chunk_count if previous else 0,
                    symbol_count=previous.symbol_count if previous else 0,
                    edge_count=previous.edge_count if previous else 0,
                    elapsed_seconds=time.perf_counter() - started,
                )
                return IngestionResult(
                    repo_id=repo_id,
                    commit_sha=snapshot.commit_sha,
                    skipped=True,
                    files_total=snapshot.file_count,
                    chunks_total=previous.chunk_count if previous else 0,
                    elapsed_seconds=time.perf_counter() - started,
                )

            return self._run(snapshot, collection, stages, full_rebuild, started, report)

        except Exception as exc:
            self._catalog.fail_ingest(repo_id, f"{type(exc).__name__}: {exc}")
            raise

    # ---------- stages ----------

    def _run(
        self,
        snapshot: RepoSnapshot,
        collection: str,
        stages: dict[str, float],
        force: bool,
        started: float,
        report: Callable[[str], None] = lambda _stage: None,
    ) -> IngestionResult:
        repo_id = snapshot.repo_id
        previous_files = {} if force else self._catalog.file_records(repo_id)

        # --- redact and chunk every file ---
        # Always, not just changed ones: BM25 and the call graph are global
        # structures rebuilt from the full chunk set, and chunking is cheap.
        chunks_by_path: dict[str, list[Chunk]] = {}
        hashes: dict[str, str] = {}
        secrets = 0
        failed: list[str] = []

        def _chunk_all() -> None:
            nonlocal secrets
            for source_file in snapshot.files:
                # One file's failure is that file's problem. A 1,500-file
                # repository must not fail to ingest because a single file
                # contains something the chunker did not anticipate — which,
                # across every Python codebase ever written, some file will.
                try:
                    clean, findings = self._redactor.redact_file(source_file)
                    file_chunks = self._chunker.chunk(clean, repo_id)
                except Exception as exc:  # noqa: BLE001 - isolated and reported
                    logger.warning("skipping %s: %s: %s", source_file.path, type(exc).__name__, exc)
                    failed.append(source_file.path)
                    continue
                secrets += len(findings)
                # Hash the *redacted* text: that is what gets indexed, so a
                # change in a secret's value should count as a change.
                hashes[clean.path] = clean.content_hash
                chunks_by_path[clean.path] = file_chunks

        _timed(stages, "chunk", _chunk_all, report)

        all_chunks = [c for chunks in chunks_by_path.values() for c in chunks]

        # --- work out what actually changed ---
        changed_paths = {
            path
            for path, content_hash in hashes.items()
            if path not in previous_files or previous_files[path].content_hash != content_hash
        }
        removed_paths = set(previous_files) - set(hashes)

        # --- embed and upsert only the changed files' chunks ---
        changed_chunks = [chunk for path in sorted(changed_paths) for chunk in chunks_by_path[path]]

        def _embed_and_store() -> None:
            self._vector_store.ensure_collection(collection, self._embedder.dimension)
            if changed_chunks:
                vectors = self._embedder.embed_chunks(changed_chunks)
                self._vector_store.upsert(collection, changed_chunks, vectors)

        _timed(stages, "embed", _embed_and_store, report)

        # --- delete points for code that no longer exists ---
        # A chunk id is stable across edits, so an id that was produced last
        # time and is not produced now means that function was deleted or
        # renamed. Upserts alone would leave it in the index forever.
        live_ids = {chunk.id for chunk in all_chunks}
        stale_ids = sorted(
            chunk_id
            for record in previous_files.values()
            for chunk_id in record.chunk_ids
            if chunk_id not in live_ids
        )
        if stale_ids and hasattr(self._vector_store, "delete_by_ids"):
            self._vector_store.delete_by_ids(collection, stale_ids)  # type: ignore[attr-defined]
            logger.info("deleted %d stale points from %s", len(stale_ids), collection)

        # --- rebuild the global indexes ---
        def _build_bm25() -> BM25Index:
            index = BM25Index.build(all_chunks)
            index.save(bm25_path_for(repo_id, self._bm25_dir))
            return index

        _timed(stages, "bm25", _build_bm25, report)

        graph: CallGraph
        graph, _ = _timed(stages, "callgraph", lambda: build_call_graph(snapshot), report)

        # --- record what happened ---
        file_records = [
            FileRecord(
                path=path,
                content_hash=hashes[path],
                chunk_ids=tuple(c.id for c in chunks_by_path[path]),
            )
            for path in sorted(hashes)
        ]
        elapsed = time.perf_counter() - started

        self._catalog.complete_ingest(
            repo_id=repo_id,
            commit_sha=snapshot.commit_sha,
            file_records=file_records,
            chunk_count=len(all_chunks),
            symbol_count=graph.symbol_count,
            edge_count=graph.edge_count,
            elapsed_seconds=elapsed,
        )

        logger.info(
            "ingested %s: %d files (%d changed, %d removed), %d chunks "
            "(%d embedded, %d deleted) in %.1fs",
            repo_id,
            len(hashes),
            len(changed_paths),
            len(removed_paths),
            len(all_chunks),
            len(changed_chunks),
            len(stale_ids),
            elapsed,
        )

        return IngestionResult(
            repo_id=repo_id,
            commit_sha=snapshot.commit_sha,
            skipped=False,
            files_total=len(hashes),
            files_changed=len(changed_paths),
            files_removed=len(removed_paths),
            chunks_total=len(all_chunks),
            chunks_embedded=len(changed_chunks),
            chunks_deleted=len(stale_ids),
            secrets_redacted=secrets,
            files_failed=len(failed),
            symbols=graph.symbol_count,
            edges=graph.edge_count,
            elapsed_seconds=elapsed,
            stage_seconds=stages,
        )

    # ---------- helpers ----------

    def _decide(self, previous: object, snapshot: RepoSnapshot, collection: str) -> _Decision:
        """Decide whether to skip, do incremental work, or rebuild everything.

        Trusting the commit SHA alone is not enough: the collection may have
        been dropped, or a previous run may have died between upserting and
        recording the manifest. Cross-checking the stored chunk count against
        the live one catches both, and costs a single count query.

        When they disagree, the file hashes in the catalog no longer describe
        what is in the store, so incremental work would embed nothing and
        leave the collection empty. That case must force a full rebuild.
        """
        if previous is None or snapshot.commit_sha is None:
            return _Decision(skip=False, force_full=False)

        record = previous
        if getattr(record, "status", None) != "ready":
            return _Decision(skip=False, force_full=False)

        expected = getattr(record, "chunk_count", 0)
        actual = self._vector_store.count(collection)
        if actual != expected:
            logger.warning(
                "catalog says %d chunks but %s holds %d; rebuilding from scratch",
                expected,
                collection,
                actual,
            )
            # The manifest cannot be trusted, so every file counts as changed.
            return _Decision(skip=False, force_full=True)

        if getattr(record, "commit_sha", None) != snapshot.commit_sha:
            return _Decision(skip=False, force_full=False)

        return _Decision(skip=True, force_full=False)


def _ignore(_stage: str) -> None:
    return None


def _timed(stages: dict[str, float], name: str, fn, on_stage=None):  # type: ignore[no-untyped-def]
    """Run a stage, record how long it took, return its value."""
    if on_stage is not None:
        on_stage(name)
    start = time.perf_counter()
    value = fn()
    stages[name] = time.perf_counter() - start
    return value
