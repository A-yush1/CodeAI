"""Per-repository runtime state, loaded once and shared by every request.

To answer a question about a repository the agent needs its checkout on
disk, its call graph, its BM25 index, a retriever over its vector
collection, and a citation verifier. Building those takes a second or two —
crawl, parse, build the graph, load the index — which is fine once and
unacceptable per request. So they are built on first use, kept in a small
LRU cache, and shared.

Two concurrency problems come with any shared cache, and both are handled.

**Stampede.** Ten requests arrive for a repository that is not loaded yet.
A naive cache sees ten misses and loads it ten times in parallel. Here each
repository has its own load lock: the first request loads, the other nine
wait on that lock and then find it loaded. Per key, not global, so loading
one repository never blocks requests for another.

**Staleness.** A re-ingest moves the repository to a new commit. A cached
workspace from the old commit would verify citations against old files.
Each lookup compares the cached commit with the catalog's; a mismatch is a
miss. The ingest job also invalidates explicitly, but the commit check
means correctness never depends on remembering to.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from codeai.agent.tools import ToolContext
from codeai.agent.verification import CitationVerifier
from codeai.codegraph import build_call_graph
from codeai.domain import CallGraph
from codeai.domain.errors import RepositoryNotFoundError, RepositoryNotReadyError
from codeai.indexing.embedder import TextEmbedder
from codeai.indexing.vector_store import VectorStore, collection_name_for
from codeai.ingestion.crawler import RepositoryCrawler
from codeai.persistence.catalog import RepositoryCatalog
from codeai.retrieval.bm25 import BM25Index, bm25_path_for
from codeai.retrieval.hybrid import HybridRetriever, RetrievalConfig
from codeai.retrieval.reranker import Reranker

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class RepoWorkspace:
    repo_id: str
    commit_sha: str | None
    root: Path
    collection: str
    graph: CallGraph
    retriever: HybridRetriever
    tool_context: ToolContext
    verifier: CitationVerifier
    loaded_at: float = field(default_factory=time.time)
    load_seconds: float = 0.0


class WorkspaceCache:
    """LRU cache of RepoWorkspace, safe under concurrent requests."""

    def __init__(
        self,
        *,
        catalog: RepositoryCatalog,
        crawler: RepositoryCrawler,
        embedder: TextEmbedder,
        vector_store: VectorStore,
        bm25_dir: Path,
        reranker_factory: Callable[[], Reranker | None] = lambda: None,
        retrieval_config: RetrievalConfig | None = None,
        max_entries: int = 4,
    ) -> None:
        self._catalog = catalog
        self._crawler = crawler
        self._embedder = embedder
        self._vector_store = vector_store
        self._bm25_dir = Path(bm25_dir)
        self._reranker_factory = reranker_factory
        self._retrieval_config = retrieval_config or RetrievalConfig()
        self._max = max_entries

        self._entries: OrderedDict[str, RepoWorkspace] = OrderedDict()
        self._lock = threading.Lock()  # guards _entries and _load_locks
        self._load_locks: dict[str, threading.Lock] = {}
        self.loads = 0  # how many times a workspace was actually built

    def get(self, repo_id: str) -> RepoWorkspace:
        record = self._catalog.get(repo_id)
        if record is None:
            raise RepositoryNotFoundError(f"repository {repo_id} has not been ingested")
        if record.status != "ready":
            raise RepositoryNotReadyError(repo_id, record.status)

        cached = self._fresh(repo_id, record.commit_sha)
        if cached is not None:
            return cached

        with self._lock:
            load_lock = self._load_locks.setdefault(repo_id, threading.Lock())

        with load_lock:
            # Whoever held the lock before us may have just loaded it.
            cached = self._fresh(repo_id, record.commit_sha)
            if cached is not None:
                return cached

            source = record.local_path or record.source_url
            workspace = self._load(repo_id, source, record.commit_sha)
            with self._lock:
                self._entries[repo_id] = workspace
                self._entries.move_to_end(repo_id)
                while len(self._entries) > self._max:
                    evicted, _ = self._entries.popitem(last=False)
                    logger.info("evicted workspace %s", evicted)
            return workspace

    def peek(self, repo_id: str) -> RepoWorkspace | None:
        """The cached workspace if present and current, without loading."""
        record = self._catalog.get(repo_id)
        if record is None or record.status != "ready":
            return None
        return self._fresh(repo_id, record.commit_sha)

    def invalidate(self, repo_id: str) -> None:
        with self._lock:
            if self._entries.pop(repo_id, None) is not None:
                logger.info("invalidated workspace %s", repo_id)

    def stats(self) -> dict[str, object]:
        with self._lock:
            return {"cached": list(self._entries), "capacity": self._max, "loads": self.loads}

    # ---------- internals ----------

    def _fresh(self, repo_id: str, commit_sha: str | None) -> RepoWorkspace | None:
        with self._lock:
            entry = self._entries.get(repo_id)
            if entry is None:
                return None
            if entry.commit_sha != commit_sha:
                # Re-ingested since this was built: never serve it.
                del self._entries[repo_id]
                return None
            self._entries.move_to_end(repo_id)
            return entry

    def _load(self, repo_id: str, source: str | None, commit_sha: str | None) -> RepoWorkspace:
        if not source:
            raise RepositoryNotReadyError(repo_id, "missing its source location")
        started = time.perf_counter()

        # refresh=False: the checkout as it was indexed, never a newer fetch.
        snapshot = self._crawler.crawl(source, refresh=False)
        if commit_sha and snapshot.commit_sha and snapshot.commit_sha != commit_sha:
            logger.warning(
                "%s checkout is at %s but the index is at %s; citations may drift",
                repo_id,
                snapshot.commit_sha[:12],
                commit_sha[:12],
            )

        graph, _ = build_call_graph(snapshot)
        bm25_file = bm25_path_for(repo_id, self._bm25_dir)
        bm25 = BM25Index.load(bm25_file) if bm25_file.exists() else None
        collection = collection_name_for(repo_id)
        root = Path(snapshot.root_path)

        retriever = HybridRetriever(
            embedder=self._embedder,
            vector_store=self._vector_store,
            bm25=bm25,
            reranker=self._reranker_factory(),
            config=self._retrieval_config,
        )
        workspace = RepoWorkspace(
            repo_id=repo_id,
            commit_sha=commit_sha,
            root=root,
            collection=collection,
            graph=graph,
            retriever=retriever,
            tool_context=ToolContext(
                collection=collection,
                repo_root=root,
                retriever=retriever,
                call_graph=graph,
                repo_url=snapshot.source_url,
                commit_sha=snapshot.commit_sha,
            ),
            verifier=CitationVerifier(root, graph),
            load_seconds=time.perf_counter() - started,
        )
        self.loads += 1
        logger.info(
            "loaded workspace %s: %d symbols, bm25=%s, in %.2fs",
            repo_id,
            graph.symbol_count,
            "yes" if bm25 else "no",
            workspace.load_seconds,
        )
        return workspace
