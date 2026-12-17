"""Vector storage and search, backed by Qdrant.

The retrieval layer depends on the VectorStore protocol, not on Qdrant
directly, so tests can substitute an in-memory implementation and run with
no server present.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import threading
import urllib.request
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar, runtime_checkable

from qdrant_client import QdrantClient, models

from codeai.domain import Chunk, ChunkKind, SourceLocation

logger = logging.getLogger(__name__)

UPSERT_BATCH_SIZE = 256

F = TypeVar("F", bound=Callable[..., Any])


def _serialised(method: F) -> F:
    """Run the method under the store's lock (a no-op lock for a server)."""

    @functools.wraps(method)
    def wrapper(self: QdrantVectorStore, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            return method(self, *args, **kwargs)

    return wrapper  # type: ignore[return-value]


@dataclass(frozen=True, slots=True)
class VectorHit:
    """One search result: the stored chunk plus its similarity score."""

    chunk: Chunk
    score: float  # cosine similarity; 0..1 for normalised vectors


@runtime_checkable
class VectorStore(Protocol):
    """What the retrieval layer needs. Qdrant is one implementation."""

    def ensure_collection(self, name: str, dimension: int) -> None: ...

    def upsert(self, name: str, chunks: list[Chunk], vectors: list[list[float]]) -> int: ...

    def search(
        self,
        name: str,
        vector: list[float],
        limit: int = 20,
        file_path: str | None = None,
        kinds: list[ChunkKind] | None = None,
    ) -> list[VectorHit]: ...

    def get_by_ids(self, name: str, ids: list[str]) -> dict[str, Chunk]: ...

    def count(self, name: str) -> int: ...

    def delete_collection(self, name: str) -> None: ...


class QdrantVectorStore:
    """Qdrant-backed implementation of VectorStore.

    Pass a URL for a running server, or location=":memory:" for an embedded
    instance (useful in tests and demos with no Docker available).
    """

    def __init__(
        self,
        url: str | None = "http://localhost:6333",
        location: str | None = None,
        timeout: int = 60,
    ) -> None:
        self._url = None if location is not None else (url or "").rstrip("/")
        if location is not None:
            self._client = QdrantClient(location=location)
            # Embedded mode is plain Python data structures with no locking.
            # Under concurrent writes it corrupts itself — measured: parallel
            # upserts left the payload mask and the deletion mask at
            # different lengths, and every later call on that collection
            # crashed. A server serves each request safely, so only the
            # embedded client gets a lock. RLock, because one public method
            # may call another.
            self._lock: contextlib.AbstractContextManager[Any] = threading.RLock()
        else:
            self._client = QdrantClient(url=url, timeout=timeout)
            self._lock = contextlib.nullcontext()

    # ---------- collection management ----------

    @_serialised
    def ensure_collection(self, name: str, dimension: int) -> None:
        """Create the collection if absent; verify its size if present.

        A dimension mismatch is fatal: vectors from a different model live in
        a different space, so comparing them would be meaningless.
        """
        if self._client.collection_exists(name):
            info = self._client.get_collection(name)
            existing = info.config.params.vectors.size  # type: ignore[union-attr]
            if existing != dimension:
                raise ValueError(
                    f"Collection '{name}' has dimension {existing}, but the "
                    f"embedder produces {dimension}. Delete the collection or "
                    f"change the model."
                )
            return

        logger.info("creating collection '%s' (dim=%d)", name, dimension)
        self._client.create_collection(
            collection_name=name,
            vectors_config=models.VectorParams(
                size=dimension,
                # COSINE over already-normalised vectors reduces to a dot
                # product, the cheapest comparison available.
                distance=models.Distance.COSINE,
            ),
            hnsw_config=models.HnswConfigDiff(
                m=16,  # neighbours per node: recall vs memory
                ef_construct=100,  # build-time search effort: quality vs speed
            ),
        )

        # Payload indexes make filtered search fast. Only the fields actually
        # filtered on, since each index costs memory and write throughput.
        # Embedded (local) Qdrant ignores them and warns, which is harmless.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            for field, schema in (
                ("file_path", models.PayloadSchemaType.KEYWORD),
                ("kind", models.PayloadSchemaType.KEYWORD),
            ):
                self._client.create_payload_index(
                    collection_name=name, field_name=field, field_schema=schema
                )

    @_serialised
    def delete_collection(self, name: str) -> None:
        if self._client.collection_exists(name):
            self._client.delete_collection(name)
            logger.info("deleted collection '%s'", name)

    def ping(self, timeout: float = 2.0) -> bool:
        """Is the server able to serve? Answers within `timeout`, always.

        A readiness check must fail fast. The first version called the
        client, which inherits the client's 60-second timeout; with Qdrant
        frozen (accepting connections, never answering) `/ready` hung
        instead of returning 503, and each hung probe held a server thread.
        Probes arrive every few seconds, so enough of them would exhaust the
        thread pool and take the whole API down — the health check becoming
        the outage. Qdrant's own `/readyz` endpoint, with a short deadline,
        answers the question without that risk.

        Not serialised: in embedded mode there is nothing to reach.
        """
        if self._url is None:
            return True
        request = urllib.request.Request(f"{self._url}/readyz")  # noqa: S310 - fixed host
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            return bool(response.status == 200)

    @_serialised
    def count(self, name: str) -> int:
        if not self._client.collection_exists(name):
            return 0
        return self._client.count(name, exact=True).count

    # ---------- writing ----------

    @_serialised
    def upsert(self, name: str, chunks: list[Chunk], vectors: list[list[float]]) -> int:
        if len(chunks) != len(vectors):
            raise ValueError(f"chunk/vector count mismatch: {len(chunks)} vs {len(vectors)}")
        if not chunks:
            return 0

        points = [
            models.PointStruct(
                id=chunk.id,  # deterministic, so re-ingest replaces in place
                vector=vector,
                payload=_to_payload(chunk),
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]

        # Batched: one huge request risks timeouts and memory spikes on both
        # sides, and partial progress survives a mid-run failure.
        for start in range(0, len(points), UPSERT_BATCH_SIZE):
            self._client.upsert(
                collection_name=name,
                points=points[start : start + UPSERT_BATCH_SIZE],
                # Block until written, so a search issued immediately after
                # ingestion cannot miss data.
                wait=True,
            )

        logger.info("upserted %d points into '%s'", len(points), name)
        return len(points)

    @_serialised
    def delete_by_ids(self, name: str, ids: list[str]) -> None:
        """Remove specific points, e.g. chunks of functions that were deleted."""
        if not ids:
            return
        self._client.delete(
            collection_name=name,
            points_selector=models.PointIdsList(points=ids),  # type: ignore[arg-type]
            wait=True,
        )

    # ---------- searching ----------

    @_serialised
    def search(
        self,
        name: str,
        vector: list[float],
        limit: int = 20,
        file_path: str | None = None,
        kinds: list[ChunkKind] | None = None,
    ) -> list[VectorHit]:
        if not self._client.collection_exists(name):
            return []

        conditions: list[models.FieldCondition] = []
        if file_path:
            conditions.append(
                models.FieldCondition(key="file_path", match=models.MatchValue(value=file_path))
            )
        if kinds:
            conditions.append(
                models.FieldCondition(
                    key="kind",
                    match=models.MatchAny(any=[k.value for k in kinds]),
                )
            )

        response = self._client.query_points(
            collection_name=name,
            query=vector,
            limit=limit,
            query_filter=models.Filter(must=conditions) if conditions else None,
            with_payload=True,
            # The payload already carries the content, so returning raw
            # vectors would only waste bandwidth.
            with_vectors=False,
        )

        return [
            VectorHit(chunk=_from_payload(point.payload or {}), score=point.score)
            for point in response.points
        ]

    @_serialised
    def get_by_ids(self, name: str, ids: list[str]) -> dict[str, Chunk]:
        """Fetch chunks by id, without any vector comparison.

        Needed because keyword search returns ids while the chunk bodies live
        in the vector store's payloads. Without this, a BM25 hit that vector
        search missed would have to be discarded — which is exactly the case
        hybrid search exists to catch.
        """
        if not ids or not self._client.collection_exists(name):
            return {}

        records = self._client.retrieve(
            collection_name=name,
            ids=list(ids),  # type: ignore[arg-type]
            with_payload=True,
            with_vectors=False,
        )
        chunks = (_from_payload(r.payload or {}) for r in records)
        return {c.id: c for c in chunks}


# ---------- payload mapping ----------
#
# Plain functions, so the storage format lives in one place and the domain
# model stays free of anything Qdrant-specific.


def _to_payload(chunk: Chunk) -> dict[str, Any]:
    """Flatten a chunk for storage.

    Location is flattened rather than nested so file_path and the line
    numbers can be indexed and filtered directly.
    """
    return {
        "repo_id": chunk.repo_id,
        "kind": chunk.kind.value,
        "name": chunk.name,
        "qualified_name": chunk.qualified_name,
        "file_path": chunk.location.file_path,
        "start_line": chunk.location.start_line,
        "end_line": chunk.location.end_line,
        "content": chunk.content,
        "content_hash": chunk.content_hash,
        "signature": chunk.signature,
        "docstring": chunk.docstring,
        "parent_class": chunk.parent_class,
        "language": chunk.language,
    }


def _from_payload(payload: dict[str, Any]) -> Chunk:
    """Rebuild a Chunk from a stored payload.

    Chunk.create() recomputes the ID and content hash from the stored fields,
    so the round trip is self-verifying: a corrupted payload fails validation
    here rather than silently producing a wrong citation.
    """
    return Chunk.create(
        repo_id=payload["repo_id"],
        kind=ChunkKind(payload["kind"]),
        name=payload["name"],
        qualified_name=payload["qualified_name"],
        location=SourceLocation(
            file_path=payload["file_path"],
            start_line=payload["start_line"],
            end_line=payload["end_line"],
        ),
        content=payload["content"],
        signature=payload.get("signature"),
        docstring=payload.get("docstring"),
        parent_class=payload.get("parent_class"),
        language=payload.get("language", "python"),
    )


def collection_name_for(repo_id: str) -> str:
    """Map a repo_id to a valid Qdrant collection name.

    'psf/requests' -> 'repo__psf__requests'
    """
    safe = repo_id.replace("/", "__").replace("-", "_").replace(".", "_")
    return f"repo__{safe}"
