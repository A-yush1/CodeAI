"""Cross-encoder reranking: a slow, precise second pass over few candidates.

The bi-encoder in the indexing layer embeds query and document separately,
so documents can be precomputed and search is fast — but each document is
compressed into a fixed vector before the query is ever seen.

A cross-encoder reads (query, document) together in one forward pass, so
attention can relate specific query words to specific code. Far more
accurate, and far too slow to run over a whole corpus: one pass per pair.

Hence the funnel: hybrid search retrieves ~20 cheaply, the cross-encoder
rescores those 20 precisely, and the top 5 reach the model.
"""

from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING, Protocol

from codeai.domain import Chunk

if TYPE_CHECKING:  # heavy import (torch); kept out of module import time
    from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)

# How much of a chunk the reranker reads. Cross-encoders have a token limit
# covering query and document together, and truncation is silent.
MAX_DOCUMENT_CHARS = 2_000


class Reranker(Protocol):
    """What the retriever needs from a reranker.

    Not @runtime_checkable: isinstance() would call hasattr() on each member,
    and any lazy-loading property would then download a model as a side
    effect of a type check.
    """

    def rerank(
        self, query: str, chunks: list[Chunk], limit: int | None = None
    ) -> list[tuple[Chunk, float]]: ...


class CrossEncoderReranker:
    """sentence-transformers cross-encoder, loaded on first use."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        batch_size: int = 32,
        device: str | None = None,
    ) -> None:
        self._model_name = model_name
        self._batch_size = batch_size
        self._device = device
        self._model: CrossEncoder | None = None
        self._load_lock = threading.Lock()

    @property
    def model(self) -> CrossEncoder:
        # Double-checked locking, as in Embedder.model: one shared instance
        # serves every request, so two first requests must not both load it.
        if self._model is None:
            with self._load_lock:
                if self._model is None:
                    from sentence_transformers import CrossEncoder

                    logger.info("loading cross-encoder: %s", self._model_name)
                    self._model = CrossEncoder(self._model_name, device=self._device)
        return self._model

    def rerank(
        self, query: str, chunks: list[Chunk], limit: int | None = None
    ) -> list[tuple[Chunk, float]]:
        """Rescore candidates against the query, best first."""
        if not chunks:
            return []

        pairs = [(query, _document_text(c)) for c in chunks]
        scores = self.model.predict(pairs, batch_size=self._batch_size)

        ranked = sorted(
            zip(chunks, (float(s) for s in scores), strict=True),
            key=lambda pair: -pair[1],
        )
        return ranked[:limit] if limit is not None else ranked


class IdentityReranker:
    """Keeps the incoming order. Used when reranking is disabled or offline.

    Scores descend from 1.0 so downstream code that sorts by score or applies
    a threshold still behaves sensibly.
    """

    def rerank(
        self, query: str, chunks: list[Chunk], limit: int | None = None
    ) -> list[tuple[Chunk, float]]:
        scored = [(c, 1.0 - i * 1e-6) for i, c in enumerate(chunks)]
        return scored[:limit] if limit is not None else scored


def _document_text(chunk: Chunk) -> str:
    """What the cross-encoder reads for a chunk.

    Same structural framing as the embedder, truncated to the model's budget
    so the header is never the part that gets cut.
    """
    return chunk.embedding_text()[:MAX_DOCUMENT_CHARS]
