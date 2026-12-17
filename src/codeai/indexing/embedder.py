"""Turn text into dense vectors using a local sentence-transformers model.

Two entry points, deliberately separate: BGE models were trained with an
instruction prefix on queries and none on documents, and using the wrong one
degrades retrieval silently, with no error to notice.
"""

from __future__ import annotations

import hashlib
import logging
import math
import threading
from typing import TYPE_CHECKING, Protocol

from codeai.domain import Chunk

if TYPE_CHECKING:  # heavy import (pulls in torch); kept out of import time
    from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

# Prefix the BGE family expects on queries. Documents get none.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class TextEmbedder(Protocol):
    """What the rest of the system needs from an embedder.

    Typing against this rather than the concrete class lets tests and CI run
    with a deterministic stand-in, no model download and no network.

    Deliberately NOT @runtime_checkable: isinstance() against a runtime
    protocol calls hasattr() for each member, which would evaluate the
    `dimension` property and trigger a model download as a side effect of a
    type check. Static checking is what this protocol is for.
    """

    @property
    def dimension(self) -> int: ...

    def embed_documents(
        self, texts: list[str], show_progress: bool = False
    ) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...

    def embed_chunks(
        self, chunks: list[Chunk], show_progress: bool = False
    ) -> list[list[float]]: ...


class Embedder:
    """Wraps a sentence-transformers bi-encoder.

    The model loads on first use rather than in __init__, so importing this
    module stays instant and code paths that never embed never pay the cost.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        batch_size: int = 32,
        device: str | None = None,
        query_prefix: str = BGE_QUERY_PREFIX,
    ) -> None:
        self._model_name = model_name
        self._batch_size = batch_size
        self._device = device
        self._query_prefix = query_prefix
        self._model: SentenceTransformer | None = None
        self._dimension: int | None = None
        self._load_lock = threading.Lock()

    # ---------- model lifecycle ----------

    @property
    def model(self) -> SentenceTransformer:
        """The model, loaded once on first use.

        Double-checked locking. The unlocked check keeps the common case (the
        model is already loaded) free of any lock at all; the second check,
        inside the lock, stops two threads that both saw None from both
        loading it. In a server the first request and a background ingest
        job routinely arrive together, and without the lock each would load
        its own copy — twice the memory, twice the startup time, and one
        copy silently discarded.
        """
        if self._model is None:
            with self._load_lock:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer

                    logger.info("loading embedding model: %s", self._model_name)
                    model = SentenceTransformer(self._model_name, device=self._device)
                    self._dimension = model.get_sentence_embedding_dimension()
                    # Published last, so no thread can see a model whose
                    # dimension has not been recorded yet.
                    self._model = model
                    logger.info("model ready: dim=%s device=%s", self._dimension, model.device)
        return self._model

    @property
    def dimension(self) -> int:
        """Vector size. Must match the collection's configured size exactly.

        Read from the model rather than hardcoded, so switching models cannot
        silently produce vectors the collection will not accept.
        """
        if self._dimension is None:
            _ = self.model  # triggers the load, which sets _dimension
        assert self._dimension is not None
        return self._dimension

    # ---------- embedding ----------

    def embed_documents(self, texts: list[str], show_progress: bool = False) -> list[list[float]]:
        """Embed passages for storage. No instruction prefix."""
        if not texts:
            return []
        return self._encode(texts, show_progress=show_progress)

    def embed_query(self, query: str) -> list[float]:
        """Embed a search query, with the prefix the model was trained on."""
        return self._encode([self._query_prefix + query])[0]

    def embed_chunks(self, chunks: list[Chunk], show_progress: bool = False) -> list[list[float]]:
        """Embed chunks using each chunk's own embedding_text().

        That method prepends the qualified name, parent class and docstring,
        which is what lets a terse function body match a natural-language
        question.
        """
        return self.embed_documents(
            [c.embedding_text() for c in chunks], show_progress=show_progress
        )

    def _encode(self, texts: list[str], show_progress: bool = False) -> list[list[float]]:
        # Passing the whole list lets sentence-transformers sort by length
        # internally, so each batch pads to a similar size rather than to the
        # longest text in the entire input.
        vectors = self.model.encode(
            texts,
            batch_size=self._batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            # Normalising here makes every later cosine comparison a plain dot
            # product, and removes text length as a factor in similarity.
            normalize_embeddings=True,
        )
        return [v.tolist() for v in vectors]


class HashEmbedder:
    """A deterministic, offline stand-in for Embedder.

    Produces normalised vectors from a hash of the text's word bag, so texts
    sharing words land near each other. It captures nothing about meaning, and
    is only for tests, CI and wiring checks where downloading a real model
    would be slow or impossible. Never use it to judge retrieval quality.
    """

    def __init__(self, dimension: int = 384, query_prefix: str = "") -> None:
        self._dimension = dimension
        self._query_prefix = query_prefix

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_documents(self, texts: list[str], show_progress: bool = False) -> list[list[float]]:
        return [self._encode_one(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._encode_one(self._query_prefix + query)

    def embed_chunks(self, chunks: list[Chunk], show_progress: bool = False) -> list[list[float]]:
        return self.embed_documents([c.embedding_text() for c in chunks])

    def _encode_one(self, text: str) -> list[float]:
        vector = [0.0] * self._dimension
        for word in text.lower().split():
            # Hash each word to a fixed slot, so shared vocabulary produces
            # overlapping vectors and cosine similarity is meaningful-ish.
            digest = hashlib.sha256(word.encode("utf-8")).digest()
            slot = int.from_bytes(digest[:4], "big") % self._dimension
            vector[slot] += 1.0

        norm = math.sqrt(sum(x * x for x in vector))
        if norm == 0.0:
            vector[0] = 1.0  # a zero vector has no direction; pick one
            return vector
        return [x / norm for x in vector]
