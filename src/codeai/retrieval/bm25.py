"""BM25 keyword search over chunks, built once and persisted to disk.

Scoring comes from the `rank-bm25` library (BM25Okapi). This module adds the
three things the library deliberately leaves out:

  * code-aware tokenisation (see tokenizer.py) — the part that decides
    whether "parse date" can ever match `parse_date`
  * a mapping from the library's positional corpus back to chunk ids
  * persistence, so the index is built once at ingest rather than rebuilt
    on every query

The formula BM25Okapi implements, summed over each query term t:

    IDF(t) * ( f(t,d) * (k1 + 1) ) / ( f(t,d) + k1 * (1 - b + b * |d|/avgdl) )

Three ideas, each fixing a flaw in naive term counting:

  IDF            rare terms carry more signal than common ones
  k1 saturation  the 10th mention of a term adds far less than the 2nd
  b length norm  long documents don't win just by containing more words

Note on IDF: rank-bm25 uses the classic Robertson form,
log(N - n + 0.5) - log(n + 0.5), which goes negative for a term appearing in
more than half the corpus. It floors those at `epsilon * average_idf` rather
than letting a common term actively penalise a document.
"""

from __future__ import annotations

import gzip
import json
import logging
from dataclasses import dataclass
from pathlib import Path

from rank_bm25 import BM25Okapi

from codeai.domain import Chunk
from codeai.retrieval.tokenizer import tokenize

logger = logging.getLogger(__name__)

# rank-bm25 defaults to k1=1.5; 1.2 is the classic TREC value and saturates
# term frequency slightly sooner, which suits short code chunks.
DEFAULT_K1 = 1.2
DEFAULT_B = 0.75
DEFAULT_EPSILON = 0.25  # floor for negative IDF, as a fraction of average IDF

# Bumped whenever tokenisation or the stored layout changes, so a stale index
# fails loudly instead of scoring against tokens queries no longer produce.
INDEX_FORMAT_VERSION = 3


@dataclass(frozen=True, slots=True)
class KeywordHit:
    """One BM25 result: a chunk id and its score."""

    chunk_id: str
    score: float


class BM25Index:
    """Persistent BM25 index over chunks, backed by rank-bm25.

    The library scores a *positional* corpus, so this class owns the mapping
    from corpus position back to chunk id, and keeps the tokenised corpus so
    the index can be rebuilt on load without re-reading the repository.
    """

    def __init__(
        self,
        chunk_ids: list[str],
        corpus_tokens: list[list[str]],
        k1: float = DEFAULT_K1,
        b: float = DEFAULT_B,
        epsilon: float = DEFAULT_EPSILON,
    ) -> None:
        if len(chunk_ids) != len(corpus_tokens):
            raise ValueError(
                f"chunk_ids/corpus size mismatch: {len(chunk_ids)} vs {len(corpus_tokens)}"
            )

        self.k1 = k1
        self.b = b
        self.epsilon = epsilon
        self._chunk_ids = chunk_ids
        self._corpus_tokens = corpus_tokens
        # BM25Okapi divides by the average document length, so an empty
        # corpus raises. Keep the index valid but inert instead.
        self._bm25 = (
            BM25Okapi(corpus_tokens, k1=k1, b=b, epsilon=epsilon) if corpus_tokens else None
        )

    # ---------- building ----------

    @classmethod
    def build(
        cls,
        chunks: list[Chunk],
        k1: float = DEFAULT_K1,
        b: float = DEFAULT_B,
        epsilon: float = DEFAULT_EPSILON,
    ) -> BM25Index:
        chunk_ids: list[str] = []
        corpus_tokens: list[list[str]] = []

        for chunk in chunks:
            # Tokenising the same text the embedder sees keeps both retrievers
            # searching the same surface, so a chunk findable by one is
            # findable by the other.
            tokens = tokenize(chunk.embedding_text())
            if not tokens:
                continue  # nothing to match on; keeping it would skew avgdl
            chunk_ids.append(chunk.id)
            corpus_tokens.append(tokens)

        index = cls(chunk_ids, corpus_tokens, k1=k1, b=b, epsilon=epsilon)
        logger.info(
            "built BM25 index: %d chunks, %d unique terms",
            index.doc_count,
            index.term_count,
        )
        return index

    # ---------- properties ----------

    @property
    def doc_count(self) -> int:
        return len(self._chunk_ids)

    @property
    def term_count(self) -> int:
        return len({t for doc in self._corpus_tokens for t in doc})

    # ---------- searching ----------

    def search(self, query: str, limit: int = 20) -> list[KeywordHit]:
        """Return the best-matching chunk ids, highest score first.

        get_scores() returns a score for every document, so zeros (documents
        sharing no query term) are dropped before ranking — otherwise the
        result list would be padded with irrelevant chunks that then occupy
        real rank positions in fusion.
        """
        if self._bm25 is None:
            return []

        terms = tokenize(query)
        if not terms:
            return []

        scores = self._bm25.get_scores(terms)

        ranked = sorted(
            ((self._chunk_ids[i], float(score)) for i, score in enumerate(scores) if score > 0.0),
            # Tie-break on chunk id so ordering is deterministic across runs.
            key=lambda pair: (-pair[1], pair[0]),
        )
        return [KeywordHit(chunk_id=cid, score=s) for cid, s in ranked[:limit]]

    # ---------- persistence ----------

    def save(self, path: Path) -> None:
        """Write the tokenised corpus as gzipped JSON.

        rank-bm25 has no serialisation of its own, so what gets stored is the
        input it was built from. Reconstruction on load is O(corpus), but it
        happens once per process rather than once per query.

        gzip matters because the token lists repeat heavily across chunks and
        compress by roughly 5x.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": INDEX_FORMAT_VERSION,
            "k1": self.k1,
            "b": self.b,
            "epsilon": self.epsilon,
            "chunk_ids": self._chunk_ids,
            "corpus_tokens": self._corpus_tokens,
        }
        # Write then rename: a crash mid-write leaves the previous index
        # intact rather than a truncated file that fails to load.
        temp = path.with_suffix(path.suffix + ".tmp")
        with gzip.open(temp, "wt", encoding="utf-8") as handle:
            json.dump(payload, handle)
        temp.replace(path)
        logger.info(
            "saved BM25 index to %s (%d chunks, %d KB)",
            path,
            self.doc_count,
            path.stat().st_size // 1024,
        )

    @classmethod
    def load(cls, path: Path) -> BM25Index:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            payload = json.load(handle)

        if payload.get("version") != INDEX_FORMAT_VERSION:
            raise ValueError(
                f"BM25 index at {path} has format version "
                f"{payload.get('version')}, expected {INDEX_FORMAT_VERSION}. "
                f"Re-ingest the repository to rebuild it."
            )

        return cls(
            chunk_ids=payload["chunk_ids"],
            corpus_tokens=payload["corpus_tokens"],
            k1=payload["k1"],
            b=payload["b"],
            epsilon=payload.get("epsilon", DEFAULT_EPSILON),
        )


def bm25_path_for(repo_id: str, base_dir: Path) -> Path:
    """Where a repository's BM25 index lives on disk."""
    safe = repo_id.replace("/", "__")
    return base_dir / f"{safe}.bm25.json.gz"
