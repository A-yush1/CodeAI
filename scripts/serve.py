"""Run the CodeAI API server.

Usage:
    python scripts/serve.py                     # real models, Qdrant on :6333
    python scripts/serve.py --fake --memory --echo   # no key, no Docker, no download
    python scripts/serve.py --port 8080

    --fake    HashEmbedder instead of the real embedding model
    --memory  embedded Qdrant instead of a server (single process only)
    --echo    RetrievalEchoLLM instead of Groq: answers by citing search results

Then open http://localhost:8000/docs for the interactive API.

The production equivalent is simply:
    uvicorn codeai.api.app:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import sys

import uvicorn

from codeai.api import build_container, create_app
from codeai.indexing import HashEmbedder, QdrantVectorStore
from codeai.llm import RetrievalEchoLLM
from codeai.observability import configure_logging
from codeai.settings import settings


def main() -> None:
    flags = {a for a in sys.argv[1:] if a.startswith("--")}
    port = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8000

    configure_logging(settings.log_level)
    container = build_container(
        settings,
        llm=RetrievalEchoLLM() if "--echo" in flags else None,
        embedder=HashEmbedder() if "--fake" in flags else None,
        vector_store=QdrantVectorStore(location=":memory:") if "--memory" in flags else None,
        reranker="--fake" not in flags,
    )
    # One process, because embedded Qdrant and the in-memory rate limiter
    # live in this process's memory. With a Qdrant server and Redis-backed
    # limits, `--workers N` would be safe.
    uvicorn.run(create_app(container), host="127.0.0.1", port=port, log_config=None)


if __name__ == "__main__":
    main()
