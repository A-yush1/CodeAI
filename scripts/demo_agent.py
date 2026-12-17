"""Ask questions about a repository with the ReAct agent.

Usage:
    python scripts/demo_agent.py https://github.com/psf/requests --live
    python scripts/demo_agent.py https://github.com/psf/requests --live \\
        "how is the request body encoded?"
    python scripts/demo_agent.py . --scripted --fake --memory

    --live      real Groq model, needs GROQ_API_KEY
    --scripted  a scripted loop that proves the graph without an API key
    --fake      HashEmbedder, no model download
    --memory    embedded Qdrant, no server
"""

from __future__ import annotations

import logging
import sys
import tempfile
from pathlib import Path

from codeai.agent import (
    AgentConfig,
    CitationVerifier,
    CodeAgent,
    ConversationMemory,
    ToolContext,
)
from codeai.codegraph import build_call_graph
from codeai.indexing import (
    Embedder,
    HashEmbedder,
    QdrantVectorStore,
    TextEmbedder,
    collection_name_for,
)
from codeai.ingestion import (
    GitClient,
    PythonChunker,
    RepositoryCrawler,
    SecretRedactor,
)
from codeai.llm import CostTracker, FakeLLM, GroqClient
from codeai.llm.models import ModelTier, ToolCall
from codeai.persistence import create_database_engine, create_session_factory
from codeai.retrieval import (
    BM25Index,
    CrossEncoderReranker,
    HybridRetriever,
    RetrievalConfig,
)
from codeai.settings import settings

DEFAULT_QUESTIONS = [
    "How is the length of a request body determined?",
    "What would break if I changed requests.utils.super_len?",
]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")

    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = {a for a in sys.argv[1:] if a.startswith("--")}
    source = args[0] if args else "."
    questions = args[1:] or DEFAULT_QUESTIONS

    # --- build every index the agent needs ---
    print("indexing...")
    snapshot = RepositoryCrawler(
        git=GitClient(timeout_seconds=300), repos_dir=Path(settings.repos_dir)
    ).crawl(source)

    redactor, chunker = SecretRedactor(), PythonChunker()
    chunks = []
    for source_file in snapshot.files:
        clean, _ = redactor.redact_file(source_file)
        chunks.extend(chunker.chunk(clean, repo_id=snapshot.repo_id))

    embedder: TextEmbedder = HashEmbedder() if "--fake" in flags else Embedder()
    store = (
        QdrantVectorStore(location=":memory:")
        if "--memory" in flags
        else QdrantVectorStore(url=settings.qdrant_url)
    )
    collection = collection_name_for(snapshot.repo_id)
    store.ensure_collection(collection, embedder.dimension)
    store.upsert(collection, chunks, embedder.embed_chunks(chunks))

    graph, _ = build_call_graph(snapshot)
    repo_root = Path(snapshot.root_path)

    context = ToolContext(
        collection=collection,
        repo_root=repo_root,
        retriever=HybridRetriever(
            embedder=embedder,
            vector_store=store,
            bm25=BM25Index.build(chunks),
            reranker=None if "--fake" in flags else CrossEncoderReranker(),
            config=RetrievalConfig(final_limit=5),
        ),
        call_graph=graph,
        repo_url=snapshot.source_url,
        commit_sha=snapshot.commit_sha,
    )

    print(f"  {len(chunks)} chunks, {graph.symbol_count} symbols, {graph.edge_count} call edges")

    # --- wire up the agent ---
    work = Path(tempfile.mkdtemp()) if "--memory" in flags else Path(settings.data_dir)
    factory = create_session_factory(create_database_engine(work / "agent.db"))
    tracker = CostTracker(factory)
    tracker.ensure_budget(collection, max_cost_usd=0.10)
    memory = ConversationMemory(factory)

    llm = (
        _scripted_llm()
        if "--scripted" in flags
        else GroqClient(
            api_key=settings.groq_api_key,
            cheap_model=settings.cheap_model,
            strong_model=settings.strong_model,
        )
    )

    agent = CodeAgent(
        llm=llm,
        context=context,
        verifier=CitationVerifier(repo_root, graph),
        cost_tracker=tracker,
        config=AgentConfig(max_turns=settings.agent_max_turns),
    )

    if "--scripted" in flags:
        questions = ["How is the length of a request body determined?"]

    for question in questions:
        print(f"\n{'=' * 74}")
        print(f"Q: {question}")
        print("=" * 74)

        result = agent.ask(question)

        if not result.succeeded:
            print(f"\nfailed: {result.error}")
            continue

        print(f"\n{result.answer}\n")
        print("-" * 74)
        print(f"turns      : {result.turns}")
        print(f"tools      : {' -> '.join(result.tools_used) or 'none'}")
        print(
            f"citations  : {result.citations_valid} verified, {result.citations_invalid} rejected"
        )
        print(f"escalated  : {result.escalated}")
        print(f"cost       : ${result.cost_usd:.6f}")
        print(f"elapsed    : {result.elapsed_ms:.0f}ms")

        memory.record(
            session_id=collection,
            repo_id=snapshot.repo_id,
            question=question,
            answer=result.answer,
            tools_used=result.tools_used,
            citations_valid=result.citations_valid,
            citations_invalid=result.citations_invalid,
            cost_usd=result.cost_usd,
        )

    spend = tracker.spend(collection)
    print(f"\n{'=' * 74}")
    print(
        f"session total: {spend.call_count} model calls, "
        f"${spend.spent_usd:.6f} of ${spend.max_cost_usd:.2f} "
        f"({spend.percent_used:.1f}%)"
    )


def _scripted_llm() -> FakeLLM:
    """A fixed three-turn loop: search, then callers, then answer.

    Proves the graph end to end — tool dispatch, result feeding, citation
    verification — with no API key and no variability.
    """
    answer = (
        "The body length is computed by `super_len` "
        "(src/requests/utils.py:160-228), which handles files, streams and "
        "strings. It is called from `prepare_body` "
        "(src/requests/models.py:576-652) and `prepare_content_length` "
        "(src/requests/models.py:654-668)."
    )
    return FakeLLM(
        by_tier={ModelTier.CHEAP: ["", "", answer]},
        tool_calls=[
            (ToolCall("c1", "search_code", {"query": "length of request body", "limit": 3}),),
            (ToolCall("c2", "get_callers", {"qualified_name": "requests.utils.super_len"}),),
            (),
        ],
    )


if __name__ == "__main__":
    main()
