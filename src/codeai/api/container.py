"""Builds every long-lived object the server needs, once, in one place.

This is the composition root. Everything else in the system receives its
dependencies as constructor arguments and never builds them itself; this
module is the one place that decides *which* implementations are used —
Groq or a scripted fake, the real embedding model or a hash, a Qdrant
server or an embedded one — and connects them.

That is what makes the whole server runnable in a test with no API key, no
model download and no Docker: build the container with fakes, hand it to
`create_app`, and every route, job and stream runs for real against them.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from codeai.agent import AgentConfig, CodeAgent, ConversationMemory
from codeai.api.ratelimit import RateLimiter
from codeai.api.workspace import RepoWorkspace, WorkspaceCache
from codeai.domain.errors import CodeAIError
from codeai.github.auth import GitHubAppAuth, TokenAuth
from codeai.github.client import GitHubAuth, GitHubClient
from codeai.github.publisher import ReviewPublisher
from codeai.indexing import Embedder, QdrantVectorStore, TextEmbedder
from codeai.indexing.vector_store import VectorStore
from codeai.ingestion import GitClient, RepositoryCrawler
from codeai.ingestion.pipeline import IngestionPipeline
from codeai.jobs import JobContext, JobStore, WorkerPool
from codeai.llm import CostTracker, GroqClient, LLMClient
from codeai.persistence import (
    RepositoryCatalog,
    create_database_engine,
    create_session_factory,
)
from codeai.persistence.deliveries import WebhookDeliveryLog
from codeai.retrieval import CrossEncoderReranker, RetrievalConfig
from codeai.review.service import PullRequestReviewService, ReviewServiceConfig
from codeai.settings import Settings

logger = logging.getLogger(__name__)

INGEST_STAGES = ("crawl", "chunk", "embed", "bm25", "callgraph")


@dataclass
class Container:
    settings: Settings
    catalog: RepositoryCatalog
    jobs: JobStore
    costs: CostTracker
    memory: ConversationMemory
    llm: LLMClient
    embedder: TextEmbedder
    vector_store: VectorStore
    workspaces: WorkspaceCache
    crawler: RepositoryCrawler
    limiter: RateLimiter
    github: GitHubClient
    publisher: ReviewPublisher | None
    deliveries: WebhookDeliveryLog
    data_dir: Path
    workers: WorkerPool = field(init=False)

    # ---------- factories for per-request objects ----------

    def agent_for(self, workspace: RepoWorkspace) -> CodeAgent:
        s = self.settings
        return CodeAgent(
            llm=self.llm,
            context=workspace.tool_context,
            verifier=workspace.verifier,
            cost_tracker=self.costs,
            config=AgentConfig(
                max_turns=s.agent_max_turns,
                max_tokens=s.agent_max_tokens,
                max_verify_attempts=s.max_verify_attempts,
            ),
        )

    def pipeline(self) -> IngestionPipeline:
        return IngestionPipeline(
            crawler=self.crawler,
            embedder=self.embedder,
            vector_store=self.vector_store,
            catalog=self.catalog,
            bm25_dir=Path(self.settings.bm25_dir),
        )

    def review_service(self) -> PullRequestReviewService:
        return PullRequestReviewService(
            llm=self.llm,
            github=self.github,
            work_dir=self.data_dir / "pulls",
            publisher=self.publisher,
            cost_tracker=self.costs,
            index_lookup=self._base_index,
            config=ReviewServiceConfig(budget_usd=self.settings.review_budget_usd),
        )

    def _base_index(self, repo: str) -> tuple[Any, str] | None:
        """The base branch's retriever, if that repository was ingested."""
        try:
            workspace = self.workspaces.get(repo)
        except CodeAIError:
            return None
        return workspace.retriever, workspace.collection

    # ---------- job handlers ----------

    def handle_ingest(self, ctx: JobContext) -> dict[str, Any]:
        def on_stage(stage: str) -> None:
            index = INGEST_STAGES.index(stage) if stage in INGEST_STAGES else 0
            ctx.progress(
                stage,
                f"stage {index + 1} of {len(INGEST_STAGES)}",
                percent=100 * index / len(INGEST_STAGES),
            )

        result = self.pipeline().ingest(
            str(ctx.payload["source"]),
            force=bool(ctx.payload.get("force", False)),
            on_stage=on_stage,
        )
        # The commit check in the cache would catch this anyway; dropping
        # the entry now just frees its memory sooner.
        self.workspaces.invalidate(result.repo_id)
        return asdict(result)

    def handle_review(self, ctx: JobContext) -> dict[str, Any]:
        p = ctx.payload
        return self.review_service().run(
            repo=str(p["repo"]),
            pr_number=int(p["pr_number"]),  # type: ignore[arg-type]
            expected_head_sha=p.get("head_sha"),  # type: ignore[arg-type]
            installation_id=p.get("installation_id"),  # type: ignore[arg-type]
            publish=bool(p.get("publish", False)),
            progress=lambda stage, message: ctx.progress(stage, message),
        )

    # ---------- lifecycle ----------

    def start(self) -> None:
        self.workers.start()

    def stop(self) -> None:
        self.workers.stop()


def build_container(
    settings: Settings,
    *,
    llm: LLMClient | None = None,
    embedder: TextEmbedder | None = None,
    vector_store: VectorStore | None = None,
    reranker: bool = True,
) -> Container:
    """Wire the real implementations, or accept substitutes for any of them."""
    data_dir = Path(settings.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    sessions = create_session_factory(create_database_engine(settings.database_path))
    catalog = RepositoryCatalog(sessions)

    embedder = embedder or Embedder(
        model_name=settings.embedding_model,
        batch_size=settings.embedding_batch_size,
        device=settings.embedding_device,
    )
    vector_store = vector_store or QdrantVectorStore(url=settings.qdrant_url)
    llm = llm or GroqClient(
        api_key=settings.groq_api_key,
        cheap_model=settings.cheap_model,
        strong_model=settings.strong_model,
    )

    crawler = RepositoryCrawler(
        git=GitClient(timeout_seconds=settings.git_timeout_seconds, token=settings.github_token),
        repos_dir=Path(settings.repos_dir),
    )

    # One reranker for every workspace: a cross-encoder is ~90 MB, and
    # loading one per repository would multiply that by the cache size.
    shared_reranker = CrossEncoderReranker(settings.reranker_model) if reranker else None

    workspaces = WorkspaceCache(
        catalog=catalog,
        crawler=crawler,
        embedder=embedder,
        vector_store=vector_store,
        bm25_dir=Path(settings.bm25_dir),
        reranker_factory=lambda: shared_reranker,
        retrieval_config=RetrievalConfig(
            vector_candidates=settings.vector_candidates,
            keyword_candidates=settings.keyword_candidates,
            fusion_candidates=settings.fusion_candidates,
            final_limit=settings.final_results,
            rrf_k=settings.rrf_k,
            vector_weight=settings.vector_weight,
            keyword_weight=settings.keyword_weight,
            min_rerank_score=settings.min_rerank_score,
        ),
        max_entries=settings.workspace_cache_size,
    )

    github = GitHubClient(auth=_github_auth(settings), api_root=settings.github_api_url)
    can_publish = bool(settings.github_app_id or settings.github_token)
    publisher = (
        ReviewPublisher(github, request_changes=settings.review_request_changes)
        if can_publish
        else None
    )

    container = Container(
        settings=settings,
        catalog=catalog,
        jobs=JobStore(sessions),
        costs=CostTracker(sessions, default_budget_usd=settings.session_budget_usd),
        memory=ConversationMemory(sessions, history_turns=settings.agent_history_turns),
        llm=llm,
        embedder=embedder,
        vector_store=vector_store,
        workspaces=workspaces,
        crawler=crawler,
        limiter=RateLimiter(rate_per_minute=settings.api_rate_per_minute, burst=settings.api_burst),
        github=github,
        publisher=publisher,
        deliveries=WebhookDeliveryLog(sessions),
        data_dir=data_dir,
    )
    container.workers = WorkerPool(
        container.jobs,
        {"ingest": container.handle_ingest, "review": container.handle_review},
        workers=settings.worker_threads,
        lease_seconds=settings.job_lease_seconds,
    )
    return container


def _github_auth(settings: Settings) -> GitHubAuth:
    """App auth when configured, else a personal token, else anonymous."""
    if settings.github_app_id and settings.github_app_private_key_path:
        return GitHubAppAuth.from_key_file(
            app_id=settings.github_app_id,
            key_path=settings.github_app_private_key_path,
            api_root=settings.github_api_url,
        )
    return TokenAuth(settings.github_token or None)
