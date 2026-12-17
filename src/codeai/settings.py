"""Application settings, loaded and validated from environment variables.

Settings are read once, on first use. A missing required value fails
immediately with a clear message, rather than surfacing as a NoneType
error deep inside an ingestion run.

"On first use" rather than "at import": the `Settings` class must be
importable without a production environment. A test or a server that
builds its own `Settings(...)` should not need GROQ_API_KEY set merely to
import the class. `from codeai.settings import settings` still works — the
module-level `__getattr__` builds the singleton when that name is asked for.
"""

from functools import lru_cache
from typing import Any

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # API keys
    groq_api_key: str = Field(..., description="Groq API key. Required.")
    github_token: str = Field(default="", description="Raises GitHub rate limit.")

    # Models
    cheap_model: str = "llama-3.1-8b-instant"
    strong_model: str = "llama-3.3-70b-versatile"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Infrastructure
    qdrant_url: str = "http://localhost:6333"
    data_dir: str = "data"
    log_level: str = "INFO"

    # Embedding
    embedding_batch_size: int = 32
    embedding_device: str | None = None  # None lets torch choose

    # Crawler
    repos_dir: str = "data/repos"
    git_timeout_seconds: int = 300
    max_file_bytes: int = 1_000_000
    max_files: int = 5_000
    max_total_bytes: int = 100_000_000

    # Retrieval
    bm25_dir: str = "data/bm25"
    vector_candidates: int = 30
    keyword_candidates: int = 30
    fusion_candidates: int = 20
    final_results: int = 5
    rrf_k: int = 60
    vector_weight: float = 1.0
    keyword_weight: float = 1.0
    min_rerank_score: float | None = None

    # LLM
    llm_timeout_seconds: float = 60.0
    llm_max_retries: int = 3
    circuit_failure_threshold: int = 5
    circuit_recovery_seconds: float = 30.0
    default_budget_usd: float = 0.10
    max_validation_attempts: int = 2

    # Agent
    agent_max_turns: int = 5
    agent_max_tokens: int = 1024
    agent_history_turns: int = 3
    max_verify_attempts: int = 1

    # Catalog
    database_path: str = "data/codeai.db"

    # Call graph
    blast_radius_depth: int = 3

    # Chunker
    max_chunk_chars: int = 2_000
    chunk_overlap_lines: int = 5

    # API server (Module 13)
    # Empty disables auth: convenient on a laptop, logged loudly at startup.
    api_key: str = ""
    # Token bucket per client: `api_rate_per_minute` steady, `api_burst` at once.
    api_rate_per_minute: int = 30
    api_burst: int = 10
    session_budget_usd: float = 0.10
    workspace_cache_size: int = 4

    # Background jobs
    worker_threads: int = 2
    job_lease_seconds: float = 120.0
    job_max_attempts: int = 3

    # GitHub App (PR review on webhooks)
    github_api_url: str = "https://api.github.com"
    github_webhook_secret: str = ""
    github_app_id: str = ""
    github_app_private_key_path: str = ""
    # COMMENT by default: a bot that can block merges should earn that.
    review_request_changes: bool = False
    review_budget_usd: float = 0.25


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def __getattr__(name: str) -> Any:
    if name == "settings":
        return get_settings()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
