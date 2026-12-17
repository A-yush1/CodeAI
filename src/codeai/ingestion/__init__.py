"""Ingestion layer: crawl, redact, chunk, and the pipeline that runs them."""

from codeai.ingestion.chunker import ChunkerConfig, PythonChunker
from codeai.ingestion.crawler import CrawlLimits, RepositoryCrawler, build_crawler
from codeai.ingestion.git_client import GitClient
from codeai.ingestion.pipeline import IngestionPipeline, IngestionResult
from codeai.ingestion.secrets import SecretFinding, SecretRedactor
from codeai.ingestion.source import RepoRef, SourceKind, parse_repo_source

__all__ = [
    "ChunkerConfig",
    "CrawlLimits",
    "GitClient",
    "IngestionPipeline",
    "IngestionResult",
    "PythonChunker",
    "RepoRef",
    "RepositoryCrawler",
    "SecretFinding",
    "SecretRedactor",
    "SourceKind",
    "build_crawler",
    "parse_repo_source",
]
