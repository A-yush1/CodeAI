"""Shared fixtures.

Every test here is hermetic: no network, no model download, no API key, no
Docker. The real implementations are swapped for deterministic ones at the
seams built for exactly this — `TextEmbedder` (HashEmbedder), `VectorStore`
(embedded Qdrant), `LLMClient` (FakeLLM / RetrievalEchoLLM) — and the
composition root (`build_container`) accepts them. So these tests exercise
the real routes, jobs, graphs and SQL, just not the real model weights.

Expensive, read-only things (the sample repository, its chunks and call
graph) are session-scoped and built once. Anything a test can mutate — a
database, a container, a client — is function-scoped, so no test can leak
state into another.
"""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from codeai.api import build_container, create_app
from codeai.api.container import Container
from codeai.codegraph import build_call_graph
from codeai.domain import CallGraph, Chunk, RepoSnapshot
from codeai.indexing import HashEmbedder, QdrantVectorStore
from codeai.ingestion import GitClient, PythonChunker, RepositoryCrawler, SecretRedactor
from codeai.llm import RetrievalEchoLLM
from codeai.persistence import create_database_engine, create_session_factory
from codeai.settings import Settings

FIXTURES = Path(__file__).parent / "fixtures"
API_KEY = "test-api-key"
WEBHOOK_SECRET = "test-webhook-secret"


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def make_git_repo(source: Path, dest: Path) -> Path:
    """Copy a fixture tree and commit it, so it has a real commit sha."""
    shutil.copytree(source, dest)
    _git(dest, "init", "-q")
    _git(dest, "add", "-A")
    _git(dest, "-c", "user.email=t@example.com", "-c", "user.name=t", "commit", "-qm", "init")
    return dest


# ---------- the sample repository (session: built once, never mutated) ----------


@pytest.fixture(scope="session")
def sample_repo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return make_git_repo(FIXTURES / "sample_repo", tmp_path_factory.mktemp("repos") / "sample")


@pytest.fixture(scope="session")
def snapshot(sample_repo: Path, tmp_path_factory: pytest.TempPathFactory) -> RepoSnapshot:
    crawler = RepositoryCrawler(git=GitClient(), repos_dir=tmp_path_factory.mktemp("cache"))
    return crawler.crawl(str(sample_repo))


@pytest.fixture(scope="session")
def chunks(snapshot: RepoSnapshot) -> list[Chunk]:
    redactor, chunker = SecretRedactor(), PythonChunker()
    out: list[Chunk] = []
    for source_file in snapshot.files:
        clean, _ = redactor.redact_file(source_file)
        out.extend(chunker.chunk(clean, snapshot.repo_id))
    return out


@pytest.fixture(scope="session")
def call_graph(snapshot: RepoSnapshot) -> CallGraph:
    graph, _ = build_call_graph(snapshot)
    return graph


# ---------- per-test state ----------


@pytest.fixture
def fresh_sample_repo(tmp_path: Path) -> Path:
    """A private, mutable copy of the sample repository, committed once."""
    return make_git_repo(FIXTURES / "sample_repo", tmp_path / "shop-repo")


@pytest.fixture
def session_factory(tmp_path: Path):  # type: ignore[no-untyped-def]
    return create_session_factory(create_database_engine(tmp_path / "test.db"))


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Explicit values for everything that matters.

    `_env_file=None` stops a developer's own .env from leaking into the test
    run: a test that passes on one laptop and fails on another because of an
    untracked file is the most expensive kind of flaky test.
    """
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        groq_api_key="test",
        github_token="",
        api_key=API_KEY,
        api_rate_per_minute=6_000,
        api_burst=1_000,
        data_dir=str(tmp_path / "data"),
        database_path=str(tmp_path / "data" / "codeai.db"),
        bm25_dir=str(tmp_path / "data" / "bm25"),
        repos_dir=str(tmp_path / "data" / "repos"),
        github_webhook_secret=WEBHOOK_SECRET,
        github_app_id="",
        github_app_private_key_path="",
        worker_threads=1,
        job_lease_seconds=30,
        session_budget_usd=1.0,
    )


@pytest.fixture
def container(settings: Settings) -> Container:
    return build_container(
        settings,
        llm=RetrievalEchoLLM(),
        embedder=HashEmbedder(),
        vector_store=QdrantVectorStore(location=":memory:"),
        reranker=False,
    )


@pytest.fixture
def client(container: Container) -> Iterator[TestClient]:
    """The real app, with workers NOT started.

    Background threads make tests racy: an assertion about a job can run
    before or after the worker touches it. Instead tests drain the queue
    themselves with `drain(container)`, so every job runs at a known moment,
    on the test's own thread, and a failure has a readable stack trace.
    """
    app = create_app(container, start_workers=False)
    with TestClient(app, headers={"Authorization": f"Bearer {API_KEY}"}) as test_client:
        yield test_client


def drain(container: Container, limit: int = 20) -> int:
    """Run queued jobs synchronously until none are left. Returns how many ran."""
    ran = 0
    while ran < limit and container.workers.run_once("test-worker"):
        ran += 1
    return ran


@pytest.fixture
def ingested(client: TestClient, container: Container, sample_repo: Path) -> str:
    """The sample repository, ingested through the API. Returns its repo id."""
    response = client.post("/v1/repositories", json={"source": str(sample_repo)})
    assert response.status_code == 202, response.text
    drain(container)
    job = client.get(f"/v1/jobs/{response.json()['job_id']}").json()
    assert job["status"] == "succeeded", job
    return job["result"]["repo_id"]
