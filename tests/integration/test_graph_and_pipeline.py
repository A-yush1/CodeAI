"""Call-graph resolution, and incremental ingestion through the pipeline."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from codeai.codegraph import build_call_graph
from codeai.indexing import HashEmbedder, QdrantVectorStore, collection_name_for
from codeai.ingestion import GitClient, RepositoryCrawler
from codeai.ingestion.pipeline import IngestionPipeline
from codeai.persistence import RepositoryCatalog

# ---------- call graph ----------


def test_edges_through_every_import_style(call_graph) -> None:  # type: ignore[no-untyped-def]
    edges = {(e.caller, e.callee) for e in call_graph.edges}
    # from-import of a function
    assert ("shop.cart.Cart.total", "shop.pricing.apply_tax") in edges
    assert ("shop.cart.Cart.total", "shop.pricing.discount") in edges
    # self.method() inside a class
    assert ("shop.cart.Cart.total", "shop.cart.Cart.subtotal") in edges
    # `import shop.pricing as pricing` then pricing.apply_tax(...)
    assert ("shop.checkout.quote", "shop.pricing.apply_tax") in edges


def test_edges_carry_the_line_of_the_call(call_graph) -> None:  # type: ignore[no-untyped-def]
    edge = next(
        e
        for e in call_graph.edges
        if (e.caller, e.callee) == ("shop.checkout.quote", "shop.pricing.apply_tax")
    )
    assert edge.location.citation() == "shop/checkout.py:13"


def test_blast_radius_walks_callers(call_graph) -> None:  # type: ignore[no-untyped-def]
    radius = call_graph.blast_radius("shop.pricing.apply_tax")
    assert radius == {"shop.cart.Cart.total": 1, "shop.checkout.quote": 1}


def test_the_resolver_does_not_guess_a_parameters_type(call_graph, snapshot) -> None:  # type: ignore[no-untyped-def]
    """`cart.total()` where `cart` is a parameter: no edge, by design.

    Guessing the receiver's type from a name would add edges that are
    sometimes wrong, and a wrong "this change breaks X" is worse than a
    missing one. The miss is counted, not hidden.
    """
    assert "shop.checkout.checkout" not in call_graph.callers_of("shop.cart.Cart.total")
    _, stats = build_call_graph(snapshot)
    assert stats.needs_type_inference >= 1
    assert stats.rate == stats.resolved / stats.in_scope


# ---------- incremental ingestion ----------


@pytest.fixture
def pipeline(session_factory, tmp_path):  # type: ignore[no-untyped-def]
    store = QdrantVectorStore(location=":memory:")
    catalog = RepositoryCatalog(session_factory)
    return (
        IngestionPipeline(
            crawler=RepositoryCrawler(git=GitClient(), repos_dir=tmp_path / "repos"),
            embedder=HashEmbedder(),
            vector_store=store,
            catalog=catalog,
            bm25_dir=tmp_path / "bm25",
        ),
        store,
        catalog,
    )


def _commit(repo: Path, message: str) -> None:
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.email=t@e",
            "-c",
            "user.name=t",
            "commit",
            "-qm",
            message,
        ],
        check=True,
    )


def test_ingest_then_reingest_only_embeds_what_changed(pipeline, fresh_sample_repo) -> None:  # type: ignore[no-untyped-def]
    ingest, store, catalog = pipeline
    repo = fresh_sample_repo

    first = ingest.ingest(str(repo))
    collection = collection_name_for(first.repo_id)
    assert first.chunks_embedded == first.chunks_total > 0
    assert store.count(collection) == first.chunks_total
    assert catalog.get(first.repo_id).status == "ready"

    unchanged = ingest.ingest(str(repo))
    assert unchanged.skipped  # same commit, store agrees: no work at all

    pricing = repo / "shop" / "pricing.py"
    pricing.write_text(pricing.read_text().replace("0.18", "0.20"))
    _commit(repo, "raise tax")
    changed = ingest.ingest(str(repo))
    assert not changed.skipped
    assert changed.files_changed == 1
    # Only pricing.py's chunks went back to the embedding model.
    assert 0 < changed.chunks_embedded < first.chunks_total
    assert store.count(collection) == changed.chunks_total


def test_deleted_functions_leave_the_index(pipeline, fresh_sample_repo) -> None:  # type: ignore[no-untyped-def]
    ingest, store, _ = pipeline
    repo = fresh_sample_repo
    first = ingest.ingest(str(repo))
    collection = collection_name_for(first.repo_id)

    checkout = repo / "shop" / "checkout.py"
    checkout.write_text(checkout.read_text().split("\n\ndef quote")[0] + "\n")
    _commit(repo, "remove quote")
    second = ingest.ingest(str(repo))

    assert second.chunks_deleted >= 1
    assert store.count(collection) == second.chunks_total


def test_a_dropped_collection_forces_a_full_rebuild(pipeline, fresh_sample_repo) -> None:  # type: ignore[no-untyped-def]
    """The Module 8 bug: hashes matched, so nothing was re-embedded into an empty store."""
    ingest, store, _ = pipeline
    repo = fresh_sample_repo
    first = ingest.ingest(str(repo))
    store.delete_collection(collection_name_for(first.repo_id))

    rebuilt = ingest.ingest(str(repo))
    assert rebuilt.chunks_embedded == rebuilt.chunks_total
    assert store.count(collection_name_for(first.repo_id)) == rebuilt.chunks_total


def test_one_bad_file_does_not_fail_the_ingest(pipeline, fresh_sample_repo, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ingest, _, catalog = pipeline
    repo = fresh_sample_repo

    real_chunk = ingest._chunker.chunk

    def flaky_chunk(file, repo_id):  # type: ignore[no-untyped-def]
        if file.path == "shop/models.py":
            raise RuntimeError("something the chunker never anticipated")
        return real_chunk(file, repo_id)

    monkeypatch.setattr(ingest._chunker, "chunk", flaky_chunk)
    result = ingest.ingest(str(repo))
    assert result.files_failed == 1
    assert result.files_total == 4
    assert catalog.get(result.repo_id).status == "ready"


# ---------- repositories owned by someone else ----------


def test_a_repo_owned_by_another_user_keeps_its_commit(
    fresh_sample_repo, monkeypatch, tmp_path
) -> None:  # type: ignore[no-untyped-def]
    """Found running the API container against a mounted repository.

    git refuses to read a repository owned by a different user ("dubious
    ownership"), which is the normal case for a Docker volume mount. The
    crawler used to treat that refusal as "not a git repository" and carry
    on with no commit, silently disabling skip-if-unchanged and commit
    pinning. git's own test switch simulates the other owner here.
    """
    monkeypatch.setenv("GIT_TEST_ASSUME_DIFFERENT_OWNER", "1")
    snapshot = RepositoryCrawler(git=GitClient(), repos_dir=tmp_path / "cache").crawl(
        str(fresh_sample_repo)
    )
    expected = subprocess.run(
        [
            "git",
            "-C",
            str(fresh_sample_repo),
            "-c",
            f"safe.directory={fresh_sample_repo}",
            "rev-parse",
            "HEAD",
        ],
        capture_output=True,
        text=True,
        check=True,
        env={"PATH": "/usr/bin:/bin"},
    ).stdout.strip()
    assert snapshot.commit_sha == expected
