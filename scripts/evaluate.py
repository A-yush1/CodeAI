"""Measure retrieval quality against a golden dataset.

Usage:
    python scripts/evaluate.py                       # evals/psf_requests.json
    python scripts/evaluate.py evals/my_repo.json
    python scripts/evaluate.py --no-rerank           # skip the cross-encoder
    python scripts/evaluate.py --fake --memory       # wiring check only
    python scripts/evaluate.py --verbose             # per-question detail
    python scripts/evaluate.py --json results.json   # machine-readable, for the CI gate

Builds the index from scratch, then runs the same questions through four
configurations so the only variable is the retrieval strategy.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

from codeai.evaluation import (
    ConfigurationReport,
    EvaluationRunner,
    GoldenDataset,
    compare,
    validate_dataset,
)
from codeai.evaluation.gate import summarise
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
from codeai.retrieval import BM25Index, CrossEncoderReranker


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)-7s %(message)s")

    json_target = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    args = [a for a in sys.argv[1:] if not a.startswith("--") and a != json_target]
    flags = {a for a in sys.argv[1:] if a.startswith("--")}

    dataset = GoldenDataset.load(Path(args[0] if args else "evals/psf_requests.json"))
    print(f"dataset : {len(dataset.questions)} questions over {dataset.repo_id}")

    embedder: TextEmbedder = HashEmbedder() if "--fake" in flags else Embedder()
    store = QdrantVectorStore(location=":memory:") if "--memory" in flags else QdrantVectorStore()
    reranker = None if "--no-rerank" in flags else CrossEncoderReranker()

    # --- build the index ---
    print("indexing...")
    git = GitClient(timeout_seconds=300)
    source = dataset.source_url
    if dataset.commit_sha:
        # Check out exactly the commit the answers were written against. An
        # evaluation of whatever the repository looks like today would drift
        # as upstream changes, and a CI gate on drifting numbers fails for
        # reasons that have nothing to do with the change being tested.
        pinned = (
            Path("data/repos") / f"{dataset.repo_id.replace('/', '__')}@{dataset.commit_sha[:12]}"
        )
        if not pinned.exists():
            git.fetch_ref_shallow(dataset.source_url + ".git", dataset.commit_sha, pinned)
        source = str(pinned)
    snapshot = RepositoryCrawler(git=git, repos_dir=Path("data/repos")).crawl(source, refresh=False)

    if dataset.commit_sha and snapshot.commit_sha != dataset.commit_sha:
        # Answers were written against one commit. A different one may have
        # renamed or removed them, which would look like a retrieval drop.
        print(
            f"  WARNING: dataset was written for {dataset.commit_sha[:8]}, "
            f"index is at {(snapshot.commit_sha or '?')[:8]}"
        )

    redactor, chunker = SecretRedactor(), PythonChunker()
    chunks = []
    for source_file in snapshot.files:
        clean, _ = redactor.redact_file(source_file)
        chunks.extend(chunker.chunk(clean, repo_id=snapshot.repo_id))

    collection = collection_name_for(snapshot.repo_id)
    store.delete_collection(collection)
    store.ensure_collection(collection, embedder.dimension)
    store.upsert(collection, chunks, embedder.embed_chunks(chunks))
    bm25 = BM25Index.build(chunks)
    print(f"  {len(chunks)} chunks indexed")

    # --- the dataset must be answerable before it can measure anything ---
    known = {c.qualified_name.split("#")[0] for c in chunks}
    validation = validate_dataset(dataset, known)
    if not validation.is_valid:
        print("\n  DATASET ERRORS: these expected answers are not in the index")
        for question_id, names in validation.missing.items():
            print(f"    {question_id}: {', '.join(names)}")
        print("  Fix the dataset before trusting any score below.\n")
    else:
        print("  dataset validated: every expected answer exists")

    # --- run ---
    reports = EvaluationRunner(
        collection=collection,
        embedder=embedder,
        vector_store=store,
        bm25=bm25,
        reranker=reranker,
    ).run(dataset)

    _print_table(reports)
    _print_comparisons(reports)
    _print_by_category(reports)

    if "--json" in sys.argv:
        out = Path(sys.argv[sys.argv.index("--json") + 1])
        out.write_text(
            json.dumps(
                {
                    "dataset": dataset.repo_id,
                    "commit": snapshot.commit_sha,
                    "embedder": type(embedder).__name__,
                    "reranker": reranker is not None,
                    "configurations": summarise(reports),
                },
                indent=2,
            )
        )
        print(f"\nresults written to {out}")

    if "--verbose" in flags:
        _print_per_question(dataset, reports)


def _print_table(reports: dict[str, ConfigurationReport]) -> None:
    print(f"\n{'=' * 78}")
    print(
        f"{'configuration':<16} {'R@1':>6} {'R@3':>6} {'R@5':>6} {'R@10':>6} "
        f"{'MRR':>6} {'nDCG@5':>7} {'answered':>9} {'ms':>6}"
    )
    print("-" * 78)
    for name, report in reports.items():
        print(
            f"{name:<16} "
            f"{report.recall.get(1, 0):>6.3f} {report.recall.get(3, 0):>6.3f} "
            f"{report.recall.get(5, 0):>6.3f} {report.recall.get(10, 0):>6.3f} "
            f"{report.mrr:>6.3f} {report.ndcg.get(5, 0):>7.3f} "
            f"{report.answered:>4}/{report.total:<4} {report.mean_latency_ms:>6.1f}"
        )
    print(f"{'=' * 78}")
    print("R@k = Recall@k, the share of correct chunks reaching the top k")
    print("answered = questions with at least one correct chunk in the top 5")


def _print_comparisons(reports: dict[str, ConfigurationReport]) -> None:
    pairs = [("vector", "hybrid"), ("bm25", "hybrid"), ("hybrid", "hybrid+rerank")]
    shown = False
    for baseline, candidate in pairs:
        deltas = compare(reports, baseline, candidate)
        if not deltas:
            continue
        if not shown:
            print("\nrelative improvement")
            shown = True
        parts = "  ".join(f"{metric} {value:+.1f}%" for metric, value in deltas.items())
        print(f"  {candidate} over {baseline}:  {parts}")


def _print_by_category(reports: dict[str, ConfigurationReport]) -> None:
    categories = sorted({c for r in reports.values() for c in r.recall_by_category()})
    if len(categories) < 2:
        return

    print("\nRecall@5 by question type")
    header = f"{'configuration':<16}" + "".join(f"{c:>14}" for c in categories)
    print(header)
    print("-" * len(header))
    for name, report in reports.items():
        by_category = report.recall_by_category()
        row = f"{name:<16}" + "".join(f"{by_category.get(c, 0.0):>14.3f}" for c in categories)
        print(row)


def _print_per_question(dataset: GoldenDataset, reports: dict[str, ConfigurationReport]) -> None:
    print("\nper-question rank of the first correct result")
    names = list(reports)
    header = f"{'id':<5} {'question':<46}" + "".join(f"{n:>15}" for n in names)
    print(header)
    print("-" * len(header))

    by_config = {
        name: {r.question_id: r for r in report.per_question} for name, report in reports.items()
    }
    for question in dataset.questions:
        cells = ""
        for name in names:
            result = by_config[name].get(question.id)
            rank = result.first_hit_rank if result else None
            cells += f"{(str(rank) if rank else '-'):>15}"
        print(f"{question.id:<5} {question.question[:45]:<46}{cells}")


if __name__ == "__main__":
    main()
