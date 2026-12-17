"""Review a pull request with the five-specialist panel.

Usage:
    # a real PR, real models
    python scripts/demo_review.py https://github.com/psf/requests/pull/6731 --live

    # a local diff, scripted models, no key and no network
    # (--no-index skips the embedding model; without it, it downloads once)
    git diff > /tmp/change.diff
    python scripts/demo_review.py --diff /tmp/change.diff --scripted --no-index

    # the speedup measurement: same work, parallel vs sequential
    python scripts/demo_review.py --diff /tmp/change.diff --scripted --no-index --benchmark

    --live       real Groq models, needs GROQ_API_KEY
    --scripted   FakeLLM with realistic per-call latency, no key needed
    --diff PATH  review a local diff instead of fetching a PR
    --repo PATH  checkout to build call-graph context from (default: .)
    --benchmark  run parallel and sequential and report the ratio
    --no-index   skip embedding, so no model download and no vector store
"""

from __future__ import annotations

import json
import logging
import statistics
import sys
import time
from pathlib import Path

from codeai.codegraph import build_call_graph
from codeai.ingestion import GitClient, PythonChunker, RepositoryCrawler, SecretRedactor
from codeai.llm import FakeLLM, GroqClient
from codeai.llm.models import ModelTier
from codeai.review import (
    ALL_REVIEWERS,
    CodeReviewer,
    GitHubPullRequestFetcher,
    ReviewConfig,
    ReviewContextBuilder,
    diff_from_text,
)
from codeai.settings import settings

# What a Groq call actually takes for a ~1.5k-token structured response.
# Used only by --scripted, so the benchmark measures the orchestration
# rather than the provider's mood on the day.
SIMULATED_LATENCY_MS = 1_800.0


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")

    argv = sys.argv[1:]
    flags = {a for a in argv if a.startswith("--")}
    positional = [a for a in argv if not a.startswith("--")]

    diff_path = _option(argv, "--diff")
    repo_path = Path(_option(argv, "--repo") or ".").resolve()

    # --- get a diff ---
    if diff_path:
        text = Path(diff_path).read_text(encoding="utf-8", errors="replace")
        diff = diff_from_text(text)
        title, description, pr_number, repo_slug = Path(diff_path).name, "", None, ""
    else:
        if not positional:
            print(__doc__)
            sys.exit(1)
        payload = GitHubPullRequestFetcher(token=settings.github_token).fetch(positional[0])
        diff = payload.diff
        title, description = payload.title, payload.description
        pr_number, repo_slug = payload.number, payload.ref.slug
        print(f"PR #{pr_number} by {payload.author}: {title}")
        print(f"  head {payload.head_sha[:8]} onto {payload.base_ref}")

    print(
        f"\ndiff: {len(diff.files)} files, "
        f"+{diff.total_added} -{diff.total_removed}, "
        f"{len(diff.python_files)} reviewable Python files"
    )
    if not diff.python_files:
        print("nothing to review")
        return

    # --- build the context sources ---
    print("\nbuilding call graph...")
    snapshot = RepositoryCrawler(
        git=GitClient(timeout_seconds=300), repos_dir=Path(settings.repos_dir)
    ).crawl(str(repo_path))
    graph, stats = build_call_graph(snapshot)
    print(f"  {graph.symbol_count} symbols, {graph.edge_count} call edges")

    retriever, collection = None, ""
    if "--no-index" not in flags:
        retriever, collection = _build_index(snapshot)

    builder = ReviewContextBuilder(
        repo_root=Path(snapshot.root_path),
        call_graph=graph,
        retriever=retriever,
        collection=collection,
    )

    # --- show what the reviewers will actually see ---
    context = builder.build(diff, title=title, description=description)
    print(f"\ncontext: {len(context.render()):,} chars")
    for file_ctx in context.files:
        if file_ctx.is_reviewable:
            callers = sum(len(s.callers) for s in file_ctx.symbols)
            print(
                f"  {file_ctx.file.path}: "
                f"{len(file_ctx.symbols)} touched functions, "
                f"{callers} callers, "
                f"{len(file_ctx.similar_code)} similar chunks, "
                f"{len(file_ctx.commentable_lines)} commentable lines"
            )
        else:
            print(f"  {file_ctx.file.path}: skipped ({file_ctx.skipped_reason})")

    # --- run the review ---
    if "--benchmark" in flags:
        _benchmark(builder, diff, title, description, scripted="--live" not in flags)
        return

    llm = (
        GroqClient(
            api_key=settings.groq_api_key,
            cheap_model=settings.cheap_model,
            strong_model=settings.strong_model,
        )
        if "--live" in flags
        else _scripted_llm()
    )

    reviewer = CodeReviewer(
        llm=llm,
        context_builder=builder,
        config=ReviewConfig(session_id="demo-review"),
    )

    print("\nreviewing...")
    report = reviewer.review(
        diff,
        repo=repo_slug,
        pr_number=pr_number,
        title=title,
        description=description,
    )

    print("\n" + "=" * 74)
    print(report.to_markdown())
    print("=" * 74)

    print("\nper reviewer:")
    for run in report.runs:
        state = run.error or (
            f"{run.findings_raw} raw -> {run.findings_kept} kept"
            + (" [escalated]" if run.escalated else "")
        )
        print(f"  {run.category.value:14} {run.elapsed_ms:7.0f}ms  {state}")

    print(
        f"\nverdict: {report.verdict}  "
        f"({len(report.blocking)} blocking, "
        f"{report.findings_rejected} findings rejected as unciteable)"
    )
    print(f"cost: ${report.total_cost_usd:.6f}   wall: {report.elapsed_ms:.0f}ms")


def _build_index(snapshot: object) -> tuple[object, str]:
    """Index the checkout so the reviewers can see comparable code."""
    from codeai.indexing import Embedder, QdrantVectorStore, collection_name_for
    from codeai.retrieval import BM25Index, HybridRetriever, RetrievalConfig

    redactor, chunker = SecretRedactor(), PythonChunker()
    chunks = []
    for source_file in snapshot.files:  # type: ignore[attr-defined]
        clean, _ = redactor.redact_file(source_file)
        chunks.extend(chunker.chunk(clean, repo_id=snapshot.repo_id))  # type: ignore[attr-defined]

    embedder = Embedder()
    store = QdrantVectorStore(location=":memory:")
    collection = collection_name_for(snapshot.repo_id)  # type: ignore[attr-defined]
    store.ensure_collection(collection, embedder.dimension)
    store.upsert(collection, chunks, embedder.embed_chunks(chunks))

    print(f"  indexed {len(chunks)} chunks for convention lookup")
    return (
        HybridRetriever(
            embedder=embedder,
            vector_store=store,
            bm25=BM25Index.build(chunks),
            reranker=None,
            config=RetrievalConfig(final_limit=5),
        ),
        collection,
    )


def _benchmark(
    builder: ReviewContextBuilder,
    diff: object,
    title: str,
    description: str,
    *,
    scripted: bool,
    runs: int = 3,
) -> None:
    """Run the same review both ways and report the ratio.

    Three runs of each, reporting the median, because a single pair of
    timings is an anecdote. The parallel and sequential paths do identical
    work — same prompts, same specialists, same context — so the only
    difference measured is the fan-out.
    """
    print(f"\n{'=' * 74}")
    print(
        f"benchmark: {runs} runs each, "
        f"{'simulated' if scripted else 'live'} latency"
        + (f" of {SIMULATED_LATENCY_MS:.0f}ms per call" if scripted else "")
    )
    print("=" * 74)

    parallel: list[float] = []
    sequential: list[float] = []

    for index in range(runs):
        reviewer = CodeReviewer(
            llm=_scripted_llm() if scripted else _live_llm(),
            context_builder=builder,
            config=ReviewConfig(session_id=f"bench-{index}"),
        )
        started = time.perf_counter()
        report = reviewer.review(diff, title=title, description=description)  # type: ignore[arg-type]
        parallel.append((time.perf_counter() - started) * 1000)
        calls_p = len(report.runs)

        reviewer = CodeReviewer(
            llm=_scripted_llm() if scripted else _live_llm(),
            context_builder=builder,
            config=ReviewConfig(session_id=f"bench-seq-{index}"),
        )
        started = time.perf_counter()
        report_seq = reviewer.review_sequentially(diff, title=title, description=description)
        sequential.append((time.perf_counter() - started) * 1000)

        print(
            f"  run {index + 1}: parallel {parallel[-1]:7.0f}ms   "
            f"sequential {sequential[-1]:7.0f}ms   "
            f"({calls_p} reviewers, "
            f"{len(report.findings)} vs {len(report_seq.findings)} findings)"
        )

    p_median = statistics.median(parallel)
    s_median = statistics.median(sequential)
    workers = len(ALL_REVIEWERS)
    # Amdahl: the review is `workers` parallel calls plus one serial
    # synthesis call, so the best possible ratio is (workers + 1) / 2.
    ceiling = (workers + 1) / 2

    print(f"\n  parallel   median {p_median:8.0f}ms")
    print(f"  sequential median {s_median:8.0f}ms")
    print(f"  speedup    {s_median / p_median:8.2f}x   (ceiling {ceiling:.2f}x)")
    print(
        "\n  Both paths issue identical model calls, so the only difference\n"
        "  measured is that the parallel path overlaps the waiting.\n\n"
        f"  The ceiling is NOT {workers}x, and the reason is worth knowing.\n"
        f"  A review is {workers} reviewer calls that can overlap plus one\n"
        "  synthesis call that cannot, because synthesis needs every\n"
        "  reviewer's findings before it can start. So the serial fraction\n"
        f"  is 1/{workers + 1} of the work, and Amdahl's law caps the\n"
        f"  speedup at ({workers} + 1) / (1 + 1) = {ceiling:.2f}x however\n"
        "  many threads are used. Adding a sixth reviewer would raise the\n"
        "  ceiling; making the reviewers faster would not."
    )


def _live_llm() -> GroqClient:
    return GroqClient(
        api_key=settings.groq_api_key,
        cheap_model=settings.cheap_model,
        strong_model=settings.strong_model,
    )


def _scripted_llm() -> FakeLLM:
    """Findings that exercise every merge path, with realistic latency.

    Two reviewers deliberately report the same line, so corroboration is
    visible; one reports a line the diff never touched, so rejection is
    visible; one reports nothing, which is the most common real outcome.
    """
    findings = json.dumps(
        {
            "findings": [
                {
                    "file": "pkg/calc.py",
                    "line": 2,
                    "severity": "high",
                    "title": "Raises on input the callers do not expect",
                    "body": (
                        "add() now raises ValueError for None, but the listed "
                        "callers do not catch it."
                    ),
                    "suggestion": "Return None or document the new exception.",
                    "confidence": 0.8,
                },
                {
                    "file": "pkg/calc.py",
                    "line": 999,
                    "severity": "critical",
                    "title": "Unreachable line, should be rejected",
                    "body": "This line is not in the diff.",
                    "confidence": 0.9,
                },
            ],
            "summary": "One behavioural change worth a second look.",
        }
    )
    corroborating = json.dumps(
        {
            "findings": [
                {
                    "file": "pkg/calc.py",
                    "line": 2,
                    "severity": "medium",
                    "title": "New exception path is undocumented",
                    "body": "The raise is not mentioned anywhere.",
                    "confidence": 0.7,
                }
            ],
            "summary": "Mostly fine.",
        }
    )
    empty = json.dumps({"findings": [], "summary": "No issues found."})

    # Every specialist draws from the same queue; which one gets which
    # payload depends on scheduling, and that is fine — the point is the
    # mix, not the assignment.
    return FakeLLM(
        by_tier={
            ModelTier.CHEAP: [corroborating, empty, empty, "Looks broadly sound."],
            ModelTier.STRONG: [findings, empty],
        },
        latency_ms=SIMULATED_LATENCY_MS,
    )


def _option(argv: list[str], name: str) -> str | None:
    if name in argv:
        index = argv.index(name)
        if index + 1 < len(argv):
            return argv[index + 1]
    return None


if __name__ == "__main__":
    main()
