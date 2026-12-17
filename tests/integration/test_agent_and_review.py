"""The ReAct agent and the multi-agent reviewer, with scripted models."""

from __future__ import annotations

import json

import pytest

from codeai.agent import AgentConfig, CitationVerifier, CodeAgent, ToolContext
from codeai.indexing import HashEmbedder, QdrantVectorStore, collection_name_for
from codeai.llm import CostTracker, FakeLLM
from codeai.llm.models import Message, ModelTier, ToolCall
from codeai.retrieval import BM25Index, HybridRetriever, RetrievalConfig
from codeai.review import CodeReviewer, ReviewConfig, ReviewContextBuilder, parse_unified_diff

ANSWER = (
    "Tax is added by `apply_tax` (shop/pricing.py:6-8), "
    "called from Cart.total (shop/cart.py:20-25)."
)
BAD_ANSWER = "Tax is added in shop/pricing.py:400."


@pytest.fixture
def tool_context(chunks, snapshot, call_graph, sample_repo) -> ToolContext:  # type: ignore[no-untyped-def]
    embedder, store = HashEmbedder(), QdrantVectorStore(location=":memory:")
    collection = collection_name_for(snapshot.repo_id)
    store.ensure_collection(collection, embedder.dimension)
    store.upsert(collection, chunks, embedder.embed_chunks(chunks))
    return ToolContext(
        collection=collection,
        repo_root=sample_repo,
        retriever=HybridRetriever(
            embedder=embedder,
            vector_store=store,
            bm25=BM25Index.build(chunks),
            config=RetrievalConfig(final_limit=3),
        ),
        call_graph=call_graph,
    )


def _agent(llm, ctx, sample_repo, call_graph, **kw) -> CodeAgent:  # type: ignore[no-untyped-def]
    return CodeAgent(llm=llm, context=ctx, verifier=CitationVerifier(sample_repo, call_graph), **kw)


def _search_then_callers_then(answer: str) -> FakeLLM:
    return FakeLLM(
        by_tier={ModelTier.CHEAP: ["", "", answer], ModelTier.STRONG: [ANSWER]},
        tool_calls=[
            (ToolCall("c1", "search_code", {"query": "tax"}),),
            (ToolCall("c2", "get_callers", {"qualified_name": "shop.pricing.apply_tax"}),),
        ],
    )


def test_the_agent_uses_tools_then_answers_with_verified_citations(
    tool_context, sample_repo, call_graph
) -> None:  # type: ignore[no-untyped-def]
    llm = _search_then_callers_then(ANSWER)
    result = _agent(llm, tool_context, sample_repo, call_graph).ask("how is tax added?")

    assert result.succeeded
    assert result.tools_used == ["search_code", "get_callers"]
    assert (result.citations_valid, result.citations_invalid) == (2, 0)
    # The tool results really reached the model: turn 3 saw both of them.
    third_call_messages = llm.calls[2][1]
    tool_outputs = [m.content for m in third_call_messages if m.role == "tool"]
    assert any("shop.cart.Cart.total" in out for out in tool_outputs)


def test_bad_citations_are_sent_back_and_escalated(tool_context, sample_repo, call_graph) -> None:  # type: ignore[no-untyped-def]
    llm = _search_then_callers_then(BAD_ANSWER)
    result = _agent(llm, tool_context, sample_repo, call_graph).ask("how is tax added?")

    assert result.escalated
    assert result.citations_invalid == 0 and result.citations_valid == 2
    tiers = [tier for tier, _ in llm.calls]
    assert tiers[-1] is ModelTier.STRONG
    # The correction named the exact bad citation.
    correction = llm.calls[-1][1][-1]
    assert correction.role == "user" and "shop/pricing.py:400" in correction.content


def test_the_stream_reports_each_step_in_order(tool_context, sample_repo, call_graph) -> None:  # type: ignore[no-untyped-def]
    events = list(
        _agent(_search_then_callers_then(ANSWER), tool_context, sample_repo, call_graph).stream(
            "how is tax added?"
        )
    )
    assert [e.type for e in events] == [
        "tool_call",
        "tool_result",
        "tool_call",
        "tool_result",
        "verification",
        "answer",
    ]
    assert events[-1].data["citations_valid"] == 2


def test_history_sits_between_instructions_and_the_new_question(
    tool_context, sample_repo, call_graph
) -> None:  # type: ignore[no-untyped-def]
    llm = FakeLLM(by_tier={ModelTier.CHEAP: [ANSWER]})
    history = [
        Message(role="user", content="what is apply_tax?"),
        Message(role="assistant", content="It adds tax."),
    ]
    _agent(llm, tool_context, sample_repo, call_graph).ask("and its callers?", history=history)
    roles = [(m.role, m.content[:20]) for m in llm.calls[0][1]]
    assert roles[0][0] == "system"
    assert roles[1:] == [
        ("user", "what is apply_tax?"),
        ("assistant", "It adds tax."),
        ("user", "and its callers?"),
    ]


def test_a_looping_model_is_stopped_at_the_turn_limit(
    tool_context, sample_repo, call_graph
) -> None:  # type: ignore[no-untyped-def]
    llm = FakeLLM(
        by_tier={ModelTier.CHEAP: ["", "", ANSWER]},
        tool_calls=[(ToolCall(f"c{i}", "search_code", {"query": "x"}),) for i in range(10)],
    )
    result = _agent(
        llm, tool_context, sample_repo, call_graph, config=AgentConfig(max_turns=3)
    ).ask("loop forever")
    assert result.turns == 3
    assert len(llm.calls) == 3  # the last turn was given no tools


def test_a_spent_budget_refuses_before_calling_the_model(
    tool_context, sample_repo, call_graph, session_factory
) -> None:  # type: ignore[no-untyped-def]
    tracker = CostTracker(session_factory)
    tracker.ensure_budget("s", max_cost_usd=0.0000001)
    llm = FakeLLM(by_tier={ModelTier.CHEAP: [ANSWER]})
    result = _agent(llm, tool_context, sample_repo, call_graph, cost_tracker=tracker).ask(
        "anything", session_id="s"
    )
    assert not result.succeeded and "spent" in (result.error or "")
    assert llm.calls == []


def test_tools_refuse_paths_outside_the_repository(tool_context) -> None:  # type: ignore[no-untyped-def]
    from codeai.agent import run_tool

    output = run_tool("read_file", tool_context, {"file_path": "../../../etc/passwd"})
    assert "outside" in output.lower()


# ---------- the review graph ----------

DIFF = """\
diff --git a/shop/pricing.py b/shop/pricing.py
--- a/shop/pricing.py
+++ b/shop/pricing.py
@@ -5,4 +5,6 @@ TAX_RATE = 0.18

 def apply_tax(amount: float) -> float:
     \"\"\"Add sales tax, rounded to cents.\"\"\"
+    if amount < 0:
+        raise ValueError("negative amount")
     return round(amount * (1 + TAX_RATE), 2)
"""


def _review_llm() -> FakeLLM:
    finding = {
        "findings": [
            {
                "file": "shop/pricing.py",
                "line": 9,
                "severity": "high",
                "title": "new exception",
                "body": "callers do not catch it",
                "confidence": 0.8,
            },
            {
                "file": "shop/pricing.py",
                "line": 1,
                "severity": "critical",
                "title": "untouched line",
                "body": "not in the diff",
                "confidence": 0.9,
            },
        ],
        "summary": "s",
    }
    reply = json.dumps(finding)
    return FakeLLM(
        by_tier={ModelTier.CHEAP: [reply, reply, reply, "summary"], ModelTier.STRONG: [reply]}
    )


def test_review_context_includes_the_changed_function_and_its_callers(
    sample_repo, call_graph
) -> None:  # type: ignore[no-untyped-def]
    context = ReviewContextBuilder(repo_root=sample_repo, call_graph=call_graph).build(
        parse_unified_diff(DIFF)
    )
    (file_ctx,) = context.reviewable
    (symbol,) = file_ctx.symbols
    assert symbol.symbol.qualified_name == "shop.pricing.apply_tax"
    assert set(symbol.callers) == {"shop.cart.Cart.total", "shop.checkout.quote"}
    assert file_ctx.commentable_lines == {8, 9}
    assert "UNTRUSTED" in context.render()  # PR content is fenced as data


def test_parallel_and_sequential_reviews_agree(sample_repo, call_graph) -> None:  # type: ignore[no-untyped-def]
    def reviewer() -> CodeReviewer:
        return CodeReviewer(
            llm=_review_llm(),
            context_builder=ReviewContextBuilder(repo_root=sample_repo, call_graph=call_graph),
            config=ReviewConfig(summarise=False),
        )

    diff = parse_unified_diff(DIFF)
    parallel = reviewer().review(diff)
    sequential = reviewer().review_sequentially(diff)

    for report in (parallel, sequential):
        assert len(report.runs) == 5
        assert [(f.file, f.line) for f in report.findings] == [("shop/pricing.py", 9)]
        assert report.findings_rejected == 5  # line 1 rejected by every reviewer
        assert report.findings[0].is_corroborated
        assert report.should_request_changes


def test_one_failing_reviewer_does_not_sink_the_review(sample_repo, call_graph) -> None:  # type: ignore[no-untyped-def]
    llm = FakeLLM(
        by_tier={ModelTier.CHEAP: ["not json at all"], ModelTier.STRONG: ["still not json"]}
    )
    report = CodeReviewer(
        llm=llm,
        context_builder=ReviewContextBuilder(repo_root=sample_repo, call_graph=call_graph),
        config=ReviewConfig(summarise=False),
    ).review(parse_unified_diff(DIFF))
    assert len(report.runs) == 5
    assert all(run.error for run in report.runs)
    assert report.verdict == "clean"
