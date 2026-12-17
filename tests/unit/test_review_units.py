"""Diff parsing, finding verification and merging, citation verification."""

from __future__ import annotations

from pathlib import Path

import pytest

from codeai.agent.verification import CitationVerifier, strip_invalid_citations
from codeai.review.diff import ChangeKind, LineKind, parse_unified_diff
from codeai.review.graph import _merge, _verify
from codeai.review.models import Finding, RawFinding, ReviewCategory, Severity
from codeai.review.reviewers import CONVENTION, DOCUMENTATION, SECURITY

DIFF = """\
diff --git a/pkg/calc.py b/pkg/calc.py
index abd71b3..e2c299a 100644
--- a/pkg/calc.py
+++ b/pkg/calc.py
@@ -1,4 +1,6 @@
 def add(a, b):
+    if a is None or b is None:
+        raise ValueError('operands required')
     return a + b


@@ -7,7 +9,4 @@ def subtract(a, b):


 def multiply(a, b):
-    result = 0
-    for _ in range(b):
-        result += a
-    return result
+    return a * b
diff --git a/pkg/new.py b/pkg/new.py
new file mode 100644
--- /dev/null
+++ b/pkg/new.py
@@ -0,0 +1,2 @@
+def hello():
+    return "hi"
diff --git a/pkg/old.py b/pkg/old.py
deleted file mode 100644
--- a/pkg/old.py
+++ /dev/null
@@ -1,1 +0,0 @@
-x = 1
diff --git a/pkg/a.py b/pkg/b.py
similarity index 100%
rename from pkg/a.py
rename to pkg/b.py
"""

# ---------- diff parsing ----------


def test_every_change_kind_is_recognised() -> None:
    kinds = {f.path: f.kind for f in parse_unified_diff(DIFF).files}
    assert kinds == {
        "pkg/calc.py": ChangeKind.MODIFIED,
        "pkg/new.py": ChangeKind.ADDED,
        "pkg/old.py": ChangeKind.DELETED,
        "pkg/b.py": ChangeKind.RENAMED,
    }


def test_two_line_counters_advance_independently() -> None:
    """The core invariant: added lines move only the new counter, removed only the old."""
    calc = next(f for f in parse_unified_diff(DIFF).files if f.path == "pkg/calc.py")
    second = calc.hunks[1]
    removed = [line for line in second.lines if line.kind is LineKind.REMOVED]
    added = [line for line in second.lines if line.kind is LineKind.ADDED]
    assert [line.old_line for line in removed] == [10, 11, 12, 13]
    assert all(line.new_line is None for line in removed)
    assert [line.new_line for line in added] == [12]
    assert calc.changed_new_lines == {2, 3, 12}


def test_hunk_bodies_match_their_headers() -> None:
    for file in parse_unified_diff(DIFF).files:
        for hunk in file.hunks:
            assert sum(1 for x in hunk.lines if x.old_line is not None) == hunk.old_count
            assert sum(1 for x in hunk.lines if x.new_line is not None) == hunk.new_count


def test_format_patch_signature_is_not_read_as_a_removed_line() -> None:
    """`git format-patch` ends with "-- " and a version; the header count is the bound."""
    text = (
        "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n"
        "@@ -1,1 +1,2 @@\n keep\n+added\n-- \n2.40.0\n"
    )
    (file,) = parse_unified_diff(text).files
    assert [line.kind for line in file.hunks[0].lines] == [LineKind.CONTEXT, LineKind.ADDED]


def test_only_live_python_files_are_reviewable() -> None:
    paths = {f.path for f in parse_unified_diff(DIFF).python_files}
    assert "pkg/old.py" not in paths  # deleted: nothing left to comment on
    assert {"pkg/calc.py", "pkg/new.py"} <= paths


def test_garbage_and_empty_input_parse_to_nothing() -> None:
    assert parse_unified_diff("").files == ()
    assert parse_unified_diff("not a diff\n").files == ()


# ---------- finding verification ----------


def _raw(line: int, severity: str = "high", confidence: float = 0.8, file: str = "pkg/calc.py"):  # type: ignore[no-untyped-def]
    return RawFinding(
        file=file, line=line, severity=severity, title="t", body="b", confidence=confidence
    )


COMMENTABLE = {"pkg/calc.py": {2, 3, 12}}


def test_findings_on_lines_the_diff_did_not_touch_are_rejected() -> None:
    kept, rejected = _verify([_raw(2), _raw(999), _raw(5)], SECURITY, COMMENTABLE)
    assert [f.line for f in kept] == [2]
    assert rejected == 2


def test_findings_on_files_outside_the_diff_are_rejected() -> None:
    kept, rejected = _verify([_raw(2, file="elsewhere.py")], SECURITY, COMMENTABLE)
    assert kept == [] and rejected == 1


def test_path_suffix_mismatches_are_reconciled() -> None:
    kept, _ = _verify([_raw(2, file="calc.py")], SECURITY, COMMENTABLE)
    assert kept[0].file == "pkg/calc.py"


def test_severity_ceiling_is_enforced_per_specialist() -> None:
    """A documentation reviewer cannot raise a critical finding."""
    kept, _ = _verify([_raw(2, severity="critical")], DOCUMENTATION, COMMENTABLE)
    assert kept[0].severity is Severity.LOW


def test_confidence_floor_differs_per_specialist() -> None:
    raw = [_raw(2, confidence=0.4)]
    assert _verify(raw, SECURITY, COMMENTABLE)[0]  # security keeps it (floor 0.3)
    assert not _verify(raw, CONVENTION, COMMENTABLE)[0]  # convention drops it (0.6)


def test_sloppy_model_output_is_coerced_not_rejected() -> None:
    raw = RawFinding(
        file="pkg/calc.py",
        line="line 2",
        severity=" HIGH ",
        title="t",
        body="b",  # type: ignore[arg-type]
        confidence="lots",  # type: ignore[arg-type]
    )
    assert raw.line == 2
    assert raw.severity is Severity.HIGH
    assert raw.confidence == 0.7


# ---------- merging ----------


def _finding(
    category: ReviewCategory, severity: Severity, line: int = 2, confidence: float = 0.7
) -> Finding:
    return Finding(
        file="pkg/calc.py",
        line=line,
        severity=severity,
        category=category,
        title=category.value,
        body="b",
        confidence=confidence,
    )


def test_same_line_from_two_specialists_merges_with_corroboration() -> None:
    merged = _merge(
        [
            _finding(ReviewCategory.CONVENTION, Severity.MEDIUM),
            _finding(ReviewCategory.SECURITY, Severity.HIGH),
        ]
    )
    assert len(merged) == 1
    assert merged[0].category is ReviewCategory.SECURITY  # the more severe survives
    assert merged[0].corroborated_by == (ReviewCategory.CONVENTION,)


def test_ranking_is_severity_then_corroboration_then_confidence() -> None:
    lone_confident = _finding(ReviewCategory.PERFORMANCE, Severity.MEDIUM, line=3, confidence=0.99)
    corroborated = [
        _finding(ReviewCategory.CORRECTNESS, Severity.MEDIUM, line=12, confidence=0.5),
        _finding(ReviewCategory.CONVENTION, Severity.MEDIUM, line=12, confidence=0.5),
    ]
    critical = _finding(ReviewCategory.SECURITY, Severity.CRITICAL, line=2, confidence=0.3)
    ranked = _merge([lone_confident, *corroborated, critical])
    assert [f.line for f in ranked] == [2, 12, 3]


# ---------- citation verification (the agent's guard) ----------


@pytest.fixture
def verifier(sample_repo: Path, call_graph) -> CitationVerifier:  # type: ignore[no-untyped-def]
    return CitationVerifier(sample_repo, call_graph)


def test_real_citations_verify(verifier: CitationVerifier) -> None:
    result = verifier.verify("Tax is added by apply_tax (shop/pricing.py:6-8).")
    assert result.all_valid


def test_out_of_range_and_missing_files_are_caught(verifier: CitationVerifier) -> None:
    result = verifier.verify("See shop/pricing.py:900 and shop/nope.py:1.")
    assert len(result.invalid) == 2
    assert "shop/pricing.py" in result.feedback()


def test_path_traversal_in_a_citation_is_invalid(verifier: CitationVerifier) -> None:
    result = verifier.verify("Look at ../../etc/passwd.py:1")
    assert not result.all_valid


def test_unverifiable_citations_are_marked_in_the_answer(verifier: CitationVerifier) -> None:
    text = "Real (shop/pricing.py:6-8), fake (shop/pricing.py:999)."
    marked = strip_invalid_citations(text, verifier.verify(text))
    assert marked == "Real (shop/pricing.py:6-8), fake [unverified]."
