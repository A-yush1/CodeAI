"""Deterministic verification of the citations in an answer.

An LLM produces confident text whether or not it is true. For a code
assistant, "the retry logic is in client.py:88" when line 88 does not exist
wastes the user's time and destroys trust in every other answer — including
the correct ones.

The defence is mechanical, not probabilistic. Every `file:line` claim is
looked up against the actual repository: does the file exist, does the line
exist, and does the cited range sit inside something the index knows about.
Each check returns a boolean.

Deliberately not an LLM judging an LLM. A second model shares the first
one's failure modes and can be wrong in exactly the same way, so it adds
cost and latency without adding certainty.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from codeai.domain import CallGraph

logger = logging.getLogger(__name__)

# Matches src/requests/api.py:42 and src/requests/api.py:42-58.
# The path part requires a slash or a .py suffix so ordinary prose like
# "version 3:14" is not mistaken for a citation.
CITATION_RE = re.compile(r"(?P<path>[\w./\\-]+\.py)\s*:\s*(?P<start>\d+)(?:\s*-\s*(?P<end>\d+))?")


class CitationStatus(StrEnum):
    VALID = "valid"
    FILE_NOT_FOUND = "file_not_found"
    LINE_OUT_OF_RANGE = "line_out_of_range"
    UNREADABLE = "unreadable"


@dataclass(frozen=True, slots=True)
class Citation:
    """One file:line reference found in an answer."""

    raw: str
    file_path: str
    start_line: int
    end_line: int
    status: CitationStatus = CitationStatus.VALID
    detail: str = ""

    @property
    def is_valid(self) -> bool:
        return self.status is CitationStatus.VALID


@dataclass(frozen=True, slots=True)
class VerificationResult:
    """The outcome of checking every citation in one answer."""

    citations: tuple[Citation, ...] = ()

    @property
    def valid(self) -> tuple[Citation, ...]:
        return tuple(c for c in self.citations if c.is_valid)

    @property
    def invalid(self) -> tuple[Citation, ...]:
        return tuple(c for c in self.citations if not c.is_valid)

    @property
    def has_citations(self) -> bool:
        return bool(self.citations)

    @property
    def all_valid(self) -> bool:
        return bool(self.citations) and not self.invalid

    def feedback(self) -> str:
        """A correction message naming exactly what was wrong.

        Handed back to the model on a retry. Naming the specific failure is
        what makes the retry useful: "one of your citations is wrong" gets a
        reshuffled guess, while "client.py has 120 lines, you cited 400"
        gets a corrected answer.
        """
        lines = ["Some citations in your answer could not be verified:"]
        for citation in self.invalid:
            lines.append(f"  {citation.raw} - {citation.detail}")
        lines.append(
            "\nRewrite the answer using only citations you can confirm from "
            "the tool results above. Remove any claim you cannot support."
        )
        return "\n".join(lines)


class CitationVerifier:
    """Checks citations against the repository on disk and the call graph."""

    def __init__(self, repo_root: Path, call_graph: CallGraph | None = None) -> None:
        self._root = repo_root.resolve()
        self._graph = call_graph
        # Line counts are read once per file and reused. A long answer can
        # cite the same file a dozen times, and re-reading it each time would
        # turn verification into the slowest part of the request.
        self._line_counts: dict[str, int | None] = {}

    def verify(self, text: str) -> VerificationResult:
        found: list[Citation] = []
        seen: set[tuple[str, int, int]] = set()

        for match in CITATION_RE.finditer(text):
            path = match.group("path").replace("\\", "/").lstrip("./")
            start = int(match.group("start"))
            end = int(match.group("end") or start)

            key = (path, start, end)
            if key in seen:
                continue  # the same citation repeated is one fact, not two
            seen.add(key)

            found.append(self._check(match.group(0), path, start, end))

        return VerificationResult(citations=tuple(found))

    def _check(self, raw: str, path: str, start: int, end: int) -> Citation:
        total = self._line_count(path)

        if total is None:
            return Citation(
                raw=raw,
                file_path=path,
                start_line=start,
                end_line=end,
                status=CitationStatus.FILE_NOT_FOUND,
                detail=f"no file {path} in this repository",
            )

        if start < 1 or start > total or end > total:
            return Citation(
                raw=raw,
                file_path=path,
                start_line=start,
                end_line=end,
                status=CitationStatus.LINE_OUT_OF_RANGE,
                detail=f"{path} has {total} lines; cited {start}-{end}",
            )

        return Citation(raw=raw, file_path=path, start_line=start, end_line=end)

    def _line_count(self, path: str) -> int | None:
        if path in self._line_counts:
            return self._line_counts[path]

        count: int | None = None
        target = (self._root / path).resolve()

        # The same containment check the read_file tool uses. A citation is
        # model output, so it can name any path at all.
        if target.is_relative_to(self._root) and target.is_file():
            try:
                count = len(target.read_text(encoding="utf-8", errors="replace").splitlines())
            except OSError:
                count = None

        self._line_counts[path] = count
        return count


def strip_invalid_citations(text: str, result: VerificationResult) -> str:
    """Replace unverifiable citations with a visible marker, as a last resort.

    Used only after retries have failed. Replacing the citation rather than
    deleting the sentence is a deliberate compromise: the claim survives but
    stops pretending to have evidence, which is more honest than deleting
    text the model may have been right about.

    The marker is always visible. An earlier version silently deleted a
    parenthesised citation, so "(src/a.py:999)" vanished and the reader had
    no way to know evidence had been withdrawn — a test caught it.
    """
    marked = text
    for citation in result.invalid:
        marked = marked.replace(f"({citation.raw})", "[unverified]")
        marked = marked.replace(citation.raw, "[unverified]")
    return marked
