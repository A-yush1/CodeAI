"""Parse a unified diff into structured changes with correct line numbers.

This is the least glamorous and most correctness-critical part of PR review.
An inline comment posted at the wrong line is worse than no comment: it
sends the reader to unrelated code and makes the whole review look broken.

A unified diff looks like this:

    diff --git a/src/api.py b/src/api.py
    --- a/src/api.py
    +++ b/src/api.py
    @@ -10,7 +10,8 @@ def existing_function():
     unchanged line
    -removed line
    +added line
    +another added line
     unchanged line

The hunk header is the whole game:

    @@ -old_start,old_count +new_start,new_count @@ optional heading

Two line counters run through a hunk at different speeds. A removed line
advances only the old counter, an added line only the new one, and a context
line advances both. Conflate them and every line number after the first
addition is wrong.

Review comments go on **new-file** line numbers, because that is what the
reader sees and what GitHub's review API expects.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from enum import StrEnum

logger = logging.getLogger(__name__)

# @@ -10,7 +10,8 @@ optional section heading
# The counts are optional: "@@ -10 +10,2 @@" means a count of 1.
HUNK_RE = re.compile(
    r"^@@\s+-(?P<old_start>\d+)(?:,(?P<old_count>\d+))?"
    r"\s+\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))?\s+@@"
)
FILE_HEADER_RE = re.compile(r"^diff --git a/(?P<a>.+?) b/(?P<b>.+)$")
OLD_FILE_RE = re.compile(r"^--- (?:a/)?(?P<path>.+?)(?:\t.*)?$")
NEW_FILE_RE = re.compile(r"^\+\+\+ (?:b/)?(?P<path>.+?)(?:\t.*)?$")

DEV_NULL = "/dev/null"


class ChangeKind(StrEnum):
    ADDED = "added"
    MODIFIED = "modified"
    DELETED = "deleted"
    RENAMED = "renamed"


class LineKind(StrEnum):
    CONTEXT = "context"
    ADDED = "added"
    REMOVED = "removed"


@dataclass(frozen=True, slots=True)
class DiffLine:
    """One line of a hunk, with its position in whichever files contain it.

    `old_line` is None for an added line and `new_line` is None for a
    removed one, because those lines genuinely do not exist in that file.
    Using 0 or -1 as a sentinel invites arithmetic on a number that means
    "absent".
    """

    kind: LineKind
    content: str
    old_line: int | None
    new_line: int | None


@dataclass(frozen=True, slots=True)
class Hunk:
    """One contiguous region of change."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int
    heading: str  # the text git puts after @@, usually the enclosing function
    lines: tuple[DiffLine, ...]

    @property
    def added(self) -> tuple[DiffLine, ...]:
        return tuple(line for line in self.lines if line.kind is LineKind.ADDED)

    @property
    def removed(self) -> tuple[DiffLine, ...]:
        return tuple(line for line in self.lines if line.kind is LineKind.REMOVED)

    @property
    def new_line_range(self) -> tuple[int, int]:
        """The span this hunk occupies in the new file."""
        return (self.new_start, self.new_start + max(self.new_count, 1) - 1)


@dataclass(frozen=True, slots=True)
class FileDiff:
    """Every change to one file."""

    path: str  # new path; for a delete, the path that was removed
    old_path: str | None  # differs from `path` only on a rename
    kind: ChangeKind
    hunks: tuple[Hunk, ...] = ()
    is_binary: bool = False

    @property
    def added_lines(self) -> tuple[DiffLine, ...]:
        return tuple(line for hunk in self.hunks for line in hunk.added)

    @property
    def removed_lines(self) -> tuple[DiffLine, ...]:
        return tuple(line for hunk in self.hunks for line in hunk.removed)

    @property
    def is_python(self) -> bool:
        return self.path.endswith(".py")

    @property
    def changed_new_lines(self) -> set[int]:
        """New-file line numbers that were added. Where comments can go.

        GitHub only accepts an inline review comment on a line that appears
        in the diff, so this set is the hard boundary on where a finding can
        be placed.
        """
        return {line.new_line for line in self.added_lines if line.new_line is not None}

    def to_patch_text(self, max_chars: int = 6_000) -> str:
        """The file's diff, rendered back for a prompt.

        Line numbers are prefixed so the model can cite a real location
        instead of counting lines, which it does badly.
        """
        parts: list[str] = [f"--- {self.old_path or self.path}", f"+++ {self.path}"]
        for hunk in self.hunks:
            parts.append(
                f"@@ -{hunk.old_start},{hunk.old_count} "
                f"+{hunk.new_start},{hunk.new_count} @@ {hunk.heading}".rstrip()
            )
            for line in hunk.lines:
                marker = {
                    LineKind.ADDED: "+",
                    LineKind.REMOVED: "-",
                    LineKind.CONTEXT: " ",
                }[line.kind]
                # `is not None`, not truthiness: a line number is never 0
                # today, but a blank column for a real line would silently
                # send a reviewer to the wrong place.
                number = f"{line.new_line:>5}" if line.new_line is not None else "     "
                parts.append(f"{number} {marker}{line.content}")

        text = "\n".join(parts)
        if len(text) <= max_chars:
            return text
        return text[:max_chars] + "\n... (patch truncated)"


@dataclass(frozen=True, slots=True)
class PullRequestDiff:
    """Every file changed in one pull request."""

    files: tuple[FileDiff, ...] = field(default_factory=tuple)

    @property
    def python_files(self) -> tuple[FileDiff, ...]:
        """Only files this system can reason about.

        A reviewer with no parser for a language cannot say anything useful
        about it, and a confident review of a file you cannot parse is worse
        than silence.
        """
        return tuple(f for f in self.files if f.is_python and f.kind is not ChangeKind.DELETED)

    @property
    def total_added(self) -> int:
        return sum(len(f.added_lines) for f in self.files)

    @property
    def total_removed(self) -> int:
        return sum(len(f.removed_lines) for f in self.files)


def parse_unified_diff(text: str) -> PullRequestDiff:
    """Parse a unified diff into files, hunks and lines."""
    files: list[FileDiff] = []
    lines = text.splitlines()
    index = 0

    while index < len(lines):
        line = lines[index]

        if not line.startswith("diff --git"):
            index += 1
            continue

        file_diff, index = _parse_file(lines, index)
        if file_diff is not None:
            files.append(file_diff)

    logger.info(
        "parsed diff: %d files, +%d -%d lines",
        len(files),
        sum(len(f.added_lines) for f in files),
        sum(len(f.removed_lines) for f in files),
    )
    return PullRequestDiff(files=tuple(files))


def _parse_file(lines: list[str], start: int) -> tuple[FileDiff | None, int]:
    """Parse one file's section, returning it and the next index to read."""
    header = FILE_HEADER_RE.match(lines[start])
    if header is None:
        return None, start + 1

    # The a/ and b/ paths in the header are the fallback. The --- and +++
    # lines are authoritative, because they carry /dev/null for add/delete.
    old_path: str | None = header.group("a")
    new_path: str = header.group("b")
    kind = ChangeKind.MODIFIED
    is_binary = False
    hunks: list[Hunk] = []

    index = start + 1
    while index < len(lines):
        line = lines[index]

        if line.startswith("diff --git"):
            break  # the next file's section

        if line.startswith("Binary files") or line.startswith("GIT binary patch"):
            is_binary = True
            index += 1
            continue

        if line.startswith("--- "):
            match = OLD_FILE_RE.match(line)
            if match:
                raw = match.group("path")
                # /dev/null on the old side means the file is new.
                old_path = None if raw == DEV_NULL else raw
                if old_path is None:
                    kind = ChangeKind.ADDED
            index += 1
            continue

        if line.startswith("+++ "):
            match = NEW_FILE_RE.match(line)
            if match:
                raw = match.group("path")
                if raw == DEV_NULL:
                    kind = ChangeKind.DELETED
                    # The deleted file's own path is the useful identifier.
                    new_path = old_path or new_path
                else:
                    new_path = raw
            index += 1
            continue

        if line.startswith("@@"):
            hunk, index = _parse_hunk(lines, index)
            if hunk is not None:
                hunks.append(hunk)
            continue

        index += 1

    if old_path is not None and kind is ChangeKind.MODIFIED and old_path != new_path:
        kind = ChangeKind.RENAMED

    return (
        FileDiff(
            path=new_path,
            old_path=old_path if old_path != new_path else None,
            kind=kind,
            hunks=tuple(hunks),
            is_binary=is_binary,
        ),
        index,
    )


def _parse_hunk(lines: list[str], start: int) -> tuple[Hunk | None, int]:
    """Parse one hunk, walking two line counters at different speeds."""
    match = HUNK_RE.match(lines[start])
    if match is None:
        return None, start + 1

    old_start = int(match.group("old_start"))
    new_start = int(match.group("new_start"))
    # An omitted count means 1. A count of 0 is legal too, for a pure
    # insertion into an empty region, so the absence has to be checked
    # rather than falling back on truthiness.
    old_count = int(match.group("old_count") or 1)
    new_count = int(match.group("new_count") or 1)
    heading = lines[start].split("@@", 2)[-1].strip()

    # Two independent cursors. This is the part that goes wrong when people
    # track a single "current line" through a hunk.
    old_line = old_start
    new_line = new_start
    # How many lines each side still owes, per the header. The header is a
    # contract, and it is the only reliable end marker: `git format-patch`
    # ends its output with the signature "-- \n2.40.0", and a line starting
    # with "-" is indistinguishable from a removed line by shape alone.
    old_seen = 0
    new_seen = 0
    parsed: list[DiffLine] = []

    index = start + 1
    while index < len(lines):
        # Both sides satisfied: the hunk is over, whatever comes next.
        if old_seen >= old_count and new_seen >= new_count:
            break

        raw = lines[index]

        # A hunk also ends at the next hunk, the next file, or anything that
        # is not a diff body line — the belt to the counts' braces, for a
        # diff whose header lies. An empty string is a context line with
        # empty content, which some tools emit without the leading space.
        if raw.startswith("@@") or raw.startswith("diff --git"):
            break
        if raw.startswith("\\"):
            index += 1  # "\ No newline at end of file": metadata, not content
            continue
        if raw and raw[0] not in " +-":
            break

        content = raw[1:] if raw else ""
        marker = raw[0] if raw else " "

        if marker == "+":
            parsed.append(DiffLine(LineKind.ADDED, content, old_line=None, new_line=new_line))
            new_line += 1
            new_seen += 1
        elif marker == "-":
            parsed.append(DiffLine(LineKind.REMOVED, content, old_line=old_line, new_line=None))
            old_line += 1
            old_seen += 1
        else:
            parsed.append(DiffLine(LineKind.CONTEXT, content, old_line=old_line, new_line=new_line))
            old_line += 1
            new_line += 1
            old_seen += 1
            new_seen += 1

        index += 1

    return (
        Hunk(
            old_start=old_start,
            old_count=old_count,
            new_start=new_start,
            new_count=new_count,
            heading=heading,
            lines=tuple(parsed),
        ),
        index,
    )
