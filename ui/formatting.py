"""Pure display helpers, kept out of the views so they can be tested alone.

A Streamlit app is a script: importing it runs it. Anything worth unit
testing therefore lives in a plain module like this one.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

# A citation as the agent writes it: path.py:12 or path.py:12-40, with or
# without brackets or backticks around it. The conditionals consume a closing
# bracket or backtick only if the opening one belongs to this citation, so
# "(see a.py:1)" keeps its own brackets. The spaces are allowed because the
# server, which counts the verified citations, allows them too.
_CITATION = (
    r"(?P<paren>\()?(?P<tick>`)?"
    r"(?P<path>[\w./-]+\.py)[ \t]*:[ \t]*(?P<start>\d+)(?:[ \t]*-[ \t]*(?P<end>\d+))?"
    r"(?(tick)`)(?(paren)\))"
)
CITATION_RE = re.compile(_CITATION)
FENCE_RE = re.compile(r"(```.*?(?:```|\Z)|~~~.*?(?:~~~|\Z))", re.DOTALL)
# What may change in prose: a citation, or the start of an image. Any other
# code span is matched only so that it is passed over whole.
_PROSE_RE = re.compile(
    _CITATION + r"|(?P<image>!\[)|(?P<span>(?P<ticks>`+)(?!`).+?(?<!`)(?P=ticks)(?!`))"
)

# tool name -> (while it runs, once it has run)
STEP_LABELS = {
    "search_code": ("Searching the code", "Searched the code"),
    "grep_code": ("Searching for exact text", "Searched for exact text"),
    "read_file": ("Reading a file", "Read a file"),
    "get_callers": ("Finding callers", "Found callers"),
    "get_callees": ("Finding what it calls", "Found what it calls"),
    "verify": ("Checking citations", "Checked citations"),
}


# ---------------------------------------------------------------- citations


@dataclass(frozen=True, slots=True)
class Source:
    """One cited place in the code."""

    path: str
    start: int
    end: int

    @property
    def lines(self) -> str:
        return f"{self.start}" if self.end == self.start else f"{self.start}–{self.end}"

    @property
    def folder(self) -> str:
        return self.path.rpartition("/")[0]

    @property
    def name(self) -> str:
        return self.path.rpartition("/")[2]


@dataclass(frozen=True, slots=True)
class Excerpt:
    """Consecutive lines of a file, the first of them numbered `start`."""

    path: str
    start: int
    lines: tuple[str, ...]
    symbol: str = ""  # the function or class they define, when a search found them


def source_link(repo: dict[str, Any] | None, source: Source) -> str | None:
    """The lines on the code host, at the exact indexed commit.

    Pinned to the commit sha, not the branch: a link to `main` drifts as
    the file changes and ends up pointing at the wrong lines.
    """
    if not repo or not repo.get("source_url") or not repo.get("commit_sha"):
        return None
    base = repo["source_url"].removesuffix(".git").rstrip("/")
    if not base.startswith(("https://", "http://")):
        return None
    return f"{base}/blob/{repo['commit_sha']}/{source.path}#L{source.start}-L{source.end}"


def _source(match: re.Match[str]) -> Source:
    start = int(match["start"])
    return Source(match["path"], start, int(match["end"] or start))


def linkify(text: str, repo: dict[str, Any] | None) -> str:
    """Make somebody else's Markdown ready to show.

    Citations become links to the exact indexed commit. Images are switched
    off: a page that loads a picture from any address lets text hidden in a
    repository send data to that address without a single click.
    """

    def change(match: re.Match[str]) -> str:
        if match["image"]:
            return "!\\["
        link = source_link(repo, _source(match)) if match["path"] else None
        if link is None:
            return match[0]
        source = _source(match)
        suffix = f"-{source.end}" if source.end != source.start else ""
        return f"[`{source.path}:{source.start}{suffix}`]({link})"

    return _outside_code_blocks(text, lambda prose: _PROSE_RE.sub(change, prose))


def plain(text: str) -> str:
    """Text for a label that Streamlit would read as Markdown: `__init__` is not bold."""
    return re.sub(r"([\\`*_\[\]<>#$~:|])", r"\\\1", " ".join(text.split()))


def extract_sources(answer: str) -> list[Source]:
    """Every distinct place an answer cites, in the order it cites them."""
    return list(dict.fromkeys(_source(m) for m in CITATION_RE.finditer(answer)))


def _outside_code_blocks(text: str, change: Any) -> str:
    """Apply `change` to prose only; fenced code is shown exactly as written."""
    return "".join(
        part if part.startswith(("```", "~~~")) else change(part) for part in FENCE_RE.split(text)
    )


_SEARCH_HIT_RE = re.compile(
    r"^\[\d+\] (?P<symbol>\S+) +\((?P<path>[^():]+\.py):(?P<start>\d+)(?:-\d+)?\)\n"
)
_READ_HEAD_RE = re.compile(r"^(?P<path>\S+\.py) lines (?P<start>\d+)-\d+ of \d+\n")
_NUMBERED_RE = re.compile(r"^ *\d+ \| ?")


def excerpt_from_preview(preview: str, total_chars: int) -> Excerpt | None:
    """The code inside a tool-result preview, if there is any.

    The API sends the first 240 characters of each result. That usually
    holds a few whole lines of the best hit and one that is cut off, so the
    cut-off line is dropped instead of being shown as if it were the code.

    A class or module is indexed as an outline, with `...` for each body, so
    its lines stop matching the file there. A long one is split, and every
    later part claims the line numbers of the whole. Neither may be shown as
    numbered evidence, so the excerpt ends at the gap, or is not made at all.
    """
    search = _SEARCH_HIT_RE.match(preview)
    head = search or _READ_HEAD_RE.match(preview)
    if head is None:
        return None
    symbol, _, part = (search["symbol"] if search else "").partition("#part")
    if part and part != "1":
        return None
    body = preview[head.end() :]
    if search and "\n\n[" in body:  # the next hit starts here
        body = body.split("\n\n[", 1)[0]
    elif total_chars > len(preview):
        body = body.rpartition("\n")[0]
    lines = body.split("\n")
    if search:
        outline = next((i for i, line in enumerate(lines) if line.strip() == "..."), len(lines))
        lines = lines[:outline]
    else:
        lines = [_NUMBERED_RE.sub("", line) for line in lines]
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        return None
    return Excerpt(head["path"], int(head["start"]), tuple(lines), symbol)


def excerpt_for(source: Source, excerpts: Iterable[Excerpt], limit: int = 6) -> Excerpt | None:
    """The cited lines themselves, cut out of whatever excerpts cover them."""
    for excerpt in excerpts:
        if excerpt.path != source.path:
            continue
        skip = source.start - excerpt.start
        if skip < 0:
            continue
        wanted = min(limit, source.end - source.start + 1)
        lines = excerpt.lines[skip : skip + wanted]
        if lines:
            return Excerpt(source.path, source.start, lines)
    return None


def follow_ups(turn: dict[str, Any], limit: int = 3) -> list[str]:
    """Questions worth asking next, about the code this answer cites.

    Each one maps to something the agent has a tool for, and leaves out what
    it has already looked up for this answer.
    """
    cited = {(source.path, source.start) for source in extract_sources(turn["answer"])}
    asked = {(step["name"], step["detail"]) for step in turn.get("steps", [])}
    symbols = [e.symbol for e in turn.get("excerpts", []) if (e.path, e.start) in cited]
    questions = []
    for symbol in dict.fromkeys(s for s in symbols if s):
        name = ".".join(symbol.split(".")[-2:])
        for tool, words in (
            ("get_callers", "What calls {}?"),
            ("get_callees", "What does {} call?"),
        ):
            if (tool, symbol) not in asked:
                questions.append(words.format(f"`{name}`"))
    return questions[:limit]


# ---------------------------------------------------------------- review reports


@dataclass(frozen=True, slots=True)
class Finding:
    location: str
    severity: str
    category: str
    title: str
    body: str
    suggestion: str = ""
    also: str = ""

    @property
    def source(self) -> Source | None:
        match = CITATION_RE.fullmatch(self.location)
        return _source(match) if match else None


@dataclass(slots=True)
class Report:
    summary: str = ""
    findings: list[Finding] = field(default_factory=list)


_FINDING_RE = re.compile(
    r"^### `(?P<location>[^`]+)` — (?P<severity>[A-Z]+) \[(?P<category>\w+)\].*$", re.MULTILINE
)


def parse_report(markdown: str, expected: int) -> Report | None:
    """Read the API's Markdown report back into parts that can be laid out.

    Returns None unless every finding the API counted was recognised. The
    caller then shows the Markdown as it is: a plain report is fine, one
    with a finding silently missing is not.
    """
    heads = list(_FINDING_RE.finditer(markdown))
    if len(heads) != expected:
        return None
    intro = markdown[: heads[0].start()] if heads else markdown.rpartition("\n---")[0]
    summary = "\n".join(
        line
        for line in intro.splitlines()
        if not line.startswith("## ") and not re.match(r"^\*\*\d+ findings\*\*", line)
    ).strip()
    report = Report(summary=summary)
    for index, head in enumerate(heads):
        last = index == len(heads) - 1
        end = markdown.rfind("\n---") if last else heads[index + 1].start()
        report.findings.append(_finding(head, markdown[head.end() : end if end > 0 else None]))
    return report


def _finding(head: re.Match[str], text: str) -> Finding:
    title, _, rest = text.strip().partition("\n")
    also = suggestion = ""
    if match := re.search(r"\n_Also flagged by: (.+?)_\s*$", rest):
        also, rest = match[1], rest[: match.start()]
    if "\n_Suggested fix:_ " in rest:
        rest, _, suggestion = rest.partition("\n_Suggested fix:_ ")
    return Finding(
        location=head["location"],
        severity=head["severity"].lower(),
        category=head["category"],
        title=title.strip().removeprefix("**").removesuffix("**"),
        body=rest.strip(),
        suggestion=suggestion.strip(),
        also=also,
    )


def fix_prompt(subject: str, findings: Iterable[Finding]) -> str:
    """The findings as one request for a coding assistant."""
    parts = [
        f"Fix these problems found while reviewing {subject}. Check each one against the code "
        "first, and say so if it is wrong."
    ]
    for number, finding in enumerate(findings, start=1):
        lines = [f"{number}. {finding.location} ({finding.severity}): {finding.title}"]
        lines += [finding.body] if finding.body else []
        lines += [f"Suggested fix: {finding.suggestion}"] if finding.suggestion else []
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


# ---------------------------------------------------------------- small text


def plural(count: int, word: str, words: str | None = None) -> str:
    return f"{count:,} {word if count == 1 else words or word + 's'}"


def duration(seconds: float | None) -> str:
    if seconds is None:
        return "–"
    if seconds < 0.1:
        return "under 0.1 s"
    if seconds < 60:
        return f"{seconds:.1f} s"
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes} min {rest} s" if minutes < 60 else f"{minutes // 60} h {minutes % 60} min"


def money(usd: float) -> str:
    if usd == 0:
        return "$0"
    if usd >= 1:
        return f"${usd:,.2f}"
    whole, _, cents = f"{usd:.4f}".partition(".")
    return f"${whole}.{cents[:2]}{cents[2:].rstrip('0')}"


def parse_time(value: str | None) -> datetime | None:
    """The API stores UTC and sends it without an offset."""
    if not value:
        return None
    moment = datetime.fromisoformat(value)
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


def ago(value: str | None, now: datetime | None = None) -> str:
    moment = parse_time(value)
    if moment is None:
        return "–"
    seconds = ((now or datetime.now(UTC)) - moment).total_seconds()
    if seconds < 45:
        return "just now"
    if seconds < 3600:
        return f"{max(1, round(seconds / 60))} min ago"
    if seconds < 86_400:
        return f"{round(seconds / 3600)} h ago"
    if seconds < 7 * 86_400:
        return plural(round(seconds / 86_400), "day") + " ago"
    return f"{moment.day} {moment:%b %Y}"


def clean_source(text: str) -> str:
    """Windows' "Copy as path" wraps the path in quotes the API rejects."""
    return text.strip().strip("\"'").strip()


def short_name(repo_id: str) -> str:
    """`local/shop-61b1c8f9` -> `shop`. The suffix only keeps ids unique."""
    owner, _, name = repo_id.partition("/")
    return re.sub(r"-[0-9a-f]{8}$", "", name) if owner == "local" else repo_id


def repository_names(repos: Iterable[dict[str, Any]]) -> dict[str, str]:
    """A name for every repository that no other one shares.

    Two checkouts can both be called `backend`. A picker that shows the same
    words twice hands back the wrong one, so those two keep their full id.
    """
    ids = [repo["repo_id"] for repo in repos]
    short = [short_name(i) for i in ids]
    return {
        i: name if short.count(name) == 1 else i.removeprefix("local/")
        for i, name in zip(ids, short, strict=True)
    }


def error_text(error: str | None) -> str:
    """The first line of a server error, without the name of the Python class."""
    first = (error or "").strip().partition("\n")[0]
    return re.sub(r"^\w+(?:Error|Exception): ", "", first)


def step_detail(arguments: Any) -> str:
    """The one argument of a tool call worth showing: what it looked for."""
    if not isinstance(arguments, dict):
        return ""
    for key in ("query", "pattern", "file_path", "qualified_name"):
        if value := arguments.get(key):
            return str(value)
    return next((str(v) for v in arguments.values() if isinstance(v, str)), "")


def job_subject(job: dict[str, Any], known: dict[str, str]) -> str:
    """What a job is about, in the server's words or the best guess without them."""
    if subject := job.get("subject"):
        return short_name(subject) if job["kind"] == "ingest" else subject
    if name := known.get(job["id"]):
        return name
    result = job.get("result") or {}
    if repo_id := result.get("repo_id"):
        return short_name(repo_id)
    if match := re.match(
        r"https://github\.com/([^/]+/[^/]+)/pull/(\d+)", result.get("review_url") or ""
    ):
        return f"{match[1]}#{match[2]}"
    if match := re.search(r"PR #(\d+)", result.get("report_markdown") or ""):
        return f"Pull request #{match[1]}"
    return "Pull request" if job["kind"] == "review" else "Repository"
