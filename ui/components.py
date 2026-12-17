"""The small pieces of HTML that Streamlit has no widget for.

Every value that comes from the API, a repository or a person passes through
`esc` before it joins a string of HTML. File names, commit messages and model
output are all text somebody else wrote.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from html import escape
from textwrap import dedent
from typing import Any

import streamlit as st
from formatting import Excerpt, Source, excerpt_for, plural, source_link

INDEX_STAGES = (
    ("crawl", "Read files"),
    ("chunk", "Split code"),
    ("embed", "Embed"),
    ("bm25", "Keyword index"),
    ("callgraph", "Call graph"),
)
REVIEW_STAGES = (
    ("fetch", "Read pull request"),
    ("checkout", "Check out code"),
    ("graph", "Call graph"),
    ("review", "Review"),
    ("publish", "Finish"),
)

# API status -> (colour of the dot, words)
STATUS = {
    "ready": ("ok", "Ready"),
    "succeeded": ("ok", "Succeeded"),
    "running": ("busy", "Running"),
    "queued": ("idle", "Queued"),
    "pending": ("idle", "Pending"),
    "cancelled": ("idle", "Cancelled"),
    "failed": ("bad", "Failed"),
}
ACTIVE = ("queued", "running")
VERDICTS = {
    "request_changes": ("bad", "Changes requested"),
    "approve": ("ok", "Approved with comments"),
    "clean": ("ok", "No issues found"),
}


def esc(value: object) -> str:
    return escape(str(value), quote=True)


def inline_code(text: str) -> str:
    """Escape a one-line title, keeping its `code` spans."""
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", esc(text))


def html(markup: str) -> None:
    """Markup built in this module. Never pass it a string from outside."""
    st.html(markup)


def status(value: str) -> str:
    tone, words = STATUS.get(value, ("idle", value.replace("_", " ").capitalize()))
    return dot(tone, words)


def outcome(job: dict[str, Any]) -> tuple[str, str]:
    """(tone, words) for a job. A review that ran is judged by what it found.

    Every page uses this one, so a review whose reviewers all failed is
    "Incomplete" everywhere and never a green "Succeeded".
    """
    result = job.get("result") or {}
    if job["status"] != "succeeded":
        return STATUS.get(job["status"], ("idle", job["status"].capitalize()))
    if result.get("skipped") and job["kind"] == "review":
        return "idle", "Skipped"
    if job["kind"] != "review":
        return STATUS["succeeded"]
    if any(run.get("error") for run in result.get("reviewers", [])):
        return "warn", "Incomplete"
    verdict = str(result.get("verdict", ""))
    return VERDICTS.get(verdict, ("idle", verdict.replace("_", " ").capitalize() or "Finished"))


def dot(tone: str, words: str) -> str:
    return f'<span class="ca-status ca-{esc(tone)}">{esc(words)}</span>'


# ---------------------------------------------------------------- page furniture


def page_header(title: str, about: str) -> None:
    html(f'<div class="ca-head"><h1>{esc(title)}</h1><p>{esc(about)}</p></div>')


def section(title: str, note: str = "", apart: bool = False) -> None:
    extra = f"<span>{esc(note)}</span>" if note else ""
    html(
        f'<div class="ca-section{" ca-apart" if apart else ""}"><h2>{esc(title)}</h2>{extra}</div>'
    )


# The CodeAI mark in clay: a page of code with one line marked.
CLAY_MARK = '<div class="ca-clay" aria-hidden="true"><i></i><i></i><i></i></div>'


def empty(title: str, about: str) -> None:
    html(f'<div class="ca-empty">{CLAY_MARK}<strong>{esc(title)}</strong><p>{esc(about)}</p></div>')


def facts(pairs: Iterable[tuple[str, str]], across: bool = False) -> str:
    """Labels with their values, as rows or side by side. Values are HTML: escape them."""
    rows = "".join(f"<div><dt>{esc(label)}</dt><dd>{value}</dd></div>" for label, value in pairs)
    return f'<dl class="ca-facts{" ca-across" if across else ""}">{rows}</dl>'


def question(text: str) -> None:
    """A question exactly as typed. As Markdown, `__init__` would turn bold."""
    html(f'<h2 class="ca-question">{esc(text)}</h2>')


def meter(label: str, value: str, share: float) -> str:
    width = min(max(share, 0.0), 1.0) * 100
    tone = " ca-high" if share >= 0.8 else ""
    return (
        f'<div class="ca-meter{tone}"><div><span>{esc(label)}</span><span>{esc(value)}</span></div>'
        f'<i><b style="width:{width:.1f}%"></b></i></div>'
    )


# ---------------------------------------------------------------- progress


def stages(job: dict[str, Any], steps: Sequence[tuple[str, str]]) -> str:
    """Where a running job is, as the server's own list of stages."""
    progress = job.get("progress") or {}
    names = [name for name, _ in steps]
    done = job["status"] == "succeeded"
    at = len(steps) if done else names.index(s) if (s := progress.get("stage")) in names else -1
    items = []
    for index, (_, label) in enumerate(steps):
        state = "done" if index < at else "now" if index == at else "next"
        current = ' aria-current="step"' if state == "now" else ""
        items.append(f'<li class="ca-{state}"{current}>{esc(label)}</li>')
    note = {"queued": "Waiting for a free worker", "retrying": "Retrying"}.get(
        str(progress.get("stage", "")), ""
    )
    if progress.get("stage") == "retrying" and progress.get("message"):
        note = f"Hit a temporary problem; {progress['message']}"
    return f'<ol class="ca-stages">{"".join(items)}</ol>' + (
        f'<p class="ca-note">{esc(note)}</p>' if note else ""
    )


def stage_times(seconds: dict[str, float]) -> str:
    """How an indexing run spent its time, longest bar first in the pipeline's order."""
    longest = max(seconds.values(), default=0) or 1
    labels = dict(INDEX_STAGES)
    rows = "".join(
        f"<div><span>{esc(labels.get(name, name))}</span>"
        f'<i><b style="width:{max(value / longest * 100, 0.5):.1f}%"></b></i>'
        f"<span>{value:.2f} s</span></div>"
        for name, value in seconds.items()
    )
    return f'<div class="ca-bars">{rows}</div>'


# ---------------------------------------------------------------- code


_TOKEN_RE = re.compile(
    r"(?P<comment>\#.*$)"
    r"|(?P<string>[rbfuRBFU]{0,2}(?:'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"))"
    r"|\b(?P<keyword>and|as|assert|async|await|break|class|continue|def|del|elif|else|except|"
    r"finally|for|from|global|if|import|in|is|lambda|nonlocal|not|or|pass|raise|return|try|"
    r"while|with|yield|None|True|False)\b"
)


def code_lines(excerpt: Excerpt, missing: int = 0) -> str:
    """The excerpt with line numbers, lightly coloured and without shared indent.

    Enough Python to make a few lines readable. Text inside a multi-line
    docstring is left alone, or ordinary words in it would light up as
    keywords.
    """
    out, quote = [], ""
    lines = dedent("\n".join(excerpt.lines)).split("\n")
    for number, line in enumerate(lines, start=excerpt.start):
        opened = quote
        for mark in re.findall(r'"""|\'\'\'', line):
            quote = "" if quote == mark else quote or mark
        if opened or quote or '"""' in line or "'''" in line:
            text = f'<span class="ca-s">{esc(line)}</span>'
        else:
            text = _colour(line)
        out.append(f'<span class="ca-ln">{number}</span><span class="ca-cl">{text or " "}</span>')
    if missing > 0:
        out.append(
            '<span class="ca-ln"></span>'
            f'<span class="ca-cl ca-c">{plural(missing, "more line")}</span>'
        )
    return f'<div class="ca-code" translate="no">{"".join(out)}</div>'


def _colour(line: str) -> str:
    out, at = [], 0
    for match in _TOKEN_RE.finditer(line):
        kind = {"comment": "c", "string": "s", "keyword": "k"}[str(match.lastgroup)]
        out.append(esc(line[at : match.start()]))
        out.append(f'<span class="ca-{kind}">{esc(match[0])}</span>')
        at = match.end()
    return "".join(out) + esc(line[at:])


def evidence(
    sources: Sequence[Source], excerpts: Sequence[Excerpt], repo: dict[str, Any] | None
) -> str:
    """What an answer rests on: each cited place, with its code when known."""
    cards = []
    for source in sources:
        folder = f"<span>{esc(source.folder)}/</span>" if source.folder else ""
        label = (
            f'<span class="ca-path">{folder}<b>{esc(source.name)}</b></span>'
            f'<span class="ca-lines">{"Line" if source.start == source.end else "Lines"} '
            f"{esc(source.lines)}</span>"
        )
        link = source_link(repo, source)
        head = (
            f'<a class="ca-src" href="{esc(link)}" target="_blank" rel="noopener">{label}</a>'
            if link
            else f'<div class="ca-src">{label}</div>'
        )
        code = ""
        if excerpt := excerpt_for(source, excerpts):
            code = code_lines(excerpt, source.end - source.start + 1 - len(excerpt.lines))
        cards.append(f"<li>{head}{code}</li>")
    return (
        f'<div class="ca-evidence"><h3>{plural(len(sources), "source")}</h3>'
        f"<ul>{''.join(cards)}</ul></div>"
    )
