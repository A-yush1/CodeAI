"""The tools the agent can call, and the registry that runs them.

Five capabilities, each answering a question the others cannot:

    search_code   meaning        "where is authentication handled?"
    grep_code     exact text     "every line containing timeout="
    read_file     raw source     "show me lines 40-80 of adapters.py"
    get_callers   structure up   "what breaks if I change this?"
    get_callees   structure down "what does this function depend on?"

A tool's *description* is its interface: the model never sees the code, only
the name, description and parameter schema. A vague description produces a
tool the model either ignores or misuses, so each one states plainly what it
is for and when to prefer it.

Every tool returns a string, because that is what goes back into the
conversation. Results are truncated to a token budget — an unbounded tool
result can consume the whole context window and push out the question.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from codeai.domain import CallGraph
from codeai.llm.models import ToolSpec
from codeai.observability import traced
from codeai.retrieval.hybrid import HybridRetriever

logger = logging.getLogger(__name__)

# Per-result and per-call limits. A single tool result that fills the context
# leaves no room for the question, the history, or the answer.
MAX_RESULT_CHARS = 4_000
MAX_FILE_LINES = 200
MAX_GREP_MATCHES = 40


@dataclass(frozen=True, slots=True)
class ToolContext:
    """Everything the tools need to do their work.

    Passed in rather than reached for, so the same tools run against a real
    index or an in-memory fixture with no change.
    """

    collection: str
    repo_root: Path
    retriever: HybridRetriever
    call_graph: CallGraph
    repo_url: str | None = None
    commit_sha: str | None = None


@dataclass(frozen=True, slots=True)
class Tool:
    """One callable capability, with the schema the model sees."""

    spec: ToolSpec
    run: Callable[[ToolContext, dict[str, object]], str]


# ---------------------------------------------------------------------------
# Implementations
# ---------------------------------------------------------------------------


def _search_code(ctx: ToolContext, args: dict[str, object]) -> str:
    query = str(args.get("query", "")).strip()
    if not query:
        return "Error: 'query' is required."

    limit = _clamp(args.get("limit", 5), 1, 10)
    results, _ = ctx.retriever.search(ctx.collection, query, limit=limit)

    if not results:
        # An explicit "nothing found" is better than an empty string: it
        # tells the model to try different wording rather than assume the
        # tool is broken.
        return f"No code found matching {query!r}. Try different wording."

    parts: list[str] = []
    for index, result in enumerate(results, start=1):
        chunk = result.chunk
        body = chunk.content[:1200]
        truncated = "\n... (truncated)" if len(chunk.content) > 1200 else ""
        parts.append(f"[{index}] {chunk.qualified_name}  ({chunk.citation()})\n{body}{truncated}")
    return _cap("\n\n".join(parts))


def _grep_code(ctx: ToolContext, args: dict[str, object]) -> str:
    pattern = str(args.get("pattern", "")).strip()
    if not pattern:
        return "Error: 'pattern' is required."

    try:
        # Compiled once and reused. An invalid pattern is the model's
        # mistake, so it gets a message it can act on rather than a crash.
        regex = re.compile(pattern)
    except re.error as exc:
        return f"Error: invalid regular expression: {exc}"

    matches: list[str] = []
    for path in sorted(ctx.repo_root.rglob("*.py")):
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        relative = path.relative_to(ctx.repo_root).as_posix()
        for line_number, line in enumerate(text.splitlines(), start=1):
            if regex.search(line):
                matches.append(f"{relative}:{line_number}: {line.strip()[:160]}")
                if len(matches) >= MAX_GREP_MATCHES:
                    matches.append(f"... stopped at {MAX_GREP_MATCHES} matches")
                    return _cap("\n".join(matches))

    return _cap("\n".join(matches)) if matches else f"No lines match {pattern!r}."


def _read_file(ctx: ToolContext, args: dict[str, object]) -> str:
    raw_path = str(args.get("file_path", "")).strip()
    if not raw_path:
        return "Error: 'file_path' is required."

    target = (ctx.repo_root / raw_path).resolve()
    # Containment check: the model can ask for any path, including
    # '../../etc/passwd'. Resolving first and comparing against the root is
    # what stops a crafted question from reading outside the repository.
    if not target.is_relative_to(ctx.repo_root.resolve()):
        return "Error: path is outside the repository."
    if not target.is_file():
        return f"Error: no such file: {raw_path}"

    try:
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return f"Error: could not read {raw_path}: {exc}"

    start = _clamp(args.get("start_line", 1), 1, max(len(lines), 1))
    end_default = min(start + MAX_FILE_LINES - 1, len(lines))
    end = _clamp(args.get("end_line", end_default), start, len(lines))
    end = min(end, start + MAX_FILE_LINES - 1)

    # Line numbers are included so the model can cite precisely rather than
    # counting lines itself, which it does badly.
    numbered = "\n".join(
        f"{number:>5} | {text}" for number, text in enumerate(lines[start - 1 : end], start=start)
    )
    header = f"{raw_path} lines {start}-{end} of {len(lines)}"
    return _cap(f"{header}\n{numbered}")


def _get_callers(ctx: ToolContext, args: dict[str, object]) -> str:
    name = str(args.get("qualified_name", "")).strip()
    if not name:
        return "Error: 'qualified_name' is required."

    resolved = _resolve_symbol(ctx.call_graph, name)
    if resolved is None:
        return _not_found(ctx.call_graph, name)

    callers = ctx.call_graph.callers_of(resolved)
    depth = _clamp(args.get("depth", 1), 1, 3)

    lines = [f"{resolved} is called by {len(callers)} symbol(s):"]
    for caller in callers:
        symbol = ctx.call_graph.symbols.get(caller)
        location = f"  ({symbol.location.citation()})" if symbol else ""
        lines.append(f"  {caller}{location}")

    if depth > 1:
        blast = ctx.call_graph.blast_radius(resolved, depth=depth)
        indirect = {k: v for k, v in blast.items() if v > 1}
        lines.append(
            f"\nBlast radius within {depth} hops: {len(blast)} symbols ({len(indirect)} indirect)."
        )
        for symbol_name, distance in sorted(indirect.items(), key=lambda x: x[1])[:15]:
            lines.append(f"  {distance} hops: {symbol_name}")

    if not callers:
        # Distinguishing "no callers" from "not found" matters: the first is
        # an answer (public API or dead code), the second is a bad argument.
        lines.append(
            "  (none in this repository - it may be public API, an entry "
            "point, or called dynamically)"
        )
    return _cap("\n".join(lines))


def _get_callees(ctx: ToolContext, args: dict[str, object]) -> str:
    name = str(args.get("qualified_name", "")).strip()
    if not name:
        return "Error: 'qualified_name' is required."

    resolved = _resolve_symbol(ctx.call_graph, name)
    if resolved is None:
        return _not_found(ctx.call_graph, name)

    callees = ctx.call_graph.callees_of(resolved)
    lines = [f"{resolved} calls {len(callees)} symbol(s) in this repository:"]
    for callee in callees:
        symbol = ctx.call_graph.symbols.get(callee)
        location = f"  ({symbol.location.citation()})" if symbol else ""
        lines.append(f"  {callee}{location}")

    if not callees:
        lines.append("  (none - it may only call the standard library or third-party code)")
    return _cap("\n".join(lines))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _resolve_symbol(graph: CallGraph, name: str) -> str | None:
    """Accept a partial name, since the model rarely has the full FQN.

    Exact match first, then a unique suffix match: 'Session.send' should find
    'requests.sessions.Session.send'. Ambiguous suffixes return None rather
    than picking one, because guessing produces confidently wrong answers.
    """
    if name in graph.symbols:
        return name

    suffix_matches = [key for key in graph.symbols if key.endswith(f".{name}") or key == name]
    if len(suffix_matches) == 1:
        return suffix_matches[0]

    return None


def _not_found(graph: CallGraph, name: str) -> str:
    """Report a miss with candidates, so the model can retry usefully."""
    lowered = name.lower()
    candidates = sorted(k for k in graph.symbols if lowered in k.lower())[:8]
    if not candidates:
        return f"Symbol {name!r} not found in the call graph."
    return f"Symbol {name!r} is ambiguous or not found. Did you mean one of:\n" + "\n".join(
        f"  {c}" for c in candidates
    )


def _clamp(value: object, low: int, high: int) -> int:
    """Coerce a model-supplied number into a valid range.

    Models pass strings, floats and nonsense for integer parameters. Clamping
    beats validating-and-erroring: a slightly wrong limit still answers the
    question, while an error costs another round trip.
    """
    try:
        number = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return low
    return max(low, min(high, number))


def _cap(text: str) -> str:
    if len(text) <= MAX_RESULT_CHARS:
        return text
    return text[:MAX_RESULT_CHARS] + "\n... (result truncated)"


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

TOOLS: dict[str, Tool] = {
    "search_code": Tool(
        spec=ToolSpec(
            name="search_code",
            description=(
                "Search the repository by meaning. Use this first for "
                "conceptual questions such as 'where is authentication "
                "handled'. Returns matching functions and classes with their "
                "source and file:line locations."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "What to look for, in plain language.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "How many results to return (1-10).",
                    },
                },
                "required": ["query"],
            },
        ),
        run=_search_code,
    ),
    "grep_code": Tool(
        spec=ToolSpec(
            name="grep_code",
            description=(
                "Find exact text or a regular expression across all Python "
                "files. Use this when you need every occurrence of a literal "
                "string, such as a config key or an error message. Prefer "
                "search_code for conceptual questions."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "A Python regular expression.",
                    }
                },
                "required": ["pattern"],
            },
        ),
        run=_grep_code,
    ),
    "read_file": Tool(
        spec=ToolSpec(
            name="read_file",
            description=(
                "Read numbered lines from a file. Use this after a search to "
                "see the full context around a result, or to check exactly "
                "what a function does before making a claim about it."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Repository-relative path.",
                    },
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["file_path"],
            },
        ),
        run=_read_file,
    ),
    "get_callers": Tool(
        spec=ToolSpec(
            name="get_callers",
            description=(
                "List everything that calls a function or class, from the "
                "static call graph. Use this to answer impact questions - "
                "what depends on this, what would break if it changed. Set "
                "depth above 1 for indirect callers."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "qualified_name": {
                        "type": "string",
                        "description": (
                            "Dotted name, e.g. requests.utils.super_len. A "
                            "partial name such as Session.send also works if "
                            "it is unambiguous."
                        ),
                    },
                    "depth": {
                        "type": "integer",
                        "description": "Hops to follow (1-3). Default 1.",
                    },
                },
                "required": ["qualified_name"],
            },
        ),
        run=_get_callers,
    ),
    "get_callees": Tool(
        spec=ToolSpec(
            name="get_callees",
            description=(
                "List what a function calls inside this repository. Use this "
                "to understand what a function depends on before changing it."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "qualified_name": {
                        "type": "string",
                        "description": "Dotted name of the function or class.",
                    }
                },
                "required": ["qualified_name"],
            },
        ),
        run=_get_callees,
    ),
}


def tool_specs() -> list[ToolSpec]:
    return [tool.spec for tool in TOOLS.values()]


@traced(run_type="tool", name="agent.tool")
def run_tool(name: str, ctx: ToolContext, arguments: dict[str, object]) -> str:
    """Execute a tool, converting any failure into a message for the model.

    A tool that raises would end the request. A tool that returns an error
    string lets the model read it and try something else, which is usually
    what a human would do.
    """
    tool = TOOLS.get(name)
    if tool is None:
        return f"Error: unknown tool {name!r}. Available: {', '.join(TOOLS)}"

    try:
        return tool.run(ctx, arguments)
    except Exception as exc:  # noqa: BLE001 - deliberately broad
        logger.exception("tool %s failed", name)
        return f"Error: {name} failed: {type(exc).__name__}: {exc}"
