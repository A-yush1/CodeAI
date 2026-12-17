"""Split a Python SourceFile into AST-aligned Chunks using Tree-sitter.

Output per file:
  - one MODULE chunk: the file with every function/class body collapsed
  - one CLASS chunk per class: header, docstring, attributes, method signatures
  - one FUNCTION or METHOD chunk per def (nested defs stay inside their parent)
  - chunks larger than the embedding budget are split into overlapping parts

Tree-sitter parses; it never executes. Files with syntax errors are still
chunked, using whatever parsed successfully.
"""

from __future__ import annotations

import ast
import logging
from dataclasses import dataclass, field

import tree_sitter_python as tspython
from tree_sitter import Language, Node, Parser

from codeai.domain import Chunk, ChunkKind, SourceFile, SourceLocation

logger = logging.getLogger(__name__)

PY_LANGUAGE = Language(tspython.language())

_FUNCTION = "function_definition"
_CLASS = "class_definition"
_DECORATED = "decorated_definition"


@dataclass(frozen=True, slots=True)
class ChunkerConfig:
    # bge-small reads at most 512 tokens (~2,000 chars of code) and silently
    # truncates beyond that, so oversized chunks must be split.
    max_chunk_chars: int = 2_000
    overlap_lines: int = 5
    include_module_chunk: bool = True


@dataclass(slots=True)
class _FileContext:
    """Everything the helpers need about the file currently being chunked."""

    file: SourceFile
    repo_id: str
    source: bytes  # UTF-8 bytes; Tree-sitter reports byte offsets
    lines: list[str]  # content split on '\n'; index = 0-based row
    # How many times each qualified name has been emitted in this file.
    # Python allows the same name to be defined more than once (property
    # setters, conditional definitions), and chunk identity is derived from
    # the qualified name, so repeats must be disambiguated or they would
    # overwrite each other in the index.
    name_counts: dict[str, int] = field(default_factory=dict)

    @property
    def last_row(self) -> int:
        """The 0-based row of the file's last real line.

        `split("\\n")` on text ending in a newline produces one extra, empty
        element after the last line. Using `len(lines) - 1` as the last row
        therefore pointed one line past the end of almost every file, and
        every module chunk cited a line that does not exist.
        """
        last = len(self.lines) - 1
        if last > 0 and self.lines[last] == "":
            last -= 1
        return max(last, 0)

    def unique_qualified_name(self, qualified: str) -> str:
        seen = self.name_counts.get(qualified, 0)
        self.name_counts[qualified] = seen + 1
        # First definition keeps the clean name, so the common case stays
        # stable across re-ingests.
        return qualified if seen == 0 else f"{qualified}#{seen + 1}"


class PythonChunker:
    """Turns one Python file into a list of chunks.

    Not thread-safe: Tree-sitter parsers hold mutable state, so use one
    chunker instance per worker.
    """

    def __init__(self, config: ChunkerConfig | None = None) -> None:
        self._config = config or ChunkerConfig()
        self._parser = Parser(PY_LANGUAGE)

    # ---------- public API ----------

    def chunk(self, file: SourceFile, repo_id: str) -> list[Chunk]:
        if not file.content.strip():
            return []  # empty __init__.py and similar: nothing to index

        source = file.content.encode("utf-8")
        root = self._parser.parse(source).root_node
        if root.has_error:
            logger.warning("syntax errors in %s; chunking what parsed", file.path)

        ctx = _FileContext(
            file=file,
            repo_id=repo_id,
            source=source,
            lines=file.content.split("\n"),
        )
        chunks: list[Chunk] = []

        if self._config.include_module_chunk:
            self._emit_module(ctx, root, chunks)

        self._walk_block(ctx, root, prefix=file.module_name, parent_class=None, out=chunks)
        return chunks

    # ---------- tree walking ----------

    def _walk_block(
        self,
        ctx: _FileContext,
        block: Node,
        prefix: str,
        parent_class: str | None,
        out: list[Chunk],
    ) -> None:
        """Emit chunks for every def/class directly inside `block`.

        Recurses into classes (methods and nested classes get their own
        chunks) but not into functions: an inner closure is meaningless
        without the function that encloses it.
        """
        for child in block.named_children:
            outer, definition = _unwrap_decorated(child)
            if definition is None:
                continue

            name = _identifier(ctx, definition)
            if name is None:
                continue

            # @overload stubs are type declarations with an empty body; the
            # real implementation follows under the same name. Indexing them
            # adds noise and nothing searchable.
            if definition.type == _FUNCTION and _is_overload_stub(ctx, outer):
                continue

            qualified = ctx.unique_qualified_name(_join(prefix, name))

            if definition.type == _FUNCTION:
                kind = ChunkKind.METHOD if parent_class else ChunkKind.FUNCTION
                self._emit(
                    ctx,
                    kind=kind,
                    name=name,
                    qualified_name=qualified,
                    # `outer` so decorator lines are part of the chunk.
                    start_row=outer.start_point[0],
                    end_row=outer.end_point[0],
                    content=_slice_rows(ctx, outer.start_point[0], outer.end_point[0]),
                    signature=_signature(ctx, definition),
                    docstring=_docstring(ctx, definition.child_by_field_name("body")),
                    parent_class=parent_class,
                    out=out,
                )

            elif definition.type == _CLASS:
                body = definition.child_by_field_name("body")
                self._emit(
                    ctx,
                    kind=ChunkKind.CLASS,
                    name=name,
                    qualified_name=qualified,
                    start_row=outer.start_point[0],
                    end_row=outer.end_point[0],
                    # Skeleton, not full body: keeps the class chunk small and
                    # makes it match "what does this class do?" questions.
                    content=_skeleton(ctx, outer, body),
                    signature=_signature(ctx, definition),
                    docstring=_docstring(ctx, body),
                    parent_class=parent_class,
                    out=out,
                )
                if body is not None:
                    self._walk_block(ctx, body, prefix=qualified, parent_class=qualified, out=out)

    def _emit_module(self, ctx: _FileContext, root: Node, out: list[Chunk]) -> None:
        """One skeleton chunk for the whole file: imports, constants, signatures."""
        content = _skeleton(ctx, root, root)
        if not content.strip():
            return
        stem = ctx.file.path.rsplit("/", 1)[-1].removesuffix(".py")
        self._emit(
            ctx,
            kind=ChunkKind.MODULE,
            name=stem,
            qualified_name=ctx.file.module_name or stem,
            start_row=0,
            end_row=ctx.last_row,
            content=content,
            signature=None,
            docstring=_docstring(ctx, root),
            parent_class=None,
            out=out,
        )

    # ---------- chunk creation and splitting ----------

    def _emit(
        self,
        ctx: _FileContext,
        *,
        kind: ChunkKind,
        name: str,
        qualified_name: str,
        start_row: int,
        end_row: int,
        content: str,
        signature: str | None,
        docstring: str | None,
        parent_class: str | None,
        out: list[Chunk],
    ) -> None:
        if not content.strip():
            return

        budget = self._config.max_chunk_chars

        if len(content) <= budget:
            parts: list[tuple[str, int, int]] = [(content, start_row, end_row)]

        elif kind in (ChunkKind.FUNCTION, ChunkKind.METHOD):
            # Raw code is a contiguous slice of the file, so each part can
            # carry its own exact line range.
            parts = [
                (_slice_rows(ctx, w_start, w_end), w_start, w_end)
                for w_start, w_end in self._windows(start_row, end_row, ctx)
            ]
        else:
            # A skeleton is assembled text, not a contiguous slice, so parts
            # cannot be given narrower line ranges. Each keeps the full class
            # or module range, which is still a truthful citation.
            parts = [
                (text, start_row, end_row)
                for text in _split_to_budget(content, budget, self._config.overlap_lines)
            ]

        # A window can hold nothing but blank lines — seen in sympy, where a
        # function made of 6,000-character lines separated by blank ones
        # split into windows of one line each. An empty chunk has nothing to
        # embed and fails validation, so empty parts are dropped *before*
        # numbering, keeping the #partN ids contiguous and deterministic.
        parts = [part for part in parts if part[0].strip()]

        for index, (part_content, w_start, w_end) in enumerate(parts, start=1):
            # Deterministic suffix keeps part IDs stable across re-ingests.
            part_qname = qualified_name if len(parts) == 1 else f"{qualified_name}#part{index}"
            out.append(
                Chunk.create(
                    repo_id=ctx.repo_id,
                    kind=kind,
                    name=name,
                    qualified_name=part_qname,
                    location=SourceLocation(
                        file_path=ctx.file.path,
                        start_line=w_start + 1,  # 0-based row -> 1-based line
                        end_line=w_end + 1,
                    ),
                    content=part_content,
                    signature=signature,
                    docstring=docstring,
                    parent_class=parent_class,
                )
            )

    def _windows(self, start_row: int, end_row: int, ctx: _FileContext) -> list[tuple[int, int]]:
        """Overlapping row windows, each within the character budget.

        Overlap means code sitting at a split point appears complete in at
        least one window.
        """
        budget = self._config.max_chunk_chars
        windows: list[tuple[int, int]] = []
        begin = start_row

        while begin <= end_row:
            size = 0
            stop = begin
            # Always take at least one line, even if that line alone is huge.
            while stop <= end_row and (stop == begin or size + len(ctx.lines[stop]) + 1 <= budget):
                size += len(ctx.lines[stop]) + 1
                stop += 1
            windows.append((begin, stop - 1))
            if stop > end_row:
                break
            # Step back by the overlap, but always make forward progress.
            begin = max(stop - self._config.overlap_lines, begin + 1)

        return windows


# ---------- node helpers (pure functions) ----------


def _unwrap_decorated(node: Node) -> tuple[Node, Node | None]:
    """Return (outer node incl. decorators, the actual def/class node or None).

    A decorated function is a `decorated_definition` wrapping the real
    `function_definition`, so the outer node is what carries the @lines.
    """
    if node.type == _DECORATED:
        inner = node.child_by_field_name("definition")
        if inner is not None and inner.type in (_FUNCTION, _CLASS):
            return node, inner
        return node, None
    if node.type in (_FUNCTION, _CLASS):
        return node, node
    return node, None


def _is_overload_stub(ctx: _FileContext, outer: Node) -> bool:
    """True for a def carrying @overload / @typing.overload.

    These are type declarations with an empty body; the real implementation
    follows under the same name.
    """
    if outer.type != _DECORATED:
        return False
    for child in outer.named_children:
        if child.type != "decorator":
            continue
        text = ctx.source[child.start_byte : child.end_byte].decode("utf-8", "replace")
        if text.strip().removeprefix("@").split("(")[0].split(".")[-1] == "overload":
            return True
    return False


def _split_to_budget(text: str, budget: int, overlap_lines: int) -> list[str]:
    """Split assembled text into overlapping pieces within a character budget."""
    lines = text.split("\n")
    pieces: list[str] = []
    begin = 0

    while begin < len(lines):
        size = 0
        stop = begin
        # Always take at least one line, even if that line alone exceeds the budget.
        while stop < len(lines) and (stop == begin or size + len(lines[stop]) + 1 <= budget):
            size += len(lines[stop]) + 1
            stop += 1
        pieces.append("\n".join(lines[begin:stop]))
        if stop >= len(lines):
            break
        begin = max(stop - overlap_lines, begin + 1)  # always move forward

    return pieces


def _identifier(ctx: _FileContext, definition: Node) -> str | None:
    name_node = definition.child_by_field_name("name")
    if name_node is None:
        return None
    # Sliced from bytes: Tree-sitter offsets are byte offsets, and byte and
    # character positions diverge as soon as a file contains non-ASCII text.
    return ctx.source[name_node.start_byte : name_node.end_byte].decode("utf-8", "replace")


def _join(prefix: str, name: str) -> str:
    return f"{prefix}.{name}" if prefix else name


def _slice_rows(ctx: _FileContext, start_row: int, end_row: int) -> str:
    """Whole lines start_row..end_row inclusive, exactly as in the file.

    Line-based slicing guarantees chunk content lines up with the line
    numbers stored for citations.
    """
    return "\n".join(ctx.lines[start_row : end_row + 1])


def _signature(ctx: _FileContext, definition: Node) -> str:
    """Header text from 'def'/'class' up to the body, whitespace collapsed.

    e.g. 'def parse(self, raw: str) -> datetime:'
    """
    body = definition.child_by_field_name("body")
    end = body.start_byte if body is not None else definition.end_byte
    header = ctx.source[definition.start_byte : end].decode("utf-8", "replace")
    return " ".join(header.split())


def _docstring(ctx: _FileContext, body: Node | None) -> str | None:
    """A docstring is just a string literal as the first statement of a body."""
    if body is None or not body.named_children:
        return None
    first = body.named_children[0]
    if first.type != "expression_statement" or not first.named_children:
        return None
    literal = first.named_children[0]
    if literal.type != "string":
        return None

    raw = ctx.source[literal.start_byte : literal.end_byte].decode("utf-8", "replace")
    try:
        # literal_eval handles quoting, prefixes and escapes, and evaluates
        # literals only, so it cannot execute code from an untrusted repo.
        value = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return None
    return value.strip() if isinstance(value, str) and value.strip() else None


def _skeleton(ctx: _FileContext, outer: Node, body: Node | None) -> str:
    """Text of `outer` with each direct child def/class body collapsed to '...'.

    Keeps decorators, signatures, class attributes and everything else, so the
    result reads as an overview of the class or module.
    """
    start_row, end_row = outer.start_point[0], outer.end_point[0]
    elided: list[tuple[int, int]] = []

    if body is not None:
        for child in body.named_children:
            _, definition = _unwrap_decorated(child)
            if definition is None:
                continue
            inner_body = definition.child_by_field_name("body")
            if inner_body is None:
                continue
            b_start, b_end = inner_body.start_point[0], inner_body.end_point[0]
            # Skip one-liners like `def f(): return 1`, where the body starts
            # on the signature's own row and cannot be replaced by itself.
            if b_start > definition.start_point[0]:
                elided.append((b_start, b_end))

    out_lines: list[str] = []
    row = start_row
    for b_start, b_end in elided:
        out_lines.extend(ctx.lines[row:b_start])
        first = ctx.lines[b_start]
        indent = first[: len(first) - len(first.lstrip())]
        out_lines.append(f"{indent}...")
        row = b_end + 1
    out_lines.extend(ctx.lines[row : end_row + 1])

    return "\n".join(out_lines)
