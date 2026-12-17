"""Core domain models.

Pure data structures with validation. This module imports nothing from
other layers of the application and performs no I/O.
"""

from __future__ import annotations

import hashlib
import uuid
from enum import StrEnum

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    ValidationInfo,
    computed_field,
    field_validator,
)

# A fixed namespace UUID. Combined with a chunk's identity string, this
# produces a deterministic ID that is identical on every machine and every run.
CHUNK_NAMESPACE = uuid.UUID("6f1a2b3c-4d5e-6f70-8192-a3b4c5d6e7f8")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def normalise_repo_path(raw: str) -> str:
    """Convert any path to a clean, repo-relative POSIX form.

    Examples:
        "src\\dates.py"   -> "src/dates.py"
        "./src/dates.py"  -> "src/dates.py"
        ".github/ci.py"   -> ".github/ci.py"   (leading dot folders are kept)
    """
    path = raw.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]

    if not path:
        raise ValueError("path must not be empty")
    if path.startswith("/") or (len(path) > 1 and path[1] == ":"):
        raise ValueError(f"path must be repo-relative, got: {raw}")
    if ".." in path.split("/"):
        raise ValueError(f"path must not contain '..', got: {raw}")

    return path


def compute_content_hash(text: str) -> str:
    """Short SHA-256 of text. Used to detect whether content has changed."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class ChunkKind(StrEnum):
    """What a chunk represents in the source tree."""

    FUNCTION = "function"
    METHOD = "method"
    CLASS = "class"
    MODULE = "module"
    FILE_SUMMARY = "file_summary"
    PACKAGE_SUMMARY = "package_summary"


class RetrievalSource(StrEnum):
    """Which retriever surfaced a result."""

    VECTOR = "vector"
    KEYWORD = "keyword"
    BOTH = "both"


# ---------------------------------------------------------------------------
# SourceLocation
# ---------------------------------------------------------------------------


class SourceLocation(BaseModel):
    """A line range within a file.

    Value object: no identity of its own, immutable, comparable by value.
    """

    model_config = ConfigDict(frozen=True)

    file_path: str = Field(description="Repo-relative POSIX path, e.g. src/dates.py")
    start_line: int = Field(ge=1, description="1-based, inclusive")
    end_line: int = Field(ge=1, description="1-based, inclusive")

    @field_validator("file_path")
    @classmethod
    def _normalise_path(cls, v: str) -> str:
        return normalise_repo_path(v)

    @field_validator("end_line")
    @classmethod
    def _end_after_start(cls, v: int, info: ValidationInfo) -> int:
        """A range cannot end before it begins."""
        start = info.data.get("start_line")
        if start is not None and v < start:
            raise ValueError(f"end_line ({v}) must be >= start_line ({start})")
        return v

    @computed_field  # type: ignore[prop-decorator]
    @property
    def line_count(self) -> int:
        """Number of lines covered, inclusive of both endpoints."""
        return self.end_line - self.start_line + 1

    def citation(self) -> str:
        """Render as a citation string, e.g. src/dates.py:12-40"""
        if self.start_line == self.end_line:
            return f"{self.file_path}:{self.start_line}"
        return f"{self.file_path}:{self.start_line}-{self.end_line}"

    def permalink(self, repo_url: str, commit_sha: str) -> str:
        """Build a GitHub link pinned to the exact commit we indexed."""
        base = repo_url.rstrip("/").removesuffix(".git")
        anchor = f"#L{self.start_line}-L{self.end_line}"
        return f"{base}/blob/{commit_sha}/{self.file_path}{anchor}"


# ---------------------------------------------------------------------------
# Chunk
# ---------------------------------------------------------------------------


class Chunk(BaseModel):
    """One indexable unit of code: a function, method, class, or summary.

    Entity: has a stable identity derived from its position in the repository,
    independent of its content.
    """

    model_config = ConfigDict(frozen=True)

    id: str = Field(description="Deterministic UUID5, stable across re-ingests")
    repo_id: str = Field(description="Identifier of the owning repository")
    kind: ChunkKind
    name: str = Field(min_length=1, description="Bare name, e.g. parse_date")
    qualified_name: str = Field(
        min_length=1, description="Dotted path, e.g. src.dates.DateParser.parse"
    )
    location: SourceLocation
    content: str = Field(min_length=1, description="Raw source text")
    content_hash: str = Field(description="SHA-256 prefix of the content")
    signature: str | None = Field(default=None, description="The def line, if any")
    docstring: str | None = None
    parent_class: str | None = None
    language: str = Field(default="python")

    @classmethod
    def create(
        cls,
        *,
        repo_id: str,
        kind: ChunkKind,
        name: str,
        qualified_name: str,
        location: SourceLocation,
        content: str,
        signature: str | None = None,
        docstring: str | None = None,
        parent_class: str | None = None,
        language: str = "python",
    ) -> Chunk:
        """Build a chunk, deriving its ID and content hash.

        Always use this rather than the raw constructor, so identity is
        computed in exactly one place.
        """
        identity = f"{repo_id}::{location.file_path}::{qualified_name}"
        chunk_id = str(uuid.uuid5(CHUNK_NAMESPACE, identity))

        return cls(
            id=chunk_id,
            repo_id=repo_id,
            kind=kind,
            name=name,
            qualified_name=qualified_name,
            location=location,
            content=content,
            content_hash=compute_content_hash(content),
            signature=signature,
            docstring=docstring,
            parent_class=parent_class,
            language=language,
        )

    def embedding_text(self) -> str:
        """The text actually sent to the embedding model.

        Structural context is prepended because a raw function body often
        lacks the vocabulary a natural-language question would use.
        """
        parts = [f"{self.kind.value}: {self.qualified_name}"]

        if self.parent_class:
            parts.append(f"class: {self.parent_class}")
        if self.docstring:
            parts.append(self.docstring.strip())

        parts.append(self.content)
        return "\n".join(parts)

    def citation(self) -> str:
        """Convenience passthrough to the location's citation."""
        return self.location.citation()


# ---------------------------------------------------------------------------
# SearchResult
# ---------------------------------------------------------------------------


class SearchResult(BaseModel):
    """A chunk together with the scoring context that retrieved it."""

    model_config = ConfigDict(frozen=True)

    chunk: Chunk
    score: float = Field(description="Final score after fusion or reranking")
    source: RetrievalSource
    vector_rank: int | None = Field(default=None, ge=1)
    keyword_rank: int | None = Field(default=None, ge=1)
    rerank_score: float | None = None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def was_reranked(self) -> bool:
        return self.rerank_score is not None


# ---------------------------------------------------------------------------
# SourceFile
# ---------------------------------------------------------------------------


class SourceFile(BaseModel):
    """One Python file from a repository, read and cleaned.

    Content is always normalised to '\\n' line endings, so hashes and line
    numbers are identical no matter which operating system read the file.
    """

    model_config = ConfigDict(frozen=True)

    path: str = Field(description="Repo-relative POSIX path")
    content: str = Field(description="Decoded text with '\\n' line endings")
    content_hash: str
    size_bytes: int = Field(ge=0)
    line_count: int = Field(ge=0)
    language: str = "python"

    @field_validator("path")
    @classmethod
    def _normalise_path(cls, v: str) -> str:
        return normalise_repo_path(v)

    @classmethod
    def create(cls, *, path: str, content: str, language: str = "python") -> SourceFile:
        """Build a SourceFile, normalising line endings and deriving metadata."""
        text = content.replace("\r\n", "\n").replace("\r", "\n")

        line_count = text.count("\n")
        if text and not text.endswith("\n"):
            line_count += 1

        return cls(
            path=path,
            content=text,
            content_hash=compute_content_hash(text),
            size_bytes=len(text.encode("utf-8")),
            line_count=line_count,
            language=language,
        )

    @property
    def module_name(self) -> str:
        """Dotted Python module name for this file.

        "src/codeai/dates.py"     -> "src.codeai.dates"
        "src/codeai/__init__.py"  -> "src.codeai"
        """
        parts = self.path.removesuffix(".py").split("/")
        if parts[-1] == "__init__":
            parts = parts[:-1]
        return ".".join(parts)


# ---------------------------------------------------------------------------
# RepoSnapshot
# ---------------------------------------------------------------------------


class RepoSnapshot(BaseModel):
    """Everything the crawler found in one repository at one commit."""

    model_config = ConfigDict(frozen=True)

    repo_id: str = Field(description="e.g. psf/requests or local/myproject-1a2b3c4d")
    source_url: str | None = Field(default=None, description="Clone URL, if from GitHub")
    commit_sha: str | None = Field(default=None, description="None if not a git repo")
    root_path: str = Field(description="Absolute path of the checkout on this machine")
    files: tuple[SourceFile, ...]
    skipped: dict[str, int] = Field(default_factory=dict)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def file_count(self) -> int:
        return len(self.files)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_bytes(self) -> int:
        return sum(f.size_bytes for f in self.files)


# ---------------------------------------------------------------------------
# Call graph
# ---------------------------------------------------------------------------


class SymbolKind(StrEnum):
    """What a node in the call graph represents."""

    FUNCTION = "function"
    METHOD = "method"
    CLASS = "class"


class Symbol(BaseModel):
    """One callable definition, addressed by its fully-qualified name.

    A bare name is ambiguous — most repositories contain many functions
    called `run` or `main` — so the FQN is what the graph keys on.
    """

    model_config = ConfigDict(frozen=True)

    qualified_name: str = Field(min_length=1, description="e.g. requests.api.get")
    name: str = Field(min_length=1, description="Bare name, e.g. get")
    kind: SymbolKind
    module: str = Field(description="Dotted module path, e.g. requests.api")
    location: SourceLocation
    parent_class: str | None = None
    signature: str | None = None


class CallEdge(BaseModel):
    """A resolved call: `caller` invokes `callee` at `location`."""

    model_config = ConfigDict(frozen=True)

    caller: str = Field(min_length=1, description="FQN of the calling function")
    callee: str = Field(min_length=1, description="FQN of the called symbol")
    location: SourceLocation = Field(description="Where the call appears")


class CallGraph(BaseModel):
    """A directed graph of who calls whom, plus the symbols it connects.

    Adjacency is built once on construction: a graph is queried far more
    often than it is built, and scanning every edge per query would make
    traversal quadratic.
    """

    model_config = ConfigDict(frozen=True)

    repo_id: str
    symbols: dict[str, Symbol] = Field(default_factory=dict)
    edges: tuple[CallEdge, ...] = ()
    # Why call sites could not be resolved, counted by reason. Kept because
    # a resolution rate you cannot see is a resolution rate you cannot trust.
    unresolved: dict[str, int] = Field(default_factory=dict)

    _callees: dict[str, set[str]] = PrivateAttr(default_factory=dict)
    _callers: dict[str, set[str]] = PrivateAttr(default_factory=dict)

    def model_post_init(self, __context: object) -> None:
        callees: dict[str, set[str]] = {}
        callers: dict[str, set[str]] = {}
        for edge in self.edges:
            callees.setdefault(edge.caller, set()).add(edge.callee)
            callers.setdefault(edge.callee, set()).add(edge.caller)
        self._callees = callees
        self._callers = callers

    # ---------- queries ----------

    def callers_of(self, qualified_name: str) -> list[str]:
        """Who calls this directly. Sorted for deterministic output."""
        return sorted(self._callers.get(qualified_name, set()))

    def callees_of(self, qualified_name: str) -> list[str]:
        """What this calls directly."""
        return sorted(self._callees.get(qualified_name, set()))

    def blast_radius(self, qualified_name: str, depth: int = 3) -> dict[str, int]:
        """Everything transitively reachable *upward* from a symbol.

        Answers "what could break if I change this" by walking callers, not
        callees: the risk of a change lives in the code that depends on it.

        Returns each reachable symbol mapped to its distance in hops.
        Breadth-first, so the first time a symbol is seen is via its
        shortest path, and a cycle cannot loop forever.
        """
        seen: dict[str, int] = {}
        frontier = [qualified_name]

        for distance in range(1, depth + 1):
            next_frontier: list[str] = []
            for node in frontier:
                for caller in self._callers.get(node, set()):
                    if caller not in seen and caller != qualified_name:
                        seen[caller] = distance
                        next_frontier.append(caller)
            if not next_frontier:
                break
            frontier = next_frontier

        return seen

    def symbols_in_file(self, file_path: str) -> list[Symbol]:
        return sorted(
            (s for s in self.symbols.values() if s.location.file_path == file_path),
            key=lambda s: s.location.start_line,
        )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def symbol_count(self) -> int:
        return len(self.symbols)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def edge_count(self) -> int:
        return len(self.edges)
