"""Build a symbol table: every function, method and class, by qualified name.

Two jobs, and the second is the subtle one.

1. Walk each file's AST and record definitions with their line ranges.

2. Work out each file's *importable* module path. This is not the same as
   its file path. A repository laid out as `src/requests/adapters.py` is
   imported as `requests.adapters`, because `src/` is a source root, not a
   package. Getting this wrong makes every cross-file import unresolvable,
   so source roots are detected rather than assumed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import tree_sitter_python as tspython
from tree_sitter import Language, Node, Parser

from codeai.domain import SourceFile, SourceLocation, Symbol, SymbolKind

logger = logging.getLogger(__name__)

PY_LANGUAGE = Language(tspython.language())

_FUNCTION = "function_definition"
_CLASS = "class_definition"
_DECORATED = "decorated_definition"


@dataclass(frozen=True, slots=True)
class ModuleMap:
    """Maps repo-relative file paths to importable dotted module paths."""

    by_path: dict[str, str]  # "src/requests/api.py" -> "requests.api"
    by_module: dict[str, str]  # "requests.api" -> "src/requests/api.py"
    source_roots: tuple[str, ...]  # e.g. ("src",) or ("",) for repo root

    def module_for(self, file_path: str) -> str | None:
        return self.by_path.get(file_path)

    def path_for(self, module: str) -> str | None:
        return self.by_module.get(module)


def build_module_map(files: list[SourceFile]) -> ModuleMap:
    """Detect source roots, then derive each file's importable module path.

    A directory is a package if it holds __init__.py. The source root is the
    parent of the *topmost* package in a chain, because that is the directory
    Python would have on its path.

        src/requests/__init__.py   -> package chain "requests" under "src"
                                   -> source root "src"
                                   -> src/requests/api.py is "requests.api"

    Files under no package (scripts, conftest.py, standalone test files) fall
    back to their path with separators turned into dots. They are still
    addressable; they just cannot be reached by an absolute import.
    """
    package_dirs = {_parent_of(f.path) for f in files if f.path.endswith("/__init__.py")}
    # A bare "__init__.py" at the repository root makes the root a package.
    if any(f.path == "__init__.py" for f in files):
        package_dirs.add("")

    roots: set[str] = set()
    for directory in package_dirs:
        top = directory
        # Climb while the parent is also a package: the whole chain is one
        # importable namespace, and only what sits above it is a root.
        while True:
            parent = _parent_of(top)
            if parent == top or parent not in package_dirs:
                break
            top = parent
        roots.add(_parent_of(top))

    if not roots:
        roots.add("")  # flat repository: everything is relative to the root

    # Longest root first, so a nested root wins over a shallower one.
    ordered_roots = tuple(sorted(roots, key=len, reverse=True))

    by_path: dict[str, str] = {}
    by_module: dict[str, str] = {}

    for source_file in files:
        module = _module_name(source_file.path, ordered_roots)
        by_path[source_file.path] = module
        # First file wins on collision. Two files can map to the same module
        # when a repository ships several source roots (a package and its
        # tests fixtures, say); the graph only needs one target.
        by_module.setdefault(module, source_file.path)

    logger.info(
        "module map: %d files, source roots %s",
        len(by_path),
        [r or "<repo root>" for r in ordered_roots],
    )
    return ModuleMap(by_path=by_path, by_module=by_module, source_roots=ordered_roots)


def _parent_of(path: str) -> str:
    return path.rsplit("/", 1)[0] if "/" in path else ""


def _module_name(file_path: str, roots: tuple[str, ...]) -> str:
    relative = file_path
    for root in roots:
        if not root:
            break
        if file_path.startswith(root + "/"):
            relative = file_path[len(root) + 1 :]
            break

    parts = relative.removesuffix(".py").split("/")
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]  # a package's __init__ *is* the package
    return ".".join(p for p in parts if p)


class SymbolRegistry:
    """Extracts every definition in a repository, keyed by qualified name.

    One parser per instance: Tree-sitter parsers hold mutable state and are
    not safe to share across threads.
    """

    def __init__(self) -> None:
        self._parser = Parser(PY_LANGUAGE)

    def index(self, files: list[SourceFile], module_map: ModuleMap) -> dict[str, Symbol]:
        symbols: dict[str, Symbol] = {}
        for source_file in files:
            module = module_map.module_for(source_file.path) or source_file.module_name
            self._index_file(source_file, module, symbols)

        logger.info("registry: %d symbols across %d files", len(symbols), len(files))
        return symbols

    def _index_file(self, source_file: SourceFile, module: str, out: dict[str, Symbol]) -> None:
        if not source_file.content.strip():
            return

        source = source_file.content.encode("utf-8")
        root = self._parser.parse(source).root_node
        self._walk(root, source, source_file.path, module, None, out)

    def _walk(
        self,
        block: Node,
        source: bytes,
        file_path: str,
        prefix: str,
        parent_class: str | None,
        out: dict[str, Symbol],
    ) -> None:
        """Record definitions directly inside `block`, recursing into classes.

        Functions are not descended into: a closure is part of its enclosing
        function, not a separately callable target.
        """
        for child in block.named_children:
            outer, definition = _unwrap(child)
            if definition is None:
                continue

            name = _identifier(definition, source)
            if name is None:
                continue

            qualified = f"{prefix}.{name}" if prefix else name
            # Overloads, property setters and conditional definitions repeat a
            # name in one scope. First definition wins, so the graph points at
            # one stable target rather than flickering between them.
            if qualified in out:
                continue

            is_class = definition.type == _CLASS
            kind = (
                SymbolKind.CLASS
                if is_class
                else (SymbolKind.METHOD if parent_class else SymbolKind.FUNCTION)
            )

            out[qualified] = Symbol(
                qualified_name=qualified,
                name=name,
                kind=kind,
                module=prefix,
                location=SourceLocation(
                    file_path=file_path,
                    start_line=outer.start_point[0] + 1,  # 0-based row -> 1-based
                    end_line=outer.end_point[0] + 1,
                ),
                parent_class=parent_class,
                signature=_signature(definition, source),
            )

            if is_class:
                body = definition.child_by_field_name("body")
                if body is not None:
                    self._walk(body, source, file_path, qualified, qualified, out)


# ---------- node helpers ----------


def _unwrap(node: Node) -> tuple[Node, Node | None]:
    """Return (node including decorators, the def/class node or None)."""
    if node.type == _DECORATED:
        inner = node.child_by_field_name("definition")
        if inner is not None and inner.type in (_FUNCTION, _CLASS):
            return node, inner
        return node, None
    if node.type in (_FUNCTION, _CLASS):
        return node, node
    return node, None


def _identifier(definition: Node, source: bytes) -> str | None:
    name_node = definition.child_by_field_name("name")
    if name_node is None:
        return None
    # Sliced from bytes: Tree-sitter reports byte offsets, which diverge from
    # character offsets the moment a file contains non-ASCII text.
    return source[name_node.start_byte : name_node.end_byte].decode("utf-8", "replace")


def _signature(definition: Node, source: bytes) -> str:
    body = definition.child_by_field_name("body")
    end = body.start_byte if body is not None else definition.end_byte
    return " ".join(source[definition.start_byte : end].decode("utf-8", "replace").split())
