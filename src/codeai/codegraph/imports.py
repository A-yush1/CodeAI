"""Parse a file's imports into a local-name -> qualified-name table.

This is what makes a call resolvable. Seeing `parse_date(x)` in a file tells
you nothing on its own; the file's imports are what say which `parse_date`
is meant:

    from utils import parse_date        ->  parse_date  = utils.parse_date
    from utils import parse_date as pd  ->  pd          = utils.parse_date
    import numpy as np                  ->  np          = numpy
    from . import sibling               ->  sibling     = <this package>.sibling
    from ..pkg import thing             ->  thing       = <grandparent>.pkg.thing

Relative imports are resolved against the importing file's own module path,
which is why the registry has to establish module paths first.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from tree_sitter import Node

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ImportTable:
    """What names mean inside one file."""

    # Names bound to a specific symbol: `from x import y` -> {"y": "x.y"}
    symbols: dict[str, str] = field(default_factory=dict)
    # Names bound to a module: `import x.y as z` -> {"z": "x.y"}
    modules: dict[str, str] = field(default_factory=dict)
    # Modules pulled in wholesale by `from x import *`. Nothing can be
    # resolved through these, but recording them explains gaps later.
    wildcards: list[str] = field(default_factory=list)

    def resolve_name(self, name: str) -> str | None:
        """A bare name, e.g. `parse_date` in `parse_date(x)`."""
        return self.symbols.get(name)

    def resolve_dotted(self, parts: list[str]) -> str | None:
        """A dotted call, e.g. ["np", "array"] from `np.array(...)`.

        The longest matching prefix wins, so `a.b.c.run()` resolves through
        `import a.b.c` rather than stopping at `a`.
        """
        for split in range(len(parts) - 1, 0, -1):
            head = ".".join(parts[:split])
            base = self.modules.get(head) or self.symbols.get(head)
            if base:
                return ".".join([base, *parts[split:]])
        return None


def parse_imports(root: Node, source: bytes, current_module: str) -> ImportTable:
    """Collect every import in a file into one lookup table."""
    table = ImportTable()
    _collect(root, source, current_module, table)
    return table


def _collect(node: Node, source: bytes, current_module: str, table: ImportTable) -> None:
    # Imports can sit inside `if TYPE_CHECKING:`, try/except blocks or
    # function bodies, so the whole tree is walked rather than just the top
    # level. Python scoping would disagree, but over-binding a name is far
    # better here than missing an edge.
    if node.type == "import_statement":
        _handle_import(node, source, table)
    elif node.type == "import_from_statement":
        _handle_import_from(node, source, current_module, table)

    for child in node.children:
        _collect(child, source, current_module, table)


def _handle_import(node: Node, source: bytes, table: ImportTable) -> None:
    """`import os`, `import numpy as np`, `import a.b.c`"""
    for child in node.named_children:
        if child.type == "aliased_import":
            target = _text(child.child_by_field_name("name"), source)
            alias = _text(child.child_by_field_name("alias"), source)
            if target and alias:
                table.modules[alias] = target
        elif child.type == "dotted_name":
            target = _text(child, source)
            if target:
                # `import a.b.c` binds the name `a`, but `a.b.c.run()` must
                # also resolve, so both spellings are recorded.
                table.modules[target] = target
                table.modules[target.split(".")[0]] = target.split(".")[0]


def _handle_import_from(node: Node, source: bytes, current_module: str, table: ImportTable) -> None:
    """`from x import y`, `from . import y`, `from ..p.m import y as z`"""
    module_node = node.child_by_field_name("module_name")
    if module_node is None:
        return

    if module_node.type == "relative_import":
        base = _resolve_relative(module_node, source, current_module)
        if base is None:
            return
    else:
        base = _text(module_node, source) or ""

    for child in node.named_children:
        if child is module_node:
            continue

        if child.type == "wildcard_import":
            table.wildcards.append(base)
        elif child.type == "aliased_import":
            name = _text(child.child_by_field_name("name"), source)
            alias = _text(child.child_by_field_name("alias"), source)
            if name and alias:
                table.symbols[alias] = f"{base}.{name}" if base else name
        elif child.type == "dotted_name":
            name = _text(child, source)
            if name:
                table.symbols[name] = f"{base}.{name}" if base else name


def _resolve_relative(node: Node, source: bytes, current_module: str) -> str | None:
    """Turn `.`, `..pkg.mod` into an absolute dotted path.

    One dot means the current package, two means its parent, and so on. The
    current *package* is the module path minus its last segment, since a
    module is not a package.
    """
    prefix_node = next((c for c in node.children if c.type == "import_prefix"), None)
    if prefix_node is None:
        return None

    dots = _text(prefix_node, source) or ""
    level = dots.count(".")
    if level == 0:
        return None

    parts = current_module.split(".") if current_module else []
    # One dot: current package. Each extra dot climbs one more level.
    keep = len(parts) - level
    if keep < 0:
        return None  # climbs above the source root; not resolvable here
    base_parts = parts[:keep]

    tail_node = next((c for c in node.children if c.type == "dotted_name"), None)
    tail = _text(tail_node, source) if tail_node else None
    if tail:
        base_parts.extend(tail.split("."))

    return ".".join(base_parts)


def _text(node: Node | None, source: bytes) -> str | None:
    if node is None:
        return None
    return source[node.start_byte : node.end_byte].decode("utf-8", "replace")
