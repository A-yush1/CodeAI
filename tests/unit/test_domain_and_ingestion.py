"""Domain models, source parsing, secret redaction, chunking."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from codeai.domain import Chunk, ChunkKind, SourceFile, SourceLocation
from codeai.domain.errors import InvalidRepoSourceError
from codeai.domain.models import normalise_repo_path
from codeai.ingestion import PythonChunker, SecretRedactor
from codeai.ingestion.chunker import ChunkerConfig
from codeai.ingestion.source import SourceKind, parse_repo_source

# ---------- paths and locations ----------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("src/api.py", "src/api.py"),
        ("./src/api.py", "src/api.py"),
        ("src\\api.py", "src/api.py"),
        # The Step 2 bug: lstrip("./") would strip the leading dot of a
        # dot-directory. The fix strips the "./" prefix, never characters.
        ("./.github/setup.py", ".github/setup.py"),
        (".github/setup.py", ".github/setup.py"),
    ],
)
def test_paths_normalise_without_eating_dot_directories(raw: str, expected: str) -> None:
    assert normalise_repo_path(raw) == expected


def test_location_rejects_an_end_before_its_start() -> None:
    with pytest.raises(ValidationError):
        SourceLocation(file_path="a.py", start_line=10, end_line=9)


def test_location_citation_formats() -> None:
    assert SourceLocation(file_path="a.py", start_line=3, end_line=3).citation() == "a.py:3"
    assert SourceLocation(file_path="a.py", start_line=3, end_line=9).citation() == "a.py:3-9"


def _chunk(qualified_name: str, content: str) -> Chunk:
    return Chunk.create(
        repo_id="acme/app",
        kind=ChunkKind.FUNCTION,
        name=qualified_name.rsplit(".", 1)[-1],
        qualified_name=qualified_name,
        location=SourceLocation(file_path="app/x.py", start_line=1, end_line=2),
        content=content,
    )


def test_chunk_id_is_stable_across_edits_so_upserts_replace() -> None:
    """Identity excludes content: editing a function must overwrite its point."""
    before = _chunk("app.x.run", "def run(): return 1")
    after = _chunk("app.x.run", "def run(): return 2")
    assert before.id == after.id
    assert before.content_hash != after.content_hash


def test_chunk_id_differs_per_symbol() -> None:
    assert _chunk("app.x.run", "x").id != _chunk("app.x.stop", "x").id


# ---------- repository sources ----------


@pytest.mark.parametrize(
    "url",
    [
        "https://github.com/psf/requests",
        "https://github.com/psf/requests.git",
        "https://github.com/psf/requests/",
    ],
)
def test_github_urls_parse_to_one_repo_id(url: str) -> None:
    ref = parse_repo_source(url)
    assert ref.kind is SourceKind.GITHUB
    assert ref.repo_id == "psf/requests"


@pytest.mark.parametrize(
    "bad",
    [
        "https://gitlab.com/psf/requests",
        "https://github.com/psf",
        "https://github.com/psf/requests; rm -rf /",
        "not a url and not a folder",
    ],
)
def test_anything_else_is_rejected_before_git_runs(bad: str) -> None:
    with pytest.raises(InvalidRepoSourceError):
        parse_repo_source(bad)


def test_a_local_folder_is_accepted(tmp_path) -> None:  # type: ignore[no-untyped-def]
    ref = parse_repo_source(str(tmp_path))
    assert ref.kind is SourceKind.LOCAL
    assert ref.repo_id.startswith("local/")


# ---------- secret redaction ----------
# Secrets are built at runtime, never written into a fixture file: a
# realistic-looking key committed to the repository would trip GitHub's
# push protection, and deserve to.


def _file(content: str) -> SourceFile:
    return SourceFile.create(path="app/settings.py", content=content)


def test_known_secret_shapes_are_redacted_and_lines_preserved() -> None:
    aws = "AKIA" + "IOSFODNN7EXAMPLE"
    source = f'import os\nAWS_KEY = "{aws}"\nDEBUG = True\n'
    clean, findings = SecretRedactor().redact_file(_file(source))
    assert aws not in clean.content
    assert findings
    # Redaction must not shift line numbers, or every later citation breaks.
    assert clean.content.count("\n") == source.count("\n")
    assert clean.content.splitlines()[2] == "DEBUG = True"


def test_ordinary_code_is_left_alone() -> None:
    source = 'name = "hello world"\ncount = 42\n'
    clean, findings = SecretRedactor().redact_file(_file(source))
    assert findings == []
    assert clean.content == source


# ---------- chunking ----------


def test_chunk_line_ranges_match_the_source(chunks, snapshot) -> None:  # type: ignore[no-untyped-def]
    """Every function chunk's text is exactly the file's lines at its range."""
    files = {f.path: f.content.splitlines() for f in snapshot.files}
    checked = 0
    for chunk in chunks:
        if chunk.kind not in (ChunkKind.FUNCTION, ChunkKind.METHOD):
            continue
        lines = files[chunk.location.file_path]
        expected = "\n".join(lines[chunk.location.start_line - 1 : chunk.location.end_line])
        assert chunk.content.strip() == expected.strip(), chunk.qualified_name
        checked += 1
    assert checked >= 8


def test_expected_symbols_become_chunks(chunks) -> None:  # type: ignore[no-untyped-def]
    names = {c.qualified_name: c.kind for c in chunks}
    assert names["shop.pricing.apply_tax"] is ChunkKind.FUNCTION
    assert names["shop.cart.Cart.total"] is ChunkKind.METHOD
    assert names["shop.cart.Cart"] is ChunkKind.CLASS
    assert names["shop.pricing"] is ChunkKind.MODULE


def test_class_chunks_are_skeletons(chunks) -> None:  # type: ignore[no-untyped-def]
    cart = next(c for c in chunks if c.qualified_name == "shop.cart.Cart")
    assert "def total(self" in cart.content
    assert "apply_tax(amount)" not in cart.content  # method bodies collapsed


def test_chunk_ids_are_unique(chunks) -> None:  # type: ignore[no-untyped-def]
    ids = [c.id for c in chunks]
    assert len(ids) == len(set(ids))


def test_overload_stubs_do_not_collide() -> None:
    """The psf/requests bug: @overload stubs shared one id and overwrote each other."""
    source = (
        "from typing import overload\n\n"
        "@overload\ndef f(x: int) -> int: ...\n\n"
        "@overload\ndef f(x: str) -> str: ...\n\n"
        "def f(x):\n    return x\n"
    )
    out = PythonChunker().chunk(SourceFile.create(path="m.py", content=source), "acme/app")
    functions = [c for c in out if c.kind is ChunkKind.FUNCTION]
    assert len(functions) == 1
    assert "return x" in functions[0].content


def test_huge_lines_never_produce_empty_chunks() -> None:
    """The sympy bug: blank windows between giant lines became empty chunks."""
    giant = "    x = " + " + ".join(["1"] * 1_500)
    body = "\n\n".join([giant] * 4)
    source = f"def big():\n{body}\n    return x\n"
    out = PythonChunker(ChunkerConfig(max_chunk_chars=2_000)).chunk(
        SourceFile.create(path="big.py", content=source), "acme/app"
    )
    parts = [c for c in out if c.qualified_name.startswith("big.big")]
    assert len(parts) > 1
    assert all(c.content.strip() for c in out)
    assert len({c.id for c in out}) == len(out)


def test_every_chunk_of_every_kind_lies_inside_its_file(chunks, snapshot) -> None:  # type: ignore[no-untyped-def]
    """The general invariant behind every citation.

    The earlier "zero mismatches" check covered only function chunks. Module
    chunks, checked here too, cited one line past the end of every file that
    ends in a newline — found when a search ranked a module chunk first and
    the citation verifier rightly refused it.
    """
    line_counts = {f.path: len(f.content.splitlines()) for f in snapshot.files}
    for chunk in chunks:
        loc = chunk.location
        assert 1 <= loc.start_line <= loc.end_line <= line_counts[loc.file_path], (
            f"{chunk.kind.value} {chunk.qualified_name} cites {loc.citation()} "
            f"but the file has {line_counts[loc.file_path]} lines"
        )
