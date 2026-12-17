"""Run the ingestion pipeline built so far and print what it produced.

Usage:
    python scripts/demo_ingest.py                              # this repo
    python scripts/demo_ingest.py https://github.com/psf/requests
    python scripts/demo_ingest.py C:\\path\\to\\some\\project

Pipeline: crawl -> redact secrets -> chunk on AST boundaries.
"""

from __future__ import annotations

import collections
import logging
import sys
import time
from pathlib import Path

from codeai.ingestion.chunker import PythonChunker
from codeai.ingestion.crawler import RepositoryCrawler
from codeai.ingestion.git_client import GitClient
from codeai.ingestion.secrets import SecretRedactor


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(name)s: %(message)s")

    source = sys.argv[1] if len(sys.argv) > 1 else "."

    crawler = RepositoryCrawler(git=GitClient(), repos_dir=Path("data/repos"))
    snapshot = crawler.crawl(source)

    redactor = SecretRedactor()
    chunker = PythonChunker()

    started = time.time()
    chunks = []
    secrets_found = 0
    for source_file in snapshot.files:
        clean, findings = redactor.redact_file(source_file)
        secrets_found += len(findings)
        chunks.extend(chunker.chunk(clean, repo_id=snapshot.repo_id))
    elapsed = time.time() - started

    print(f"\n{'=' * 70}")
    print(f"repo          : {snapshot.repo_id}")
    print(f"commit        : {snapshot.commit_sha or 'not a git repository'}")
    print(f"files indexed : {snapshot.file_count}  ({snapshot.total_bytes:,} bytes)")
    print(f"files skipped : {snapshot.skipped or 'none'}")
    print(f"secrets       : {secrets_found} redacted")
    print(f"chunks        : {len(chunks)} in {elapsed:.2f}s")
    print(f"by kind       : {dict(collections.Counter(c.kind.value for c in chunks))}")
    print(f"unique ids    : {len({c.id for c in chunks}) == len(chunks)}")
    print(f"{'=' * 70}\n")

    for chunk in chunks[:5]:
        header = f"[{chunk.kind.value}] {chunk.qualified_name}  ({chunk.citation()})"
        print(header)
        print("-" * len(header))
        body = chunk.content.splitlines()
        print("\n".join(body[:12]))
        if len(body) > 12:
            print(f"... ({len(body) - 12} more lines)")
        print()

    if snapshot.source_url and snapshot.commit_sha and chunks:
        first = chunks[0]
        print("permalink example:")
        print("  " + first.location.permalink(snapshot.source_url, snapshot.commit_sha))


if __name__ == "__main__":
    main()
