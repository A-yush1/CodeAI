"""Parse a user-supplied repository source into a structured reference.

Accepts:
    https://github.com/owner/repo
    https://github.com/owner/repo.git
    https://github.com/owner/repo/tree/main/some/path   (extra path is ignored)
    github.com/owner/repo
    git@github.com:owner/repo.git
    C:\\path\\to\\local\\folder  or  /path/to/local/folder
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from codeai.domain.errors import InvalidRepoSourceError

# GitHub rules: owner is letters, digits, hyphens, max 39 characters,
# must start with a letter or digit. Repo names also allow '.' and '_'.
_OWNER = r"[A-Za-z0-9][A-Za-z0-9-]{0,38}"
_REPO = r"[A-Za-z0-9._-]{1,100}"

_HTTPS_RE = re.compile(
    rf"^(?:https?://)?(?:www\.)?github\.com/(?P<owner>{_OWNER})/(?P<repo>{_REPO})(?:/.*)?$",
    re.IGNORECASE,
)
_SSH_RE = re.compile(
    rf"^git@github\.com:(?P<owner>{_OWNER})/(?P<repo>{_REPO})$",
    re.IGNORECASE,
)


class SourceKind(StrEnum):
    GITHUB = "github"
    LOCAL = "local"


@dataclass(frozen=True, slots=True)
class RepoRef:
    """A validated reference to a repository we are allowed to ingest."""

    repo_id: str
    kind: SourceKind
    clone_url: str | None = None
    local_path: Path | None = None

    @property
    def cache_dir_name(self) -> str:
        """Folder name for the local clone, e.g. psf__requests."""
        return self.repo_id.replace("/", "__")


def parse_repo_source(raw: str) -> RepoRef:
    """Turn raw user input into a RepoRef, or raise InvalidRepoSourceError."""
    text = raw.strip()
    if not text:
        raise InvalidRepoSourceError("Repository source must not be empty.")

    match = _HTTPS_RE.match(text) or _SSH_RE.match(text)
    if match:
        owner = match["owner"]
        repo = match["repo"].removesuffix(".git")
        if repo in {"", ".", ".."}:
            raise InvalidRepoSourceError(f"Invalid repository name in: {raw}")

        return RepoRef(
            repo_id=f"{owner}/{repo}".lower(),
            kind=SourceKind.GITHUB,
            # Rebuilt from validated parts only; the user's raw text is never
            # passed through to git.
            clone_url=f"https://github.com/{owner}/{repo}.git",
        )

    path = Path(text).expanduser()
    if path.is_dir():
        resolved = path.resolve()
        # Two folders can share a name, so the ID includes a hash of the full
        # path. Same folder -> same ID; different folders -> different IDs.
        path_digest = hashlib.sha1(str(resolved).lower().encode()).hexdigest()[:8]
        return RepoRef(
            repo_id=f"local/{resolved.name.lower()}-{path_digest}",
            kind=SourceKind.LOCAL,
            local_path=resolved,
        )

    raise InvalidRepoSourceError(f"Not a GitHub URL or an existing folder: {raw!r}")
