"""A thin, safe wrapper around the git command-line tool.

Safety properties:
    - Arguments are passed as a list; no shell is ever involved.
    - Git never prompts for input, so it cannot hang waiting for a password.
    - Every command has a timeout.
    - Credentials never appear in URLs, command lines, or .git/config.
    - Clones happen in a temporary folder and are renamed into place only
      when complete, so a failed clone never leaves a half-finished cache.
"""

from __future__ import annotations

import base64
import logging
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

from codeai.domain.errors import RepoFetchError

logger = logging.getLogger(__name__)


class GitClient:
    """Runs a small, fixed set of git commands safely."""

    def __init__(self, timeout_seconds: int = 300, token: str | None = None) -> None:
        executable = shutil.which("git")
        if executable is None:
            raise RepoFetchError("git was not found on PATH. Install Git and try again.")

        self._git = executable
        self._timeout = timeout_seconds
        self._token = token or None

    # ---------- public operations ----------

    def clone_shallow(self, url: str, dest: Path) -> None:
        """Clone only the latest commit of the default branch into dest.

        Clone-then-rename: a rename on the same filesystem is atomic, so if
        `dest` exists afterwards it is guaranteed to be a complete clone.
        """
        dest.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".clone-", dir=dest.parent))

        try:
            self._run(
                [
                    "clone",
                    "--depth=1",  # latest commit only, no history
                    "--single-branch",  # default branch only
                    "--no-tags",
                    "--config=core.longpaths=true",  # Windows 260-char limit
                    "--config=core.symlinks=false",  # symlinks become inert text files
                    url,
                    str(staging),
                ]
            )
            staging.rename(dest)
        except BaseException:
            # BaseException, not Exception, so cleanup also runs on Ctrl+C.
            force_rmtree(staging)
            raise

    def fetch_ref_shallow(self, url: str, ref: str, dest: Path) -> str:
        """Check out one ref (e.g. `refs/pull/42/head`) at depth 1. Returns its SHA.

        A pull request's code does not live on any branch of the base
        repository — for a PR from a fork it is not in the base repository's
        branches at all. GitHub publishes it under `refs/pull/<n>/head`,
        which a plain clone never fetches. So this initialises an empty
        repository and fetches exactly that one ref, one commit deep.

        Same staging-then-rename as `clone_shallow`, so a half-finished
        fetch never masquerades as a checkout.
        """
        dest.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".fetch-", dir=dest.parent))
        try:
            self._run(["init", "--quiet"], cwd=staging)
            self._run(["config", "core.longpaths", "true"], cwd=staging)
            self._run(["config", "core.symlinks", "false"], cwd=staging)
            self._run(["fetch", "--depth=1", "--no-tags", url, ref], cwd=staging)
            self._run(["checkout", "--quiet", "--detach", "FETCH_HEAD"], cwd=staging)
            sha = self.head_sha(staging)
            if dest.exists():
                force_rmtree(dest)
            staging.rename(dest)
            return sha
        except BaseException:
            force_rmtree(staging)
            raise

    def update_shallow(self, repo_dir: Path) -> None:
        """Bring an existing shallow clone up to the latest remote commit."""
        self._run(["fetch", "--depth=1", "--no-tags", "origin", "HEAD"], cwd=repo_dir)
        self._run(["reset", "--hard", "FETCH_HEAD"], cwd=repo_dir)
        # Remove anything not tracked by the remote, so the cache is an exact
        # mirror rather than a mix of old and new files.
        self._run(["clean", "-ffdx"], cwd=repo_dir)

    def head_sha(self, repo_dir: Path) -> str:
        """The full commit SHA currently checked out."""
        return self._run([*_read_only_trust(repo_dir), "rev-parse", "HEAD"], cwd=repo_dir).strip()

    def is_repository(self, path: Path) -> bool:
        try:
            self._run([*_read_only_trust(path), "rev-parse", "--is-inside-work-tree"], cwd=path)
            return True
        except RepoFetchError:
            return False

    # ---------- internals ----------

    def _run(self, args: list[str], cwd: Path | None = None) -> str:
        logger.debug("git %s (cwd=%s)", " ".join(args), cwd)
        try:
            result = subprocess.run(
                [self._git, *args],  # list, not string: no shell, no injection
                cwd=cwd,
                env=self._build_env(),
                stdin=subprocess.DEVNULL,  # git can never block on input
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self._timeout,
                check=False,  # we raise our own error type below
            )
        except subprocess.TimeoutExpired as exc:
            raise RepoFetchError(f"git {args[0]} timed out after {self._timeout} seconds") from exc

        if result.returncode != 0:
            last_line = (result.stderr.strip().splitlines() or ["no error output"])[-1]
            raise RepoFetchError(
                f"git {args[0]} failed (exit code {result.returncode}): {last_line}"
            )

        return result.stdout

    def _build_env(self) -> dict[str, str]:
        env = os.environ.copy()
        env["GIT_TERMINAL_PROMPT"] = "0"  # never ask in the terminal
        env["GCM_INTERACTIVE"] = "never"  # never pop up Windows credential UI
        env["GIT_LFS_SKIP_SMUDGE"] = "1"  # don't download large LFS blobs

        # Per-command git config passed through the environment. Unlike a URL
        # or a -c flag, this never lands in .git/config and never shows up in
        # the process list.
        config: list[tuple[str, str]] = [("credential.helper", "")]
        if self._token:
            creds = base64.b64encode(f"x-access-token:{self._token}".encode()).decode()
            config.append(("http.https://github.com/.extraheader", f"AUTHORIZATION: basic {creds}"))

        env["GIT_CONFIG_COUNT"] = str(len(config))
        for index, (key, value) in enumerate(config):
            env[f"GIT_CONFIG_KEY_{index}"] = key
            env[f"GIT_CONFIG_VALUE_{index}"] = value

        return env


def _read_only_trust(path: Path) -> list[str]:
    """Let git read a repository another user owns, and nothing more.

    Since 2.35.2 git refuses to operate on a repository owned by a different
    user ("dubious ownership"), because such a repository's own config could
    make git run commands. That is exactly the situation for a directory
    mounted into a container, and the crawler used to read the refusal as
    "not a repository" and continue with no commit, silently.

    The exception is as narrow as it can be: only the directory the user
    asked to ingest, only for the read-only `rev-parse` calls, and with the
    two config-driven ways of running code in a read switched off —
    fsmonitor (a program git runs to watch files) and hooks.
    """
    return [
        "-c",
        f"safe.directory={Path(path).resolve()}",
        "-c",
        "core.fsmonitor=false",
        "-c",
        f"core.hooksPath={os.devnull}",
    ]


def force_rmtree(path: Path) -> None:
    """Delete a folder tree, including read-only files.

    Git marks its object files read-only. On Windows, shutil.rmtree cannot
    delete a read-only file, so we clear the flag and retry each failure.
    """
    if not path.exists():
        return

    def _clear_readonly_and_retry(func, target, _exc):  # type: ignore[no-untyped-def]
        os.chmod(target, stat.S_IWRITE)
        func(target)

    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=_clear_readonly_and_retry)
    else:
        shutil.rmtree(path, onerror=_clear_readonly_and_retry)
