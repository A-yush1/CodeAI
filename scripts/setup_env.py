"""One setup step for any OS and any environment (venv or conda).

Run it from the repository root, after `pip install -r requirements-dev.txt`,
with the environment you installed into activated:

    python scripts/setup_env.py

It does what scripts/setup-env.ps1 and setup-env.sh do, in plain Python so it
behaves the same on Windows, macOS and Linux:

1. checks the Python version, the environment and git;
2. writes codeai.pth into site-packages, pointing at src/, so `import codeai`
   works from any directory (the same mechanism an editable install uses);
3. creates .env from .env.example if there is none, and blanks a placeholder
   GITHUB_TOKEN (a fake token makes GitHub refuse even public clones);
4. verifies that codeai and its main dependencies import.
"""

from __future__ import annotations

import importlib.util
import locale
import os
import re
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REQUIRED = [
    "fastapi",
    "uvicorn",
    "pydantic",
    "pydantic_settings",
    "sqlalchemy",
    "alembic",
    "tree_sitter",
    "tree_sitter_python",
    "rank_bm25",
    "qdrant_client",
    "sentence_transformers",
    "torch",
    "groq",
    "langgraph",
    "sse_starlette",
    "jwt",
    "httpx",
    "pytest",
    "streamlit",
]
PLACEHOLDER = re.compile(r"^GITHUB_TOKEN=\s*your[_-].*$", re.MULTILINE)


def ok(text: str) -> None:
    print(f"  OK    {text}")


def warn(text: str) -> None:
    print(f"  WARN  {text}")


def fail(text: str) -> None:
    print(f"  FAIL  {text}")


def main() -> int:
    problems = 0
    print("Checking the interpreter...")
    version = sys.version_info
    if version < (3, 11):
        fail(f"Python {version.major}.{version.minor} found; CodeAI needs 3.11 or newer.")
        return 1
    ok(f"Python {version.major}.{version.minor}.{version.micro} at {sys.executable}")
    in_env = sys.prefix != sys.base_prefix or bool(os.environ.get("CONDA_PREFIX"))
    if in_env:
        ok("running inside a virtual environment")
    else:
        warn("not inside a venv or conda env: packages go into the global Python")
    if shutil.which("git"):
        ok("git found (needed to clone GitHub repositories)")
    else:
        warn("git not found: local folders still work, GitHub URLs will not")

    print("Checking installed packages...")
    missing = [name for name in REQUIRED if importlib.util.find_spec(name) is None]
    if missing:
        fail("missing: " + ", ".join(missing))
        print("        run: pip install -r requirements-dev.txt")
        problems += 1
    else:
        ok(f"all {len(REQUIRED)} main packages are installed")

    print("Registering src/ on the interpreter path...")
    site_packages = Path(sysconfig.get_paths()["purelib"])
    pth = site_packages / "codeai.pth"
    # Python 3.13+ reads .pth files as UTF-8; older versions use the locale's encoding.
    encoding = "utf-8" if sys.version_info >= (3, 13) else locale.getpreferredencoding(False)
    pth.write_text(str(ROOT / "src") + "\n", encoding=encoding)
    ok(f"wrote {pth}")

    print("Preparing .env...")
    env_file, example = ROOT / ".env", ROOT / ".env.example"
    if not env_file.exists():
        shutil.copyfile(example, env_file)
        ok("created .env from .env.example (add GROQ_API_KEY for real answers)")
    else:
        ok(".env already exists, left as it is")
    text = env_file.read_text(encoding="utf-8")
    if PLACEHOLDER.search(text):
        env_file.write_text(PLACEHOLDER.sub("GITHUB_TOKEN=", text), encoding="utf-8")
        ok("blanked the placeholder GITHUB_TOKEN in .env")

    print("Verifying `import codeai` from another directory...")
    check = subprocess.run(
        [sys.executable, "-c", "import codeai; print(codeai.__version__, codeai.__file__)"],
        cwd=Path.home(),
        capture_output=True,
        text=True,
    )
    if check.returncode == 0:
        ok("codeai " + check.stdout.strip())
    else:
        fail("import codeai failed:\n" + check.stderr.strip())
        problems += 1

    print()
    if problems:
        print("Setup finished with problems; fix the FAIL lines above and run it again.")
        return 1
    print("Environment ready. Next:")
    print("  pytest                                          # 203 tests, 1-2 minutes")
    print("  python scripts/serve.py --fake --memory --echo  # API on http://localhost:8000/docs")
    print("  streamlit run ui/app.py                         # UI on http://localhost:8501")
    return 0


if __name__ == "__main__":
    sys.exit(main())
