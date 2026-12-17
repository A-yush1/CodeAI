#!/usr/bin/env bash
# Bootstraps the CodeAI development environment on Linux/macOS.
# Run from the repository root with the 'codeai' env activated.
set -euo pipefail

echo "Installing dependencies..."
# Upgrading pip is a convenience, never a reason to abort setup.
python -m pip install --upgrade pip || echo "  (pip upgrade skipped)"
python -m pip install -r requirements-dev.txt

echo "Registering src/ on the interpreter path..."
SITE_PACKAGES=$(python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
echo "$(cd src && pwd)" > "$SITE_PACKAGES/codeai.pth"
echo "  Wrote $SITE_PACKAGES/codeai.pth"

if [ ! -f .env ]; then
  cp .env.example .env
  echo "  Created .env from .env.example - add your keys to it."
fi

echo "Verifying..."
(cd / && python -c "import codeai; print('  codeai', codeai.__version__, 'at', codeai.__file__)")

echo "Environment ready."
