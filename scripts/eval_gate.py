"""Fail CI if retrieval quality regressed.

Usage:
    python scripts/evaluate.py --json results.json
    python scripts/eval_gate.py results.json                     # check
    python scripts/eval_gate.py results.json --update-baseline   # accept these numbers

Exit code 1 on any failure, which is what makes it a gate.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from codeai.evaluation.gate import compare, render

BASELINE = Path("evals/baseline.json")


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        print(__doc__)
        sys.exit(2)

    run = json.loads(Path(args[0]).read_text())
    metrics = run["configurations"]

    if "--update-baseline" in sys.argv:
        BASELINE.write_text(json.dumps(run, indent=2) + "\n")
        print(f"baseline updated: {BASELINE}")
        return

    baseline = json.loads(BASELINE.read_text())["configurations"] if BASELINE.exists() else None
    if baseline is not None and run.get("embedder") != json.loads(BASELINE.read_text()).get(
        "embedder"
    ):
        # Comparing a real model's scores with a hash embedder's would be
        # comparing two different systems. Refuse rather than mislead.
        print("baseline was produced with a different embedder; regression check skipped")
        baseline = None

    result = compare(metrics, baseline)
    print(render(result))
    sys.exit(0 if result.passed else 1)


if __name__ == "__main__":
    main()
