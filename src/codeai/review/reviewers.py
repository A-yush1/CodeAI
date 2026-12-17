"""Five specialists, each with one job.

The obvious design is one reviewer told to "find all the problems". It
performs badly, for a reason worth understanding rather than working
around: a single prompt covering correctness, security, performance, style
and documentation forces the model to allocate attention across five
unrelated kinds of reasoning in one pass. In practice it does the easiest
one. Style issues are cheap to spot and abundant, so a general reviewer
returns a list of naming nits and misses the race condition.

Splitting the work fixes that by construction. The security reviewer is
never asked about naming, so it has nothing to do except look for security
problems, and its prompt can carry the specific things worth looking for
instead of a paragraph of generalities.

Three further properties fall out of the split, and they are the reasons
this is worth the extra calls rather than a stylistic preference:

1.  **Independence.** No reviewer sees another's output. When two of them
    land on the same line, that is genuine corroboration — a signal that
    cannot exist when one model produces the whole list.
2.  **Parallelism.** Five independent calls run concurrently, so the
    review takes about as long as its slowest reviewer instead of the sum
    of all five. The work is entirely network-bound waiting, which is
    exactly the case where concurrency pays.
3.  **Tuning in isolation.** A false-positive problem in the convention
    reviewer is fixed by editing the convention prompt, with no chance of
    disturbing the security one. In a single monolithic prompt every edit
    is a regression risk for every category.

Each specialist also carries its own model tier and severity ceiling.
Documentation findings cannot be CRITICAL no matter how strongly the model
feels about a missing docstring, because a review whose top item is a
docstring trains its readers to skip the top item.
"""

from __future__ import annotations

from dataclasses import dataclass

from codeai.llm.models import ModelTier
from codeai.review.models import ReviewCategory, Severity


@dataclass(frozen=True, slots=True)
class ReviewerSpec:
    """One specialist's configuration."""

    category: ReviewCategory
    specialty: str  # substituted into the shared REVIEW_DIFF template
    focus: str  # what this reviewer looks for
    ignore: str  # what it must stay out of, to stop overlap
    tier: ModelTier = ModelTier.CHEAP
    # Nothing this reviewer reports may exceed this. Applied after parsing,
    # so a model that calls everything critical cannot flood the top of the
    # report.
    max_severity: Severity = Severity.CRITICAL
    # Findings below this are dropped unhead. A low-confidence style note is
    # noise; a low-confidence security note is still worth a human's glance,
    # so the threshold differs per specialist.
    min_confidence: float = 0.5
    max_tokens: int = 1_400

    def system_prompt(self, injection_warning: str, template: object) -> str:
        """Render the shared review template with this specialist's focus."""
        base = template.render(  # type: ignore[attr-defined]
            specialty=self.specialty, injection_warning=injection_warning
        )
        return (
            f"{base}\n"
            f"LOOK FOR:\n{self.focus}\n\n"
            f"DO NOT REPORT:\n{self.ignore}\n\n"
            "Every finding must name a file and a line number that appears "
            "as an added line in the diff. A finding on any other line will "
            "be discarded, so if the problem is in unchanged code, report "
            "the changed line that depends on it instead."
        )


CORRECTNESS = ReviewerSpec(
    category=ReviewCategory.CORRECTNESS,
    specialty="correctness",
    focus=(
        "- Logic that produces a wrong result for a realistic input\n"
        "- Off-by-one errors, inverted conditions, wrong operator\n"
        "- Unhandled None, empty collection, or zero\n"
        "- Exceptions that can escape where the caller cannot handle them\n"
        "- Resources opened and not closed on the error path\n"
        "- Mutable default arguments, and shared mutable state\n"
        "- A changed return type or signature the listed callers do not expect\n"
        "- Concurrency: shared state touched without synchronisation"
    ),
    ignore=(
        "- Naming, formatting, import order, line length\n"
        "- Missing docstrings or type hints\n"
        "- Performance, unless the code is outright wrong"
    ),
    # Correctness gets the strong model. It is the category where a missed
    # finding is most expensive and where reasoning depth actually helps;
    # spending the budget evenly across five reviewers would be spending it
    # where it does least good.
    tier=ModelTier.STRONG,
    min_confidence=0.45,
)

SECURITY = ReviewerSpec(
    category=ReviewCategory.SECURITY,
    specialty="application security",
    focus=(
        "- Injection: SQL, shell, template, or path traversal from input\n"
        "- subprocess with shell=True, or a command built by string joining\n"
        "- eval, exec, pickle.loads, yaml.load on data from outside\n"
        "- Secrets, tokens or keys in source, logs, or error messages\n"
        "- Authentication or authorisation checks that can be bypassed\n"
        "- TLS verification disabled, or certificates not checked\n"
        "- Unsafe deserialisation, unbounded reads, zip traversal\n"
        "- User input reaching a filesystem path without containment checks"
    ),
    ignore=(
        "- Theoretical issues with no reachable path from real input\n"
        "- Style, naming, or documentation\n"
        "- Dependency versions, which are not visible in this diff"
    ),
    tier=ModelTier.STRONG,
    # Deliberately the lowest bar of the five. A security finding that turns
    # out to be wrong costs a reviewer two minutes; one that is suppressed
    # costs whatever the vulnerability costs. The asymmetry is the whole
    # argument, and it is why a single global threshold would be wrong.
    min_confidence=0.3,
)

PERFORMANCE = ReviewerSpec(
    category=ReviewCategory.PERFORMANCE,
    specialty="performance",
    focus=(
        "- A query or network call inside a loop (the N+1 pattern)\n"
        "- Quadratic behaviour where linear is available\n"
        "- Reading a whole file or result set into memory unnecessarily\n"
        "- Repeated work that an obvious cache or hoist would remove\n"
        "- Blocking I/O on a path documented or named as async\n"
        "- A hot path made materially slower by this change"
    ),
    ignore=(
        "- Micro-optimisations with no measurable effect\n"
        "- Anything in test code, setup code, or a one-off script\n"
        "- Speculation about scale the code does not claim to handle"
    ),
    max_severity=Severity.HIGH,
    min_confidence=0.55,
)

CONVENTION = ReviewerSpec(
    category=ReviewCategory.CONVENTION,
    specialty="code convention and maintainability",
    focus=(
        "- Departure from the patterns visible in the similar existing code\n"
        "- A helper reimplemented when the codebase already has one\n"
        "- Names that do not say what the thing is\n"
        "- A function doing several unrelated things\n"
        "- Dead code, commented-out code, leftover debugging output\n"
        "- Magic numbers or strings that should be named constants"
    ),
    ignore=(
        "- Anything a formatter or linter fixes automatically: whitespace,\n"
        "  quote style, import order, line length. These are not worth a\n"
        "  human's attention in a review.\n"
        "- Correctness, security, or performance"
    ),
    max_severity=Severity.MEDIUM,
    min_confidence=0.6,
)

DOCUMENTATION = ReviewerSpec(
    category=ReviewCategory.DOCUMENTATION,
    specialty="documentation and API clarity",
    focus=(
        "- A new public function or class with no docstring\n"
        "- A docstring that no longer matches the code after this change\n"
        "- A changed signature whose callers' expectations are undocumented\n"
        "- Non-obvious logic with no comment explaining why\n"
        "- A raised exception that the docstring does not mention"
    ),
    ignore=(
        "- Private helpers whose names are already clear\n"
        "- Test functions\n"
        "- Docstring formatting or style preferences\n"
        "- Anything other than documentation"
    ),
    max_severity=Severity.LOW,
    min_confidence=0.6,
)


ALL_REVIEWERS: tuple[ReviewerSpec, ...] = (
    CORRECTNESS,
    SECURITY,
    PERFORMANCE,
    CONVENTION,
    DOCUMENTATION,
)

BY_CATEGORY: dict[ReviewCategory, ReviewerSpec] = {spec.category: spec for spec in ALL_REVIEWERS}


def select(categories: list[ReviewCategory] | None = None) -> tuple[ReviewerSpec, ...]:
    """Pick which specialists run. All of them by default."""
    if not categories:
        return ALL_REVIEWERS
    return tuple(BY_CATEGORY[c] for c in categories if c in BY_CATEGORY)
