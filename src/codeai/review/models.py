"""What a review produces, and the contract the model is held to.

Two families of type live here, and keeping them apart matters.

`ReviewerFindings` and `RawFinding` are **what the model is asked to
return**. They are deliberately forgiving: a model that returns a line
number as a string, or a severity in the wrong case, should be coerced
rather than crash the run. Being strict here means one sloppy reviewer
takes down the whole review.

`Finding` and `ReviewReport` are **what the system stands behind**. By the
time a raw finding becomes a `Finding`, its file has been checked against
the diff, its line has been checked against the lines the diff actually
touched, and its severity has been normalised. The gap between the two
types is where verification happens, and it is the same idea as citation
verification in the agent: the model proposes, deterministic code disposes.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Severity(StrEnum):
    """How much a finding should interrupt the reader.

    Ordered, because a review's value is mostly in its ordering. Twenty
    findings in arbitrary order is a wall of text nobody reads; the same
    twenty sorted by severity is a review where the first three lines are
    the ones that matter.
    """

    CRITICAL = "critical"  # data loss, security hole, guaranteed crash
    HIGH = "high"  # wrong behaviour in a realistic case
    MEDIUM = "medium"  # fragile, or wrong in an edge case
    LOW = "low"  # smell, naming, missing test
    INFO = "info"  # observation, no action required

    @property
    def rank(self) -> int:
        """Sort key. Lower is more urgent."""
        return _SEVERITY_RANK[self]

    @property
    def blocks_merge(self) -> bool:
        """Whether this alone is grounds to request changes."""
        return self in (Severity.CRITICAL, Severity.HIGH)


_SEVERITY_RANK: dict[Severity, int] = {
    Severity.CRITICAL: 0,
    Severity.HIGH: 1,
    Severity.MEDIUM: 2,
    Severity.LOW: 3,
    Severity.INFO: 4,
}


class ReviewCategory(StrEnum):
    """Which specialist raised a finding.

    Carried through to the report so a reader can see that the security
    reviewer and the correctness reviewer independently flagged the same
    line — which is a much stronger signal than either one alone.
    """

    CORRECTNESS = "correctness"
    SECURITY = "security"
    PERFORMANCE = "performance"
    CONVENTION = "convention"
    DOCUMENTATION = "documentation"


# ---------------------------------------------------------------------------
# What the model returns
# ---------------------------------------------------------------------------


class RawFinding(BaseModel):
    """One issue as the model reported it, before verification.

    Every field is coerced rather than rejected. A reviewer that returns
    `"line": "42"` or `"severity": "High"` has still done useful work, and
    discarding it over a type would be throwing away the actual output to
    protect the type system.
    """

    file: str = Field(description="Path of the file, exactly as in the diff")
    line: int = Field(description="Line number in the NEW version of the file")
    severity: Severity = Field(description="How urgent this is")
    title: str = Field(description="One short line naming the problem")
    body: str = Field(description="What is wrong and why it matters")
    suggestion: str = Field(default="", description="Concrete fix, if there is one")
    confidence: float = Field(
        default=0.7,
        description="0.0 to 1.0; how sure the reviewer is this is a real issue",
    )

    @field_validator("severity", mode="before")
    @classmethod
    def _normalise_severity(cls, v: object) -> object:
        """Accept 'HIGH', 'High', ' high '. Reject nothing over casing."""
        if isinstance(v, str):
            cleaned = v.strip().lower()
            if cleaned in _SEVERITY_RANK or cleaned in Severity.__members__.values():
                return cleaned
            # An unknown word is information, not a crash: treat it as the
            # middle of the range and let verification decide.
            return Severity.MEDIUM.value
        return v

    @field_validator("line", mode="before")
    @classmethod
    def _coerce_line(cls, v: object) -> object:
        if isinstance(v, str):
            digits = "".join(c for c in v if c.isdigit())
            return int(digits) if digits else 0
        return v

    @field_validator("confidence", mode="before")
    @classmethod
    def _clamp_confidence(cls, v: object) -> object:
        try:
            return min(1.0, max(0.0, float(v)))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return 0.7


class ReviewerFindings(BaseModel):
    """One specialist's full output.

    A list, not a single finding, because the natural unit of work is "look
    at this diff and tell me everything you see". An empty list is the most
    common correct answer and the schema says so in the prompt, which
    measurably reduces invented findings.
    """

    findings: list[RawFinding] = Field(
        default_factory=list,
        description="Every issue found. An empty list is valid and common.",
    )
    summary: str = Field(default="", description="One sentence on the state of this diff")


# ---------------------------------------------------------------------------
# What the system stands behind
# ---------------------------------------------------------------------------


class Finding(BaseModel):
    """A verified finding, safe to post as an inline comment."""

    model_config = ConfigDict(frozen=True)

    file: str
    line: int = Field(ge=1)
    severity: Severity
    category: ReviewCategory
    title: str
    body: str
    suggestion: str = ""
    confidence: float = Field(ge=0.0, le=1.0, default=0.7)
    # Set when more than one specialist independently flagged this line.
    # Agreement between reviewers that never saw each other's output is the
    # nearest thing this system has to a second opinion.
    corroborated_by: tuple[ReviewCategory, ...] = ()

    @property
    def location(self) -> str:
        return f"{self.file}:{self.line}"

    @property
    def is_corroborated(self) -> bool:
        return len(self.corroborated_by) > 0

    def sort_key(self) -> tuple[int, int, float, str, int]:
        """Severity first, corroboration next, then confidence.

        Corroboration outranks confidence on purpose: a model's own
        confidence score is self-reported and poorly calibrated, whereas two
        independent reviewers landing on the same line is evidence that did
        not come from asking the model how sure it was.
        """
        return (
            self.severity.rank,
            0 if self.is_corroborated else 1,
            -self.confidence,
            self.file,
            self.line,
        )


class ReviewerRun(BaseModel):
    """What one specialist cost and produced. Kept for the trace."""

    model_config = ConfigDict(frozen=True)

    category: ReviewCategory
    findings_raw: int = 0
    findings_kept: int = 0
    summary: str = ""
    cost_usd: float = 0.0
    elapsed_ms: float = 0.0
    escalated: bool = False
    error: str | None = None

    @property
    def succeeded(self) -> bool:
        return self.error is None


class ReviewReport(BaseModel):
    """Everything one pull request review produced."""

    model_config = ConfigDict(frozen=True)

    repo: str = ""
    pr_number: int | None = None
    verdict: str = ""
    summary: str = ""
    findings: tuple[Finding, ...] = ()
    runs: tuple[ReviewerRun, ...] = ()
    files_reviewed: int = 0
    total_cost_usd: float = 0.0
    elapsed_ms: float = 0.0
    # Findings the model produced that pointed at a line the diff never
    # touched. Surfaced rather than hidden: a rate that climbs is the
    # earliest signal that a prompt change has gone wrong.
    findings_rejected: int = 0

    @property
    def blocking(self) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings if f.severity.blocks_merge)

    @property
    def should_request_changes(self) -> bool:
        return len(self.blocking) > 0

    def by_severity(self, severity: Severity) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings if f.severity is severity)

    def counts(self) -> dict[Severity, int]:
        return {
            severity: len(self.by_severity(severity))
            for severity in Severity
            if self.by_severity(severity)
        }

    def to_markdown(self) -> str:
        """The report as a PR comment."""
        lines: list[str] = [f"## Code review{_pr_suffix(self.pr_number)}", ""]

        counts = self.counts()
        if counts:
            if self.summary:
                lines += [self.summary, ""]
            tally = ", ".join(f"{n} {s.value}" for s, n in counts.items())
            lines += [f"**{len(self.findings)} findings** ({tally})", ""]
        else:
            # With nothing found, the summary IS the report. Printing it and
            # then a stock "no issues" line says the same thing twice.
            lines += [self.summary or "No issues found in the changed lines.", ""]

        for finding in self.findings:
            mark = "**+**" if finding.is_corroborated else ""
            lines.append(
                f"### `{finding.location}` — {finding.severity.value.upper()} "
                f"[{finding.category.value}] {mark}".rstrip()
            )
            lines.append(f"**{finding.title}**")
            lines.append("")
            lines.append(finding.body)
            if finding.suggestion:
                lines += ["", f"_Suggested fix:_ {finding.suggestion}"]
            if finding.is_corroborated:
                also = ", ".join(c.value for c in finding.corroborated_by)
                lines += ["", f"_Also flagged by: {also}_"]
            lines.append("")

        lines += [
            "---",
            f"_{self.files_reviewed} files · {len(self.runs)} reviewers · "
            f"${self.total_cost_usd:.4f} · {self.elapsed_ms / 1000:.1f}s_",
        ]
        return "\n".join(lines)


def _pr_suffix(pr_number: int | None) -> str:
    return f" — PR #{pr_number}" if pr_number else ""
