"""The golden dataset: questions with known-correct answers.

Questions are keyed on **qualified names**, not chunk ids. A chunk id is a
hash of repo, path and qualified name, so it is stable across edits — but it
is opaque, cannot be written by hand, and says nothing to a reviewer. A
qualified name like `requests.sessions.Session.send` is readable, reviewable
in a pull request, and survives re-ingestion just as well.

Relevance is graded, not binary:

    2  the chunk that directly answers the question
    1  a chunk that genuinely helps but is not the answer

Binary relevance cannot distinguish "found the answer" from "found something
adjacent", and nDCG needs the distinction to reward correct ordering.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

PRIMARY_GRADE = 2.0
SUPPORTING_GRADE = 1.0


@dataclass(frozen=True, slots=True)
class GoldenQuestion:
    """One question and the chunks that should answer it."""

    id: str
    question: str
    # Qualified names that directly answer the question.
    primary: tuple[str, ...]
    # Qualified names that are genuinely relevant but secondary.
    supporting: tuple[str, ...] = ()
    # Free-form tag, e.g. "identifier" or "conceptual". Used to report which
    # retriever wins on which kind of question, not to score anything.
    category: str = "general"
    note: str = ""

    @property
    def relevant(self) -> set[str]:
        return set(self.primary) | set(self.supporting)

    @property
    def grades(self) -> dict[str, float]:
        grades = {name: SUPPORTING_GRADE for name in self.supporting}
        # Primary wins on overlap: a name listed in both is the answer.
        grades.update({name: PRIMARY_GRADE for name in self.primary})
        return grades


@dataclass(frozen=True, slots=True)
class GoldenDataset:
    """A set of questions for one repository at one commit."""

    repo_id: str
    source_url: str
    commit_sha: str | None
    questions: tuple[GoldenQuestion, ...] = ()
    description: str = ""

    def categories(self) -> dict[str, list[GoldenQuestion]]:
        grouped: dict[str, list[GoldenQuestion]] = {}
        for question in self.questions:
            grouped.setdefault(question.category, []).append(question)
        return grouped

    # ---------- persistence ----------

    @classmethod
    def load(cls, path: Path) -> GoldenDataset:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            repo_id=payload["repo_id"],
            source_url=payload["source_url"],
            commit_sha=payload.get("commit_sha"),
            description=payload.get("description", ""),
            questions=tuple(
                GoldenQuestion(
                    id=q["id"],
                    question=q["question"],
                    primary=tuple(q["primary"]),
                    supporting=tuple(q.get("supporting", ())),
                    category=q.get("category", "general"),
                    note=q.get("note", ""),
                )
                for q in payload["questions"]
            ),
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "repo_id": self.repo_id,
            "source_url": self.source_url,
            "commit_sha": self.commit_sha,
            "description": self.description,
            "questions": [
                {
                    "id": q.id,
                    "question": q.question,
                    "primary": list(q.primary),
                    "supporting": list(q.supporting),
                    "category": q.category,
                    "note": q.note,
                }
                for q in self.questions
            ],
        }
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


@dataclass(frozen=True, slots=True)
class DatasetValidation:
    """Whether every answer in a dataset actually exists in the index."""

    missing: dict[str, list[str]] = field(default_factory=dict)

    @property
    def is_valid(self) -> bool:
        return not self.missing


def validate_dataset(dataset: GoldenDataset, known_names: set[str]) -> DatasetValidation:
    """Check every expected answer exists among the indexed chunks.

    Worth running before every evaluation. A renamed or deleted function
    turns its question into one that can never be answered, which silently
    drags every score down and looks like a retrieval regression.
    """
    missing: dict[str, list[str]] = {}
    for question in dataset.questions:
        absent = sorted(name for name in question.relevant if name not in known_names)
        if absent:
            missing[question.id] = absent
    return DatasetValidation(missing=missing)
