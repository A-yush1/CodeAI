"""Detect and redact secrets in source files before they are indexed.

Two techniques, used together:
  1. Known-shape patterns (AWS keys, GitHub tokens, private keys, ...)
  2. Generic assignments (password = "...") filtered by Shannon entropy

Guarantees:
  - Line numbers never change: replacements keep the original newline count.
  - Secret values are never logged or returned; only rule name and line.
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from dataclasses import dataclass

from codeai.domain import SourceFile

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SecretFinding:
    """Where a secret was found. Deliberately excludes the secret itself."""

    rule: str
    line: int


@dataclass(frozen=True, slots=True)
class _Rule:
    name: str
    pattern: re.Pattern[str]
    group: int = 0  # which regex group holds the secret value
    min_entropy: float = 0.0  # 0 means "the pattern alone is enough"
    min_length: int = 0


# Values that look like secrets syntactically but are obviously placeholders.
# Only consulted for entropy-filtered rules, never for exact-shape ones.
_PLACEHOLDER_HINTS = (
    "your_",
    "your-",
    "example",
    "changeme",
    "placeholder",
    "dummy",
    "xxxx",
    "<",
    "${",
    "{{",
    "://",
)

# Order matters: specific rules come first, so an overlapping match is
# reported under the more precise rule name.
_RULES: tuple[_Rule, ...] = (
    _Rule(
        "private_key",
        # DOTALL so '.' spans newlines; '.*?' is lazy so it stops at the
        # first END marker rather than the last one in the file.
        re.compile(
            r"-----BEGIN[ A-Z]*PRIVATE KEY-----.*?-----END[ A-Z]*PRIVATE KEY-----",
            re.DOTALL,
        ),
    ),
    _Rule("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    _Rule("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b")),
    _Rule("github_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{60,}\b")),
    _Rule("slack_token", re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}\b")),
    _Rule("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    _Rule("stripe_live_key", re.compile(r"\b[sr]k_live_[0-9A-Za-z]{24,}\b")),
    _Rule("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{32,}\b")),
    _Rule("openai_key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{32,}\b")),
    _Rule("groq_key", re.compile(r"\bgsk_[A-Za-z0-9]{40,}\b")),
    _Rule(
        "jwt",
        re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
    ),
    # Generic: any variable whose name suggests a credential, assigned a
    # quoted value. Only flagged if the value is long and random-looking.
    # (?i) case-insensitive, (?x) verbose so the pattern can be laid out.
    _Rule(
        "generic_credential",
        re.compile(
            r"""(?ix)
            [\w.-]*
            (?:password|passwd|secret|token|api[_-]?key|access[_-]?key|credential)
            [\w.-]*
            \s*[:=]\s*
            ["']([^"'\s]{12,})["']
            """
        ),
        group=1,
        min_entropy=3.5,
        min_length=12,
    ),
)


def shannon_entropy(value: str) -> float:
    """Average bits of information per character. Higher means more random.

    "aaaaaaaa"          -> 0.0   (one repeated character)
    "password123"       -> ~3.1  (words, repeated letters)
    "xK9#mQ2$vL8pR4nW"  -> ~4.0  (no pattern; looks generated)
    """
    if not value:
        return 0.0
    length = len(value)
    return -sum((count / length) * math.log2(count / length) for count in Counter(value).values())


class SecretRedactor:
    def __init__(self, rules: tuple[_Rule, ...] = _RULES) -> None:
        self._rules = rules

    def redact_file(self, file: SourceFile) -> tuple[SourceFile, list[SecretFinding]]:
        """Return a cleaned copy of the file plus what was found.

        SourceFile is immutable, so a new one is built. Its content_hash is
        computed from the redacted text, which is what actually gets indexed.
        """
        clean_text, findings = self.redact_text(file.content)
        if not findings:
            return file, []

        for finding in findings:
            # Rule name and line only. The value is never logged.
            logger.warning(
                "secret redacted: file=%s line=%d rule=%s",
                file.path,
                finding.line,
                finding.rule,
            )
        return (
            SourceFile.create(path=file.path, content=clean_text, language=file.language),
            findings,
        )

    def redact_text(self, text: str) -> tuple[str, list[SecretFinding]]:
        spans = self._find_spans(text)
        if not spans:
            return text, []

        pieces: list[str] = []
        findings: list[SecretFinding] = []
        cursor = 0

        for start, end, rule_name in spans:
            secret = text[start:end]
            pieces.append(text[cursor:start])
            # Keep the same number of newlines so every later line number,
            # and therefore every citation in this file, stays correct.
            pieces.append(f"[REDACTED:{rule_name}]" + "\n" * secret.count("\n"))
            findings.append(SecretFinding(rule=rule_name, line=text.count("\n", 0, start) + 1))
            cursor = end

        pieces.append(text[cursor:])
        return "".join(pieces), findings

    def _find_spans(self, text: str) -> list[tuple[int, int, str]]:
        """All secret spans, sorted, with overlaps removed (first match wins)."""
        candidates: list[tuple[int, int, str]] = []

        for rule in self._rules:
            for match in rule.pattern.finditer(text):
                value = match.group(rule.group)
                if not self._passes_filters(value, rule):
                    continue
                candidates.append((match.start(rule.group), match.end(rule.group), rule.name))

        candidates.sort()
        merged: list[tuple[int, int, str]] = []
        for start, end, name in candidates:
            if merged and start < merged[-1][1]:
                continue  # already covered by an earlier (more specific) span
            merged.append((start, end, name))
        return merged

    @staticmethod
    def _passes_filters(value: str, rule: _Rule) -> bool:
        if len(value) < rule.min_length:
            return False
        if rule.min_entropy > 0:
            lowered = value.lower()
            if any(hint in lowered for hint in _PLACEHOLDER_HINTS):
                return False
            if shannon_entropy(value) < rule.min_entropy:
                return False
        return True
