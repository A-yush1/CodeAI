"""Tokenisation for keyword search over source code.

English tokenisers split on whitespace and punctuation, which is wrong for
code: `parse_date` becomes one opaque token, so a search for "parse date"
misses it entirely. This module emits both the whole identifier and its
parts, so exact and natural-language spellings both match.

    parse_date      -> parse_date, parse, date
    RetryAdapter    -> retryadapter, retry, adapter
    HTTPResponse    -> httpresponse, http, response
"""

from __future__ import annotations

import re

# Identifiers, numbers, and standalone operators worth keeping.
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")

# Split camelCase and PascalCase, including acronym runs:
#   "HTTPResponse" -> ["HTTP", "Response"], "parseURL" -> ["parse", "URL"]
_CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z0-9]+|[A-Z]+|\d+")

# Words so common in Python that matching them says nothing about relevance.
# Deliberately short: over-pruning removes real signal, and BM25's IDF term
# already discounts frequent words automatically.
STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "and",
        "or",
        "is",
        "are",
        "be",
        "to",
        "of",
        "in",
        "for",
        "on",
        "with",
        "this",
        "that",
        "it",
        "as",
        "at",
        "by",
        "from",
        "self",
        "cls",
        "none",
        "true",
        "false",
        "def",
        "class",
        "return",
        "import",
        "if",
        "else",
        "elif",
        "not",
        "pass",
    }
)

MIN_TOKEN_LENGTH = 2


def split_identifier(identifier: str) -> list[str]:
    """Break an identifier into its constituent words, lowercased.

    Handles snake_case, camelCase, PascalCase and SCREAMING_SNAKE_CASE.
    """
    parts: list[str] = []
    for piece in identifier.split("_"):
        if piece:
            parts.extend(m.group(0).lower() for m in _CAMEL_RE.finditer(piece))
    return parts


def tokenize(text: str, *, drop_stopwords: bool = True) -> list[str]:
    """Turn source text into search tokens.

    Each identifier contributes its full lowercased form plus its parts, so
    a query of "retry adapter" and a query of "RetryAdapter" both match the
    same code. Repeats are kept, because BM25 scores term frequency.
    """
    tokens: list[str] = []

    for match in _TOKEN_RE.finditer(text):
        raw = match.group(0)
        lowered = raw.lower()

        if len(lowered) >= MIN_TOKEN_LENGTH and not (drop_stopwords and lowered in STOPWORDS):
            tokens.append(lowered)

        # Sub-word parts, but only when they differ from the whole token,
        # so single-word identifiers are not counted twice.
        parts = split_identifier(raw)
        if len(parts) > 1:
            tokens.extend(
                p
                for p in parts
                if len(p) >= MIN_TOKEN_LENGTH and not (drop_stopwords and p in STOPWORDS)
            )

    return tokens
