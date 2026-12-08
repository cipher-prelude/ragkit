"""Shared text utilities: tokenization and sentence splitting."""
from __future__ import annotations
import re

_WORD = re.compile(r"[A-Za-z0-9_]+")
_SENT = re.compile(r"(?<=[.!?])\s+")


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _WORD.findall(text)]


def sentences(text: str) -> list[str]:
    parts = [s.strip() for s in _SENT.split(text.strip()) if s.strip()]
    return parts or ([text.strip()] if text.strip() else [])


def token_set(text: str) -> set[str]:
    return set(tokenize(text))


# Minimal stopword list so overlap metrics compare *content*, not filler.
STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "is", "are",
    "was", "were", "be", "been", "as", "at", "by", "with", "that", "this",
    "it", "its", "into", "from", "such", "can", "does", "do", "what", "when",
    "how", "which", "between", "used", "use", "using", "about", "measures",
    "measure", "means", "mean", "stands",
}


def content_tokens(text: str) -> set[str]:
    return {t for t in tokenize(text) if t not in STOPWORDS}
