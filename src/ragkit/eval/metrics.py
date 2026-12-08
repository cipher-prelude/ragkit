"""Deterministic retrieval and answer metrics (no LLM needed)."""
from __future__ import annotations

from ..text import token_set
from ..vectorstore import Hit
from .dataset import GoldenItem


def retrieval_hit_at_k(item: GoldenItem, hits: list[Hit]) -> float:
    """1.0 if any retrieved chunk belongs to a relevant doc, else 0.0.

    If the item declares no relevant docs, the metric is not applicable and we
    return 1.0 (nothing to miss)."""
    if not item.relevant_doc_ids:
        return 1.0
    retrieved_docs = {h.doc_id for h in hits}
    return 1.0 if retrieved_docs & set(item.relevant_doc_ids) else 0.0


def context_precision(item: GoldenItem, hits: list[Hit]) -> float:
    """Fraction of retrieved chunks that come from a relevant doc."""
    if not item.relevant_doc_ids or not hits:
        return 1.0 if not item.relevant_doc_ids else 0.0
    rel = set(item.relevant_doc_ids)
    good = sum(1 for h in hits if h.doc_id in rel)
    return good / len(hits)


def answer_coverage(item: GoldenItem, answer: str) -> float:
    """Fraction of `must_include` phrases present in the answer (case-insensitive)."""
    if not item.must_include:
        return 1.0
    a = answer.lower()
    hit = sum(1 for p in item.must_include if p.lower() in a)
    return hit / len(item.must_include)


def token_overlap(a: str, b: str) -> float:
    """Jaccard token overlap — a cheap relevance proxy."""
    sa, sb = token_set(a), token_set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)
