"""Central configuration, overridable via environment variables."""
from __future__ import annotations
import os
from dataclasses import dataclass, field


def _get_float(name: str, default: float) -> float:
    try:
        return float(os.environ[name])
    except (KeyError, ValueError):
        return default


def _get_int(name: str, default: int) -> int:
    try:
        return int(os.environ[name])
    except (KeyError, ValueError):
        return default


@dataclass
class Config:
    # Retrieval
    embed_dim: int = _get_int("RAG_EMBED_DIM", 512)
    chunk_size: int = _get_int("RAG_CHUNK_SIZE", 90)      # words per chunk
    chunk_overlap: int = _get_int("RAG_CHUNK_OVERLAP", 20)
    top_k: int = _get_int("RAG_TOP_K", 3)
    # "vector" (cosine only), "graph" (knowledge-graph only) or "hybrid" (RRF of both)
    retriever: str = os.environ.get("RAG_RETRIEVER", "vector")
    kg_neighbors: int = _get_int("RAG_KG_NEIGHBORS", 8)
    kg_hop_decay: float = _get_float("RAG_KG_HOP_DECAY", 0.5)

    # LLM provider: "auto" uses Anthropic if ANTHROPIC_API_KEY is set, else stub.
    llm_provider: str = os.environ.get("RAG_LLM_PROVIDER", "auto")
    llm_model: str = os.environ.get("RAG_LLM_MODEL", "claude-haiku-5-5")
    judge_model: str = os.environ.get("RAG_JUDGE_MODEL", "claude-haiku-5-5")

    # Eval regression gate: minimum acceptable aggregate scores (0..1).
    gates: dict = field(default_factory=lambda: {
        "retrieval_hit_at_k": _get_float("RAG_GATE_HIT", 0.80),
        "context_precision": _get_float("RAG_GATE_CTX_PREC", 0.45),
        "faithfulness": _get_float("RAG_GATE_FAITH", 0.70),
        "answer_relevance": _get_float("RAG_GATE_RELEVANCE", 0.60),
    })

    def anthropic_available(self) -> bool:
        return bool(os.environ.get("ANTHROPIC_API_KEY"))
