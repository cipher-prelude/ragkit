"""Embedding backends.

HashingEmbedder is deterministic and dependency-free (just numpy): it hashes
token n-grams into a fixed-dimension vector and L2-normalizes. This keeps the
whole pipeline reproducible offline. If `sentence-transformers` is installed
and RAG_EMBED_BACKEND=sbert, a real neural embedder is used instead.
"""
from __future__ import annotations
import hashlib
import os
import numpy as np

from .text import tokenize


class HashingEmbedder:
    backend = "hashing"

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _tokens(self, text: str) -> list[str]:
        toks = tokenize(text)
        # add bigrams for a little word-order signal
        bigrams = [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        return toks + bigrams

    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for tok in self._tokens(text):
            h = hashlib.md5(tok.encode("utf-8")).digest()
            idx = int.from_bytes(h[:4], "little") % self.dim
            sign = 1.0 if h[4] & 1 else -1.0
            vec[idx] += sign
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self.embed(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)


class SbertEmbedder:  # pragma: no cover - optional heavy dependency
    backend = "sbert"

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()

    def embed(self, text: str) -> np.ndarray:
        v = self.model.encode([text], normalize_embeddings=True)[0]
        return np.asarray(v, dtype=np.float32)

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), np.float32)
        return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=np.float32)


def get_embedder(dim: int = 512):
    if os.environ.get("RAG_EMBED_BACKEND") == "sbert":
        try:
            return SbertEmbedder()
        except Exception as e:  # fall back gracefully
            print(f"[embeddings] sbert unavailable ({e}); using hashing embedder")
    return HashingEmbedder(dim=dim)
