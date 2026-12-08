"""In-memory cosine-similarity vector store with JSON/NPZ persistence.

Vectors are L2-normalized on add, so cosine similarity is a dot product.
Small and dependency-light on purpose; the retrieval interface mirrors what a
production store (pgvector, FAISS, a managed vector DB) would expose.
"""
from __future__ import annotations
from dataclasses import dataclass
import json
import os
import numpy as np


@dataclass
class Hit:
    chunk_id: str
    doc_id: str
    text: str
    score: float


class VectorStore:
    def __init__(self, dim: int):
        self.dim = dim
        self._vecs = np.zeros((0, dim), dtype=np.float32)
        self._meta: list[dict] = []

    def __len__(self) -> int:
        return len(self._meta)

    def add(self, vectors: np.ndarray, metas: list[dict]) -> None:
        if len(vectors) != len(metas):
            raise ValueError("vectors and metas length mismatch")
        if len(vectors) == 0:
            return
        if vectors.shape[1] != self.dim:
            raise ValueError(f"expected dim {self.dim}, got {vectors.shape[1]}")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self._vecs = np.vstack([self._vecs, (vectors / norms).astype(np.float32)])
        self._meta.extend(metas)

    def search(self, query_vec: np.ndarray, top_k: int = 4) -> list[Hit]:
        if len(self) == 0:
            return []
        q = query_vec.astype(np.float32)
        n = np.linalg.norm(q)
        if n > 0:
            q = q / n
        scores = self._vecs @ q
        k = min(top_k, len(self))
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx])]
        return [
            Hit(chunk_id=self._meta[i]["chunk_id"], doc_id=self._meta[i]["doc_id"],
                text=self._meta[i]["text"], score=float(scores[i]))
            for i in idx
        ]

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        np.savez_compressed(os.path.join(path, "vectors.npz"), vecs=self._vecs)
        with open(os.path.join(path, "meta.json"), "w") as f:
            json.dump({"dim": self.dim, "meta": self._meta}, f)

    @classmethod
    def load(cls, path: str) -> "VectorStore":
        with open(os.path.join(path, "meta.json")) as f:
            payload = json.load(f)
        store = cls(dim=payload["dim"])
        store._vecs = np.load(os.path.join(path, "vectors.npz"))["vecs"].astype(np.float32)
        store._meta = payload["meta"]
        return store
