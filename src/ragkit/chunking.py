"""Word-window chunking with overlap."""
from __future__ import annotations
from dataclasses import dataclass
import re


@dataclass
class Chunk:
    doc_id: str
    chunk_id: str
    text: str


def chunk_document(doc_id: str, text: str, size: int = 90, overlap: int = 20) -> list[Chunk]:
    words = text.split()
    if not words:
        return []
    if overlap >= size:
        overlap = max(0, size // 3)
    step = size - overlap
    chunks: list[Chunk] = []
    for i, start in enumerate(range(0, len(words), step)):
        window = words[start:start + size]
        if not window:
            break
        chunks.append(Chunk(doc_id=doc_id, chunk_id=f"{doc_id}#{i}", text=" ".join(window)))
        if start + size >= len(words):
            break
    return chunks
