"""The RAG pipeline: ingest -> retrieve -> generate (with citations)."""
from __future__ import annotations
from dataclasses import dataclass, field
import glob
import os

from .config import Config
from .embeddings import get_embedder
from .chunking import chunk_document
from .vectorstore import VectorStore, Hit
from .llm import get_llm

SYSTEM = (
    "You are a precise assistant. Answer ONLY from the provided context. "
    "If the context does not contain the answer, say you don't have enough "
    "information. Be concise and do not invent facts."
)


@dataclass
class RAGAnswer:
    question: str
    answer: str
    hits: list[Hit]
    citations: list[str] = field(default_factory=list)


class RAGPipeline:
    def __init__(self, cfg: Config | None = None, store: VectorStore | None = None):
        self.cfg = cfg or Config()
        self.embedder = get_embedder(self.cfg.embed_dim)
        self.store = store or VectorStore(dim=self.embedder.dim)
        self.llm = get_llm(self.cfg)

    # ---- ingest ----
    def ingest_text(self, doc_id: str, text: str) -> int:
        chunks = chunk_document(doc_id, text, self.cfg.chunk_size, self.cfg.chunk_overlap)
        vecs = self.embedder.embed_batch([c.text for c in chunks])
        metas = [{"chunk_id": c.chunk_id, "doc_id": c.doc_id, "text": c.text} for c in chunks]
        self.store.add(vecs, metas)
        return len(chunks)

    def ingest_dir(self, corpus_dir: str, pattern: str = "*.md") -> int:
        total = 0
        for path in sorted(glob.glob(os.path.join(corpus_dir, pattern))):
            doc_id = os.path.splitext(os.path.basename(path))[0]
            with open(path, encoding="utf-8") as f:
                total += self.ingest_text(doc_id, f.read())
        return total

    # ---- query ----
    def retrieve(self, question: str) -> list[Hit]:
        qv = self.embedder.embed(question)
        return self.store.search(qv, top_k=self.cfg.top_k)

    def answer(self, question: str) -> RAGAnswer:
        hits = self.retrieve(question)
        context = "\n\n".join(f"[{h.chunk_id}] {h.text}" for h in hits)
        prompt = f"QUESTION: {question}\n\nCONTEXT:\n{context}\n\nAnswer:"
        out = self.llm.complete(SYSTEM, prompt)
        return RAGAnswer(
            question=question,
            answer=out.strip(),
            hits=hits,
            citations=[h.chunk_id for h in hits],
        )
