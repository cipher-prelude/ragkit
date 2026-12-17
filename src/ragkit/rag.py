"""The RAG pipeline: process -> ingest (with lineage) -> retrieve (vector,
graph or hybrid) -> generate (with citations and provenance)."""
from __future__ import annotations
from dataclasses import dataclass, field
import glob
import os

from .config import Config
from .embeddings import get_embedder
from .chunking import chunk_document
from .docproc import ProcessedDoc, process_file, process_text, sha256_text, SUPPORTED_EXTS
from .kg import KnowledgeGraph, GraphRetriever, HybridRetriever
from .lineage import LineageLog, SourceRecord, ChunkRecord
from .vectorstore import VectorStore, Hit
from .llm import get_llm

SYSTEM = (
    "You are a precise assistant. Answer ONLY from the provided context. "
    "If the context does not contain the answer, say you don't have enough "
    "information. Be concise and do not invent facts."
)
RETRIEVERS = ("vector", "graph", "hybrid")


@dataclass
class RAGAnswer:
    question: str
    answer: str
    hits: list[Hit]
    citations: list[str] = field(default_factory=list)
    provenance: list[dict] = field(default_factory=list)   # lineage trace per citation
    graph: dict = field(default_factory=dict)              # entities linked/expanded


class RAGPipeline:
    def __init__(self, cfg: Config | None = None, store: VectorStore | None = None,
                 lineage: LineageLog | None = None, graph: KnowledgeGraph | None = None):
        self.cfg = cfg or Config()
        if self.cfg.retriever not in RETRIEVERS:
            raise ValueError(f"retriever must be one of {RETRIEVERS}, got {self.cfg.retriever!r}")
        self.embedder = get_embedder(self.cfg.embed_dim)
        self.store = store or VectorStore(dim=self.embedder.dim)
        self.llm = get_llm(self.cfg)
        self.lineage = lineage or LineageLog()
        self._graph = graph

    # ---- ingest ----
    def _run_config(self) -> dict:
        return {"chunk_size": self.cfg.chunk_size, "chunk_overlap": self.cfg.chunk_overlap,
                "embedder": getattr(self.embedder, "backend", "unknown"), "embed_dim": self.embedder.dim}

    def ingest_document(self, doc: ProcessedDoc) -> int:
        """Chunk, embed and index one processed document, recording lineage."""
        own_run = self.lineage._open is None
        if own_run:
            self.lineage.start_run(self._run_config())
        chunks = chunk_document(doc.doc_id, doc.text, self.cfg.chunk_size, self.cfg.chunk_overlap)
        vecs = self.embedder.embed_batch([c.text for c in chunks])
        metas = [{"chunk_id": c.chunk_id, "doc_id": c.doc_id, "text": c.text} for c in chunks]
        self.store.add(vecs, metas)
        self.lineage.record_source(SourceRecord(
            doc_id=doc.doc_id, source_path=doc.source_path, source_sha256=doc.content_sha256,
            fmt=doc.fmt, processor=doc.processor, n_chunks=len(chunks), fields=doc.fields))
        for c in chunks:
            self.lineage.record_chunk(ChunkRecord(
                chunk_id=c.chunk_id, doc_id=c.doc_id, chunk_sha256=sha256_text(c.text),
                word_start=c.word_start, word_end=c.word_end, run_id="pending"))
        if own_run:
            self.lineage.finish_run()
        self._graph = None  # graph is rebuilt lazily from the updated index
        return len(chunks)

    def ingest_text(self, doc_id: str, text: str, fmt: str = "markdown") -> int:
        return self.ingest_document(process_text(doc_id, text, fmt=fmt))

    def ingest_dir(self, corpus_dir: str, pattern: str | None = None) -> int:
        """Ingest every supported document (md, txt, html, json) in a directory,
        or only files matching ``pattern``. One directory = one lineage run."""
        paths = sorted(glob.glob(os.path.join(corpus_dir, pattern))) if pattern else sorted(
            p for p in glob.glob(os.path.join(corpus_dir, "*"))
            if os.path.splitext(p)[1].lower() in SUPPORTED_EXTS)
        self.lineage.start_run(self._run_config())
        total = sum(self.ingest_document(process_file(p)) for p in paths)
        self.lineage.finish_run()
        return total

    # ---- knowledge graph ----
    @property
    def graph(self) -> KnowledgeGraph:
        if self._graph is None:
            self._graph = KnowledgeGraph.build(self.store._meta)
        return self._graph

    # ---- query ----
    def _vector_search(self, question: str, k: int) -> list[Hit]:
        return self.store.search(self.embedder.embed(question), top_k=k)

    def retrieve(self, question: str) -> list[Hit]:
        k = self.cfg.top_k
        if self.cfg.retriever == "vector":
            return self._vector_search(question, k)
        gr = GraphRetriever(self.graph, self.cfg.kg_neighbors, self.cfg.kg_hop_decay)
        if self.cfg.retriever == "graph":
            return gr.search(question, k)
        return HybridRetriever(self._vector_search, gr).search(question, k)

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
            provenance=[self.lineage.trace(h.chunk_id) for h in hits],
            graph=self.graph.explain(question) if self.cfg.retriever != "vector" else {},
        )

    # ---- persistence ----
    def save(self, index_dir: str) -> None:
        self.store.save(index_dir)
        self.lineage.save(index_dir)
        self.graph.save(index_dir)

    @classmethod
    def load(cls, index_dir: str, cfg: Config | None = None) -> "RAGPipeline":
        graph = KnowledgeGraph.load(index_dir) if os.path.exists(
            os.path.join(index_dir, KnowledgeGraph.FILENAME)) else None
        return cls(cfg, store=VectorStore.load(index_dir),
                   lineage=LineageLog.load(index_dir), graph=graph)
