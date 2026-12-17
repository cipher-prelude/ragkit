"""Data lineage for ingestion.

Every chunk in the index can be traced back through the transformations that
produced it:

    source file (path, sha256)
      -> processed document (format, processor@version, extracted fields)
        -> chunk (word span, chunk sha256, chunk size/overlap)
          -> embedding (backend, dim)
            -> ingest run (run id, config snapshot)

The log is persisted next to the vector index as ``lineage.json`` and powers
three things: ``trace(chunk_id)`` for answer provenance, ``stale_sources()`` to
detect sources that changed since they were indexed, and an audit trail of
ingest runs. Run ids are content-derived (hash of source hashes + config), so
re-ingesting identical inputs with identical settings yields the same run id.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
import hashlib
import json
import os
import time


@dataclass
class SourceRecord:
    doc_id: str
    source_path: str
    source_sha256: str
    fmt: str
    processor: str
    n_chunks: int = 0
    fields: dict = field(default_factory=dict)


@dataclass
class ChunkRecord:
    chunk_id: str
    doc_id: str
    chunk_sha256: str
    word_start: int
    word_end: int
    run_id: str = ""


@dataclass
class IngestRun:
    run_id: str
    started_at: float
    config: dict
    doc_ids: list[str] = field(default_factory=list)


class LineageLog:
    FILENAME = "lineage.json"

    def __init__(self):
        self.sources: dict[str, SourceRecord] = {}
        self.chunks: dict[str, ChunkRecord] = {}
        self.runs: list[IngestRun] = []
        self._open: IngestRun | None = None

    # ---- recording ----
    def start_run(self, config: dict) -> IngestRun:
        self._open = IngestRun(run_id="pending", started_at=time.time(), config=dict(config))
        return self._open

    def record_source(self, rec: SourceRecord) -> None:
        self.sources[rec.doc_id] = rec
        if self._open is not None and rec.doc_id not in self._open.doc_ids:
            self._open.doc_ids.append(rec.doc_id)

    def record_chunk(self, rec: ChunkRecord) -> None:
        self.chunks[rec.chunk_id] = rec

    def finish_run(self) -> IngestRun | None:
        run, self._open = self._open, None
        if run is None:
            return None
        h = hashlib.sha256(json.dumps(run.config, sort_keys=True).encode())
        for d in sorted(run.doc_ids):
            h.update(self.sources[d].source_sha256.encode())
        run.run_id = h.hexdigest()[:12]
        for c in self.chunks.values():
            if c.doc_id in run.doc_ids and c.run_id in ("", "pending"):
                c.run_id = run.run_id
        self.runs.append(run)
        return run

    # ---- querying ----
    def trace(self, chunk_id: str) -> dict:
        """Full provenance chain for one chunk (empty dict if unknown)."""
        c = self.chunks.get(chunk_id)
        if c is None:
            return {}
        s = self.sources.get(c.doc_id)
        run = next((r for r in reversed(self.runs) if r.run_id == c.run_id), None)
        return {
            "chunk": asdict(c),
            "source": asdict(s) if s else None,
            "run": {"run_id": run.run_id, "config": run.config} if run else None,
        }

    def stale_sources(self, corpus_paths: dict[str, str]) -> list[str]:
        """doc_ids whose file on disk no longer matches the indexed sha256,
        plus doc_ids that are on disk but were never indexed."""
        from .docproc import sha256_text
        stale = []
        for doc_id, path in sorted(corpus_paths.items()):
            with open(path, encoding="utf-8") as f:
                digest = sha256_text(f.read())
            rec = self.sources.get(doc_id)
            if rec is None or rec.source_sha256 != digest:
                stale.append(doc_id)
        return stale

    def remove_doc(self, doc_id: str) -> list[str]:
        """Drop a document's records; returns the chunk ids that were removed."""
        self.sources.pop(doc_id, None)
        gone = [cid for cid, c in self.chunks.items() if c.doc_id == doc_id]
        for cid in gone:
            del self.chunks[cid]
        return gone

    # ---- persistence ----
    def to_dict(self) -> dict:
        return {
            "sources": {k: asdict(v) for k, v in self.sources.items()},
            "chunks": {k: asdict(v) for k, v in self.chunks.items()},
            "runs": [asdict(r) for r in self.runs],
        }

    def save(self, index_dir: str) -> str:
        os.makedirs(index_dir, exist_ok=True)
        path = os.path.join(index_dir, self.FILENAME)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        return path

    @classmethod
    def load(cls, index_dir: str) -> "LineageLog":
        log = cls()
        path = os.path.join(index_dir, cls.FILENAME)
        if not os.path.exists(path):
            return log
        with open(path) as f:
            d = json.load(f)
        log.sources = {k: SourceRecord(**v) for k, v in d.get("sources", {}).items()}
        log.chunks = {k: ChunkRecord(**v) for k, v in d.get("chunks", {}).items()}
        log.runs = [IngestRun(**r) for r in d.get("runs", [])]
        return log
