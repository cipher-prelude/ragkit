"""A lightweight knowledge graph over the indexed chunks, and retrievers built
on it.

Construction (deterministic, no model calls):
  * Entities are extracted per chunk: acronyms (CPM, GMV), multi-word proper
    names (Mira Solano, Glow Lab), and recurring domain terms (content words and
    bigrams that appear in at least two chunks, so one-off words stay out).
  * Edges connect entities that co-occur in the same sentence, or in the same
    record of a structured document (JSON paths such as ``posts[0].creator``
    and ``posts[0].topic`` belong to one record). Edge weight = co-occurrence
    count; an edge remembers its relation type.
  * "X stands for Y" adds an ``alias`` edge so acronyms and expansions resolve
    to each other.
  * Every entity keeps the set of chunks that mention it.

Retrieval:
  * ``GraphRetriever`` links the query to entities, expands one hop along the
    strongest edges (with decay), and scores chunks by the IDF-weighted
    entities they mention. This finds chunks that never share words with the
    query but are connected to it through the graph (multi-hop questions).
  * ``HybridRetriever`` fuses vector and graph rankings with reciprocal rank
    fusion, so neither signal has to be tuned against the other's scale.
"""
from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass, field
import json
import math
import os
import re

from .text import tokenize, sentences, STOPWORDS
from .vectorstore import Hit

_ACRONYM = re.compile(r"\b[A-Z][A-Z0-9]{1,9}s?\b")
_PROPER = re.compile(r"\b[A-Z][a-z0-9]+(?:\s+(?:of|and|&)?\s*[A-Z][a-z0-9]+)+\b")
_RECORD = re.compile(r"^([\w\[\]\.]+?)\.(\w+):\s")
_ALIAS = re.compile(r"\b([A-Z][A-Z0-9]{1,9})\s+stands\s+for\s+([a-z][a-z ]{2,60}?)(?=\s+and\b|[.,;]|$)")
_EXTRA_STOP = STOPWORDS | {"also", "each", "every", "many", "more", "most", "other", "than",
                           "their", "them", "they", "these", "those", "only", "while",
                           "will", "would", "should", "could", "have", "has", "had", "not"}


def _norm_tok(t: str) -> str:
    return t[:-1] if len(t) > 4 and t.endswith("s") and not t.endswith("ss") else t


def norm_key(text: str) -> str:
    return " ".join(_norm_tok(t) for t in tokenize(text))


def _content(toks: list[str]) -> list[str]:
    return [t for t in toks if t not in _EXTRA_STOP and len(t) > 2 and not t.isdigit()]


def _grams(text: str) -> set[str]:
    """Content unigrams + bigrams of *adjacent* content words (no bridging over
    stopwords, so 'creator who covers' does not yield 'creator covers')."""
    toks = [(_norm_tok(t) if t not in _EXTRA_STOP and len(t) > 2 and not t.isdigit() else None)
            for t in tokenize(text)]
    out = {t for t in toks if t}
    out.update(f"{a} {b}" for a, b in zip(toks, toks[1:]) if a and b)
    return out


_DETERMINERS = {"The", "This", "That", "These", "Those", "A", "An", "His", "Her", "Its",
                "Our", "Their", "It", "He", "She", "They", "We", "In", "On", "For"}


def _names(text: str) -> list[str]:
    """Multi-word proper names. Chunk text has no line breaks, so a heading that
    ends in a name ("...: Mira Solano") runs straight into the next sentence
    ("Mira Solano is..."); split runs at determiners and undo such repeats."""
    out = []
    for m in _PROPER.finditer(text):
        run: list[str] = []
        for w in m.group(0).split() + ["The"]:
            if w in _DETERMINERS:
                if len(run) >= 2:
                    half = len(run) // 2
                    if len(run) % 2 == 0 and run[:half] == run[half:]:
                        run = run[:half]
                    out.append(" ".join(run[-4:]))
                run = []
            else:
                run.append(w)
    return out


@dataclass
class Entity:
    key: str
    label: str
    kind: str                     # acronym | name | term
    chunks: set[str] = field(default_factory=set)


@dataclass
class Edge:
    weight: float = 0.0
    relations: set[str] = field(default_factory=set)


def _units(text: str) -> list[str]:
    """Sentences, with consecutive lines of one structured record merged."""
    out: list[str] = []
    prev_rec = None
    for s in sentences(text):
        m = _RECORD.match(s)
        rec = m.group(1) if m else None
        if rec is not None and rec == prev_rec and out:
            out[-1] = out[-1] + " " + s
        else:
            out.append(s)
        prev_rec = rec
    return out


_VALUE = re.compile(r"[\w\[\]]+(?:\.[\w\[\]]+)*\.(\w+):\s+([^.]+)\.")


_RECORD_FIELD = re.compile(r"[\w\[\]]+(?:\.[\w\[\]]+)*\.(\w+):")


def _record_values(unit: str) -> list[tuple[str, str]]:
    """(field, value) pairs from a structured record whose values are short
    categorical strings; those values become entities typed by their field
    (e.g. topic=skincare, format=tutorial, creator=Mira Solano)."""
    out = []
    for m in _VALUE.finditer(unit):
        value = m.group(2).strip()
        if 0 < len(value.split()) <= 3 and not any(ch.isdigit() for ch in value):
            out.append((m.group(1), value))
    return out


def _strip_paths(unit: str) -> str:
    # "posts[0].topic: skincare." -> "topic: skincare." (paths are not entities)
    return re.sub(r"[\w\[\]]+(?:\.[\w\[\]]+)*\.(\w+):", r"\1:", unit)


class KnowledgeGraph:
    FILENAME = "graph.json"

    def __init__(self):
        self.entities: dict[str, Entity] = {}
        self.edges: dict[tuple[str, str], Edge] = {}
        self.adj: dict[str, dict[str, float]] = defaultdict(dict)
        self.chunk_text: dict[str, tuple[str, str]] = {}   # chunk_id -> (doc_id, text)

    # ---------------- construction ----------------
    @classmethod
    def build(cls, chunks: list[dict], min_term_df: int = 2) -> "KnowledgeGraph":
        """chunks: [{"chunk_id", "doc_id", "text"}] (the vector store's metadata)."""
        g = cls()
        for c in chunks:
            g.chunk_text[c["chunk_id"]] = (c["doc_id"], c["text"])
        n = max(1, len(chunks))

        # recurring domain terms: unigrams/bigrams by chunk document-frequency
        df: dict[str, int] = defaultdict(int)
        for c in chunks:
            grams = set()
            for unit in _units(c["text"]):
                grams |= _grams(_strip_paths(unit))
            for gm in grams:
                df[gm] += 1
        max_df = max(min_term_df, int(0.8 * n))
        terms = {t for t, d in df.items() if min_term_df <= d <= max_df}

        for c in chunks:
            for unit in _units(c["text"]):
                values = _record_values(unit)
                if values:
                    # structured record: its categorical values are the entities,
                    # and every pair is a typed relation such as creator->topic
                    ents = {norm_key(v): (v, f) for f, v in values}
                    # field names are attributes the record has ("hook retention"),
                    # so a question about an attribute reaches the records holding it
                    for f in _RECORD_FIELD.findall(unit):
                        ents.setdefault(norm_key(f.replace("_", " ")), (f.replace("_", " "), "attribute"))
                    for i, (fa, va) in enumerate(values):
                        for fb, vb in values[i + 1:]:
                            g._add_edge(norm_key(va), norm_key(vb), 2.0, f"{fa}-{fb}")
                else:
                    ents = g._extract(_strip_paths(unit), terms)
                for key, (label, kind) in ents.items():
                    e = g.entities.setdefault(key, Entity(key, label, kind))
                    e.chunks.add(c["chunk_id"])
                if not values:
                    keys = sorted(ents)
                    for i, a in enumerate(keys):
                        for b in keys[i + 1:]:
                            if set(a.split()) & set(b.split()):
                                continue  # "graph" inside "identity graph": not a relation
                            g._add_edge(a, b, 1.0, "co_occurs")
                for m in _ALIAS.finditer(unit):
                    a, b = norm_key(m.group(1)), norm_key(m.group(2))
                    for k, lab, kind in ((a, m.group(1), "acronym"), (b, m.group(2), "term")):
                        e = g.entities.setdefault(k, Entity(k, lab, kind))
                        e.chunks.add(c["chunk_id"])
                    g._add_edge(a, b, 3.0, "alias")
        return g

    def _extract(self, unit: str, terms: set[str]) -> dict[str, tuple[str, str]]:
        found: dict[str, tuple[str, str]] = {}
        for name in _names(unit):
            found[norm_key(name)] = (name, "name")
        for m in _ACRONYM.finditer(unit):
            found.setdefault(norm_key(m.group(0)), (m.group(0), "acronym"))
        for gm in _grams(unit) & terms:
            found.setdefault(gm, (gm, "term"))
        return found

    def _add_edge(self, a: str, b: str, w: float, rel: str) -> None:
        if a == b:
            return
        k = (a, b) if a < b else (b, a)
        e = self.edges.setdefault(k, Edge())
        e.weight += w
        e.relations.add(rel)
        self.adj[a][b] = e.weight
        self.adj[b][a] = e.weight

    # ---------------- querying ----------------
    def link(self, text: str) -> list[str]:
        """Entities mentioned in free text (e.g. a question)."""
        toks = {_norm_tok(t) for t in tokenize(text)}
        hits = []
        for key in self.entities:
            parts = key.split()
            if parts and all(p in toks for p in parts):
                hits.append(key)
        # prefer the most specific: drop entities contained in a longer match
        return sorted(k for k in hits
                      if not any(k != o and set(k.split()) < set(o.split()) for o in hits))

    def neighbors(self, key: str, n: int = 8) -> list[tuple[str, float]]:
        """Strongest neighbors: edge weight x IDF, so specific entities
        ("skincare", "Glow Lab") outrank generic ones ("video", "first")."""
        scored = [(nb, w * self.idf(nb)) for nb, w in self.adj.get(key, {}).items()]
        return sorted(scored, key=lambda kv: (-kv[1], kv[0]))[:n]

    def idf(self, key: str) -> float:
        N = max(1, len(self.chunk_text))
        return math.log(1 + N / (1 + len(self.entities[key].chunks)))

    def expand(self, seeds: list[str], n_neighbors: int = 8, decay: float = 0.5) -> dict[str, float]:
        weights = {s: 1.0 for s in seeds}
        for s in seeds:
            nbs = self.neighbors(s, n_neighbors)
            top = nbs[0][1] if nbs else 1.0
            for nb, w in nbs:
                weights[nb] = max(weights.get(nb, 0.0), decay * w / top)
        return weights

    def explain(self, question: str, n_neighbors: int = 8) -> dict:
        seeds = self.link(question)
        return {
            "seeds": seeds,
            "expanded": {s: [nb for nb, _ in self.neighbors(s, n_neighbors)] for s in seeds},
        }

    # ---------------- persistence ----------------
    def to_dict(self) -> dict:
        return {
            "entities": {k: {"label": e.label, "kind": e.kind, "chunks": sorted(e.chunks)}
                         for k, e in sorted(self.entities.items())},
            "edges": [{"a": a, "b": b, "weight": e.weight, "relations": sorted(e.relations)}
                      for (a, b), e in sorted(self.edges.items())],
            "chunks": {k: list(v) for k, v in self.chunk_text.items()},
        }

    def save(self, index_dir: str) -> str:
        os.makedirs(index_dir, exist_ok=True)
        path = os.path.join(index_dir, self.FILENAME)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        return path

    @classmethod
    def load(cls, index_dir: str) -> "KnowledgeGraph":
        with open(os.path.join(index_dir, cls.FILENAME)) as f:
            d = json.load(f)
        g = cls()
        g.chunk_text = {k: tuple(v) for k, v in d["chunks"].items()}
        for k, e in d["entities"].items():
            g.entities[k] = Entity(k, e["label"], e["kind"], set(e["chunks"]))
        for e in d["edges"]:
            g.edges[(e["a"], e["b"])] = Edge(e["weight"], set(e["relations"]))
            g.adj[e["a"]][e["b"]] = e["weight"]
            g.adj[e["b"]][e["a"]] = e["weight"]
        return g


class GraphRetriever:
    def __init__(self, graph: KnowledgeGraph, n_neighbors: int = 8, decay: float = 0.5):
        self.graph, self.n_neighbors, self.decay = graph, n_neighbors, decay

    def search(self, question: str, top_k: int = 3) -> list[Hit]:
        g = self.graph
        seeds = g.link(question)
        if not seeds:
            return []
        weights = g.expand(seeds, self.n_neighbors, self.decay)
        scores: dict[str, float] = defaultdict(float)
        for key, w in weights.items():
            idf = g.idf(key)
            for cid in g.entities[key].chunks:
                scores[cid] += w * idf
        if not scores:
            return []
        top = max(scores.values())
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        return [Hit(chunk_id=cid, doc_id=g.chunk_text[cid][0], text=g.chunk_text[cid][1],
                    score=round(s / top, 6)) for cid, s in ranked]


class HybridRetriever:
    """Reciprocal rank fusion of a vector ranking and a graph ranking."""

    def __init__(self, vector_search, graph: GraphRetriever, k: int = 60, pool: int = 4):
        self.vector_search, self.graph, self.k, self.pool = vector_search, graph, k, pool

    def search(self, question: str, top_k: int = 3) -> list[Hit]:
        depth = top_k * self.pool
        fused: dict[str, float] = defaultdict(float)
        by_id: dict[str, Hit] = {}
        for ranking in (self.vector_search(question, depth), self.graph.search(question, depth)):
            for rank, h in enumerate(ranking):
                fused[h.chunk_id] += 1.0 / (self.k + rank + 1)
                by_id.setdefault(h.chunk_id, h)
        ranked = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        return [Hit(chunk_id=c, doc_id=by_id[c].doc_id, text=by_id[c].text, score=round(s, 6))
                for c, s in ranked]
