# ragkit — RAG pipeline + automated evaluation harness

[![tests-and-rag-eval](https://github.com/cipher-prelude/ragkit/actions/workflows/eval.yml/badge.svg)](https://github.com/cipher-prelude/ragkit/actions/workflows/eval.yml)

A small, **honest** retrieval-augmented-generation system with the piece most demos
skip: an **automated evaluation harness** with a **golden dataset**, **retrieval and
answer metrics**, **LLM-as-a-judge**, and a **regression gate** that fails CI when
quality drops.

Everything runs **fully offline and deterministically** (a hashing embedder + an
extractive stub LLM + a heuristic judge), so `pytest` and the eval gate are
reproducible with zero API keys. Set `ANTHROPIC_API_KEY` to swap in a real LLM for
generation and judging; set `RAG_EMBED_BACKEND=sbert` for neural embeddings — no code
changes.

## Architecture

```
source files ─▶ process (md/txt/html/json → text, sections, fields) ─▶ chunk ─▶ embed ─▶ vector store
      │                                                                   │            │
      └──────────── lineage log (source sha256 → chunk span → run) ───────┘     knowledge graph
                                                                                 (entities + typed edges)
query ─▶ retrieve: vector │ graph │ hybrid (RRF) ─▶ build context ─▶ LLM ─▶ answer + citations + provenance
                                  │
golden set ─▶ [ retrieval metrics ] + [ LLM-as-judge: faithfulness, relevance ]
                                  │
                      aggregate ─▶ regression gate (pass/fail) ─▶ report.json / report.md
```

| Concern | Module | Notes |
|---|---|---|
| Document processing | `ragkit/docproc.py` | Markdown, text, HTML, JSON → clean text, sections, key/value fields |
| Data lineage | `ragkit/lineage.py` | source hash → processor → chunk span → embedder → ingest run; `trace`, stale detection |
| Chunking | `ragkit/chunking.py` | word-window with overlap, records word spans |
| Embeddings | `ragkit/embeddings.py` | `HashingEmbedder` (offline) or `SbertEmbedder` |
| Vector store | `ragkit/vectorstore.py` | in-memory cosine, NPZ/JSON persistence |
| LLM provider | `ragkit/llm.py` | `StubLLM` (offline) or `AnthropicLLM` |
| Knowledge graph | `ragkit/kg.py` | entity extraction, typed relations, graph + hybrid (RRF) retrievers |
| RAG pipeline | `ragkit/rag.py` | retrieve → grounded answer with citations and provenance |
| Golden data | `ragkit/eval/dataset.py` | `.jsonl` Q / expected answer / relevant docs |
| Metrics | `ragkit/eval/metrics.py` | hit@k, context precision, answer coverage |
| Judge | `ragkit/eval/judge.py` | `LLMJudge` → `HeuristicJudge` fallback |
| Harness + gate | `ragkit/eval/harness.py` | aggregate, gate, failure-mode report |

## Quickstart

```bash
pip install -e ".[dev]"        # or: pip install numpy pytest
make test                      # 27 unit tests, offline
make eval                      # runs the regression gate, writes .reports/
make eval-kg                   # hybrid gate on the main set + multi-hop graph gate
make ingest && make query Q="What does CPM mean in advertising?"
python -m ragkit.cli trace --index .index --chunk adtech_metrics#0   # provenance
python -m ragkit.cli graph --index .index --entity "identity graph"  # neighbors
python -m ragkit.cli stale --index .index --corpus data/corpus       # changed sources
```

## Eval output (offline, deterministic baseline)

```
judge=heuristic  items=10
  retrieval_hit_at_k     1.000
  context_precision      0.500
  faithfulness           1.000
  answer_relevance       0.926
  answer_coverage        1.000
GATE: PASS
```

The gate thresholds live in `ragkit/config.py` and are env-overridable
(`RAG_GATE_FAITH`, …). CI (`.github/workflows/eval.yml`) runs the unit tests **and**
the eval gate on every push/PR, and uploads the report as an artifact — so a change
that regresses retrieval or starts hallucinating **fails the build**.

## Knowledge graph, data lineage and document processing

**Document processing.** `ingest_dir` reads Markdown, text, HTML and JSON. HTML loses
scripts, styles and tags but keeps headings as sections; JSON records are flattened into
`path: value.` sentences; labelled lines such as `Fee: 4,500 USD per video` are
extracted as fields from every format. That is what lets a creator contract be queried
clause by clause. Markdown text is passed through unchanged, so existing indexes and
scores do not move.

**Data lineage.** Every chunk records its source path and SHA-256, the processor and
version, its word span, its own hash, and the ingest run (content-derived run id plus a
config snapshot of chunking and embedder settings). Answers return this chain as
`provenance` next to their citations. `stale` lists sources that changed or are new
since they were indexed. The log lives next to the index as `lineage.json`.

**Knowledge graph.** Built from the indexed chunks without any model calls: acronyms,
multi-word names and recurring domain terms become entities; sentence co-occurrence
links them; "X stands for Y" adds an `alias` edge; and in structured records the
categorical values become typed entities joined by field-named relations (a post record
gives `Mira Solano -creator-topic- skincare`). `GraphRetriever` links the question to
entities, expands one hop along the most specific edges, and ranks chunks by the
IDF-weighted entities they mention, so it can reach a document that shares no words
with the question. `HybridRetriever` fuses vector and graph rankings with reciprocal
rank fusion. Select with `--retriever {vector,graph,hybrid}` or `RAG_RETRIEVER`.

`data/corpus_kg/` is a small **synthetic** creator-marketing corpus (creator profiles,
a JSON file of post deconstructions, campaign briefs and HTML contracts) with a golden
set of direct, field-lookup and multi-hop questions (`data/golden_kg.jsonl`). Offline,
deterministic results:

| Set | Retriever | hit@k | context precision |
|---|---|---|---|
| main (10) | vector | 1.000 | 0.500 |
| main (10) | hybrid | 1.000 | 0.567 |
| creator KG (8) | vector | 0.875 | 0.375 |
| creator KG (8) | graph | 1.000 | 0.458 |
| creator KG (8) | hybrid | 0.875 | 0.417 |

CI gates the hybrid retriever on the main set and the graph retriever on the creator
set. On the creator set only retrieval is gated: the offline extractive stub cannot
compose an answer across several documents, so answer relevance there is reported but
not gated. The sets are small, so treat the differences as directional.

## Design choices worth noting

- **Refusal over hallucination.** When retrieval finds nothing relevant, the pipeline
  answers *"I don't have enough information…"* instead of inventing an answer. The
  heuristic judge scores that as faithful-but-not-relevant, exactly as it should.
- **Deterministic fallbacks everywhere.** No test or gate depends on a network call or
  a stochastic model, so results are reproducible and CI is stable. Real models plug in
  behind the same interfaces.
- **Provider-agnostic.** `get_llm` / `get_embedder` / `get_judge` select a backend from
  config + environment; nothing above them changes when you switch to Anthropic or
  sentence-transformers.

## Extending to production

Swap `VectorStore` for pgvector/FAISS/a managed vector DB, point `AnthropicLLM` at your
model, grow `data/golden.jsonl`, and tune the gates. The harness, metrics, and CI wiring
stay the same.
