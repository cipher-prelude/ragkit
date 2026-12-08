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
ingest ─▶ chunk ─▶ embed ─▶ vector store
                                  │
query ─▶ embed ─▶ retrieve (cosine, top-k) ─▶ build context ─▶ LLM ─▶ answer + citations
                                  │
golden set ─▶ [ retrieval metrics ] + [ LLM-as-judge: faithfulness, relevance ]
                                  │
                      aggregate ─▶ regression gate (pass/fail) ─▶ report.json / report.md
```

| Concern | Module | Notes |
|---|---|---|
| Chunking | `ragkit/chunking.py` | word-window with overlap |
| Embeddings | `ragkit/embeddings.py` | `HashingEmbedder` (offline) or `SbertEmbedder` |
| Vector store | `ragkit/vectorstore.py` | in-memory cosine, NPZ/JSON persistence |
| LLM provider | `ragkit/llm.py` | `StubLLM` (offline) or `AnthropicLLM` |
| RAG pipeline | `ragkit/rag.py` | retrieve → grounded answer with citations |
| Golden data | `ragkit/eval/dataset.py` | `.jsonl` Q / expected answer / relevant docs |
| Metrics | `ragkit/eval/metrics.py` | hit@k, context precision, answer coverage |
| Judge | `ragkit/eval/judge.py` | `LLMJudge` → `HeuristicJudge` fallback |
| Harness + gate | `ragkit/eval/harness.py` | aggregate, gate, failure-mode report |

## Quickstart

```bash
pip install -e ".[dev]"        # or: pip install numpy pytest
make test                      # 12 unit tests, offline
make eval                      # runs the regression gate, writes .reports/
make query Q="What does CPM mean in advertising?"
```

## Eval output (offline, deterministic baseline)

```
judge=heuristic  items=10
  retrieval_hit_at_k     1.000
  context_precision      0.500
  faithfulness           0.933
  answer_relevance       0.926
  answer_coverage        1.000
GATE: PASS
```

The gate thresholds live in `ragkit/config.py` and are env-overridable
(`RAG_GATE_FAITH`, …). CI (`.github/workflows/eval.yml`) runs the unit tests **and**
the eval gate on every push/PR, and uploads the report as an artifact — so a change
that regresses retrieval or starts hallucinating **fails the build**.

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
