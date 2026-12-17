.PHONY: install test ingest query eval eval-kg clean

install:
	python -m pip install -e ".[dev]"

test:
	PYTHONPATH=src python -m pytest -q

ingest:
	PYTHONPATH=src python -m ragkit.cli ingest --corpus data/corpus --index .index

query:
	PYTHONPATH=src python -m ragkit.cli query --index .index --q "$(Q)"

eval:
	PYTHONPATH=src python -m ragkit.cli eval --corpus data/corpus --golden data/golden.jsonl --out .reports

eval-kg:
	PYTHONPATH=src python -m ragkit.cli eval --corpus data/corpus --golden data/golden.jsonl --retriever hybrid --out .reports/hybrid
	RAG_GATE_RELEVANCE=0 PYTHONPATH=src python -m ragkit.cli eval --corpus data/corpus_kg --golden data/golden_kg.jsonl --retriever graph --out .reports/kg

clean:
	rm -rf .index .reports .pytest_cache **/__pycache__
