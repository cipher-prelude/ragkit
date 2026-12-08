.PHONY: install test ingest query eval clean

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

clean:
	rm -rf .index .reports .pytest_cache **/__pycache__
