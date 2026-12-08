"""ragkit — a small, honest RAG pipeline with an automated evaluation harness.

Runs fully offline with deterministic components (hashing embedder + extractive
stub LLM + heuristic judge) so tests and the eval regression gate are
reproducible in CI. Plugs into a real LLM (Anthropic) when an API key is set.
"""
__version__ = "0.1.0"
