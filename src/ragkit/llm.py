"""LLM provider abstraction.

- StubLLM: deterministic, offline. For generation it is extractive — it returns
  the retrieved sentences most relevant to the question. This gives the eval
  harness a real, judge-able answer without any network call, and keeps CI
  reproducible.
- AnthropicLLM: used when ANTHROPIC_API_KEY is set (provider "auto" or
  "anthropic"). Thin wrapper over the Messages API.

Both implement .complete(system, prompt) -> str.
"""
from __future__ import annotations
import os
import re

from .text import sentences, token_set
from .config import Config

_CITE = re.compile(r"\[[^\]]+\]")
_MDHEAD = re.compile(r"(?m)^\s*#+\s*")


class StubLLM:
    name = "stub"

    def complete(self, system: str, prompt: str) -> str:
        # Protocol: callers pass the question on a line "QUESTION: ..." and the
        # retrieved context after a "CONTEXT:" marker. Extract the context,
        # rank its sentences by token overlap with the question, return top ones.
        question, context = _split_prompt(prompt)
        context = _MDHEAD.sub("", _CITE.sub("", context)).strip()
        q_tokens = token_set(question)
        ranked = sorted(
            sentences(context),
            key=lambda s: len(token_set(s) & q_tokens),
            reverse=True,
        )
        picked = [s for s in ranked[:2] if token_set(s) & q_tokens]
        if not picked:
            return "I don't have enough information in the provided context to answer."
        return " ".join(picked)


class AnthropicLLM:  # pragma: no cover - requires network + key
    name = "anthropic"

    def __init__(self, model: str):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model = model

    def complete(self, system: str, prompt: str) -> str:
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(block.text for block in msg.content if block.type == "text")


def _split_prompt(prompt: str) -> tuple[str, str]:
    question, context = "", prompt
    if "CONTEXT:" in prompt:
        head, context = prompt.split("CONTEXT:", 1)
        for line in head.splitlines():
            if line.strip().upper().startswith("QUESTION:"):
                question = line.split(":", 1)[1].strip()
    return question, context


def get_llm(cfg: Config, model: str | None = None):
    provider = cfg.llm_provider
    model = model or cfg.llm_model
    if provider == "stub":
        return StubLLM()
    if provider in ("anthropic", "auto") and cfg.anthropic_available():
        try:
            return AnthropicLLM(model=model)
        except Exception as e:
            print(f"[llm] Anthropic unavailable ({e}); falling back to stub")
    return StubLLM()
