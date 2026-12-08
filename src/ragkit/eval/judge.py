"""LLM-as-judge for faithfulness and answer relevance, with a deterministic
heuristic judge used offline and as a fallback.

faithfulness   — is the answer grounded in the retrieved context (no hallucination)?
answer_relevance — does the answer actually address the question?

Both return a float in [0, 1].
"""
from __future__ import annotations
import json
import re

from ..text import token_set, content_tokens, sentences
from ..config import Config
from ..llm import get_llm


class HeuristicJudge:
    """Deterministic, offline. Faithfulness = share of answer content-tokens
    supported by the context. Relevance = token overlap of answer with the
    question and the reference answer."""
    name = "heuristic"

    def score(self, question: str, answer: str, context: str, reference: str = "") -> dict:
        a_tokens = content_tokens(answer)
        if not a_tokens:
            return {"faithfulness": 0.0, "answer_relevance": 0.0, "judge": self.name}
        # "I don't have enough information" is faithful (it refuses) but not relevant
        refusal = "don't have enough information" in answer.lower() or \
                  "do not have enough information" in answer.lower()

        # faithfulness: share of answer content tokens grounded in the context
        ctx_tokens = content_tokens(context)
        supported = len(a_tokens & ctx_tokens) / len(a_tokens)
        faithfulness = 1.0 if refusal else round(supported, 4)

        # relevance: how much of the question's and reference's *content* the
        # answer actually covers (token recall, not length-penalizing Jaccard)
        q_tokens = content_tokens(question)
        ref_tokens = content_tokens(reference)
        rel_q = len(a_tokens & q_tokens) / len(q_tokens) if q_tokens else 0.0
        rel_ref = len(a_tokens & ref_tokens) / len(ref_tokens) if ref_tokens else 0.0
        answer_relevance = 0.0 if refusal else round(max(rel_q, rel_ref), 4)
        return {"faithfulness": faithfulness, "answer_relevance": answer_relevance, "judge": self.name}


JUDGE_SYSTEM = (
    "You are a strict evaluation judge. Score an AI answer on two axes from 0.0 "
    "to 1.0: faithfulness (is every claim supported by the CONTEXT, with no "
    "invented facts) and answer_relevance (does it directly address the "
    "QUESTION). Reply with ONLY compact JSON: "
    '{"faithfulness": <float>, "answer_relevance": <float>}.'
)


class LLMJudge:  # pragma: no cover - requires key/network
    name = "llm"

    def __init__(self, cfg: Config):
        self.llm = get_llm(cfg, model=cfg.judge_model)
        self.fallback = HeuristicJudge()
        # if get_llm handed back a stub, there is no real judge available
        self.is_real = getattr(self.llm, "name", "stub") != "stub"

    def score(self, question: str, answer: str, context: str, reference: str = "") -> dict:
        if not self.is_real:
            return self.fallback.score(question, answer, context, reference)
        prompt = (
            f"QUESTION: {question}\n\nCONTEXT:\n{context}\n\nANSWER:\n{answer}\n\n"
            "Return the JSON now."
        )
        try:
            raw = self.llm.complete(JUDGE_SYSTEM, prompt)
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            data = json.loads(m.group(0))
            return {
                "faithfulness": float(data["faithfulness"]),
                "answer_relevance": float(data["answer_relevance"]),
                "judge": self.name,
            }
        except Exception as e:
            print(f"[judge] LLM judge failed ({e}); using heuristic")
            return self.fallback.score(question, answer, context, reference)


def get_judge(cfg: Config):
    if cfg.anthropic_available() and cfg.llm_provider in ("auto", "anthropic"):
        return LLMJudge(cfg)
    return HeuristicJudge()
