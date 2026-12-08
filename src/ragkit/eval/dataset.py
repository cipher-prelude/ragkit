"""Golden dataset loading.

Each line in a .jsonl golden set is one example:
{
  "id": "q1",
  "question": "...",
  "expected_answer": "...",            # reference answer
  "relevant_doc_ids": ["doc_a"],        # docs that should be retrieved
  "must_include": ["phrase", ...]       # substrings a faithful answer should contain
}
"""
from __future__ import annotations
from dataclasses import dataclass, field
import json


@dataclass
class GoldenItem:
    id: str
    question: str
    expected_answer: str = ""
    relevant_doc_ids: list[str] = field(default_factory=list)
    must_include: list[str] = field(default_factory=list)


def load_golden(path: str) -> list[GoldenItem]:
    items: list[GoldenItem] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            d = json.loads(line)
            items.append(GoldenItem(
                id=d["id"],
                question=d["question"],
                expected_answer=d.get("expected_answer", ""),
                relevant_doc_ids=d.get("relevant_doc_ids", []),
                must_include=d.get("must_include", []),
            ))
    if not items:
        raise ValueError(f"no golden items found in {path}")
    return items
