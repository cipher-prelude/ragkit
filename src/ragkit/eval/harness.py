"""Run the golden set through the pipeline, aggregate metrics, apply the
regression gate, and emit a JSON + Markdown report with per-item failure modes.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
import json
import os
import statistics

from ..config import Config
from ..rag import RAGPipeline
from .dataset import GoldenItem, load_golden
from . import metrics as M
from .judge import get_judge

METRIC_KEYS = ["retrieval_hit_at_k", "context_precision", "faithfulness",
               "answer_relevance", "answer_coverage"]


@dataclass
class ItemResult:
    id: str
    question: str
    answer: str
    citations: list[str]
    scores: dict
    failures: list[str] = field(default_factory=list)


@dataclass
class EvalReport:
    aggregate: dict
    gates: dict
    passed: bool
    judge: str
    n_items: int
    retriever: str = "vector"
    items: list[ItemResult] = field(default_factory=list)


def _evaluate_item(item: GoldenItem, pipe: RAGPipeline, judge) -> ItemResult:
    ans = pipe.answer(item.question)
    context = "\n\n".join(h.text for h in ans.hits)
    jr = judge.score(item.question, ans.answer, context, item.expected_answer)
    scores = {
        "retrieval_hit_at_k": M.retrieval_hit_at_k(item, ans.hits),
        "context_precision": M.context_precision(item, ans.hits),
        "answer_coverage": M.answer_coverage(item, ans.answer),
        "faithfulness": jr["faithfulness"],
        "answer_relevance": jr["answer_relevance"],
    }
    return ItemResult(
        id=item.id, question=item.question, answer=ans.answer,
        citations=ans.citations, scores=scores,
    ), jr.get("judge", "heuristic")


def run_eval(corpus_dir: str, golden_path: str, cfg: Config | None = None) -> EvalReport:
    cfg = cfg or Config()
    pipe = RAGPipeline(cfg)
    pipe.ingest_dir(corpus_dir)
    judge = get_judge(cfg)
    items = load_golden(golden_path)

    results: list[ItemResult] = []
    judge_name = getattr(judge, "name", "heuristic")
    for item in items:
        res, jname = _evaluate_item(item, pipe, judge)
        judge_name = jname
        # per-item failure modes vs gates
        for key, gate in cfg.gates.items():
            if res.scores.get(key, 1.0) < gate:
                res.failures.append(f"{key}={res.scores[key]:.2f} < {gate:.2f}")
        results.append(res)

    aggregate = {
        k: round(statistics.mean(r.scores[k] for r in results), 4)
        for k in METRIC_KEYS
    }
    passed = all(aggregate.get(k, 1.0) >= g for k, g in cfg.gates.items())
    return EvalReport(
        aggregate=aggregate, gates=cfg.gates, passed=passed,
        judge=judge_name, n_items=len(results), items=results, retriever=cfg.retriever,
    )


def write_reports(report: EvalReport, out_dir: str) -> tuple[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, "report.json")
    md_path = os.path.join(out_dir, "report.md")
    with open(json_path, "w") as f:
        json.dump(_report_to_dict(report), f, indent=2)
    with open(md_path, "w") as f:
        f.write(_report_to_md(report))
    return json_path, md_path


def _report_to_dict(report: EvalReport) -> dict:
    d = asdict(report)
    return d


def _report_to_md(r: EvalReport) -> str:
    status = "PASS ✅" if r.passed else "FAIL ❌"
    lines = [
        f"# RAG Evaluation Report — {status}",
        "",
        f"- Items: **{r.n_items}**  |  Judge: **{r.judge}**  |  Retriever: **{r.retriever}**",
        "",
        "## Aggregate scores vs. regression gates",
        "",
        "| Metric | Score | Gate | OK |",
        "|---|---|---|---|",
    ]
    for k in METRIC_KEYS:
        gate = r.gates.get(k)
        score = r.aggregate.get(k, 0.0)
        if gate is None:
            lines.append(f"| {k} | {score:.3f} | — | — |")
        else:
            ok = "✅" if score >= gate else "❌"
            lines.append(f"| {k} | {score:.3f} | {gate:.2f} | {ok} |")
    failing = [it for it in r.items if it.failures]
    lines += ["", f"## Failure modes ({len(failing)} item(s))", ""]
    if not failing:
        lines.append("_None — every item cleared every gate._")
    for it in failing:
        lines.append(f"- **{it.id}** — {it.question}")
        lines.append(f"  - answer: {it.answer[:120]}")
        lines.append(f"  - {'; '.join(it.failures)}")
    return "\n".join(lines) + "\n"
