"""Command-line interface.

  python -m ragkit.cli ingest --corpus data/corpus --index .index
  python -m ragkit.cli query  --index .index --q "what is CPM?"
  python -m ragkit.cli eval   --corpus data/corpus --golden data/golden.jsonl --out .reports
  python -m ragkit.cli trace  --index .index --chunk adtech_metrics#0
  python -m ragkit.cli stale  --index .index --corpus data/corpus
  python -m ragkit.cli graph  --index .index --entity "identity graph"

--retriever {vector,graph,hybrid} on query/eval overrides RAG_RETRIEVER.
"""
from __future__ import annotations
import argparse
import glob
import json
import os
import sys

from .config import Config
from .rag import RAGPipeline, RETRIEVERS
from .docproc import SUPPORTED_EXTS
from .kg import KnowledgeGraph
from .lineage import LineageLog
from .eval.harness import run_eval, write_reports


def _cmd_ingest(args) -> int:
    cfg = Config()
    pipe = RAGPipeline(cfg)
    n = pipe.ingest_dir(args.corpus)
    pipe.save(args.index)
    run = pipe.lineage.runs[-1]
    print(f"ingested {n} chunks from {args.corpus} -> {args.index}  "
          f"(run {run.run_id}, {len(pipe.graph.entities)} entities, {len(pipe.graph.edges)} edges)")
    return 0


def _cmd_query(args) -> int:
    cfg = _cfg(args)
    pipe = RAGPipeline.load(args.index, cfg)
    ans = pipe.answer(args.q)
    print(f"\nQ: {ans.question}\n")
    print(f"A: {ans.answer}\n")
    print("Citations: " + ", ".join(ans.citations))
    for p in ans.provenance:
        if p:
            src = p["source"] or {}
            print(f"  {p['chunk']['chunk_id']} <- {src.get('source_path') or src.get('doc_id')} "
                  f"[{src.get('fmt')}, sha256 {src.get('source_sha256', '')[:10]}, run {p['chunk']['run_id']}]")
    if ans.graph:
        print("Graph: " + json.dumps(ans.graph))
    return 0


def _cmd_trace(args) -> int:
    t = LineageLog.load(args.index).trace(args.chunk)
    print(json.dumps(t, indent=2) if t else f"unknown chunk {args.chunk}")
    return 0 if t else 1


def _cmd_stale(args) -> int:
    paths = {os.path.splitext(os.path.basename(p))[0]: p
             for p in sorted(glob.glob(os.path.join(args.corpus, "*")))
             if os.path.splitext(p)[1].lower() in SUPPORTED_EXTS}
    stale = LineageLog.load(args.index).stale_sources(paths)
    print("\n".join(stale) if stale else "index is up to date")
    return 1 if stale else 0


def _cmd_graph(args) -> int:
    g = KnowledgeGraph.load(args.index)
    key = args.entity.lower()
    if key not in g.entities:
        linked = g.link(args.entity)
        if not linked:
            print(f"no entity matches {args.entity!r}")
            return 1
        key = linked[0]
    e = g.entities[key]
    print(f"{e.label} ({e.kind}) mentioned in {len(e.chunks)} chunk(s)")
    for nb, w in g.neighbors(key, args.n):
        a, b = sorted((key, nb))
        edge = g.edges[(a, b)]
        print(f"  -- {nb}  weight={edge.weight:g} score={w:.2f}  {sorted(edge.relations)}")
    return 0


def _cfg(args) -> Config:
    cfg = Config()
    if getattr(args, "retriever", None):
        cfg.retriever = args.retriever
    return cfg


def _cmd_eval(args) -> int:
    cfg = _cfg(args)
    report = run_eval(args.corpus, args.golden, cfg)
    jp, mp = write_reports(report, args.out)
    print(f"judge={report.judge}  retriever={report.retriever}  items={report.n_items}")
    for k, v in report.aggregate.items():
        print(f"  {k:22s} {v:.3f}")
    print(f"\nreports: {jp}  {mp}")
    print("GATE:", "PASS" if report.passed else "FAIL")
    return 0 if report.passed else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="ragkit")
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("ingest"); pi.add_argument("--corpus", required=True)
    pi.add_argument("--index", default=".index"); pi.set_defaults(fn=_cmd_ingest)

    pq = sub.add_parser("query"); pq.add_argument("--index", default=".index")
    pq.add_argument("--q", required=True); pq.add_argument("--retriever", choices=RETRIEVERS)
    pq.set_defaults(fn=_cmd_query)

    pe = sub.add_parser("eval"); pe.add_argument("--corpus", required=True)
    pe.add_argument("--golden", required=True); pe.add_argument("--out", default=".reports")
    pe.add_argument("--retriever", choices=RETRIEVERS); pe.set_defaults(fn=_cmd_eval)

    pt = sub.add_parser("trace"); pt.add_argument("--index", default=".index")
    pt.add_argument("--chunk", required=True); pt.set_defaults(fn=_cmd_trace)

    ps = sub.add_parser("stale"); ps.add_argument("--index", default=".index")
    ps.add_argument("--corpus", required=True); ps.set_defaults(fn=_cmd_stale)

    pg = sub.add_parser("graph"); pg.add_argument("--index", default=".index")
    pg.add_argument("--entity", required=True); pg.add_argument("--n", type=int, default=10)
    pg.set_defaults(fn=_cmd_graph)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
