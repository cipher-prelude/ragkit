"""Command-line interface.

  python -m ragkit.cli ingest --corpus data/corpus --index .index
  python -m ragkit.cli query  --index .index --q "what is CPM?"
  python -m ragkit.cli eval   --corpus data/corpus --golden data/golden.jsonl --out .reports
"""
from __future__ import annotations
import argparse
import sys

from .config import Config
from .rag import RAGPipeline
from .vectorstore import VectorStore
from .eval.harness import run_eval, write_reports


def _cmd_ingest(args) -> int:
    cfg = Config()
    pipe = RAGPipeline(cfg)
    n = pipe.ingest_dir(args.corpus)
    pipe.store.save(args.index)
    print(f"ingested {n} chunks from {args.corpus} -> {args.index}")
    return 0


def _cmd_query(args) -> int:
    cfg = Config()
    store = VectorStore.load(args.index)
    pipe = RAGPipeline(cfg, store=store)
    ans = pipe.answer(args.q)
    print(f"\nQ: {ans.question}\n")
    print(f"A: {ans.answer}\n")
    print("Citations: " + ", ".join(ans.citations))
    return 0


def _cmd_eval(args) -> int:
    cfg = Config()
    report = run_eval(args.corpus, args.golden, cfg)
    jp, mp = write_reports(report, args.out)
    print(f"judge={report.judge}  items={report.n_items}")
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
    pq.add_argument("--q", required=True); pq.set_defaults(fn=_cmd_query)

    pe = sub.add_parser("eval"); pe.add_argument("--corpus", required=True)
    pe.add_argument("--golden", required=True); pe.add_argument("--out", default=".reports")
    pe.set_defaults(fn=_cmd_eval)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
