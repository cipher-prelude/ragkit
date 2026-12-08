import os
from ragkit.config import Config
from ragkit.eval.judge import HeuristicJudge
from ragkit.eval.harness import run_eval, write_reports

HERE = os.path.dirname(__file__)
ROOT = os.path.dirname(HERE)
CORPUS = os.path.join(ROOT, "data", "corpus")
GOLDEN = os.path.join(ROOT, "data", "golden.jsonl")


def test_heuristic_judge_rewards_grounded_and_penalizes_refusal():
    j = HeuristicJudge()
    ctx = "cost per mille measures one thousand ad impressions"
    grounded = j.score("what is cpm", "cost per mille measures one thousand ad impressions", ctx, ctx)
    assert grounded["faithfulness"] >= 0.9
    refusal = j.score("what is cpm", "I don't have enough information to answer.", ctx, ctx)
    assert refusal["answer_relevance"] == 0.0
    assert refusal["faithfulness"] == 1.0  # refusing is faithful


def test_eval_passes_regression_gate_offline():
    cfg = Config()
    cfg.llm_provider = "stub"
    report = run_eval(CORPUS, GOLDEN, cfg)
    assert report.n_items == 10
    # core gates must clear with offline deterministic components
    assert report.aggregate["retrieval_hit_at_k"] >= cfg.gates["retrieval_hit_at_k"]
    assert report.aggregate["faithfulness"] >= cfg.gates["faithfulness"]
    assert report.passed is True


def test_reports_written(tmp_path):
    cfg = Config(); cfg.llm_provider = "stub"
    report = run_eval(CORPUS, GOLDEN, cfg)
    jp, mp = write_reports(report, str(tmp_path / "r"))
    assert os.path.exists(jp) and os.path.exists(mp)
    assert "RAG Evaluation Report" in open(mp).read()
