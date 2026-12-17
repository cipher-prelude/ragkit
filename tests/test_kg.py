import os
from ragkit.config import Config
from ragkit.eval.harness import run_eval
from ragkit.kg import KnowledgeGraph, GraphRetriever, HybridRetriever
from ragkit.rag import RAGPipeline

ROOT = os.path.dirname(os.path.dirname(__file__))
KG_CORPUS = os.path.join(ROOT, "data", "corpus_kg")
KG_GOLDEN = os.path.join(ROOT, "data", "golden_kg.jsonl")


def _chunks(**docs):
    return [{"chunk_id": f"{k}#0", "doc_id": k, "text": v} for k, v in docs.items()]


def test_names_aliases_and_record_values_become_entities():
    g = KnowledgeGraph.build(_chunks(
        a="# Profile: Mira Solano Mira Solano films skincare tutorials. CPM stands for cost per mille.",
        b="posts[0].creator: Mira Solano. posts[0].topic: skincare. posts[0].format: tutorial.",
        c="Skincare tutorials are popular. Tutorials teach skincare.",
    ))
    assert "mira solano" in g.entities and "mira solano mira solano" not in g.entities
    assert g.entities["mira solano"].chunks == {"a#0", "b#0"}
    assert "alias" in g.edges[("cost per mille", "cpm")].relations
    assert g.entities["tutorial"].kind in ("format", "term")
    assert "creator-topic" in g.edges[("mira solano", "skincare")].relations


def test_graph_retrieval_reaches_chunks_with_no_query_overlap():
    g = KnowledgeGraph.build(_chunks(
        brief="The Glow Lab campaign needs skincare creators. Glow Lab sells skincare.",
        creator="Mira Solano posts skincare routines. Mira Solano teaches skincare daily.",
        other="Dev Okafor covers budget travel. Dev Okafor likes budget travel.",
    ))
    hits = GraphRetriever(g).search("Who is right for Glow Lab?", top_k=2)
    assert [h.doc_id for h in hits] == ["brief", "creator"]  # creator never says "Glow Lab"
    assert GraphRetriever(g).search("xyzzy plugh", top_k=2) == []


def test_hybrid_fuses_both_rankings():
    g = KnowledgeGraph.build(_chunks(x="Glow Lab skincare. Glow Lab skincare.", y="Glow Lab skincare."))
    vec = lambda q, k: []
    hits = HybridRetriever(vec, GraphRetriever(g)).search("Glow Lab", top_k=2)
    assert {h.doc_id for h in hits} == {"x", "y"}


def test_graph_persistence_roundtrip(tmp_path):
    cfg = Config(); cfg.llm_provider = "stub"; cfg.retriever = "hybrid"
    pipe = RAGPipeline(cfg)
    pipe.ingest_dir(KG_CORPUS)
    pipe.save(str(tmp_path / "idx"))
    g2 = KnowledgeGraph.load(str(tmp_path / "idx"))
    assert g2.to_dict() == pipe.graph.to_dict()
    ans = RAGPipeline.load(str(tmp_path / "idx"), cfg).answer("Which creator fits the Glow Lab campaign?")
    assert "glow lab" in ans.graph["seeds"]


def test_graph_beats_vector_on_multi_hop_set():
    scores = {}
    for r in ("vector", "graph"):
        cfg = Config(); cfg.llm_provider = "stub"; cfg.retriever = r
        scores[r] = run_eval(KG_CORPUS, KG_GOLDEN, cfg).aggregate
    assert scores["graph"]["retrieval_hit_at_k"] > scores["vector"]["retrieval_hit_at_k"]
    assert scores["graph"]["context_precision"] >= scores["vector"]["context_precision"]


def test_hybrid_does_not_regress_main_set():
    cfg = Config(); cfg.llm_provider = "stub"; cfg.retriever = "hybrid"
    report = run_eval(os.path.join(ROOT, "data", "corpus"), os.path.join(ROOT, "data", "golden.jsonl"), cfg)
    assert report.passed and report.aggregate["retrieval_hit_at_k"] == 1.0
