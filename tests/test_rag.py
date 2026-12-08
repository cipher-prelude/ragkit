from ragkit.config import Config
from ragkit.rag import RAGPipeline


def _pipe():
    cfg = Config()
    cfg.llm_provider = "stub"  # force deterministic generation
    pipe = RAGPipeline(cfg)
    pipe.ingest_text("adtech", "CPM stands for cost per mille and measures the cost "
                                "of one thousand ad impressions. GMV is total sales value.")
    pipe.ingest_text("rag", "Retrieval augmented generation grounds answers in retrieved "
                             "documents to reduce hallucination.")
    return pipe


def test_answer_cites_and_grounds():
    pipe = _pipe()
    ans = pipe.answer("What is CPM?")
    assert ans.citations, "expected citations"
    assert "cost per mille" in ans.answer.lower()
    # grounded: answer tokens come from retrieved context
    ctx = " ".join(h.text.lower() for h in ans.hits)
    assert "cost per mille" in ctx


def test_refuses_when_no_overlap():
    pipe = _pipe()
    ans = pipe.answer("xyzzy plugh frobnicate")
    assert "enough information" in ans.answer.lower()


def test_retrieve_ranks_relevant_doc_first():
    pipe = _pipe()
    hits = pipe.retrieve("reduce hallucination with retrieval")
    assert hits[0].doc_id == "rag"
