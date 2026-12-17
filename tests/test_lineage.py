import os
from ragkit.config import Config
from ragkit.lineage import LineageLog
from ragkit.rag import RAGPipeline


def _corpus(tmp_path):
    d = tmp_path / "corpus"
    d.mkdir()
    (d / "a.md").write_text("CPM stands for cost per mille. " * 30)
    (d / "b.html").write_text("<h1>Contract</h1><p>Fee: 100 USD</p>")
    return d


def _pipe():
    cfg = Config(); cfg.llm_provider = "stub"
    return RAGPipeline(cfg)


def test_every_chunk_traces_back_to_its_source(tmp_path):
    d = _corpus(tmp_path)
    pipe = _pipe()
    n = pipe.ingest_dir(str(d))
    assert len(pipe.lineage.chunks) == n
    t = pipe.lineage.trace("b#0")
    assert t["source"]["fmt"] == "html"
    assert t["source"]["fields"] == {"Fee": "100 USD"}
    assert t["source"]["source_path"].endswith("b.html")
    assert t["chunk"]["run_id"] == t["run"]["run_id"] != "pending"
    assert t["run"]["config"]["chunk_size"] == pipe.cfg.chunk_size
    spans = [pipe.lineage.chunks[c] for c in sorted(pipe.lineage.chunks) if c.startswith("a#")]
    assert spans[0].word_start == 0 and spans[1].word_start < spans[0].word_end  # overlap kept


def test_run_id_is_content_derived(tmp_path):
    d = _corpus(tmp_path)
    p1, p2 = _pipe(), _pipe()
    p1.ingest_dir(str(d)); p2.ingest_dir(str(d))
    assert p1.lineage.runs[-1].run_id == p2.lineage.runs[-1].run_id
    (d / "b.html").write_text("<p>Fee: 200 USD</p>")
    p3 = _pipe(); p3.ingest_dir(str(d))
    assert p3.lineage.runs[-1].run_id != p1.lineage.runs[-1].run_id


def test_stale_sources_and_persistence(tmp_path):
    d = _corpus(tmp_path)
    pipe = _pipe()
    pipe.ingest_dir(str(d))
    idx = str(tmp_path / "idx")
    pipe.save(idx)
    log = LineageLog.load(idx)
    paths = {"a": str(d / "a.md"), "b": str(d / "b.html")}
    assert log.stale_sources(paths) == []
    (d / "a.md").write_text("changed")
    (d / "c.txt").write_text("new")
    paths["c"] = str(d / "c.txt")
    assert log.stale_sources(paths) == ["a", "c"]
    assert log.remove_doc("a") and "a" not in log.sources


def test_answers_carry_provenance(tmp_path):
    d = _corpus(tmp_path)
    pipe = _pipe()
    pipe.ingest_dir(str(d))
    idx = str(tmp_path / "idx")
    pipe.save(idx)
    loaded = RAGPipeline.load(idx, pipe.cfg)
    ans = loaded.answer("What does CPM stand for?")
    assert ans.provenance and all(p["source"] for p in ans.provenance)
    assert {p["chunk"]["chunk_id"] for p in ans.provenance} == set(ans.citations)
    assert os.path.exists(os.path.join(idx, "lineage.json"))
