import numpy as np
from ragkit.embeddings import HashingEmbedder
from ragkit.vectorstore import VectorStore


def _store():
    emb = HashingEmbedder(dim=256)
    store = VectorStore(dim=256)
    docs = {
        "a": "cost per mille measures one thousand ad impressions",
        "b": "an identity graph unifies signals into resolved profiles",
        "c": "a regression gate fails the build below thresholds",
    }
    store.add(emb.embed_batch(list(docs.values())),
              [{"chunk_id": k, "doc_id": k, "text": v} for k, v in docs.items()])
    return emb, store


def test_search_returns_most_relevant_first():
    emb, store = _store()
    hits = store.search(emb.embed("what does cost per mille mean"), top_k=3)
    assert hits[0].doc_id == "a"
    assert hits[0].score >= hits[-1].score  # sorted desc


def test_persistence_roundtrip(tmp_path):
    emb, store = _store()
    store.save(str(tmp_path / "idx"))
    loaded = VectorStore.load(str(tmp_path / "idx"))
    assert len(loaded) == len(store)
    hits = loaded.search(emb.embed("identity graph signals"), top_k=1)
    assert hits[0].doc_id == "b"


def test_empty_store_returns_no_hits():
    store = VectorStore(dim=8)
    assert store.search(np.ones(8, dtype=np.float32), top_k=3) == []
