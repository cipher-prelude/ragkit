from ragkit.chunking import chunk_document


def test_chunks_cover_all_words_with_overlap():
    text = " ".join(f"w{i}" for i in range(200))
    chunks = chunk_document("d", text, size=90, overlap=20)
    assert len(chunks) >= 2
    assert chunks[0].chunk_id == "d#0"
    # overlap: last 20 words of chunk 0 reappear at start of chunk 1
    c0 = chunks[0].text.split()
    c1 = chunks[1].text.split()
    assert c0[-20:] == c1[:20]
    # every word appears somewhere
    seen = set()
    for c in chunks:
        seen.update(c.text.split())
    assert seen == set(text.split())


def test_empty_document():
    assert chunk_document("d", "   ") == []


def test_overlap_clamped_when_ge_size():
    chunks = chunk_document("d", " ".join(["x"] * 50), size=10, overlap=10)
    assert len(chunks) > 1  # did not infinite-loop / single chunk
