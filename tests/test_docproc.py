import json
from ragkit.docproc import process_text, process_file, extract_fields


def test_html_is_stripped_and_structured():
    html = ("<html><head><style>p{color:red}</style><script>var x=1</script></head><body>"
            "<h1>Agreement</h1><p>Covers sponsored content &amp; usage.</p>"
            "<h2>Terms</h2><ul><li>Fee: 4,500 USD per video</li><li>Term: 90 days</li></ul>"
            "</body></html>")
    d = process_text("c", html, fmt="html")
    assert "color" not in d.text and "var x" not in d.text
    assert "sponsored content & usage." in d.text
    assert [s.title for s in d.sections] == ["Agreement.", "Terms."]
    assert d.fields == {"Fee": "4,500 USD per video", "Term": "90 days"}


def test_json_is_flattened_to_sentences_and_fields():
    raw = json.dumps({"posts": [{"creator": "Mira Solano", "topic": "skincare"}]})
    d = process_text("p", raw, fmt="json")
    assert "posts[0].creator: Mira Solano." in d.text
    assert d.fields["posts[0].topic"] == "skincare"


def test_markdown_text_is_unchanged_and_sectioned():
    md = "# Title\n\nIntro line.\n\n## Part two\n\nMore text."
    d = process_text("m", md)
    assert d.text == md  # existing corpora embed exactly as before
    assert [s.title for s in d.sections] == ["Title", "Part two"]
    assert len(d.content_sha256) == 64


def test_field_extraction_ignores_headings_and_prose():
    text = "# Fee: not a field\nThe fee is negotiable: sometimes.\n- Exclusivity: none"
    assert extract_fields(text) == {"Exclusivity": "none"}


def test_process_file_detects_format(tmp_path):
    p = tmp_path / "contract.html"
    p.write_text("<p>Fee: 10 USD</p>")
    d = process_file(str(p))
    assert d.doc_id == "contract" and d.fmt == "html" and d.fields["Fee"] == "10 USD"
