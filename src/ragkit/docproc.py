"""Document processing: turn heterogeneous source files into clean text plus
structure (sections and key/value fields) before chunking.

Supported formats: Markdown, plain text, HTML and JSON. Everything is
standard-library only and deterministic.

- Markdown / text: text is kept verbatim (so embeddings of existing corpora do
  not change); headings become sections.
- HTML: scripts/styles dropped, tags stripped, entities unescaped; <h1>-<h6>
  become sections, block elements become line breaks.
- JSON: nested objects/lists are flattened into "path: value." lines so the
  extractive LLM and the knowledge graph can read them as sentences.

Key/value fields ("Fee: $4,500", "Term: 90 days") are extracted from every
format, which is what makes semi-structured documents such as contracts
queryable field by field.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from html import unescape
from html.parser import HTMLParser
import hashlib
import json
import os
import re

PROCESSOR = "ragkit.docproc"
PROCESSOR_VERSION = "1.0"
SUPPORTED_EXTS = {".md": "markdown", ".markdown": "markdown", ".txt": "text",
                  ".html": "html", ".htm": "html", ".json": "json"}

_MD_HEADING = re.compile(r"^\s*(#{1,6})\s+(.*\S)\s*$")
_NOT_KEY = {"the", "a", "an", "is", "are", "was", "were", "be", "it", "this", "that", "we", "you"}
_FIELD = re.compile(r"^\s*(?:[-*]\s+)?([A-Z][A-Za-z0-9 /&()-]{1,40}?)\s*:\s+(\S.*?)\s*$")


@dataclass
class Section:
    title: str
    text: str


@dataclass
class ProcessedDoc:
    doc_id: str
    fmt: str
    text: str
    source_path: str = ""
    sections: list[Section] = field(default_factory=list)
    fields: dict[str, str] = field(default_factory=dict)
    content_sha256: str = ""
    processor: str = f"{PROCESSOR}@{PROCESSOR_VERSION}"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def detect_format(path: str) -> str | None:
    return SUPPORTED_EXTS.get(os.path.splitext(path)[1].lower())


def process_file(path: str, doc_id: str | None = None) -> ProcessedDoc:
    fmt = detect_format(path)
    if fmt is None:
        raise ValueError(f"unsupported document type: {path}")
    with open(path, encoding="utf-8") as f:
        raw = f.read()
    doc_id = doc_id or os.path.splitext(os.path.basename(path))[0]
    return process_text(doc_id, raw, fmt=fmt, source_path=path)


def process_text(doc_id: str, raw: str, fmt: str = "markdown", source_path: str = "") -> ProcessedDoc:
    if fmt in ("markdown", "text"):
        text, sections = raw, _markdown_sections(raw)
    elif fmt == "html":
        text, sections = _html_to_text(raw)
    elif fmt == "json":
        text = _json_to_text(json.loads(raw))
        sections = [Section(title=doc_id, text=text)]
        leaves = dict(line.rstrip(".").split(": ", 1) for line in text.splitlines() if ": " in line)
        return ProcessedDoc(doc_id=doc_id, fmt=fmt, text=text, source_path=source_path,
                            sections=sections, fields=leaves, content_sha256=sha256_text(raw))
    else:
        raise ValueError(f"unsupported format: {fmt}")
    return ProcessedDoc(
        doc_id=doc_id, fmt=fmt, text=text, source_path=source_path,
        sections=sections, fields=extract_fields(text),
        content_sha256=sha256_text(raw),
    )


def extract_fields(text: str) -> dict[str, str]:
    """Key/value pairs written one per line, e.g. 'Usage Rights: 12 months'."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        if _MD_HEADING.match(line):
            continue
        m = _FIELD.match(line)
        if m:
            key = m.group(1).strip()
            words = key.lower().split()
            if len(words) > 4 or any(w in _NOT_KEY for w in words):
                continue  # prose with a colon, not a label
            out.setdefault(key, m.group(2).rstrip(". ").strip())
    return out


# ---- markdown ----
def _markdown_sections(raw: str) -> list[Section]:
    sections: list[Section] = []
    title, buf = "", []
    for line in raw.splitlines():
        m = _MD_HEADING.match(line)
        if m:
            if buf and " ".join(buf).strip():
                sections.append(Section(title, "\n".join(buf).strip()))
            title, buf = m.group(2), []
        else:
            buf.append(line)
    if " ".join(buf).strip():
        sections.append(Section(title, "\n".join(buf).strip()))
    return sections


# ---- html ----
_BLOCK = {"p", "div", "li", "br", "tr", "section", "article", "ul", "ol", "table",
          "h1", "h2", "h3", "h4", "h5", "h6", "dt", "dd"}


class _HTMLText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.lines: list[str] = []
        self.cur: list[str] = []
        self.skip = 0
        self.heading: str | None = None
        self.sections: list[tuple[str, list[str]]] = [("", [])]

    def _flush(self):
        line = re.sub(r"\s+", " ", "".join(self.cur)).strip()
        self.cur = []
        if not line:
            return
        if line[-1] not in ".!?:;":
            line += "."  # block boundaries are sentence boundaries once whitespace is collapsed
        if self.heading is not None:
            self.sections.append((line, []))
        else:
            self.sections[-1][1].append(line)
        self.lines.append(line)

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.skip += 1
        elif tag in _BLOCK:
            self._flush()
            if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
                self.heading = tag

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self.skip = max(0, self.skip - 1)
        elif tag in _BLOCK:
            self._flush()
            if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
                self.heading = None

    def handle_data(self, data):
        if not self.skip:
            self.cur.append(data)


def _html_to_text(raw: str) -> tuple[str, list[Section]]:
    p = _HTMLText()
    p.feed(raw)
    p.close()
    p._flush()
    sections = [Section(t, "\n".join(b)) for t, b in p.sections if b]
    return unescape("\n".join(p.lines)), sections


# ---- json ----
def _json_to_text(obj, path: str = "") -> str:
    lines: list[str] = []
    _flatten(obj, path, lines)
    return "\n".join(lines)


def _flatten(obj, path: str, lines: list[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _flatten(v, f"{path}.{k}" if path else str(k), lines)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _flatten(v, f"{path}[{i}]", lines)
    else:
        val = str(obj).rstrip(".")
        lines.append(f"{path}: {val}." if path else f"{val}.")
