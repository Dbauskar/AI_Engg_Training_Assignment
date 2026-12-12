"""Load data/raw/ into Document objects with metadata. Structure (sections) is parsed here; chunking happens elsewhere."""
from __future__ import annotations
import json, re
from dataclasses import dataclass, field
from pathlib import Path
from pypdf import PdfReader



@dataclass
class Document:
    doc_id: str
    source_type: str                  # manual | wiki | ticket
    title: str
    text: str
    product: str = ""
    version: str = ""
    date: str = ""
    access_tier: str = "public"
    supersedes: str = ""
    extra: dict = field(default_factory=dict)


def read_pdf(path: Path) -> str:
    """Extract text line by line, marking headings (bold, size 12) with a '## ' prefix. Font data is the reliable
    signal: a wrapped numbered step such as '2. Restart the service' is textually indistinguishable from a heading."""
    lines: list[str] = []
    def visit(text, cm, tm, font, size):
        if not text.strip():
            return
        bold = "bold" in str((font or {}).get("/BaseFont", "")).lower()
        lines.append(("## " if bold and size and size < 14 else "") + text.strip())
    for pg in PdfReader(path).pages:
        pg.extract_text(visitor_text=visit)
    return "\n".join(lines)


def load_manuals(raw: Path) -> list[Document]:
    docs = []
    for p in sorted((raw / "manuals").glob("*.pdf")):
        text = read_pdf(p)
        m = re.match(r"(?P<product>[^_]+)_(?P<kind>[a-z_]+)_v(?P<version>[\d.]+)$", p.stem)
        title = text.strip().splitlines()[0] if text.strip() else p.stem
        date = re.search(r"(\d{4}-\d{2}-\d{2})", title)
        sup = re.search(r"supersedes [^.]*?v(\d+\.\d+)", text, re.I)
        docs.append(Document(p.stem, "manual", title, text, m["product"], m["version"], date[1] if date else "",
                             "public", f"{m['product']}_{m['kind']}_v{sup[1]}" if sup else ""))
    return docs


def load_wiki(raw: Path) -> list[Document]:
    docs = []
    for p in sorted((raw / "wiki").glob("*.md")):
        t = p.read_text()
        _, fm, body = t.split("---", 2)
        meta = dict(re.findall(r"^(\w+): (.*)$", fm, re.M))
        title = (re.search(r"^# (.+)$", body, re.M) or [None, p.stem])[1]
        docs.append(Document(p.stem, "wiki", title, body.strip(), meta.get("product", ""), "", meta.get("updated", ""),
                             meta.get("access_tier", "public")))
    return docs


def load_tickets(raw: Path) -> list[Document]:
    docs = []
    for p in sorted((raw / "tickets").glob("*.json")):
        t = json.loads(p.read_text())
        text = f"Subject: {t['subject']}\nSymptom: {t['body']}\nResolution: {t['resolution_summary']}"
        docs.append(Document(t["ticket_id"], "ticket", t["subject"], text, t["product"], "", t["date"], "public",
                             extra={"error_code": t["error_code"]}))
    return docs


def load_all(raw: Path) -> list[Document]:
    return load_manuals(raw) + load_wiki(raw) + load_tickets(raw)
