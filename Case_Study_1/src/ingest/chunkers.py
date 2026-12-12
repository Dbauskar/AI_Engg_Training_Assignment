"""Chunkers. Structure-aware for manuals (numbered headings, never split a numbered procedure) and wiki (## sections);
tickets are one chunk. A fixed-window chunker is used by the v1 baseline. Sizes are in tokens (injected counter)."""
from __future__ import annotations
import re
from typing import Callable
from .loaders import Document

Count = Callable[[str], int]
STEP = re.compile(r"^\s*\d+[.)]\s+\S")
SENT = re.compile(r"(?<=[.!?])\s+")


def split_sections(text: str) -> list[tuple[str, str]]:
    """Split manual text on '## ' heading lines (marked by the PDF loader). Returns [(heading, body)]; text before the
    first heading has heading ''."""
    out, head, buf = [], "", []
    for line in text.splitlines():
        if line.startswith("## "):
            if head or any(b.strip() for b in buf): out.append((head, "\n".join(buf).strip()))
            head, buf = line[3:].strip(), []
        else:
            buf.append(line)
    out.append((head, "\n".join(buf).strip()))
    return [(h, b) for h, b in out if b or h]


def split_blocks(body: str) -> list[tuple[str, bool]]:
    """Blocks of (text, is_procedure). A run of numbered steps with their wrapped lines is one indivisible block."""
    blocks, cur, proc = [], [], False
    def flush():
        nonlocal cur, proc
        if cur: blocks.append(("\n".join(cur).strip(), proc))
        cur, proc = [], False
    for line in body.splitlines():
        if not line.strip(): flush(); continue
        if STEP.match(line):
            if not proc: flush(); proc = True
        cur.append(line)
    flush()
    return [b for b in blocks if b[0]]


def _split_long_paragraph(text: str, size: int, count: Count) -> list[str]:
    parts, cur = [], ""
    for s in SENT.split(text):
        if cur and count(cur + " " + s) > size: parts.append(cur); cur = s
        else: cur = (cur + " " + s).strip()
    if cur: parts.append(cur)
    return parts


def pack_blocks(body: str, size: int, overlap: int, count: Count) -> list[str]:
    """Greedy-pack blocks up to `size` tokens. Procedures are never split (an oversized procedure becomes one chunk).
    When a new chunk starts after a prose block, its trailing sentences (<= overlap tokens) are repeated."""
    units: list[tuple[str, bool]] = []
    for text, proc in split_blocks(body):
        if not proc and count(text) > size: units += [(t, False) for t in _split_long_paragraph(text, size, count)]
        else: units.append((text, proc))
    chunks, cur, last_prose = [], [], ""
    for text, proc in units:
        if cur and count("\n".join(cur + [text])) > size:
            chunks.append("\n".join(cur))
            tail = ""
            if overlap and last_prose:
                for s in reversed(SENT.split(last_prose)):
                    if count((s + " " + tail).strip()) > overlap: break
                    tail = (s + " " + tail).strip()
            cur = [tail] if tail else []
        cur.append(text)
        if not proc: last_prose = text
        else: last_prose = ""
    if cur: chunks.append("\n".join(cur))
    return chunks


def chunk_manual(doc: Document, size: int, overlap: int, count: Count) -> list[dict]:
    out = []
    for head, body in split_sections(doc.text):
        if head == "" and body.strip() in ("", doc.title.strip()): continue
        for i, piece in enumerate(pack_blocks(body, size, overlap, count) or [body]):
            out.append(dict(section=head or "(front matter)", text=piece, breadcrumb=f"{doc.title} > {head}" if head else doc.title))
    return out


def chunk_wiki(doc: Document, size: int, overlap: int, count: Count) -> list[dict]:
    secs, head, buf = [], "", []
    for line in doc.text.splitlines():
        if line.startswith("## "):
            if "\n".join(buf).strip(): secs.append((head, "\n".join(buf).strip()))
            head, buf = line[3:].strip(), []
        elif not line.startswith("# "):
            buf.append(line)
    if "\n".join(buf).strip(): secs.append((head, "\n".join(buf).strip()))
    out = []
    for head, body in secs:
        for piece in pack_blocks(body, size, overlap, count):
            out.append(dict(section=head or "(intro)", text=piece, breadcrumb=f"{doc.title} > {head}" if head else doc.title))
    return out


def chunk_ticket(doc: Document) -> list[dict]:
    return [dict(section="ticket", text=doc.text, breadcrumb=f"Ticket {doc.doc_id} ({doc.product})")]


def chunk_fixed(doc: Document, size: int, overlap: int, count: Count) -> list[dict]:
    """v1 baseline: fixed windows over the raw text, ignoring structure."""
    words = doc.text.split()
    if not words: return []
    per_word = max(count(doc.text) / len(words), 0.1)
    w, o = max(int(size / per_word), 1), int(overlap / per_word)
    out, i = [], 0
    while i < len(words):
        out.append(dict(section="", text=" ".join(words[i:i + w]), breadcrumb=doc.title))
        if i + w >= len(words): break
        i += max(w - o, 1)
    return out
