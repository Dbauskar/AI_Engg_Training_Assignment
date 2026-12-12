"""Documents -> chunks with metadata (including injection flags) according to a PipelineCfg."""
from __future__ import annotations
from pathlib import Path
from ..config import PipelineCfg
from . import chunkers
from .injection import scan
from .loaders import Document, load_all

_tok = None


def token_counter(model_name: str):
    """Token counter using the embedding model's own tokenizer (cached)."""
    global _tok
    from transformers import AutoTokenizer
    if _tok is None:
        _tok = AutoTokenizer.from_pretrained(model_name)
    return lambda s: len(_tok.encode(s, add_special_tokens=False))


def build_chunks(cfg: PipelineCfg, raw: Path, docs: list[Document] | None = None, count=None, dropped: list | None = None) -> list[dict]:
    docs = docs if docs is not None else load_all(raw)
    count = count or token_counter(cfg.embedding["model"])
    ch = cfg.chunking
    chunks: list[dict] = []
    for d in docs:
        if ch["strategy"] == "fixed":
            pieces = chunkers.chunk_fixed(d, ch["fixed"]["size"], ch["fixed"]["overlap"], count)
        elif d.source_type == "manual":
            pieces = chunkers.chunk_manual(d, ch["manual"]["size"], ch["manual"]["overlap"], count)
        elif d.source_type == "wiki":
            pieces = chunkers.chunk_wiki(d, ch["wiki"]["size"], ch["wiki"]["overlap"], count)
        else:
            pieces = chunkers.chunk_ticket(d)
        for i, p in enumerate(pieces):
            r = scan(p["text"])
            text_for_index = r.clean_text if cfg.strip_injection else p["text"]
            if not text_for_index.strip():      # whole chunk was injected text: drop it but remember it
                if dropped is not None:
                    dropped.append(dict(doc_id=d.doc_id, section=p["section"], rules=r.rules, lines=r.lines))
                continue
            chunks.append(dict(
                chunk_id=f"{d.doc_id}::{len(chunks):04d}", doc_id=d.doc_id, source_type=d.source_type, product=d.product,
                version=d.version, date=d.date, access_tier=d.access_tier, supersedes=d.supersedes,
                section=p["section"], error_code=d.extra.get("error_code", ""),
                injection_flag=r.flagged, injection_rules=r.rules, injection_lines=r.lines,
                text=p["text"], clean_text=r.clean_text,
                embed_text=f"{p['breadcrumb']}\n{text_for_index}", tokens=count(text_for_index)))
    return chunks
