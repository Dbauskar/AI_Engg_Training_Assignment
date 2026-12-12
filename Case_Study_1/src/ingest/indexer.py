"""Build an index directory (chunks.jsonl, chroma/, manifest.json) from a PipelineCfg. Used by scripts/build_index.py and the sweep."""
from __future__ import annotations
import hashlib, json, time
from pathlib import Path
from ..config import PipelineCfg
from .pipeline import build_chunks


def build_index(cfg: PipelineCfg, raw: Path, out: Path, cfg_bytes: bytes | None = None) -> dict:
    t0 = time.time()
    dropped: list = []
    chunks = build_chunks(cfg, raw, dropped=dropped)
    out.mkdir(parents=True, exist_ok=True)
    (out / "chunks.jsonl").write_text("\n".join(json.dumps(c) for c in chunks) + "\n")
    from sentence_transformers import SentenceTransformer
    import chromadb
    model = SentenceTransformer(cfg.embedding["model"])
    emb = model.encode([c["embed_text"] for c in chunks], normalize_embeddings=True, batch_size=32, show_progress_bar=False)
    client = chromadb.PersistentClient(path=str(out / "chroma"))
    try: client.delete_collection("chunks")
    except Exception: pass
    col = client.create_collection("chunks", metadata={"hnsw:space": "cosine"})
    keys = ["doc_id", "source_type", "product", "version", "date", "access_tier", "supersedes", "section", "error_code", "injection_flag"]
    col.add(ids=[c["chunk_id"] for c in chunks], embeddings=emb.tolist(), documents=[c["clean_text"] if cfg.strip_injection else c["text"] for c in chunks],
            metadatas=[{k: c[k] for k in keys} | {"injection_rules": ",".join(c["injection_rules"])} for c in chunks])
    corpus_hash = hashlib.sha256(b"".join(p.read_bytes() for p in sorted(raw.rglob("*")) if p.is_file() and p.name != ".gitkeep")).hexdigest()[:12]
    by = lambda k: {v: sum(c[k] == v for c in chunks) for v in sorted({c[k] for c in chunks})}
    manifest = dict(version=cfg.version, config_hash=hashlib.sha256(cfg_bytes or cfg.model_dump_json().encode()).hexdigest()[:12], corpus_hash=corpus_hash,
                    embedding_model=cfg.embedding["model"], n_chunks=len(chunks), by_source=by("source_type"),
                    injection_flagged=sum(c["injection_flag"] for c in chunks), dropped_fully_injected=[f"{d['doc_id']}/{d['section']}" for d in dropped],
                    built_at=time.strftime("%Y-%m-%dT%H:%M:%S"), build_seconds=round(time.time() - t0, 1),
                    tokens_p50=sorted(c["tokens"] for c in chunks)[len(chunks) // 2], tokens_max=max(c["tokens"] for c in chunks))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest
