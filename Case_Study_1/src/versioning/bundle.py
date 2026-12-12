"""A version is a bundle: pipeline config + index + prompt + models/router policy, identified by one content hash."""
from __future__ import annotations
import hashlib
from functools import lru_cache
from ..config import ROOT, load_pipeline
from ..generate.prompts import PROMPT_HASH


@lru_cache(maxsize=16)
def bundle_hash(version: str) -> str:
    import json
    cfg = load_pipeline(version)
    man = json.loads((ROOT / "indexes" / (cfg.index or cfg.version) / "manifest.json").read_text())
    parts = [(ROOT / "configs" / f"{version}.yaml").read_bytes(), man["config_hash"].encode(), man["corpus_hash"].encode(), PROMPT_HASH.encode(),
             (ROOT / "configs/models.yaml").read_bytes()]
    router = ROOT / "configs/router.yaml"
    if router.exists(): parts.append(router.read_bytes())          # router policy is part of the bundle once it exists
    return hashlib.sha256(b"|".join(parts)).hexdigest()[:12]
