"""Build a versioned index: indexes/<version>/{chunks.jsonl, chroma/, manifest.json}.
Usage: python scripts/build_index.py --version v1|v2"""
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.config import load_pipeline
from src.ingest.indexer import build_index


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--version", required=True); a = ap.parse_args()
    cfg = load_pipeline(a.version)
    print(json.dumps(build_index(cfg, ROOT / "data" / "raw", ROOT / "indexes" / a.version, (ROOT / "configs" / f"{a.version}.yaml").read_bytes()), indent=1))


if __name__ == "__main__":
    main()
