"""Configuration loading. Secrets come from environment variables only (.env via python-dotenv)."""
from __future__ import annotations
import os
from pathlib import Path
import yaml
from dotenv import load_dotenv
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


class GenerationCfg(BaseModel):
    temperature: float = 0.1
    max_tokens: int = 500
    reasoning_effort: str = "low"
    timeout_s: float = 8
    retries: int = 1


class ModelsCfg(BaseModel):
    cheap: str
    strong: str
    fallback: dict[str, str]
    judge: dict[str, str]
    generation: GenerationCfg = GenerationCfg()
    pricing_per_mtok: dict[str, dict[str, float]] = {}


def load_models(path: Path | None = None) -> ModelsCfg:
    path = path or ROOT / "configs" / "models.yaml"
    return ModelsCfg(**yaml.safe_load(path.read_text()))


def openrouter_api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is not set. Copy .env.example to .env and add your key.")
    return key


def openrouter_base_url() -> str:
    return os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")


class PipelineCfg(BaseModel):
    """configs/<version>.yaml. The config is the unit we version."""
    version: str
    index: str | None = None      # index directory to read (defaults to `version`; v2-bad reuses v2's index)
    embedding: dict
    chunking: dict
    strip_injection: bool = False
    retrieval: dict


def load_pipeline(version: str) -> PipelineCfg:
    return PipelineCfg(**yaml.safe_load((ROOT / "configs" / f"{version}.yaml").read_text()))
