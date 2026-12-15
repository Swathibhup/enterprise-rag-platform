"""
Central configuration loader.

Reads configs/models.yaml, configs/pipeline.yaml and configs/prompts.yaml once
and exposes them through a dotted-path accessor:

    from src.utils.config import cfg
    cfg("models.llm.answer_model", "gpt-4o-mini")
    cfg("pipeline.retrieval.top_k", 5)

Every call site passes a default, so a missing file or key never crashes the
pipeline.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs"

_FILES = {
    "models": "models.yaml",
    "pipeline": "pipeline.yaml",
    "prompts": "prompts.yaml",
    "security": "security.yaml",
}


def _load_yaml(path: Path) -> dict:
    if not path.exists() or path.stat().st_size == 0:
        return {}
    try:
        import yaml
    except ImportError:  # pragma: no cover - pyyaml ships with transformers
        return {}
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data if isinstance(data, dict) else {}


@lru_cache(maxsize=1)
def get_config() -> dict:
    return {name: _load_yaml(CONFIG_DIR / fname) for name, fname in _FILES.items()}


def reload_config() -> dict:
    get_config.cache_clear()
    return get_config()


def cfg(dotted_path: str, default: Any = None) -> Any:
    node: Any = get_config()
    for part in dotted_path.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return default if node is None else node


def resolve_path(dotted_path: str, default: str) -> Path:
    """Return a config path as an absolute Path under the project root."""
    p = Path(cfg(dotted_path, default))
    return p if p.is_absolute() else ROOT / p
