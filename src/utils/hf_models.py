"""
Pinned Hugging Face model loading  (security findings 3 / 13 — SUP-03, SUP-04)
==============================================================================
Every Hugging Face model is downloaded at the exact commit listed in
configs/security.yaml -> models.revisions, never "latest", and never with
trust_remote_code. A model that isn't pinned refuses to load.
"""

from __future__ import annotations

from src.utils.config import cfg


class UnpinnedModelError(RuntimeError):
    pass


def hf_revision(model_name: str) -> str:
    revision = (cfg("security.models.revisions", {}) or {}).get(model_name)
    if not revision or len(str(revision)) < 7:
        raise UnpinnedModelError(
            f"Hugging Face model '{model_name}' has no pinned revision in configs/security.yaml (models.revisions)."
        )
    return str(revision)


def pretrained_kwargs(model_name: str) -> dict:
    """Keyword arguments for any `from_pretrained(model_name, **kwargs)` call."""
    return {"revision": hf_revision(model_name), "trust_remote_code": False}
