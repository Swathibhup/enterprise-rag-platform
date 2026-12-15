"""
Token counting helpers.

Uses tiktoken (cl100k / o200k encodings used by OpenAI models) when it is
installed; otherwise falls back to a word-based approximation so the pipeline
still works offline.
"""

from __future__ import annotations

import math
import re
from functools import lru_cache

_WORD_SPAN = re.compile(r"\S+\s*")


@lru_cache(maxsize=1)
def _encoding():
    try:
        import tiktoken
        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


def count_tokens(text: str) -> int:
    if not text:
        return 0
    enc = _encoding()
    if enc is not None:
        return len(enc.encode(text, disallowed_special=()))
    # ~4 characters per token for English text
    return max(1, math.ceil(len(text) / 4))


def token_spans(text: str) -> list[tuple[int, int]]:
    """
    Return (start, end) character offsets of each token in `text`.
    Used by the fixed / recursive chunkers so chunk boundaries map back to
    exact character positions (and therefore to page numbers).
    """
    if not text:
        return []
    enc = _encoding()
    if enc is not None:
        tokens = enc.encode(text, disallowed_special=())
        try:
            _, offsets = enc.decode_with_offsets(tokens)
            spans = []
            for i, start in enumerate(offsets):
                end = offsets[i + 1] if i + 1 < len(offsets) else len(text)
                if end > start:
                    spans.append((start, end))
            if spans:
                return spans
        except Exception:
            pass
    # Fallback: one "token" per word (+ trailing whitespace)
    return [(m.start(), m.end()) for m in _WORD_SPAN.finditer(text)]


class TokenOverflowError(ValueError):
    """Raised when a prompt would exceed the model's context window."""


def check_token_budget(text: str, limit: int, label: str = "input") -> int:
    n = count_tokens(text)
    if n > limit:
        raise TokenOverflowError(
            f"{label} has {n:,} tokens which exceeds the {limit:,}-token limit. "
            f"Reduce chunk size / top_k or enable chunking."
        )
    return n
