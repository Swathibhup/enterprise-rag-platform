"""
TOON — Token-Oriented Object Notation encoder  (Step 8)
========================================================
A compact, LLM-friendly alternative to JSON.  Uniform arrays of objects are
written once as a header + CSV-like rows, which removes the repeated keys,
braces and quotes that make JSON expensive in tokens (typically 30-60% fewer
tokens for tabular data).

    JSON:
      {"users": [{"id": 1, "name": "Ann"}, {"id": 2, "name": "Bob"}]}

    TOON:
      users[2]{id,name}:
        1,Ann
        2,Bob

Usage:
    from src.utils.toon import to_toon, save_toon, compare_token_usage
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

_NUMBER_LIKE = re.compile(r"^-?\d+(\.\d+)?([eE][+-]?\d+)?$")
_SAFE_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")
_NEEDS_QUOTE_CHARS = set(',:"\\[]{}#\n\r\t')


# ----------------------------------------------------------------------
# Scalars
# ----------------------------------------------------------------------

def _escape(s: str) -> str:
    return (
        s.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )


def _encode_string(s: str, delimiter: str = ",") -> str:
    needs_quote = (
        s == ""
        or s != s.strip()
        or s in ("true", "false", "null")
        or _NUMBER_LIKE.match(s) is not None
        or s.startswith("- ")
        or any(c in _NEEDS_QUOTE_CHARS for c in s)
        or delimiter in s
    )
    return f'"{_escape(s)}"' if needs_quote else s


def _encode_scalar(v: Any, delimiter: str = ",") -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if math.isnan(v) or math.isinf(v):
            return "null"
        return str(int(v)) if v.is_integer() else repr(v)
    return _encode_string(str(v), delimiter)


def _encode_key(k: Any) -> str:
    k = str(k)
    return k if _SAFE_KEY.match(k) else f'"{_escape(k)}"'


def _is_scalar(v: Any) -> bool:
    return v is None or isinstance(v, (str, int, float, bool))


# ----------------------------------------------------------------------
# Containers
# ----------------------------------------------------------------------

def _tabular_fields(arr: list) -> list[str] | None:
    """Return the shared field list if `arr` is a uniform array of flat objects."""
    if not arr or not all(isinstance(x, dict) and x for x in arr):
        return None
    fields = list(arr[0].keys())
    field_set = set(fields)
    for item in arr:
        if set(item.keys()) != field_set:
            return None
        if not all(_is_scalar(v) for v in item.values()):
            return None
    return fields


def _encode_array(key: str, arr: list, depth: int, indent: int, lines: list[str]) -> None:
    pad = " " * (indent * depth)
    n = len(arr)
    prefix = f"{pad}{key}" if key else pad

    if n == 0:
        lines.append(f"{prefix}[0]:")
        return

    if all(_is_scalar(v) for v in arr):
        values = ",".join(_encode_scalar(v) for v in arr)
        lines.append(f"{prefix}[{n}]: {values}")
        return

    fields = _tabular_fields(arr)
    if fields is not None:
        header = ",".join(_encode_key(f) for f in fields)
        lines.append(f"{prefix}[{n}]{{{header}}}:")
        row_pad = " " * (indent * (depth + 1))
        for item in arr:
            lines.append(row_pad + ",".join(_encode_scalar(item[f]) for f in fields))
        return

    # Mixed / nested list -> "- item" entries
    lines.append(f"{prefix}[{n}]:")
    item_pad = " " * (indent * (depth + 1))
    for item in arr:
        if _is_scalar(item):
            lines.append(f"{item_pad}- {_encode_scalar(item)}")
        elif isinstance(item, list):
            sub: list[str] = []
            _encode_array("", item, 0, indent, sub)
            lines.append(f"{item_pad}- {sub[0].strip()}")
            for s in sub[1:]:
                lines.append(item_pad + "  " + s)
        else:  # dict
            sub = []
            _encode_object(item, 0, indent, sub)
            if not sub:
                lines.append(f"{item_pad}-")
                continue
            lines.append(f"{item_pad}- {sub[0]}")
            for s in sub[1:]:
                lines.append(item_pad + "  " + s)


def _encode_object(obj: dict, depth: int, indent: int, lines: list[str]) -> None:
    pad = " " * (indent * depth)
    for k, v in obj.items():
        key = _encode_key(k)
        if isinstance(v, dict):
            lines.append(f"{pad}{key}:")
            _encode_object(v, depth + 1, indent, lines)
        elif isinstance(v, (list, tuple)):
            _encode_array(key, list(v), depth, indent, lines)
        else:
            lines.append(f"{pad}{key}: {_encode_scalar(v)}")


# ----------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------

def to_toon(value: Any, indent: int = 2) -> str:
    lines: list[str] = []
    if isinstance(value, dict):
        _encode_object(value, 0, indent, lines)
    elif isinstance(value, (list, tuple)):
        _encode_array("", list(value), 0, indent, lines)
    else:
        lines.append(_encode_scalar(value))
    return "\n".join(lines)


def save_toon(value: Any, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(to_toon(value), encoding="utf-8")
    return p


def compare_token_usage(value: Any) -> dict:
    """Token count of compact JSON vs TOON for the same data."""
    from src.utils.tokens import count_tokens

    json_tokens = count_tokens(json.dumps(value, ensure_ascii=False, default=str))
    toon_tokens = count_tokens(to_toon(value))
    saved = json_tokens - toon_tokens
    return {
        "json_tokens": json_tokens,
        "toon_tokens": toon_tokens,
        "saved_tokens": saved,
        "saved_pct": round(100 * saved / json_tokens, 1) if json_tokens else 0.0,
    }
