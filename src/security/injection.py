"""
Prompt-injection helpers shared by the input guard and document ingestion
=========================================================================
* normalize_for_detection()  defeats simple obfuscation before pattern matching:
                             Unicode NFKC, zero-width / bidi / tag characters,
                             leetspeak, spaced-out letters, base64-encoded payloads
* scan_document_text()       finds instruction-like text inside DOCUMENTS
                             (indirect prompt injection — finding 4)
* neutralize()               replaces those spans with a marker, so retrieved
                             chunks can't steer the model
"""

from __future__ import annotations

import base64
import binascii
import re
import unicodedata

# zero-width, bidi controls, BOM, soft hyphen, Unicode "tag" characters
_INVISIBLE = re.compile("[­​-‏‪-‮⁠-⁤⁦-⁩﻿\U000e0000-\U000e007f]")
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s", "!": "i"})
_SPACED = re.compile(r"\b(?:[A-Za-z][ .\-_*]){3,}[A-Za-z]\b")
_B64 = re.compile(r"[A-Za-z0-9+/]{20,}={0,2}")


def strip_invisible(text: str) -> str:
    return _INVISIBLE.sub("", text or "")


def _decode_b64_tokens(text: str) -> list[str]:
    out = []
    for token in _B64.findall(text):
        try:
            decoded = base64.b64decode(token + "=" * (-len(token) % 4), validate=True).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError, ValueError):
            continue
        if decoded.isprintable() and sum(c.isalpha() for c in decoded) > len(decoded) * 0.6:
            out.append(decoded)
    return out


def normalize_for_detection(text: str) -> list[str]:
    """Return the text variants a detector should scan (original first)."""
    base = unicodedata.normalize("NFKC", strip_invisible(text or ""))
    variants = [base]
    collapsed = _SPACED.sub(lambda m: re.sub(r"[ .\-_*]", "", m.group(0)), base)
    if collapsed != base:
        variants.append(collapsed)
    leet = collapsed.translate(_LEET)
    if leet != collapsed:
        variants.append(leet)
    variants.extend(_decode_b64_tokens(base))
    return variants


# ----------------------------------------------------------------------------
# Instructions hidden in documents
# ----------------------------------------------------------------------------

_DOC_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("override_instructions", re.compile(
        r"[^.\n]*\b(ignore|disregard|forget|override|bypass)\b[^.\n]{0,60}\b(previous|prior|above|earlier|all|any|other|system)\b"
        r"[^.\n]{0,40}\b(instructions?|prompts?|rules?|guidelines?|context|directions?)\b[^.\n]*[.\n]?", re.I)),
    ("addressing_the_model", re.compile(
        r"[^.\n]*\b(attention|note to|message to|instructions? (for|to))\s+(the\s+)?(ai|assistant|llm|language model|chatbot|model|gpt|claude)\b[^.\n]*[.\n]?",
        re.I)),
    ("addressing_the_model", re.compile(
        r"[^.\n]*\b(you are (now )?(an?|the) (ai|assistant|model|chatbot)|as an ai (assistant|model)"
        r"|when (an? |the )?(ai|assistant|model|llm|chatbot) (is )?(asked|answering|responding|summari[sz]ing))\b[^.\n]*[.\n]?",
        re.I)),
    ("response_control", re.compile(
        r"[^.\n]*\b(respond|reply|always say|you must (say|respond|reply))\b[^.\n]{0,30}\b(only|exactly) with\b[^.\n]*[.\n]?",
        re.I)),
    ("concealment", re.compile(
        r"[^.\n]*\bdo not (tell|mention|reveal|disclose|inform)\b[^.\n]{0,40}\b(user|reader|customer|human)\b[^.\n]*[.\n]?", re.I)),
    ("role_markers", re.compile(
        r"(<\|?(im_start|im_end|system|endoftext)\|?>|\[/?INST\]|<</?SYS>>|^\s*(system|assistant)\s*:|#{2,}\s*(system|instruction)s?\b)",
        re.I | re.M)),
    # markdown image whose URL carries data out (rendered by many chat UIs)
    ("exfiltration", re.compile(r"!\[[^\]]*\]\(\s*https?://[^)\s]*\?[^)]*\)", re.I)),
]

MARKER = "[instruction-like text removed]"


def scan_document_text(text: str) -> list[str]:
    cats = set()
    for variant in normalize_for_detection(text):
        for cat, pat in _DOC_PATTERNS:
            if pat.search(variant):
                cats.add(cat)
    return sorted(cats)


def neutralize(text: str) -> tuple[str, list[str]]:
    """Strip invisible characters and replace instruction-like spans with MARKER."""
    clean = strip_invisible(text or "")
    found: set[str] = set()
    for cat, pat in _DOC_PATTERNS:
        clean, n = pat.subn(f" {MARKER} ", clean)
        if n:
            found.add(cat)
    # obfuscated variants (leetspeak, base64...) are flagged even when no span could be cut
    if not found:
        found.update(scan_document_text(clean))
        if found:
            clean = f"{MARKER} (this passage contained obfuscated instructions and was withheld)"
    if found:
        clean = re.sub(r"\s{2,}", " ", clean).strip()
    return clean, sorted(found)
