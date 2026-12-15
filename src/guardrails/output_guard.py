"""
Output Guardrail  (Step 16)
===========================
Runs on the generated answer before it is shown to the user:

  1. PII check   — masks any personal data / secrets that leaked from the
                   documents into the answer.
  2. Tonality    — flags (and masks) profanity / insulting language, shouting
                   (excessive CAPS) and excessive exclamation marks so the
                   answer stays professional.
  3. Leak check  — makes sure the model did not echo its system prompt.

`StreamingOutputGuard` applies the same masking to a token stream: it holds
text back until a sentence / line boundary so a PII value split across two
tokens is still caught before it is emitted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.guardrails.pii import detect_and_mask
from src.utils.config import cfg

_PROFANITY = [
    "damn", "crap", "shit", "fuck", "bastard", "bitch", "asshole",
    "idiot", "stupid", "moron", "dumb", "shut up", "loser",
]
_PROFANITY_RE = re.compile(r"\b(" + "|".join(re.escape(w) for w in _PROFANITY) + r")\b", re.I)

_SYSTEM_LEAK_RE = re.compile(r"you are an enterprise document intelligence assistant", re.I)


@dataclass
class OutputGuardResult:
    text: str
    pii_found: dict[str, int] = field(default_factory=dict)
    tone_issues: list[str] = field(default_factory=list)
    modified: bool = False

    def to_dict(self) -> dict:
        return {
            "pii_masked": self.pii_found,
            "tone_issues": self.tone_issues,
            "modified": self.modified,
        }


def analyse_tone(text: str) -> list[str]:
    issues: list[str] = []
    if _PROFANITY_RE.search(text):
        issues.append("unprofessional_language")

    letters = [c for c in text if c.isalpha()]
    if len(letters) >= 40:
        upper_ratio = sum(c.isupper() for c in letters) / len(letters)
        if upper_ratio > 0.6:
            issues.append("shouting")

    if text.count("!") >= 4:
        issues.append("excessive_exclamation")

    if _SYSTEM_LEAK_RE.search(text):
        issues.append("system_prompt_leak")
    return issues


class OutputGuard:

    def __init__(self, mask_pii: bool | None = None, check_tone: bool | None = None):
        self.mask_pii = cfg("pipeline.guardrails.output.mask_pii", True) if mask_pii is None else mask_pii
        self.check_tone = cfg("pipeline.guardrails.output.check_tone", True) if check_tone is None else check_tone

    def check(self, answer: str) -> OutputGuardResult:
        text = answer or ""
        result = OutputGuardResult(text=text)

        if self.mask_pii:
            pii = detect_and_mask(text)
            result.text, result.pii_found = pii.text, pii.found

        if self.check_tone:
            result.tone_issues = analyse_tone(result.text)
            if "unprofessional_language" in result.tone_issues:
                result.text = _PROFANITY_RE.sub("[removed]", result.text)
            # "shouting" is only flagged: lower-casing would corrupt acronyms
            # and figures copied from the source document.
            if "excessive_exclamation" in result.tone_issues:
                result.text = re.sub(r"!{1,}", ".", result.text)
            if "system_prompt_leak" in result.tone_issues:
                result.text = _SYSTEM_LEAK_RE.sub("", result.text).strip()

        result.modified = result.text != text
        return result


class StreamingOutputGuard:
    """Mask PII in a token stream, releasing text only at safe boundaries."""

    _BOUNDARY = re.compile(r"[\n.!?;]\s")

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self._buffer = ""
        self.pii_found: dict[str, int] = {}

    def _mask(self, text: str) -> str:
        res = detect_and_mask(text)
        for k, v in res.found.items():
            self.pii_found[k] = self.pii_found.get(k, 0) + v
        res_text = _PROFANITY_RE.sub("[removed]", res.text)
        return res_text

    def feed(self, delta: str) -> str:
        if not self.enabled:
            return delta
        self._buffer += delta
        last = None
        for m in self._BOUNDARY.finditer(self._buffer):
            last = m
        if last is None:
            return ""
        cut = last.end()
        ready, self._buffer = self._buffer[:cut], self._buffer[cut:]
        return self._mask(ready)

    def flush(self) -> str:
        if not self.enabled:
            return ""
        rest, self._buffer = self._buffer, ""
        return self._mask(rest) if rest else ""
