"""
PII detection & masking (Steps 12 and 16)
=========================================
Detects personally identifiable information and secrets with regular
expressions (plus a Luhn check for card numbers) and replaces each match with a
typed placeholder such as [EMAIL] or [AADHAAR].

Covered entity types
--------------------
EMAIL, PHONE, AADHAAR, PAN, CREDIT_CARD, SSN, IP_ADDRESS, IBAN, API_KEY
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


def _luhn_ok(number: str) -> bool:
    digits = [int(d) for d in re.sub(r"\D", "", number)]
    if not 13 <= len(digits) <= 19:
        return False
    checksum = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        checksum += d
    return checksum % 10 == 0


# Order matters: more specific patterns run first so e.g. a card number is not
# partially consumed by the phone pattern.
_PATTERNS: list[tuple[str, re.Pattern, callable | None]] = [
    ("API_KEY", re.compile(
        r"\b(?:sk-(?:proj-)?[A-Za-z0-9_\-]{20,}"          # OpenAI
        r"|sk-ant-[A-Za-z0-9_\-]{20,}"                    # Anthropic
        r"|AKIA[0-9A-Z]{16}"                              # AWS access key id
        r"|AIza[0-9A-Za-z_\-]{35}"                        # Google API key
        r"|gh[pousr]_[A-Za-z0-9]{36,}"                    # GitHub tokens
        r"|xox[abposr]-[A-Za-z0-9\-]{10,}"                # Slack tokens
        r"|eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,})"  # JWT
    ), None),
    ("API_KEY", re.compile(
        r"(?i)\b(?:api[_-]?key|secret|token|password|passwd|pwd)\b\s*[:=]\s*['\"]?([^\s'\"]{8,})"
    ), None),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"), None),
    ("CREDIT_CARD", re.compile(r"\b(?:\d[ -]?){12,18}\d\b"), _luhn_ok),
    ("AADHAAR", re.compile(r"\b[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}\b"), None),
    ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), None),
    ("SSN", re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b"), None),
    ("IBAN", re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b"), None),
    ("PHONE", re.compile(
        r"(?<![\w$.,])(?:\+\d|\(\d|\d)[\d \-.()]{7,16}\d(?![\w%])"
    ), lambda s: 10 <= len(re.sub(r"\D", "", s)) <= 15 and not _is_number_list(s)),
    ("IP_ADDRESS", re.compile(
        r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"
    ), None),
]


@dataclass
class PIIResult:
    text: str                                   # masked text
    found: dict[str, int] = field(default_factory=dict)

    @property
    def has_pii(self) -> bool:
        return bool(self.found)


def _is_number_list(s: str) -> bool:
    """
    A row of short numbers such as a table header "50 55 60 65 70 75" (ages) is data, not a phone.
    Phone numbers have 3+ digit groups, or start with "0" / "+" when written in pairs
    ("01 23 45 67 89", "+33 1 23 45 67 89"), so only those all-short, unprefixed runs are exempt.
    """
    s = s.strip()
    groups = re.findall(r"\d+", s)
    return len(groups) >= 3 and all(len(g) <= 2 for g in groups) and not s.startswith(("0", "+", "("))


def _is_plain_number(s: str) -> bool:
    """Avoid masking ordinary amounts / years such as 2024 or 1,500,000."""
    digits = re.sub(r"\D", "", s)
    return len(digits) < 10


def detect_and_mask(text: str, enabled_types: set[str] | None = None) -> PIIResult:
    if not text:
        return PIIResult(text=text or "")

    found: dict[str, int] = {}
    masked = text

    for label, pattern, validator in _PATTERNS:
        if enabled_types and label not in enabled_types:
            continue

        def _replace(m: re.Match) -> str:
            value = m.group(0)
            if validator is not None and not validator(value):
                return value
            if label == "PHONE" and _is_plain_number(value):
                return value
            found[label] = found.get(label, 0) + 1
            # For "api_key = xxx" keep the key name, mask only the secret
            if m.lastindex:
                start, end = m.span(1)
                rel_s, rel_e = start - m.start(), end - m.start()
                return value[:rel_s] + f"[{label}]" + value[rel_e:]
            return f"[{label}]"

        masked = pattern.sub(_replace, masked)

    return PIIResult(text=masked, found=found)


def mask_pii(text: str) -> str:
    return detect_and_mask(text).text
