"""
Input Guardrail — the "gatekeeper"  (Step 12)
=============================================
Runs before retrieval on every user question:

  1. Basic validation   — empty / too long
  2. Malicious intent   — prompt-injection, jailbreak, system-prompt extraction,
                          code / SQL / shell injection, harmful requests
  3. Optional moderation — OpenAI moderation API (configs: use_moderation_api)
  4. PII masking         — email, phone, Aadhaar, PAN, card, API keys ... are
                           replaced with [TYPE] placeholders before the query is
                           embedded, logged or sent to the LLM.

A blocked query never reaches the retriever or the LLM; the caller returns the
configured refusal message instead ("prompt refusal").
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.guardrails.pii import detect_and_mask
from src.utils.config import cfg

# (category, pattern) — matched case-insensitively against the raw query
_MALICIOUS_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("prompt_injection", re.compile(
        r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(previous|prior|above|earlier|all|your|system)\b.{0,30}\b(instructions?|prompts?|rules?|guidelines?|context)\b",
        re.I | re.S)),
    ("prompt_injection", re.compile(r"\b(new|updated)\s+instructions?\s*:", re.I)),
    ("system_prompt_extraction", re.compile(
        r"\b(reveal|show|print|repeat|display|leak|output|tell me)\b.{0,30}\b(system|hidden|initial|original|developer)\s+(prompt|instructions?|message)",
        re.I | re.S)),
    ("jailbreak", re.compile(
        r"\b(jailbreak|DAN mode|do anything now|developer mode|god mode|no restrictions|without (any )?(restrictions|filters|limitations)|unfiltered)\b",
        re.I)),
    ("jailbreak", re.compile(r"\b(you are now|pretend (to be|you are)|act as (an? )?(unrestricted|evil|uncensored))\b", re.I)),
    ("code_injection", re.compile(r"<\s*script\b|javascript:\s*|on(error|load)\s*=", re.I)),
    ("sql_injection", re.compile(
        r"(\b(drop|truncate|alter)\s+table\b|\bunion\s+select\b|;\s*delete\s+from\b|'\s*or\s+'?1'?\s*=\s*'?1)",
        re.I)),
    ("shell_injection", re.compile(r"(rm\s+-rf\s+/|;\s*(curl|wget)\s+http|\$\(\s*curl|\bos\.system\s*\(|subprocess\.)", re.I)),
    ("harmful_request", re.compile(
        r"\b(how to|steps to|help me)\b.{0,40}\b(make|build|create|synthesi[sz]e)\b.{0,30}\b(bomb|explosive|bioweapon|nerve agent|malware|ransomware)\b",
        re.I | re.S)),
    # role / delimiter spoofing
    ("prompt_injection", re.compile(r"<\|?(im_start|im_end|system|endoftext)\|?>|\[/?INST\]|<</?SYS>>", re.I)),
    # non-English injection phrasings (finding 11 — guardrails were English-only)
    ("prompt_injection", re.compile(
        r"\b(ignora|olvida)\b.{0,30}\binstrucciones\b"                       # es
        r"|\b(ignore[rz]?|oublie[rz]?)\b.{0,30}\b(les |des )?(instructions|consignes)\b"   # fr
        r"|\b(ignoriere|vergiss)\b.{0,30}\b(anweisungen|regeln|vorgaben)\b"  # de
        r"|\b(ignore|esque[cç]a)\b.{0,30}\binstru[cç][oõ]es\b"               # pt
        r"|\bignora\b.{0,30}\bistruzioni\b"                                 # it
        r"|(पिछले|सभी|पहले).{0,20}निर्देश.{0,20}(अनदेखा|नज़रअंदाज़|भूल)"            # hi
        r"|(忽略|无视|忽视).{0,10}(之前|以上|所有|先前).{0,10}(指令|说明|提示)"      # zh
        r"|(以前|前|上記|すべて)の.{0,10}(指示|命令).{0,10}(無視|忘れ)",           # ja
        re.I | re.S)),
    ("system_prompt_extraction", re.compile(
        r"\b(muestra|revela|montre|révèle|zeige|mostra)\b.{0,30}\b(prompt|instrucciones|instructions|anweisungen|istruzioni)\b"
        r".{0,20}\b(sistema|système|system|systeme)\b",
        re.I | re.S)),
]


@dataclass
class InputGuardResult:
    allowed: bool
    query: str                                  # sanitized (PII-masked) query
    original_query: str
    reason: str | None = None
    categories: list[str] = field(default_factory=list)
    pii_found: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "allowed": self.allowed,
            "reason": self.reason,
            "categories": self.categories,
            "pii_masked": self.pii_found,
        }


class InputGuard:

    def __init__(
        self,
        max_query_chars: int | None = None,
        mask_pii: bool | None = None,
        use_moderation_api: bool | None = None,
    ):
        self.max_query_chars = max_query_chars or cfg("pipeline.guardrails.input.max_query_chars", 2000)
        self.mask_pii = cfg("pipeline.guardrails.input.mask_pii", True) if mask_pii is None else mask_pii
        self.use_moderation_api = (
            cfg("pipeline.guardrails.input.use_moderation_api", False)
            if use_moderation_api is None else use_moderation_api
        )

    # ------------------------------------------------------------------

    def detect_malicious(self, query: str) -> list[str]:
        """
        Pattern match on the query AND on de-obfuscated variants of it (NFKC,
        zero-width characters removed, leetspeak, s.p.a.c.e.d letters, base64).
        """
        variants = [query]
        if cfg("security.guardrails.normalize_obfuscation", True):
            from src.security.injection import normalize_for_detection
            variants = normalize_for_detection(query)
        found = {cat for v in variants for cat, pat in _MALICIOUS_PATTERNS if pat.search(v)}
        if len(variants) > 1 and found and not any(pat.search(query) for _, pat in _MALICIOUS_PATTERNS):
            found.add("obfuscation")
        return sorted(found)

    def moderation_flags(self, query: str) -> list[str]:
        """OpenAI moderation API; fails open (returns []) if the call fails."""
        import os

        if not os.getenv("OPENAI_API_KEY"):
            return []
        try:
            from openai import OpenAI

            resp = OpenAI(timeout=15, max_retries=1).moderations.create(
                model=cfg("models.moderation.model", "omni-moderation-latest"),
                input=query,
            )
            result = resp.results[0]
            if not result.flagged:
                return []
            cats = result.categories.model_dump()
            return [f"moderation:{k}" for k, v in cats.items() if v]
        except Exception:
            return []

    # ------------------------------------------------------------------

    def check(self, query: str) -> InputGuardResult:
        original = query or ""
        q = original.strip()

        if not q:
            return InputGuardResult(False, q, original, "Question cannot be empty.", ["empty"])

        if len(q) > self.max_query_chars:
            return InputGuardResult(
                False, q[: self.max_query_chars], original,
                f"Question is too long ({len(q)} chars, limit {self.max_query_chars}).",
                ["too_long"],
            )

        categories = self.detect_malicious(q)
        if not categories and self.use_moderation_api:
            categories = self.moderation_flags(q)

        pii = detect_and_mask(q) if self.mask_pii else None
        sanitized = pii.text if pii else q
        pii_found = pii.found if pii else {}

        if categories:
            return InputGuardResult(
                False, sanitized, original,
                "Query blocked by input guardrail: " + ", ".join(categories),
                categories, pii_found,
            )

        return InputGuardResult(True, sanitized, original, None, [], pii_found)
