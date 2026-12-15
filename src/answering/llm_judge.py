"""
LLM-as-a-Judge  (Steps 18 & 19)
===============================
After an answer is generated, a second LLM call cross-checks it against the
retrieved context:

    groundedness  every claim is supported by the context  (no hallucination)
    relevance     it answers the question that was asked
    completeness  it covers what the context says about the question
    citations     page numbers it mentions exist in the context
    tone          professional / neutral

If the overall score is below `judge.min_score`, the answer is regenerated
once with the judge's feedback and the better-scoring answer is returned
("best final answer").
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from src.utils.config import cfg

_JUDGE_PROMPT = """You are a strict quality judge for a retrieval-augmented QA system.

QUESTION:
{question}

RETRIEVED CONTEXT:
{context}

CANDIDATE ANSWER:
{answer}

Score the answer from 0 to 10 on each criterion:
- groundedness : every factual claim is supported by the context (10 = fully grounded, 0 = invented)
- relevance    : directly answers the question
- completeness : covers the relevant information available in the context
- citations    : page numbers / sources mentioned are correct for the context
- tone         : professional, neutral and clear

If the context does not contain the answer and the candidate says so, that is a
correct, fully grounded answer.

Return ONLY JSON:
{{"groundedness": n, "relevance": n, "completeness": n, "citations": n, "tone": n,
  "issues": ["<short issue>", ...], "verdict": "pass" | "fail"}}"""


@dataclass
class JudgeResult:
    scores: dict = field(default_factory=dict)
    overall: float = 0.0
    verdict: str = "unknown"
    issues: list = field(default_factory=list)
    attempts: int = 1
    error: str | None = None

    def to_dict(self) -> dict:
        return {
            "scores": self.scores,
            "overall": self.overall,
            "verdict": self.verdict,
            "issues": self.issues,
            "attempts": self.attempts,
            "error": self.error,
        }


class LLMJudge:

    WEIGHTS = {"groundedness": 0.4, "relevance": 0.25, "completeness": 0.15, "citations": 0.1, "tone": 0.1}

    def __init__(self, model: str | None = None, min_score: float | None = None, client=None):
        self.model = model or cfg("models.llm.judge_model", "gpt-4o-mini")
        self.min_score = float(min_score if min_score is not None else cfg("pipeline.judge.min_score", 6))
        self._client = client

    @property
    def client(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(timeout=45, max_retries=1)
        return self._client

    def evaluate(self, question: str, context: str, answer: str) -> JudgeResult:
        prompt = _JUDGE_PROMPT.format(question=question, context=context[:8000], answer=answer)
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                response_format={"type": "json_object"},
            )
            data = json.loads(resp.choices[0].message.content)
        except Exception as exc:  # judge failure must never break answering
            return JudgeResult(verdict="unavailable", error=str(exc))

        scores = {}
        for k in self.WEIGHTS:
            try:
                scores[k] = max(0.0, min(10.0, float(data.get(k, 0))))
            except (TypeError, ValueError):
                scores[k] = 0.0
        overall = round(sum(scores[k] * w for k, w in self.WEIGHTS.items()), 2)
        verdict = "pass" if overall >= self.min_score and scores["groundedness"] >= self.min_score else "fail"
        return JudgeResult(scores=scores, overall=overall, verdict=verdict,
                           issues=[str(i) for i in data.get("issues", [])][:5])

    @staticmethod
    def feedback_instruction(result: JudgeResult) -> str:
        issues = "; ".join(result.issues) or "the previous answer was not well supported by the context"
        return (
            "\n\nIMPORTANT — a reviewer rejected a previous draft of this answer because: "
            f"{issues}. Answer again using ONLY facts stated in the context, cite page numbers, "
            "and say clearly if the context does not contain the information."
        )
