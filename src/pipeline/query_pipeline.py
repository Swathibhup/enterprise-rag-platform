"""
Query pipeline — Steps 11-19 in one place (shared by CLI, API and UI)
=====================================================================

 11  user question
 12  input guardrail     block malicious queries, mask PII
 13  similarity          query embedding vs document embeddings
 14  retrieval           metadata filter -> keyword | semantic | hybrid -> top-k
                         -> CrossEncoder reranker
 15  augmentation        prompt template (default / layman, text / TOON context)
     generation          LLM answer
 16  output guardrail    PII + tonality check on the answer
 17  answer + citations
 18  LLM-as-a-judge      cross-checks groundedness / relevance / ...
 19  best final answer   regenerate once with judge feedback if it failed,
                         keep the higher-scoring answer
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterator

from src.utils.config import cfg, resolve_path


@dataclass
class QueryResult:
    question: str
    answer: str
    sources: list = field(default_factory=list)
    blocked: bool = False
    guardrails: dict = field(default_factory=dict)
    judge: dict | None = None
    retrieval_mode: str | None = None
    chunks_used: int = 0
    latency_ms: float = 0.0
    stages_ms: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def sanitize_context(chunks: list[dict]) -> list[dict]:
    """
    Defence in depth for chunks about to enter the prompt — also covers indexes
    built before ingestion-time scanning existed:
      * instruction-like text is replaced by a marker   (finding 4)
      * personal data is masked                          (finding 7)
    """
    neutralize_on = cfg("security.documents.neutralize_injections", True)
    mask_on = cfg("security.privacy.mask_pii_before_llm", True)
    if not (neutralize_on or mask_on):
        return chunks
    from src.guardrails.pii import detect_and_mask
    from src.security.injection import neutralize

    out = []
    for c in chunks:
        c = dict(c)
        text = c.get("content", "") or ""
        if neutralize_on:
            text, flags = neutralize(text)
            if flags:
                c["injection_flags"] = sorted(set(c.get("injection_flags", [])) | set(flags))
        if mask_on:
            text = detect_and_mask(text).text
        c["content"] = text
        out.append(c)
    return out


def _sources_from(reranked: list[dict], answer: str | None = None) -> list[dict]:
    """Sources the answer actually cites (by its inline "(p. N)" tags); all retrieved chunks if it cites none."""
    from src.answering.citation_builder import CitationBuilder, select_cited

    cited = select_cited(answer, reranked)[1] if answer else reranked
    citations = CitationBuilder().build_citations(cited)
    by_chunk = {r.get("chunk_id"): r for r in reranked}
    out = []
    for c in citations:
        r = by_chunk.get(c.get("chunk_id"), {})
        out.append({
            "chunk_id": c.get("chunk_id", ""),
            "pages": c.get("pages", []),
            "source_type": c.get("source", "unknown"),
            "document": r.get("document"),
            "score": r.get("reranker_score", r.get("score")),
            "snippet": (r.get("content") or "")[:240],
        })
    return out


class QueryPipeline:

    def __init__(self, retriever=None, reranker=None, generator=None, judge=None,
                 input_guard=None, output_guard=None, use_reranker: bool = True,
                 index_dir: str | Path | None = None):
        self.index_dir = Path(index_dir) if index_dir else resolve_path("pipeline.paths.final_output",
                                                                        "data/final_output")
        self._retriever = retriever
        self._owns_retriever = retriever is None
        self._index_seen = None
        self._reranker = reranker
        self._generator = generator
        self._judge = judge
        self.use_reranker = use_reranker

        from src.guardrails import InputGuard, OutputGuard
        self.input_guard = input_guard or InputGuard()
        self.output_guard = output_guard or OutputGuard()

    # ------------------------------------------------------------------
    # Lazy components (heavy models load once, on first use)
    # ------------------------------------------------------------------

    @property
    def index_ready(self) -> bool:
        return (self.index_dir / "faiss_index.bin").exists() and (self.index_dir / "metadata.json").exists()

    def index_stamp(self) -> int | None:
        """Changes whenever any container rewrites the shared index (EFS on AWS)."""
        for name in ("index_manifest.json", "faiss_index.bin"):
            try:
                return (self.index_dir / name).stat().st_mtime_ns
            except FileNotFoundError:
                continue
        return None

    @property
    def retriever(self):
        if self._owns_retriever and self._retriever is not None and self.index_stamp() != self._index_seen:
            self._retriever = None          # another container re-indexed — reload
        if self._retriever is None:
            self._index_seen = self.index_stamp()
            from src.retrieval.hybrid_retriever import HybridRetriever
            from src.retrieval.index_manager import IndexManager
            IndexManager(self.index_dir).verify()          # refuse a tampered index (finding 13)
            self._retriever = HybridRetriever(self.index_dir / "faiss_index.bin", self.index_dir / "metadata.json")
        return self._retriever

    @property
    def reranker(self):
        if self._reranker is None and self.use_reranker:
            from src.retrieval.reranker import Reranker
            self._reranker = Reranker()
        return self._reranker

    @property
    def generator(self):
        if self._generator is None:
            from src.answering.answer_generator import AnswerGenerator
            self._generator = AnswerGenerator()
        return self._generator

    @property
    def judge(self):
        if self._judge is None:
            from src.answering.llm_judge import LLMJudge
            self._judge = LLMJudge()
        return self._judge

    def reload_index(self) -> None:
        """Call after (re)indexing so the next query sees the new vectors."""
        self._retriever = None

    def warm_up(self) -> None:
        if self.index_ready:
            _ = self.retriever
            _ = self.reranker

    # ------------------------------------------------------------------
    # Shared steps
    # ------------------------------------------------------------------

    @staticmethod
    def _timer(stages: dict, external: Callable | None):
        @contextmanager
        def stage(label: str):
            t = time.perf_counter()
            ctx = external(label) if external else None
            if ctx is not None:
                ctx.__enter__()
            try:
                yield
            finally:
                if ctx is not None:
                    ctx.__exit__(None, None, None)
                stages[label] = round((time.perf_counter() - t) * 1000, 1)
        return stage

    def _check_input(self, question: str):
        from src.guardrails import InputGuardResult

        if cfg("pipeline.guardrails.input.enabled", True):
            return self.input_guard.check(question)
        q = (question or "").strip()
        return InputGuardResult(bool(q), q, question, None if q else "Question cannot be empty.")

    def _retrieve(self, query: str, top_k: int, mode: str | None, filters: dict | None, stage) -> list[dict]:
        multiplier = int(cfg("pipeline.retrieval.candidate_multiplier", 4))
        with stage("S13-14 Retrieval"):
            candidates = self.retriever.search(query=query, top_k=top_k * multiplier, mode=mode, filters=filters)
        if not candidates:
            return []
        if self.reranker is None:
            results = candidates[:top_k]
        else:
            with stage("S14 Reranking"):
                results = self.reranker.rerank(query=query, retrieval_results=candidates, top_k=top_k)
        with stage("S14 Context sanitising"):
            return sanitize_context(results)

    def _build_prompt(self, query: str, reranked: list[dict], style: str | None, stage) -> tuple[str, str]:
        from src.answering.prompt_builder import PromptBuilder
        from src.utils.tokens import check_token_budget

        with stage("S15 Prompt building"):
            builder = PromptBuilder(max_context_chars=int(cfg("pipeline.prompt.max_context_chars", 6000)))
            prompt = builder.build_prompt(user_query=query, retrieval_results=reranked, style=style)
            check_token_budget(prompt, int(cfg("pipeline.chunking.llm_context_tokens", 128000)), "prompt")
            if cfg("security.privacy.save_prompts", False):     # debug only (finding 7)
                builder.save_prompt(prompt, "data/prompts/latest_prompt.txt")
            context = builder.format_chunks(reranked)
        return prompt, context

    def _moderate_output(self, answer: str, stage) -> tuple[str, list[str]]:
        """OpenAI moderation on the final answer (finding 11). Returns (answer, flags)."""
        if not (getattr(self.input_guard, "use_moderation_api", False)
                and cfg("security.guardrails.moderation_on_output", True)):
            return answer, []
        with stage("S16 Output moderation"):
            flags = self.input_guard.moderation_flags(answer)
        if flags:
            return cfg("prompts.refusal_message", "Sorry, I can't help with that request.").strip(), flags
        return answer, []

    def _refusal(self, question: str, guard, started: float, stages: dict) -> QueryResult:
        return QueryResult(
            question=question,
            answer=cfg("prompts.refusal_message", "Sorry, I can't help with that request.").strip(),
            blocked=True,
            guardrails={"input": guard.to_dict()},
            latency_ms=round((time.perf_counter() - started) * 1000, 1),
            stages_ms=stages,
        )

    # ------------------------------------------------------------------
    # Batch answer
    # ------------------------------------------------------------------

    def run(self, question: str, top_k: int | None = None, mode: str | None = None,
            filters: dict | None = None, style: str | None = None, use_judge: bool | None = None,
            stage: Callable | None = None) -> QueryResult:
        started = time.perf_counter()
        stages: dict = {}
        st = self._timer(stages, stage)
        top_k = int(top_k or cfg("pipeline.retrieval.top_k", 5))
        use_judge = cfg("pipeline.judge.enabled", True) if use_judge is None else use_judge
        mode = mode or cfg("pipeline.retrieval.mode", "hybrid")

        # Step 12 — input guardrail
        with st("S12 Input guardrail"):
            guard = self._check_input(question)
        if not guard.allowed:
            return self._refusal(question, guard, started, stages)
        query = guard.query

        # Steps 13-14 — retrieval + rerank
        reranked = self._retrieve(query, top_k, mode, filters, st)
        if not reranked:
            return QueryResult(
                question=question, answer=cfg("prompts.no_answer_message",
                                              "The document does not contain enough information."),
                guardrails={"input": guard.to_dict()}, retrieval_mode=mode,
                latency_ms=round((time.perf_counter() - started) * 1000, 1), stages_ms=stages,
            )

        # Step 15 — augmentation + generation
        prompt, context = self._build_prompt(query, reranked, style, st)
        with st("S15 Answer generation"):
            answer = self.generator.generate_answer(prompt)

        # Step 16 — output guardrail
        with st("S16 Output guardrail"):
            out = self.output_guard.check(answer) if cfg("pipeline.guardrails.output.enabled", True) else None
        final = out.text if out else answer
        final, moderation = self._moderate_output(final, st)

        # Steps 18-19 — LLM judge + best answer selection
        judge_info = None
        if use_judge and not moderation:
            with st("S18 LLM judge"):
                verdict = self.judge.evaluate(query, context, final)
            retries = int(cfg("pipeline.judge.max_retries", 1))
            attempts = 1
            while verdict.verdict == "fail" and attempts <= retries:
                attempts += 1
                with st(f"S19 Regenerate #{attempts - 1}"):
                    retry = self.generator.generate_answer(prompt + self.judge.feedback_instruction(verdict))
                    retry_out = self.output_guard.check(retry)
                    retry_verdict = self.judge.evaluate(query, context, retry_out.text)
                if retry_verdict.overall > verdict.overall:
                    final, out, verdict = retry_out.text, retry_out, retry_verdict
            verdict.attempts = attempts
            judge_info = verdict.to_dict()

        # Step 17 — citations
        with st("S17 Citations"):
            sources = _sources_from(reranked, final)

        return QueryResult(
            question=question,
            answer=final,
            sources=sources,
            guardrails={"input": guard.to_dict(),
                        "output": {**(out.to_dict() if out else {}), "moderation": moderation} if out or moderation
                        else None},
            judge=judge_info,
            retrieval_mode=mode,
            chunks_used=len(reranked),
            latency_ms=round((time.perf_counter() - started) * 1000, 1),
            stages_ms=stages,
        )

    # ------------------------------------------------------------------
    # Streaming answer (first token typically < 1 s)
    # ------------------------------------------------------------------

    def stream(self, question: str, top_k: int | None = None, mode: str | None = None,
               filters: dict | None = None, style: str | None = None,
               use_judge: bool | None = None) -> Iterator[tuple[str, object]]:
        """Yields ("token", str) events, then one ("meta", dict) event."""
        from src.guardrails import StreamingOutputGuard

        started = time.perf_counter()
        stages: dict = {}
        st = self._timer(stages, None)
        top_k = int(top_k or cfg("pipeline.retrieval.top_k", 5))
        use_judge = cfg("pipeline.judge.enabled", True) if use_judge is None else use_judge
        mode = mode or cfg("pipeline.retrieval.mode", "hybrid")

        with st("S12 Input guardrail"):
            guard = self._check_input(question)
        if not guard.allowed:
            result = self._refusal(question, guard, started, stages)
            yield "token", result.answer
            yield "meta", result.to_dict()
            return

        reranked = self._retrieve(guard.query, top_k, mode, filters, st)
        if not reranked:
            msg = cfg("prompts.no_answer_message", "The document does not contain enough information.")
            yield "token", msg
            yield "meta", QueryResult(question=question, answer=msg, retrieval_mode=mode,
                                      guardrails={"input": guard.to_dict()}).to_dict()
            return

        prompt, context = self._build_prompt(guard.query, reranked, style, st)

        out_guard = StreamingOutputGuard(enabled=cfg("pipeline.guardrails.output.enabled", True))
        parts: list[str] = []
        first_token_ms = None
        with st("S15 Answer generation (stream)"):
            for delta in self.generator.stream_answer(prompt):
                safe = out_guard.feed(delta)
                if safe:
                    if first_token_ms is None:
                        first_token_ms = round((time.perf_counter() - started) * 1000, 1)
                    parts.append(safe)
                    yield "token", safe
            tail = out_guard.flush()
            if tail:
                parts.append(tail)
                yield "token", tail
        answer = "".join(parts)
        # Tokens are already on screen, so a flagged streamed answer is reported
        # in the meta event (the UI replaces it with the refusal message).
        _, moderation = self._moderate_output(answer, st)

        judge_info = None
        if use_judge and not moderation:
            with st("S18 LLM judge"):
                judge_info = self.judge.evaluate(guard.query, context, answer).to_dict()

        result = QueryResult(
            question=question, answer=answer, sources=_sources_from(reranked, answer),
            guardrails={"input": guard.to_dict(),
                        "output": {"pii_masked": out_guard.pii_found, "moderation": moderation}},
            judge=judge_info, retrieval_mode=mode, chunks_used=len(reranked),
            latency_ms=round((time.perf_counter() - started) * 1000, 1), stages_ms=stages,
        )
        meta = result.to_dict()
        meta["first_token_ms"] = first_token_ms
        if moderation:
            meta["replace_answer"] = cfg("prompts.refusal_message", "Sorry, I can't help with that request.").strip()
            meta["answer"] = meta["replace_answer"]
        yield "meta", meta
