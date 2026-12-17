"""
Hybrid Retriever  (Step 14)
===========================
Three retrieval strategies over the same FAISS index + metadata:

  keyword   — BM25 term matching           (exact words, numbers, IDs)
  semantic  — FAISS cosine similarity      (meaning, paraphrases)
  hybrid    — both, fused with Reciprocal Rank Fusion (RRF)   <- default

Metadata filtering is applied first, so ranking only happens inside the
narrowed search area (document / page / chunk_type / source / keyword).

Each result keeps:
  score          cosine similarity (0 when only BM25 found it) — used by the
                 reranker's confidence fast-path
  keyword_score  BM25 score
  hybrid_score   RRF score used for ordering
"""

from __future__ import annotations

import json
from pathlib import Path

from src.retrieval.bm25 import BM25Index
from src.retrieval.metadata_filter import MetadataFilter
from src.utils.config import cfg

MODES = ("keyword", "semantic", "hybrid")


class HybridRetriever:

    def __init__(
        self,
        index_path,
        metadata_path,
        embedding_model: str | None = None,
        semantic_retriever=None,
        rrf_k: int | None = None,
        semantic_weight: float | None = None,
        keyword_weight: float | None = None,
    ):
        self.index_path = Path(index_path)
        self.metadata_path = Path(metadata_path)
        self.embedding_model = embedding_model or cfg("models.embedding.model", "text-embedding-3-small")
        self._semantic = semantic_retriever

        with open(self.metadata_path, "r", encoding="utf-8") as f:
            self.metadata: list[dict] = json.load(f)

        self.bm25 = BM25Index([m.get("content", "") for m in self.metadata])
        self.filter = MetadataFilter()
        self.rrf_k = rrf_k or int(cfg("pipeline.retrieval.rrf_k", 60))
        self.semantic_weight = semantic_weight if semantic_weight is not None else float(
            cfg("pipeline.retrieval.semantic_weight", 1.0))
        self.keyword_weight = keyword_weight if keyword_weight is not None else float(
            cfg("pipeline.retrieval.keyword_weight", 1.0))

    # ------------------------------------------------------------------

    @property
    def semantic(self):
        if self._semantic is None:
            from src.retrieval.retriever import Retriever
            self._semantic = Retriever(
                index_path=self.index_path,
                metadata_path=self.metadata_path,
                embedding_model=self.embedding_model,
            )
        return self._semantic

    def _result(self, pos: int) -> dict:
        m = self.metadata[pos]
        return {
            "score": 0.0,
            "keyword_score": 0.0,
            "hybrid_score": 0.0,
            "chunk_id": m.get("chunk_id"),
            "chunk_type": m.get("chunk_type"),
            "pages": m.get("pages", []),
            "line_pages": m.get("line_pages"),
            "content": m.get("content", ""),
            "document": m.get("document"),
            "source": m.get("source", m.get("chunk_type")),
            "position": pos,
        }

    def allowed_positions(self, filters: dict | None) -> set[int] | None:
        if not filters or not any(v not in (None, "", []) for v in filters.values()):
            return None
        return {i for i, m in enumerate(self.metadata) if self.filter.matches(m, filters)}

    # ------------------------------------------------------------------

    def search(self, query: str, top_k: int = 5, mode: str | None = None,
               filters: dict | None = None) -> list[dict]:
        mode = (mode or cfg("pipeline.retrieval.mode", "hybrid")).lower()
        if mode not in MODES:
            raise ValueError(f"Unknown retrieval mode '{mode}'. Choose one of {MODES}.")
        if not self.metadata:
            return []

        allowed = self.allowed_positions(filters)
        if allowed is not None and not allowed:
            return []

        pool = max(top_k * 3, 30)
        results: dict[int, dict] = {}

        if mode in ("semantic", "hybrid"):
            # With filters, scan the full index (exact search) then keep allowed positions
            k = len(self.metadata) if allowed is not None else min(pool, len(self.metadata))
            sem = [r for r in self.semantic.search(query=query, top_k=k)
                   if allowed is None or r.get("position") in allowed][:pool]
            for rank, r in enumerate(sem, start=1):
                pos = r["position"]
                item = results.setdefault(pos, self._result(pos))
                item["score"] = r["score"]
                item["hybrid_score"] += self.semantic_weight / (self.rrf_k + rank)

        if mode in ("keyword", "hybrid"):
            for rank, (pos, s) in enumerate(self.bm25.search(query, pool, allowed), start=1):
                item = results.setdefault(pos, self._result(pos))
                item["keyword_score"] = round(s, 4)
                item["hybrid_score"] += self.keyword_weight / (self.rrf_k + rank)

        ranked = sorted(results.values(), key=lambda r: r["hybrid_score"], reverse=True)
        for r in ranked:
            r["hybrid_score"] = round(r["hybrid_score"], 6)
            r["retrieval_mode"] = mode
        return ranked[:top_k]
