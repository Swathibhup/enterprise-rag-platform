"""
Keyword retrieval — Okapi BM25  (Step 14, "keywords" strategy)
==============================================================
Pure-Python BM25 so exact terms (invoice numbers, product codes, names,
amounts) that embeddings tend to blur are still found.
"""

from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN = re.compile(r"[a-z0-9]+(?:[.\-/][a-z0-9]+)*")
_STOPWORDS = set("""
a an the and or but of to in on at by for with from as is are was were be been this that these
those it its into what which who whom how when where why do does did can could would should will
me my i you your we our they their there here please tell about any some
""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall((text or "").lower()) if t not in _STOPWORDS]


class BM25Index:

    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.doc_tokens = [tokenize(d) for d in documents]
        self.doc_freqs = [Counter(t) for t in self.doc_tokens]
        self.doc_len = [len(t) for t in self.doc_tokens]
        self.n = len(documents)
        self.avgdl = (sum(self.doc_len) / self.n) if self.n else 0.0

        df = Counter()
        for toks in self.doc_tokens:
            df.update(set(toks))
        self.idf = {
            term: math.log(1 + (self.n - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def scores(self, query: str) -> list[float]:
        q_terms = tokenize(query)
        out = [0.0] * self.n
        if not q_terms or not self.n:
            return out
        for i, freqs in enumerate(self.doc_freqs):
            dl = self.doc_len[i]
            s = 0.0
            for term in q_terms:
                tf = freqs.get(term)
                if not tf:
                    continue
                denom = tf + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
                s += self.idf.get(term, 0.0) * tf * (self.k1 + 1) / denom
            out[i] = s
        return out

    def search(self, query: str, top_k: int = 10, allowed: set[int] | None = None) -> list[tuple[int, float]]:
        ranked = [
            (i, s) for i, s in enumerate(self.scores(query))
            if s > 0 and (allowed is None or i in allowed)
        ]
        ranked.sort(key=lambda x: x[1], reverse=True)
        return ranked[:top_k]
