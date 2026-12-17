"""
Chunking Strategies  (Step 9)
=============================
Large documents overflow the model context (e.g. 128k / 256k tokens), so the
text is split into chunks before embedding.  Four strategies are available,
selected with `chunking.strategy` in configs/pipeline.yaml:

1. fixed      — every chunk is exactly N tokens.  Fast, but cuts sentences in
                half and loses context between chunks.
2. recursive  — splits on paragraph -> line -> sentence -> word boundaries
                until each piece fits, then merges pieces up to N tokens with
                an overlap window (e.g. 0-10000, 8000-18000, 16000-26000) so
                neighbouring chunks share context.  Does not understand meaning.
3. semantic   — groups content by *meaning*: an LLM infers the document's
                topics and assigns every element to one, then chunks per topic
                (src/semantic_layer/chunk_generator.py).
4. graph      — builds a graph whose nodes are paragraphs and whose edges
                connect paragraphs that share key terms or sit next to each
                other; strongly connected clusters become chunks, so related
                content that is far apart in the file still lands together.

All strategies take the same input — a list of elements
{"page", "source", "meaning", "document"} — and return chunks
{"chunk_id", "chunk_type", "pages", "content", "document", "source", "strategy"}.
"""

from __future__ import annotations

import re
import uuid
from collections import Counter, defaultdict
from typing import Iterable

from src.utils.config import cfg
from src.utils.tokens import count_tokens, token_spans

STRATEGIES = ("fixed", "recursive", "semantic", "graph")
_SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " "]
_JOIN = "\n\n"

_STOPWORDS = set("""
a an the and or but if then else of to in on at by for with from as is are was were be been
being this that these those it its into over under about above below than so such can could
would should will shall may might must do does did done have has had having not no nor only
own same too very just also any all each few more most other some what which who whom whose
when where why how your you our we they them their there here per via
""".split())


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------

def _join_elements(elements: list[dict]) -> tuple[str, list[tuple[int, int, int]]]:
    """Concatenate element texts; remember each element's character span."""
    parts, spans, pos = [], [], 0
    for idx, e in enumerate(elements):
        text = e.get("meaning", "") or ""
        if parts:
            parts.append(_JOIN)
            pos += len(_JOIN)
        spans.append((pos, pos + len(text), idx))
        parts.append(text)
        pos += len(text)
    return "".join(parts), spans


def _elements_in(start: int, end: int, spans) -> list[int]:
    return [idx for s, e, idx in spans if s < end and e > start]


def line_pages(content: str, members: list[dict]) -> list:
    """
    Page of every non-empty line of `content`, so answers can cite the exact page even when a
    chunk spans several pages. Each line is matched to the member element whose text contains it
    (searching forward, then from the start); unmatched lines inherit the previous line's page.
    """
    lines = [l.strip() for l in (content or "").split("\n") if l.strip()]
    texts = [(m.get("meaning") or "") for m in members]
    out, j = [], 0
    last = members[0].get("page") if members else None
    for line in lines:
        k = next((i for i in range(j, len(texts)) if line in texts[i]), None)
        if k is None:
            k = next((i for i in range(len(texts)) if line in texts[i]), None)
        if k is not None:
            j = k
            last = members[k].get("page", last)
        out.append(last)
    return out


def _make_chunk(content: str, members: list[dict], strategy: str, chunk_type: str | None = None) -> dict:
    pages = sorted({m.get("page") for m in members if m.get("page") is not None})
    sources = Counter(m.get("source", "paragraph") for m in members)
    source = sources.most_common(1)[0][0] if sources else "paragraph"
    return {
        "chunk_id": str(uuid.uuid4()),
        "chunk_type": chunk_type or source,
        "pages": pages,
        "line_pages": line_pages(content, members),
        "content": content.strip(),
        "document": members[0].get("document") if members else None,
        "source": source,
        "strategy": strategy,
    }


def _group_by_document(elements: list[dict]) -> dict[str | None, list[dict]]:
    groups: dict[str | None, list[dict]] = defaultdict(list)
    for e in elements:
        groups[e.get("document")].append(e)
    return groups


def _hard_split(text: str, start: int, end: int, max_tokens: int) -> list[tuple[int, int]]:
    spans = token_spans(text[start:end])
    out = []
    for i in range(0, len(spans), max_tokens):
        window = spans[i: i + max_tokens]
        out.append((start + window[0][0], start + window[-1][1]))
    return out or [(start, end)]


def split_recursive(text: str, max_tokens: int, separators: list[str] | None = None,
                    start: int = 0, end: int | None = None) -> list[tuple[int, int]]:
    """Return (start, end) character spans, each <= max_tokens."""
    end = len(text) if end is None else end
    separators = _SEPARATORS if separators is None else separators
    if count_tokens(text[start:end]) <= max_tokens:
        return [(start, end)] if end > start else []
    if not separators:
        return _hard_split(text, start, end, max_tokens)

    sep, rest = separators[0], separators[1:]
    pieces, cursor = [], start
    while cursor < end:
        idx = text.find(sep, cursor, end)
        if idx == -1:
            pieces.append((cursor, end))
            break
        pieces.append((cursor, idx + len(sep)))
        cursor = idx + len(sep)

    out: list[tuple[int, int]] = []
    for ps, pe in pieces:
        if count_tokens(text[ps:pe]) <= max_tokens:
            out.append((ps, pe))
        else:
            out.extend(split_recursive(text, max_tokens, rest, ps, pe))
    return out


# ----------------------------------------------------------------------
# 1. Fixed-size
# ----------------------------------------------------------------------

def fixed_size_chunks(elements: list[dict], chunk_tokens: int = 400) -> list[dict]:
    chunks = []
    for _, group in _group_by_document(elements).items():
        text, spans = _join_elements(group)
        toks = token_spans(text)
        for i in range(0, len(toks), chunk_tokens):
            window = toks[i: i + chunk_tokens]
            s, e = window[0][0], window[-1][1]
            members = [group[j] for j in _elements_in(s, e, spans)]
            chunks.append(_make_chunk(text[s:e], members, "fixed"))
    return chunks


# ----------------------------------------------------------------------
# 2. Recursive with overlap
# ----------------------------------------------------------------------

def recursive_chunks(elements: list[dict], chunk_tokens: int = 400, overlap_tokens: int = 80) -> list[dict]:
    overlap_tokens = min(overlap_tokens, chunk_tokens // 2)
    chunks = []
    for _, group in _group_by_document(elements).items():
        text, spans = _join_elements(group)
        # Split into pieces no larger than the overlap window so the overlap
        # can be carried at sentence granularity; chunks are contiguous
        # character ranges, so the finer split loses nothing.
        piece_limit = overlap_tokens if overlap_tokens > 0 else chunk_tokens
        pieces = split_recursive(text, max(1, piece_limit))
        sizes = [count_tokens(text[s:e]) for s, e in pieces]

        windows: list[tuple[int, int]] = []
        cur: list[int] = []
        cur_tok = 0
        for i, t in enumerate(sizes):
            if cur and cur_tok + t > chunk_tokens:
                windows.append((pieces[cur[0]][0], pieces[cur[-1]][1]))
                keep, kept = [], 0
                for j in reversed(cur):          # carry the tail over as overlap
                    if kept + sizes[j] > overlap_tokens:
                        break
                    keep.insert(0, j)
                    kept += sizes[j]
                while keep and kept + t > chunk_tokens:
                    kept -= sizes[keep.pop(0)]
                cur, cur_tok = keep, kept
            cur.append(i)
            cur_tok += t
        if cur:
            windows.append((pieces[cur[0]][0], pieces[cur[-1]][1]))

        for s, e in windows:
            members = [group[j] for j in _elements_in(s, e, spans)]
            chunks.append(_make_chunk(text[s:e], members, "recursive"))
    return chunks


# ----------------------------------------------------------------------
# 3. Semantic (LLM topic grouping)
# ----------------------------------------------------------------------

def semantic_chunks(elements: list[dict], max_chunk_chars: int = 1500) -> list[dict]:
    from src.semantic_layer.chunk_generator import SemanticChunkGenerator

    gen = SemanticChunkGenerator(max_chunk_size=max_chunk_chars)
    chunks = []
    for _, group in _group_by_document(elements).items():
        chunks.extend(gen.chunk_items(group))
    for c in chunks:
        c["strategy"] = "semantic"
    return chunks


# ----------------------------------------------------------------------
# 4. Graph-based
# ----------------------------------------------------------------------

def _keywords(text: str) -> set[str]:
    words = re.findall(r"[a-z][a-z0-9]{2,}", text.lower())
    return {w for w in words if w not in _STOPWORDS}


class _UnionFind:
    def __init__(self, n: int, sizes: list[int]):
        self.parent = list(range(n))
        self.size = list(sizes)

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int, limit: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb or self.size[ra] + self.size[rb] > limit:
            return False
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        return True


def graph_chunks(elements: list[dict], chunk_tokens: int = 400, similarity_threshold: float = 0.12,
                 window: int = 30, max_df_ratio: float = 0.3) -> list[dict]:
    chunks = []
    for _, group in _group_by_document(elements).items():
        # Nodes: elements, pre-split so no node is bigger than a chunk
        nodes: list[dict] = []
        for e in group:
            text = e.get("meaning", "")
            for s, t in split_recursive(text, chunk_tokens):
                nodes.append({**e, "meaning": text[s:t].strip()})
        nodes = [n for n in nodes if n["meaning"]]
        if not nodes:
            continue

        kw = [_keywords(n["meaning"]) for n in nodes]
        sizes = [count_tokens(n["meaning"]) for n in nodes]

        # Edges: (a) neighbours inside a sliding window, (b) nodes sharing a rare term
        df = Counter(w for k in kw for w in k)
        max_df = max(2, int(len(nodes) * max_df_ratio))
        postings: dict[str, list[int]] = defaultdict(list)
        for i, k in enumerate(kw):
            for w in k:
                if df[w] <= max_df:
                    postings[w].append(i)

        candidates: set[tuple[int, int]] = set()
        for i in range(len(nodes)):
            for j in range(i + 1, min(len(nodes), i + 1 + window)):
                candidates.add((i, j))
        for ids in postings.values():
            if len(ids) <= 50:
                for a in range(len(ids)):
                    for b in range(a + 1, len(ids)):
                        candidates.add((ids[a], ids[b]))

        edges = []
        for i, j in candidates:
            union = kw[i] | kw[j]
            sim = len(kw[i] & kw[j]) / len(union) if union else 0.0
            if j == i + 1 and abs((nodes[i].get("page") or 0) - (nodes[j].get("page") or 0)) <= 1:
                sim += 0.1                      # adjacency bonus keeps reading order together
            if sim >= similarity_threshold:
                edges.append((sim, i, j))
        edges.sort(reverse=True)

        uf = _UnionFind(len(nodes), sizes)
        for _, i, j in edges:
            uf.union(i, j, chunk_tokens)

        clusters: dict[int, list[int]] = defaultdict(list)
        for i in range(len(nodes)):
            clusters[uf.find(i)].append(i)

        for members_idx in sorted(clusters.values(), key=lambda m: m[0]):
            members = [nodes[i] for i in members_idx]
            terms = Counter(w for i in members_idx for w in kw[i] if df[w] <= max_df)
            label = "_".join(w for w, _ in terms.most_common(3)) or "general"
            content = _JOIN.join(m["meaning"] for m in members)
            chunks.append(_make_chunk(content, members, "graph", chunk_type=f"graph:{label}"))
    return chunks


# ----------------------------------------------------------------------
# Dispatcher + token-overflow guard
# ----------------------------------------------------------------------

def enforce_token_limit(chunks: Iterable[dict], max_tokens: int) -> list[dict]:
    """Split any chunk larger than the embedding model's input limit."""
    out = []
    for c in chunks:
        if count_tokens(c["content"]) <= max_tokens:
            out.append(c)
            continue
        lines = [l.strip() for l in c["content"].split("\n") if l.strip()]
        per_line = c.get("line_pages") if len(c.get("line_pages") or []) == len(lines) else None
        for s, e in split_recursive(c["content"], max_tokens):
            piece = c["content"][s:e].strip()
            part = {**c, "chunk_id": str(uuid.uuid4()), "content": piece}
            if per_line:   # keep one page per line for the piece
                part["line_pages"] = line_pages(piece, [{"meaning": l, "page": p} for l, p in zip(lines, per_line)])
            out.append(part)
    return out


def chunk_elements(elements: list[dict], strategy: str | None = None, **overrides) -> list[dict]:
    strategy = (strategy or cfg("pipeline.chunking.strategy", "semantic")).lower()
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown chunking strategy '{strategy}'. Choose one of {STRATEGIES}.")

    size = int(overrides.get("chunk_tokens", cfg("pipeline.chunking.chunk_size_tokens", 400)))
    overlap = int(overrides.get("overlap_tokens", cfg("pipeline.chunking.overlap_tokens", 80)))

    elements = [e for e in elements if (e.get("meaning") or "").strip()]
    if not elements:
        return []

    if strategy == "fixed":
        chunks = fixed_size_chunks(elements, size)
    elif strategy == "recursive":
        chunks = recursive_chunks(elements, size, overlap)
    elif strategy == "graph":
        chunks = graph_chunks(
            elements, size,
            float(overrides.get("similarity_threshold", cfg("pipeline.chunking.graph_similarity_threshold", 0.12))),
        )
    else:
        chunks = semantic_chunks(
            elements, int(overrides.get("max_chunk_chars", cfg("pipeline.chunking.max_chunk_chars", 1500)))
        )

    return enforce_token_limit(chunks, int(cfg("models.embedding.max_input_tokens", 8191)))
