import pytest

from src.chunking import chunk_elements, fixed_size_chunks, graph_chunks, recursive_chunks, split_recursive
from src.utils.tokens import TokenOverflowError, check_token_budget, count_tokens


def _elements(n=30, doc="doc.txt"):
    topics = ["premium payment schedule and monthly cost",
              "long term care benefit eligibility rules",
              "death benefit paid to the beneficiary"]
    return [{"page": i // 5 + 1, "source": "paragraph", "document": doc,
             "meaning": f"Paragraph {i}. This section explains the {topics[i % 3]} in detail. " * 3}
            for i in range(n)]


def test_split_recursive_respects_limit():
    text = "Sentence one is here. " * 200
    spans = split_recursive(text, 50)
    assert spans
    assert all(count_tokens(text[s:e]) <= 50 for s, e in spans)
    # spans cover the text in order without gaps
    assert spans[0][0] == 0 and spans[-1][1] == len(text)


def test_fixed_size_chunks_cover_all_pages():
    chunks = fixed_size_chunks(_elements(), chunk_tokens=100)
    assert len(chunks) > 1
    assert {p for c in chunks for p in c["pages"]} == {1, 2, 3, 4, 5, 6}
    assert all(c["strategy"] == "fixed" and c["document"] == "doc.txt" for c in chunks)


def test_recursive_chunks_have_overlap():
    chunks = recursive_chunks(_elements(), chunk_tokens=120, overlap_tokens=30)
    assert len(chunks) > 2
    assert all(count_tokens(c["content"]) <= 140 for c in chunks)
    # consecutive chunks share text (the overlap window)
    shared = sum(1 for a, b in zip(chunks, chunks[1:]) if a["content"][-40:].strip()[:20] in b["content"])
    assert shared >= len(chunks) // 2


def test_graph_chunks_group_related_content():
    chunks = graph_chunks(_elements(), chunk_tokens=300)
    assert chunks
    assert all(c["chunk_type"].startswith("graph:") for c in chunks)
    assert all(count_tokens(c["content"]) <= 320 for c in chunks)
    # every paragraph lands in exactly one chunk (each element repeats its label 3x)
    import re
    labels = [m for c in chunks for m in re.findall(r"Paragraph (\d+)\.", c["content"])]
    assert len(labels) == 90 and len(set(labels)) == 30


def test_chunks_never_cross_documents():
    elements = _elements(10, "a.txt") + _elements(10, "b.txt")
    for strategy in ("fixed", "recursive", "graph"):
        chunks = chunk_elements(elements, strategy=strategy, chunk_tokens=150)
        assert {c["document"] for c in chunks} == {"a.txt", "b.txt"}


def test_unknown_strategy_raises():
    with pytest.raises(ValueError):
        chunk_elements(_elements(), strategy="magic")


def test_token_overflow_guard():
    with pytest.raises(TokenOverflowError):
        check_token_budget("word " * 1000, limit=100)
    assert check_token_budget("short text", limit=100) > 0
