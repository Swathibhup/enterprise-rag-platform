"""Answer-based citations: cite only the pages the answer actually uses.

Before: every retrieved chunk was cited, so an answer found on page 13 listed 9-14 pages.
Now: each source line is tagged with its page, the model ends every sentence with "(p. N)",
and code keeps only those pages (dropping any page that was not in the retrieved context).
"""
import pytest

from evaluation.evaluate import extract_numbers
from src.answering.citation_builder import extract_cited_pages, select_cited, unique_pages
from src.answering.prompt_builder import PromptBuilder, _page_tagged
from src.pipeline.query_pipeline import _sources_from

CHUNKS = [
    {"chunk_id": "a", "pages": [12, 13, 13, 14], "source": "paragraph",
     "content": "Intro line\nYou must be chronically ill\nA licensed practitioner certifies it\nBenefits table"},
    {"chunk_id": "b", "pages": [15], "source": "table", "content": "Elimination period: 90 days"},
    {"chunk_id": "c", "pages": [2], "source": "paragraph", "content": "Welcome to the brochure"},
]


@pytest.mark.parametrize("answer, pages", [
    ("You must be chronically ill (p. 13).", [13]),
    ("Two ADLs are required (pp. 13, 15).", [13, 15]),
    ("See the benefit tables (p. 14-15) and the summary (page 2).", [2, 14, 15]),
    ("Covered both ways (pages 7 and 9).", [7, 9]),
    ("No citations at all.", []),
    ("A list marker (1) is not a citation.", []),
])
def test_extract_cited_pages(answer, pages):
    assert extract_cited_pages(answer) == pages


def test_select_cited_keeps_only_cited_chunks_and_pages():
    pages, chunks, from_answer = select_cited("Chronic illness is required (p. 13). Wait 90 days (p. 15).", CHUNKS)
    assert from_answer and pages == [13, 15]
    assert [(c["chunk_id"], c["pages"]) for c in chunks] == [("a", [13]), ("b", [15])]


def test_pages_not_in_the_context_are_dropped():
    pages, chunks, _ = select_cited("Invented detail (p. 99). Real detail (p. 15).", CHUNKS)
    assert pages == [15] and [c["chunk_id"] for c in chunks] == ["b"]


def test_answer_without_citations_falls_back_to_all_retrieved():
    pages, chunks, from_answer = select_cited("No page tags here.", CHUNKS)
    assert not from_answer
    assert pages == [2, 12, 13, 14, 15] and len(chunks) == 3


def test_unique_pages_collapses_per_line_repeats():
    assert unique_pages([5, 5, 6, "7", None, 6]) == [5, 6, 7]


def test_each_line_run_is_tagged_with_its_page():
    tagged = _page_tagged(CHUNKS[0]["content"], CHUNKS[0]["pages"])
    assert tagged.splitlines() == ["[p. 12] Intro line", "[p. 13] You must be chronically ill",
                                   "A licensed practitioner certifies it", "[p. 14] Benefits table"]


def test_content_is_unchanged_when_page_list_does_not_match_lines():
    assert _page_tagged("one\ntwo", [3]) == "one\ntwo"


@pytest.mark.parametrize("context_format", ["text", "toon"])
def test_prompt_has_page_tags_unique_pages_and_grounding_rules(context_format):
    prompt = PromptBuilder(context_format=context_format).build_prompt("How do I qualify?", CHUNKS)
    assert "[p. 13] You must be chronically ill" in prompt
    assert "[12, 13, 13, 14]" not in prompt and "12;13;13;14" not in prompt
    assert "End EVERY sentence with the page(s)" in prompt
    assert "Do not add background knowledge" in prompt
    assert "acronym expansions" in prompt


def test_pipeline_sources_follow_the_answer():
    sources = _sources_from(CHUNKS, "Chronic illness is required (p. 13).")
    assert [(s["chunk_id"], s["pages"]) for s in sources] == [("a", [13])]
    assert len(_sources_from(CHUNKS)) == 3            # no answer yet: all retrieved chunks


def test_numerical_f1_ignores_page_citations_and_list_markers():
    text = "(1) Be chronically ill (p. 13).\n2. Wait 90 days (pp. 13, 15); $9,167 a month at 3.5% (p. 14-15)."
    assert extract_numbers(text) == {"90", "9167", "3.5"}


def test_not_enough_information_answer_cites_nothing():
    assert select_cited("Answer: The document does not contain enough information.", CHUNKS) == ([], [], True)
    # a real answer that merely mentions a gap still gets its citations
    assert select_cited("Benefits need chronic illness (p. 13). The document does not contain enough "
                        "information.", CHUNKS)[0] == [13]


def test_abstention_is_not_counted_as_hallucination():
    from evaluation.evaluate import hallucination_scores
    s = hallucination_scores(2, 2, ["The document does not contain enough information.", "Loans charge interest."])
    assert s["abstentions"] == 1 and s["unsupported_sentences"] == 1
    assert s["hallucination_rate"] == round(1 / 3, 4)
    assert s["unsupported_examples"] == ["Loans charge interest."]
    assert hallucination_scores(0, 1, ["The document does not contain enough information."])["hallucination_rate"] == 0.0


# ---------- line_pages: exact page per line, stored on every chunk ----------

ELEMENTS = [
    {"page": 4, "source": "title", "meaning": "What is the plan?", "document": "d.pdf"},
    {"page": 6, "source": "paragraph", "meaning": "The plan covers home repairs\nand roof damage.", "document": "d.pdf"},
    {"page": 16, "source": "figure_caption", "meaning": "Optional riders add flood cover.", "document": "d.pdf"},
]


def test_line_pages_maps_each_line_to_its_element_page():
    from src.chunking.strategies import line_pages
    content = "What is the plan?\nThe plan covers home repairs\nand roof damage.\nOptional riders add flood cover."
    assert line_pages(content, ELEMENTS) == [4, 6, 6, 16]


@pytest.mark.parametrize("strategy", ["fixed", "recursive", "graph"])
def test_every_chunking_strategy_stores_line_pages(strategy):
    from src.chunking import strategies
    fn = {"fixed": strategies.fixed_size_chunks, "recursive": strategies.recursive_chunks,
          "graph": strategies.graph_chunks}[strategy]
    chunks = fn(ELEMENTS)
    for c in chunks:
        lines = [l for l in c["content"].split("\n") if l.strip()]
        assert len(c["line_pages"]) == len(lines)
        assert set(c["line_pages"]) <= set(c["pages"])


def test_prompt_uses_line_pages_when_pages_are_unique():
    chunk = {"pages": [4, 6], "line_pages": [4, 6, 6], "source": "paragraph",
             "content": "What is the plan?\nThe plan covers home repairs\nand roof damage."}
    prompt = PromptBuilder().build_prompt("What is the plan?", [chunk])
    assert "[p. 4] What is the plan?" in prompt and "[p. 6] The plan covers home repairs" in prompt


def test_token_limit_split_keeps_line_pages_aligned():
    from src.chunking.strategies import enforce_token_limit
    lines = [f"Sentence number {i} about benefits and coverage details here." for i in range(60)]
    chunk = {"chunk_id": "x", "pages": [1, 2], "content": "\n".join(lines), "line_pages": [1] * 30 + [2] * 30}
    parts = enforce_token_limit([chunk], max_tokens=120)
    assert len(parts) > 1
    for p in parts:
        assert len(p["line_pages"]) == len([l for l in p["content"].split("\n") if l.strip()])
    assert parts[0]["line_pages"][0] == 1 and parts[-1]["line_pages"][-1] == 2
