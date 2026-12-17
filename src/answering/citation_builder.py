import json
import re
from pathlib import Path

# Inline page citations the answer prompt asks for: "(p. 13)", "(pp. 7, 9)", "(p. 14-15)", "(pages 2 and 5)".
_PAGE_REF = re.compile(r"\((?:pp?|pages?)\.?\s*(\d+(?:\s*(?:,|and|&|-|\u2013)\s*\d+)*)\)", re.IGNORECASE)


def unique_pages(pages) -> list[int]:
    """Chunk page lists can hold one entry per line (with repeats); collapse to sorted unique pages."""
    out = set()
    for p in pages or []:
        try:
            out.add(int(p))
        except (TypeError, ValueError):
            continue
    return sorted(out)


def extract_cited_pages(answer: str) -> list[int]:
    """Pages the answer cites inline. Ranges like "14-15" expand to both ends and everything between."""
    pages = set()
    for group in _PAGE_REF.findall(answer or ""):
        for part in re.split(r"\s*(?:,|and|&)\s*", group):
            bounds = [int(x) for x in re.split(r"\s*[-\u2013]\s*", part) if x.strip().isdigit()]
            if len(bounds) == 2 and 0 <= bounds[1] - bounds[0] <= 20:
                pages.update(range(bounds[0], bounds[1] + 1))
            else:
                pages.update(bounds)
    return sorted(pages)


def strip_page_refs(text: str) -> str:
    return _PAGE_REF.sub("", text or "")


def no_answer_message() -> str:
    from src.utils.config import cfg
    return cfg("prompts.no_answer_message", "The document does not contain enough information.").strip()


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", (text or "").lower())).strip()


def is_abstention(answer: str) -> bool:
    """True when the whole answer is the "not enough information" message (optionally after "Answer:")."""
    body = re.sub(r"^\s*answer\s*:\s*", "", answer or "", flags=re.IGNORECASE)
    return _norm(body) == _norm(no_answer_message())


def select_cited(answer: str, retrieval_results: list[dict]) -> tuple[list[int], list[dict], bool]:
    """
    Keep only what the answer actually cites.

    Returns (cited_pages, cited_chunks, from_answer). Pages the model names that are not in any
    retrieved chunk are dropped (it cannot cite what it was not shown). If the answer has no
    usable page citations, fall back to every retrieved chunk and return from_answer=False.
    """
    if is_abstention(answer):
        return [], [], True        # "not enough information" cites nothing
    available = {p for r in retrieval_results for p in unique_pages(r.get("pages"))}
    cited = [p for p in extract_cited_pages(answer) if p in available]
    if not cited:
        pages = sorted(available)
        return pages, [dict(r, pages=unique_pages(r.get("pages"))) for r in retrieval_results], False
    chunks = []
    for r in retrieval_results:
        overlap = [p for p in unique_pages(r.get("pages")) if p in cited]
        if overlap:
            chunks.append(dict(r, pages=overlap))
    return cited, chunks, True


class CitationBuilder:

    def __init__(self):
        pass

    # -------------------------------------
    # Extract Citations
    # -------------------------------------

    def build_citations(
        self,
        retrieval_results
    ):

        citations = []

        seen = set()

        for result in retrieval_results:

            pages = unique_pages(result.get(
                "pages",
                []
            ))

            source = result.get(
                "source",
                result.get(
                    "chunk_type",
                    "unknown"
                )
            )

            chunk_id = result.get(
                "chunk_id",
                ""
            )

            citation_key = (
                tuple(pages),
                source
            )

            if citation_key in seen:
                continue

            seen.add(
                citation_key
            )

            citations.append(
                {
                    "chunk_id":
                    chunk_id,

                    "pages":
                    pages,

                    "source":
                    source
                }
            )

        return citations

    # -------------------------------------
    # Format Citations
    # -------------------------------------

    def format_citations(
        self,
        citations
    ):

        lines = []

        lines.append(
            "\nSources:\n"
        )

        for idx, citation in enumerate(
            citations,
            start=1
        ):

            pages = citation[
                "pages"
            ]

            source = citation[
                "source"
            ]

            lines.append(
                f"{idx}. "
                f"Pages: {pages} "
                f"| Source: {source}"
            )

        return "\n".join(
            lines
        )

    # -------------------------------------
    # Append Citations To Answer
    # -------------------------------------

    def attach_citations(
        self,
        answer,
        citations
    ):

        citation_text = (
            self.format_citations(
                citations
            )
        )

        return (
            answer
            + "\n\n"
            + citation_text
        )

    # -------------------------------------
    # Save Final Response
    # -------------------------------------

    def save_response(
        self,
        final_response,
        output_file
    ):

        output_file = Path(
            output_file
        )

        output_file.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(
            output_file,
            "w",
            encoding="utf-8"
        ) as f:

            f.write(
                final_response
            )

    # -------------------------------------
    # Load Answer
    # -------------------------------------

    def load_answer(
        self,
        answer_file
    ):

        with open(
            answer_file,
            "r",
            encoding="utf-8"
        ) as f:

            return f.read()

    # -------------------------------------
    # Load Retrieval Results
    # -------------------------------------

    def load_retrieval_results(
        self,
        retrieval_file
    ):

        with open(
            retrieval_file,
            "r",
            encoding="utf-8"
        ) as f:

            return json.load(f)


# ----------------------------------------------------
# Example Usage
# ----------------------------------------------------

if __name__ == "__main__":

    builder = CitationBuilder()

    answer = """
The policy provides accelerated
long-term care benefits that can
be used while the insured is alive.
"""

    retrieval_results = [

        {
            "chunk_id":
            "chunk_001",

            "pages":
            [7],

            "source":
            "table"
        },

        {
            "chunk_id":
            "chunk_002",

            "pages":
            [8],

            "source":
            "paragraph"
        }
    ]

    citations = (
        builder.build_citations(
            retrieval_results
        )
    )

    final_response = (
        builder.attach_citations(
            answer,
            citations
        )
    )

    builder.save_response(
        final_response,
        "data/answers/final_response.txt"
    )

    print(
        final_response
    )