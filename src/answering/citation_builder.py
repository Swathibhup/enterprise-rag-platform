import json
from pathlib import Path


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

            pages = result.get(
                "pages",
                []
            )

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