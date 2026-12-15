import json
from pathlib import Path


class ResponseFormatter:

    def __init__(self):
        pass

    # ------------------------------------
    # Format Final Response
    # ------------------------------------

    def format_response(
        self,
        answer,
        citations
    ):

        response_lines = []

        response_lines.append(
            "=" * 80
        )

        response_lines.append(
            "DOCUMENT ANSWER"
        )

        response_lines.append(
            "=" * 80
        )

        response_lines.append(
            ""
        )

        response_lines.append(
            answer.strip()
        )

        response_lines.append(
            ""
        )

        response_lines.append(
            "=" * 80
        )

        response_lines.append(
            "SUPPORTING SOURCES"
        )

        response_lines.append(
            "=" * 80
        )

        response_lines.append(
            ""
        )

        for idx, citation in enumerate(
            citations,
            start=1
        ):

            pages = citation.get(
                "pages",
                []
            )

            source = citation.get(
                "source",
                "unknown"
            )

            chunk_id = citation.get(
                "chunk_id",
                ""
            )

            response_lines.append(
                f"{idx}. "
                f"Pages: {pages}"
            )

            response_lines.append(
                f"   Source: {source}"
            )

            response_lines.append(
                f"   Chunk ID: {chunk_id}"
            )

            response_lines.append(
                ""
            )

        return "\n".join(
            response_lines
        )

    # ------------------------------------
    # Save Final Response
    # ------------------------------------

    def save_response(
        self,
        response,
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
                response
            )

    # ------------------------------------
    # Load Answer
    # ------------------------------------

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

    # ------------------------------------
    # Load Citations
    # ------------------------------------

    def load_citations(
        self,
        citation_file
    ):

        with open(
            citation_file,
            "r",
            encoding="utf-8"
        ) as f:

            return json.load(f)


# ---------------------------------------------------
# Example Usage
# ---------------------------------------------------

if __name__ == "__main__":

    formatter = ResponseFormatter()

    answer = """
The policy provides accelerated
long-term care benefits that may
be accessed while the insured is alive.
"""

    citations = [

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

    final_response = (
        formatter.format_response(
            answer,
            citations
        )
    )

    formatter.save_response(
        final_response,
        "data/answers/final_response.txt"
    )

    print(
        final_response
    )