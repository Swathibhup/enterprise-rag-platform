import json
import faiss
import numpy as np

from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI


load_dotenv(override=True)


class Retriever:

    def __init__(
        self,
        index_path,
        metadata_path,
        embedding_model="text-embedding-3-small"
    ):

        self.client = OpenAI(timeout=30, max_retries=2)

        self.embedding_model = embedding_model

        self.index = faiss.read_index(
            str(index_path)
        )

        with open(
            metadata_path,
            "r",
            encoding="utf-8"
        ) as f:

            self.metadata = json.load(f)

        print(
            f"Loaded {self.index.ntotal} vectors"
        )

    # -----------------------------------
    # Generate Query Embedding
    # -----------------------------------

    def generate_query_embedding(
        self,
        query
    ):

        response = (
            self.client.embeddings.create(
                model=self.embedding_model,
                input=query,
                dimensions=1536,
            )
        )

        embedding = (
            response.data[0].embedding
        )

        embedding = np.array(
            embedding,
            dtype=np.float32
        )

        embedding = embedding.reshape(
            1,
            -1
        )

        faiss.normalize_L2(
            embedding
        )

        return embedding

    # -----------------------------------
    # Search
    # -----------------------------------

    def search(
        self,
        query,
        top_k=5
    ):

        query_embedding = (
            self.generate_query_embedding(
                query
            )
        )

        top_k = min(int(top_k), self.index.ntotal)
        if top_k <= 0:
            return []

        scores, indices = (
            self.index.search(
                query_embedding,
                top_k
            )
        )

        results = []

        for score, idx in zip(
            scores[0],
            indices[0]
        ):

            if idx == -1:
                continue

            metadata = self.metadata[
                idx
            ]

            results.append(
                {
                    "score":
                    round(
                        float(score),
                        4
                    ),

                    "chunk_id":
                    metadata.get(
                        "chunk_id"
                    ),

                    "chunk_type":
                    metadata.get(
                        "chunk_type"
                    ),

                    "pages":
                    metadata.get(
                        "pages",
                        []
                    ),

                    "line_pages":
                    metadata.get(
                        "line_pages"
                    ),

                    "content":
                    metadata.get(
                        "content",
                        ""
                    ),

                    "document":
                    metadata.get("document"),

                    "source":
                    metadata.get("source", metadata.get("chunk_type")),

                    # position in the FAISS index — used by hybrid fusion
                    "position":
                    int(idx),
                }
            )

        return results

    # -----------------------------------
    # Pretty Print
    # -----------------------------------

    def print_results(
        self,
        results
    ):

        print(
            "\nTop Results\n"
        )

        for rank, result in enumerate(
            results,
            start=1
        ):

            print(
                "=" * 80
            )

            print(
                f"Rank: {rank}"
            )

            print(
                f"Score: {result['score']}"
            )

            print(
                f"Chunk ID: {result['chunk_id']}"
            )

            print(
                f"Pages: {result['pages']}"
            )

            print(
                f"Type: {result['chunk_type']}"
            )

            print(
                "\nContent:\n"
            )

            print(
                result["content"][:500]
            )

            print("\n")


# ------------------------------------------------
# MAIN
# ------------------------------------------------

if __name__ == "__main__":

    retriever = Retriever(
        index_path=
        "data/final_output/faiss_index.bin",

        metadata_path=
        "data/final_output/metadata.json",

        embedding_model=
        "text-embedding-3-small"
    )

    query = input(
        "\nEnter Query: "
    )

    results = retriever.search(
        query=query,
        top_k=5
    )

    retriever.print_results(
        results
    )


# Query- hey summarize this document
# Embed the query-- [0.1,0.2.,0.3,,0.4]
# Now search this similar query inside your vector database (cosine similarity function)
# return the too 5 score

