"""
Embedding Generator — batched OpenAI calls
==========================================
Previously called the embeddings API once per chunk (N sequential API calls).
Now sends all chunks in a single batched request, which is:
  - ~10-30× faster for typical document sizes
  - Uses fewer API round-trips (one connection instead of N)
  - Still respects OpenAI's per-request token limit by splitting into
    sub-batches of BATCH_SIZE items if the chunk list is very large.
"""

import json
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(override=True)

# OpenAI allows up to 2048 inputs per embeddings request.
# We stay well below that to avoid hitting per-request token limits.
BATCH_SIZE = 100


class EmbeddingGenerator:

    def __init__(self, model_name: str = "text-embedding-3-small"):
        self.client     = OpenAI(timeout=120, max_retries=2)
        self.model_name = model_name

    # ------------------------------------------------------------------
    # Core batch embedding
    # ------------------------------------------------------------------

    def generate_embeddings_batch(self, texts: list[str]) -> list[list[float]]:
        """
        Embed a list of texts in as few API calls as possible.
        Returns a list of embedding vectors in the same order as `texts`.
        """
        all_embeddings: list[list[float]] = []

        for start in range(0, len(texts), BATCH_SIZE):
            batch = texts[start : start + BATCH_SIZE]

            response = self.client.embeddings.create(
                model=self.model_name,
                input=batch,
                dimensions=1536,
            )

            # API returns items sorted by index, but sort explicitly to be safe
            items = sorted(response.data, key=lambda d: d.index)
            all_embeddings.extend(item.embedding for item in items)

            end = min(start + BATCH_SIZE, len(texts))
            print(f"  Embedded {end}/{len(texts)} chunks")

        return all_embeddings

    # ------------------------------------------------------------------
    # Single-text convenience wrapper (used by retriever at query time)
    # ------------------------------------------------------------------

    def generate_embedding(self, text: str) -> list[float]:
        response = self.client.embeddings.create(
            model=self.model_name,
            input=text,
            dimensions=1536,
        )
        return response.data[0].embedding

    # ------------------------------------------------------------------
    # Main pipeline entry point
    # ------------------------------------------------------------------

    def process_chunks(self, chunk_file, output_file):

        chunk_file  = Path(chunk_file)
        output_file = Path(output_file)

        if not chunk_file.exists():
            raise FileNotFoundError(f"{chunk_file} not found")

        with open(chunk_file, "r", encoding="utf-8") as f:
            chunks = json.load(f)

        total = len(chunks)
        print(f"  Generating embeddings for {total} chunks (batch_size={BATCH_SIZE})...")

        texts      = [c.get("content", "") for c in chunks]
        embeddings = self.generate_embeddings_batch(texts)

        embedded_chunks = []
        for chunk, embedding in zip(chunks, embeddings):
            embedded_chunks.append({
                "chunk_id":   chunk.get("chunk_id"),
                "chunk_type": chunk.get("chunk_type"),
                "pages":      chunk.get("pages", []),
                "content":    chunk.get("content", ""),
                "embedding":  embedding,
            })

        output_file.parent.mkdir(parents=True, exist_ok=True)

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(embedded_chunks, f, indent=4, ensure_ascii=False)

        print(f"  Saved {len(embedded_chunks)} embeddings → {output_file}")
        return embedded_chunks


if __name__ == "__main__":

    generator = EmbeddingGenerator(model_name="text-embedding-3-small")

    generator.process_chunks(
        chunk_file="data/final_output/document_chunks.json",
        output_file="data/final_output/chunk_embeddings.json",
    )
