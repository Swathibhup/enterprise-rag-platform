import time
from sentence_transformers import CrossEncoder


class Reranker:

    def __init__(
        self,
        model_name=None
    ):

        from src.utils.config import cfg

        model_name = model_name or cfg("models.reranker.model", "cross-encoder/ms-marco-MiniLM-L-6-v2")
        self.CONFIDENCE_THRESHOLD = float(cfg("models.reranker.confidence_threshold", 0.85))

        print("Loading Reranker Model...")

        try:

            # trust_remote_code stays OFF: it would execute Python shipped in
            # the model repository. The MiniLM cross-encoder does not need it.
            # revision pins the exact model commit (supply-chain finding 13).
            from src.utils.hf_models import hf_revision
            self.model = CrossEncoder(model_name, revision=hf_revision(model_name))

            print("Model Loaded Successfully")

        except Exception as e:

            print("Exception while loading model:")
            print(type(e))
            print(e)

            import traceback
            traceback.print_exc()

            raise
    # -----------------------------------------------------
    # Rerank
    # -----------------------------------------------------

    # Cosine similarity threshold above which we trust FAISS ordering
    # and skip the expensive CrossEncoder pass entirely (~500-800ms saved).
    CONFIDENCE_THRESHOLD = 0.85

    def rerank(
        self,
        query,
        retrieval_results,
        top_k=5
    ):

        print("\nEntering rerank()")

        if len(retrieval_results) == 0:

            print("No retrieved results.")

            return []

        # ── Fast path: skip CrossEncoder if top result is very confident ──
        top_score = retrieval_results[0].get("score", 0.0)
        if top_score >= self.CONFIDENCE_THRESHOLD:
            print(f"  High confidence (score={top_score:.3f} ≥ {self.CONFIDENCE_THRESHOLD}) "
                  f"— skipping CrossEncoder, using FAISS order")
            return retrieval_results[:top_k]

        print(
            f"Retrieved Chunks : {len(retrieval_results)}"
        )

        pairs = []

        for result in retrieval_results:

            pairs.append(
                [
                    query,
                    result["content"]
                ]
            )

        print(
            f"Created {len(pairs)} Query-Chunk pairs"
        )

        print("\nRunning CrossEncoder prediction...")

        start = time.time()

        try:

            scores = self.model.predict(
                pairs,
                show_progress_bar=False
            )

        except Exception as e:

            print("Prediction Failed")
            print(e)

            raise

        print(
            f"Prediction Finished in {round(time.time()-start,2)} seconds"
        )

        reranked_results = []

        for result, score in zip(
            retrieval_results,
            scores
        ):

            temp = result.copy()

            temp["reranker_score"] = round(
                float(score),
                4
            )

            reranked_results.append(
                temp
            )

        print("Sorting Results...")

        reranked_results = sorted(

            reranked_results,

            key=lambda x: x["reranker_score"],

            reverse=True

        )

        print(
            f"Returning Top {top_k} Results"
        )

        return reranked_results[:top_k]

    # -----------------------------------------------------
    # Pretty Print
    # -----------------------------------------------------

    def print_results(
        self,
        results
    ):

        print("\nEntered print_results()")

        if len(results) == 0:

            print("No results to display.")

            return

        print("=" * 80)
        print("FINAL RERANKED RESULTS")
        print("=" * 80)

        for idx, result in enumerate(
            results,
            start=1
        ):

            print()

            print(
                f"Rank          : {idx}"
            )

            print(
                f"Score         : {result['reranker_score']}"
            )

            print(
                f"Chunk ID      : {result['chunk_id']}"
            )

            print(
                f"Pages         : {result['pages']}"
            )

            print(
                f"Chunk Type    : {result['chunk_type']}"
            )

            print()

            print("Content:")

            print("-" * 80)

            print(
                result["content"][:500]
            )

            print("-" * 80)

        print("\nFinished print_results()")


# ----------------------------------------------------------
# MAIN
# ----------------------------------------------------------

if __name__ == "__main__":

    from src.retrieval.retriever import Retriever

    print("=" * 80)
    print("STEP 1 : Loading Retriever")
    print("=" * 80)

    retriever = Retriever(

        index_path=
        "data/final_output/faiss_index.bin",

        metadata_path=
        "data/final_output/metadata.json",

        embedding_model=
        "text-embedding-3-small"

    )

    print("\nRetriever Loaded Successfully")

    query = input(
        "\nEnter Query : "
    )

    print("\nSearching FAISS...")

    retrieved_results = retriever.search(

        query=query,

        top_k=20

    )

    print(
        f"Retrieved {len(retrieved_results)} chunks"
    )

    print("\nLoading Reranker...")

    reranker = Reranker()

    print("\nRunning Reranking...")

    final_results = reranker.rerank(

        query=query,

        retrieval_results=retrieved_results,

        top_k=5

    )

    print("\nCalling print_results()")

    reranker.print_results(
        final_results
    )

    print("\nPipeline Finished Successfully.")
