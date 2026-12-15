import json
import faiss
import numpy as np
from pathlib import Path


class FAISSVectorStore:

    def __init__(self):

        self.index = None

        self.metadata = []

    # -------------------------------------
    # Load Embeddings
    # -------------------------------------

    def load_embeddings(
        self,
        embedding_file
    ):

        embedding_file = Path(
            embedding_file
        )

        if not embedding_file.exists():

            raise FileNotFoundError(
                f"{embedding_file} not found"
            )

        with open(
            embedding_file,
            "r",
            encoding="utf-8"
        ) as f:

            data = json.load(f)

        return data

    # -------------------------------------
    # Build FAISS Index
    # -------------------------------------

    def build_index(
        self,
        embedding_data
    ):

        embeddings = []

        self.metadata = []

        for record in embedding_data:

            embeddings.append(
                record["embedding"]
            )

            self.metadata.append(
                {
                    "chunk_id":
                        record.get(
                            "chunk_id"
                        ),

                    "chunk_type":
                        record.get(
                            "chunk_type"
                        ),

                    "pages":
                        record.get(
                            "pages",
                            []
                        ),

                    "content":
                        record.get(
                            "content",
                            ""
                        )
                }
            )

        embeddings = np.array(
            embeddings,
            dtype=np.float32
        )

        dimension = embeddings.shape[1]

        print(
            f"Embedding Dimension: {dimension}"
        ) # this factors controls the cost more the dimension higher the cost

        print(
            f"Total Vectors: {len(embeddings)}"
        )

        # ---------------------------------
        # Normalize vectors
        # ---------------------------------

        faiss.normalize_L2(
            embeddings
        )

        # ---------------------------------
        # Cosine Similarity Index
        # ---------------------------------

        self.index = faiss.IndexFlatIP(
            dimension
        )

        self.index.add(
            embeddings
        )

        print(
            "FAISS index created successfully."
        )

    # -------------------------------------
    # Save Index
    # -------------------------------------

    def save(
        self,
        index_path,
        metadata_path
    ):

        index_path = Path(
            index_path
        )

        metadata_path = Path(
            metadata_path
        )

        index_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        metadata_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        faiss.write_index(
            self.index,
            str(index_path)
        )

        with open(
            metadata_path,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                self.metadata,
                f,
                indent=4,
                ensure_ascii=False
            )

        print(
            f"Index saved to {index_path}"
        )

        print(
            f"Metadata saved to {metadata_path}"
        )

    # -------------------------------------
    # Load Existing Index
    # -------------------------------------

    def load(
        self,
        index_path,
        metadata_path
    ):

        self.index = (
            faiss.read_index(
                str(index_path)
            )
        )

        with open(
            metadata_path,
            "r",
            encoding="utf-8"
        ) as f:

            self.metadata = json.load(
                f
            )

        print(
            "FAISS index loaded."
        )

    # -------------------------------------
    # Stats
    # -------------------------------------

    def info(self):

        print(
            f"Vectors: {self.index.ntotal}"
        )

        print(
            f"Metadata Records: "
            f"{len(self.metadata)}"
        )


# -----------------------------------------
# MAIN
# -----------------------------------------

if __name__ == "__main__":

    store = FAISSVectorStore()

    embedding_data = (
        store.load_embeddings(
            "data/final_output/chunk_embeddings.json"
        )
    )

    store.build_index(
        embedding_data
    )

    store.save(
        index_path=
        "data/final_output/faiss_index.bin",

        metadata_path=
        "data/final_output/metadata.json"
    )

    store.info()