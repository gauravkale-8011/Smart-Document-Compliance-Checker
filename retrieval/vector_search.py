import faiss
import numpy as np

from typing import List, Dict, Any, Optional

from embeddings.embedding_model import EmbeddingModel

from config import (
    FAISS_INDEX_DIR,
    VECTOR_TOP_K,
    EMBEDDING_DIMENSION
)


class VectorSearch:
    """
    Perform semantic search using FAISS
    and the configured embedding model.
    """

    def __init__(self):

        # Initialize without loading the embedding model.
        self._embedding_model = None

        self.index = None

        self.chunks = []

        self.index_path = (
            FAISS_INDEX_DIR / "document_index.faiss"
        )

        self.metadata_path = (
            FAISS_INDEX_DIR / "document_chunks.npy"
        )

    # --------------------------------------------------
    # LAZY EMBEDDING MODEL INITIALIZATION
    # --------------------------------------------------

    @property
    def embedding_model(self) -> EmbeddingModel:
        """
        Load the embedding model only when required.
        """

        if self._embedding_model is None:

            self._embedding_model = EmbeddingModel()

        return self._embedding_model

    # --------------------------------------------------
    # BUILD FAISS INDEX
    # --------------------------------------------------

    def build_index(
        self,
        chunks: List[Dict[str, Any]]
    ):
        """
        Generate embeddings and build a FAISS index.
        """

        if not chunks:
            raise ValueError(
                "Cannot build index with empty chunks."
            )

        for chunk in chunks:

            if not isinstance(chunk, dict):
                raise TypeError(
                    "Every chunk must be a dictionary."
                )

            if not isinstance(chunk.get("text"), str):
                raise ValueError(
                    "Every chunk must contain text."
                )

            if not chunk["text"].strip():
                raise ValueError(
                    "Chunk text cannot be empty."
                )

        texts = [
            chunk["text"]
            for chunk in chunks
        ]

        # Generate embeddings.
        embeddings = self.embedding_model.generate_embeddings(
            texts
        )

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32
        )

        if embeddings.ndim != 2:
            raise ValueError(
                "Embeddings must be a two-dimensional array."
            )

        if embeddings.shape[0] != len(chunks):
            raise ValueError(
                "Number of embeddings does not match number of chunks."
            )

        if embeddings.shape[1] != EMBEDDING_DIMENSION:
            raise ValueError(
                f"Expected embedding dimension {EMBEDDING_DIMENSION}, "
                f"received {embeddings.shape[1]}."
            )

        embeddings = np.ascontiguousarray(
            embeddings,
            dtype=np.float32
        )

        # Build inner-product FAISS index.
        self.index = faiss.IndexFlatIP(
            EMBEDDING_DIMENSION
        )

        self.index.add(embeddings)

        self.chunks = chunks

        return self.index

    # --------------------------------------------------
    # SAVE FAISS INDEX
    # --------------------------------------------------

    def save_index(self):
        """
        Save FAISS index and corresponding chunk metadata.
        """

        if self.index is None:
            raise ValueError(
                "No FAISS index available to save."
            )

        FAISS_INDEX_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        faiss.write_index(
            self.index,
            str(self.index_path)
        )

        np.save(
            self.metadata_path,
            np.array(
                self.chunks,
                dtype=object
            ),
            allow_pickle=True
        )

    # --------------------------------------------------
    # LOAD FAISS INDEX
    # --------------------------------------------------

    def load_index(self):
        """
        Load FAISS index and chunk metadata from disk.
        """

        if not self.index_path.exists():

            raise FileNotFoundError(
                "FAISS index not found. Build the index first."
            )

        if not self.metadata_path.exists():

            raise FileNotFoundError(
                "Document metadata not found."
            )

        loaded_index = faiss.read_index(
            str(self.index_path)
        )

        loaded_chunks = np.load(
            self.metadata_path,
            allow_pickle=True
        ).tolist()

        if loaded_index.d != EMBEDDING_DIMENSION:
            raise ValueError(
                "Stored FAISS index has an incompatible dimension."
            )

        if loaded_index.ntotal != len(loaded_chunks):
            raise ValueError(
                "FAISS index and chunk metadata are inconsistent."
            )

        self.index = loaded_index

        self.chunks = loaded_chunks

        return self.index

    # --------------------------------------------------
    # SEMANTIC SEARCH
    # --------------------------------------------------

    def search(
        self,
        query: str,
        top_k: int = VECTOR_TOP_K
    ) -> List[Dict[str, Any]]:
        """
        Retrieve semantically similar document chunks.
        """

        if not isinstance(query, str) or not query.strip():
            raise ValueError(
                "Search query cannot be empty."
            )

        if top_k <= 0:
            raise ValueError(
                "top_k must be greater than zero."
            )

        # Load the index if not already loaded.
        if self.index is None:
            self.load_index()

        if self.index.ntotal == 0:
            return []

        # Generate query embedding.
        query_embedding = self.embedding_model.generate_embedding(
            query
        )

        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32
        )

        if query_embedding.ndim != 1:
            raise ValueError(
                "Query embedding must be one-dimensional."
            )

        if query_embedding.shape[0] != EMBEDDING_DIMENSION:
            raise ValueError(
                "Query embedding dimension mismatch."
            )

        query_embedding = np.ascontiguousarray(
            query_embedding.reshape(1, -1),
            dtype=np.float32
        )

        number_of_results = min(
            top_k,
            self.index.ntotal
        )

        scores, indices = self.index.search(
            query_embedding,
            number_of_results
        )

        results = []

        for score, idx in zip(
            scores[0],
            indices[0]
        ):

            if idx < 0:
                continue

            result = dict(
                self.chunks[int(idx)]
            )

            result["vector_score"] = float(score)

            results.append(result)

        return results
