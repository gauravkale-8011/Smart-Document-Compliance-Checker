import numpy as np
from typing import List

from sentence_transformers import SentenceTransformer

from config import (
    EMBEDDING_MODEL_NAME,
    EMBEDDING_DIMENSION
)


class EmbeddingModel:
    """
    Generate normalized vector embeddings
    using Sentence Transformers.
    """

    def __init__(self, model_name=EMBEDDING_MODEL_NAME):

        self.model_name = model_name

        print(f"Loading embedding model: {model_name}")

        self.model = SentenceTransformer(model_name)

        self.dimension = (
            self.model.get_sentence_embedding_dimension()
        )

        if self.dimension != EMBEDDING_DIMENSION:
            raise ValueError(
                f"Expected dimension {EMBEDDING_DIMENSION}, "
                f"but received {self.dimension}"
            )

        print("Embedding model loaded successfully.")

    def generate_embedding(self, text: str) -> np.ndarray:

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input text cannot be empty.")

        embedding = self.model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        return embedding.astype(np.float32)

    def generate_embeddings(
        self,
        texts: List[str],
        batch_size: int = 32
    ) -> np.ndarray:

        if not texts:
            raise ValueError("Text list cannot be empty.")

        if any(
            not isinstance(text, str) or not text.strip()
            for text in texts
        ):
            raise ValueError("All texts must be non-empty strings.")

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        return embeddings.astype(np.float32)

    def get_embedding_dimension(self) -> int:

        return self.dimension