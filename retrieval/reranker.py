from typing import List, Dict, Any

from sentence_transformers import CrossEncoder

from config import (
    RERANKER_MODEL_NAME,
    RERANKER_TOP_K
)


class Reranker:
    """
    Rerank retrieved document chunks using
    a Cross-Encoder model.
    """

    def __init__(self):

        print(f"Loading reranker model: {RERANKER_MODEL_NAME}")

        self.model = CrossEncoder(RERANKER_MODEL_NAME)

        print("Reranker model loaded successfully.")

    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = RERANKER_TOP_K
    ) -> List[Dict[str, Any]]:

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if not documents:
            return []

        # Prepare query-document pairs.
        pairs = []

        for document in documents:

            if "text" not in document:
                raise ValueError(
                    "Every document must contain a text field."
                )

            pairs.append([
                query,
                document["text"]
            ])

        # Calculate relevance scores.
        scores = self.model.predict(
            pairs,
            show_progress_bar=False
        )

        # Attach reranking scores.
        reranked_documents = []

        for document, score in zip(documents, scores):

            updated_document = document.copy()

            updated_document["reranker_score"] = float(score)

            reranked_documents.append(updated_document)

        # Sort by Cross-Encoder relevance score.
        reranked_documents.sort(
            key=lambda item: item["reranker_score"],
            reverse=True
        )

        return reranked_documents[:top_k]