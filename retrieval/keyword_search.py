import re
import pickle

from pathlib import Path
from typing import List, Dict, Any

from rank_bm25 import BM25Okapi

from config import (
    BM25_INDEX_DIR,
    BM25_TOP_K
)


class KeywordSearch:
    """
    Perform keyword-based document retrieval
    using the BM25 ranking algorithm.
    """

    def __init__(self):

        self.bm25 = None
        self.chunks = []

        self.index_path = BM25_INDEX_DIR / "bm25_index.pkl"

    def tokenize(self, text: str) -> List[str]:

        if not isinstance(text, str):
            raise TypeError("Input must be a string.")

        return re.findall(
            r"\b\w+\b",
            text.lower()
        )

    def build_index(
        self,
        chunks: List[Dict[str, Any]]
    ):

        if not chunks:
            raise ValueError("Cannot build BM25 index with empty chunks.")

        tokenized_documents = []

        for chunk in chunks:

            if "text" not in chunk:
                raise ValueError("Every chunk must contain text.")

            tokens = self.tokenize(chunk["text"])

            tokenized_documents.append(tokens)

        self.bm25 = BM25Okapi(tokenized_documents)

        self.chunks = chunks

        return self.bm25

    def save_index(self):

        if self.bm25 is None:
            raise ValueError("No BM25 index available to save.")

        index_data = {
            "bm25": self.bm25,
            "chunks": self.chunks
        }

        with open(self.index_path, "wb") as file:

            pickle.dump(
                index_data,
                file
            )

    def load_index(self):

        if not self.index_path.exists():

            raise FileNotFoundError(
                "BM25 index not found. Build the index first."
            )

        with open(self.index_path, "rb") as file:

            index_data = pickle.load(file)

        self.bm25 = index_data["bm25"]

        self.chunks = index_data["chunks"]

        return self.bm25

    def search(
        self,
        query: str,
        top_k: int = BM25_TOP_K
    ) -> List[Dict[str, Any]]:

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if self.bm25 is None:
            self.load_index()

        query_tokens = self.tokenize(query)

        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda idx: scores[idx],
            reverse=True
        )

        results = []

        for idx in ranked_indices[:top_k]:

            score = float(scores[idx])

            if score <= 0:
                continue

            result = dict(self.chunks[idx])

            result["bm25_score"] = score

            results.append(result)

        return results