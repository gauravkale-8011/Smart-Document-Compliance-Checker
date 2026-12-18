from typing import List, Dict, Any

from retrieval.vector_search import VectorSearch
from retrieval.keyword_search import KeywordSearch
from retrieval.rrf import ReciprocalRankFusion

from config import (
    VECTOR_TOP_K,
    BM25_TOP_K,
    FINAL_TOP_K
)


class HybridSearch:
    """
    Combine semantic vector search and keyword search
    using Reciprocal Rank Fusion.
    """

    def __init__(self):

        self.vector_search = VectorSearch()

        self.keyword_search = KeywordSearch()

        self.rrf = ReciprocalRankFusion()

    def build_indexes(self, chunks: List[Dict[str, Any]]):

        if not chunks:
            raise ValueError("Cannot build indexes with empty chunks.")

        # Build FAISS vector index.
        self.vector_search.build_index(chunks)

        # Build BM25 keyword index.
        self.keyword_search.build_index(chunks)

        return {
            "total_chunks": len(chunks),
            "vector_index_built": True,
            "keyword_index_built": True
        }

    def save_indexes(self):

        self.vector_search.save_index()

        self.keyword_search.save_index()

    def load_indexes(self):

        self.vector_search.load_index()

        self.keyword_search.load_index()

    def search(
        self,
        query: str,
        vector_top_k: int = VECTOR_TOP_K,
        keyword_top_k: int = BM25_TOP_K,
        final_top_k: int = FINAL_TOP_K
    ) -> List[Dict[str, Any]]:

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query cannot be empty.")

        # Retrieve semantically relevant chunks.
        vector_results = self.vector_search.search(
            query=query,
            top_k=vector_top_k
        )

        # Retrieve keyword-relevant chunks.
        keyword_results = self.keyword_search.search(
            query=query,
            top_k=keyword_top_k
        )

        # Combine both result lists using RRF.
        final_results = self.rrf.fuse(
            vector_results=vector_results,
            keyword_results=keyword_results,
            top_k=final_top_k
        )

        return final_results