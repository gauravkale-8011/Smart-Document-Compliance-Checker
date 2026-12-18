from typing import List, Dict, Any

from config import RRF_K, FINAL_TOP_K


class ReciprocalRankFusion:
    """
    Combine vector search and BM25 search results
    using Reciprocal Rank Fusion.
    """

    def __init__(self, rrf_k: int = RRF_K):

        if rrf_k <= 0:
            raise ValueError("RRF_K must be greater than zero.")

        self.rrf_k = rrf_k

    @staticmethod
    def _get_chunk_key(result: Dict[str, Any]) -> str:
        """
        Identify a chunk using its chunk_id.
        Fall back to source, page number and text
        if chunk_id is unavailable.
        """

        if result.get("chunk_id") is not None:
            return str(result["chunk_id"])

        return (
            f"{result.get('source', '')}|"
            f"{result.get('page_number', '')}|"
            f"{result.get('text', '')}"
        )

    def fuse(
        self,
        vector_results: List[Dict[str, Any]],
        keyword_results: List[Dict[str, Any]],
        top_k: int = FINAL_TOP_K
    ) -> List[Dict[str, Any]]:
        """
        Merge ranked vector and keyword results.

        RRF formula:
        Score = 1 / (RRF_K + rank)
        """

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        combined_results = {}

        result_lists = [
            vector_results,
            keyword_results
        ]

        for results in result_lists:

            for rank, result in enumerate(results, start=1):

                chunk_key = self._get_chunk_key(result)

                if chunk_key not in combined_results:

                    combined_results[chunk_key] = {
                        **result,
                        "rrf_score": 0.0,
                        "vector_rank": None,
                        "keyword_rank": None
                    }

                combined_results[chunk_key]["rrf_score"] += (
                    1.0 / (self.rrf_k + rank)
                )

        # Record individual retrieval ranks.
        for rank, result in enumerate(vector_results, start=1):

            chunk_key = self._get_chunk_key(result)

            combined_results[chunk_key]["vector_rank"] = rank

        for rank, result in enumerate(keyword_results, start=1):

            chunk_key = self._get_chunk_key(result)

            combined_results[chunk_key]["keyword_rank"] = rank

        ranked_results = sorted(
            combined_results.values(),
            key=lambda item: item["rrf_score"],
            reverse=True
        )

        return ranked_results[:top_k]