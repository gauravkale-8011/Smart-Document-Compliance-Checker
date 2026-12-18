import math
from typing import List, Dict, Any, Set

from retrieval.hybrid_search import HybridSearch


class RetrievalEvaluator:
    """
    Evaluate Hybrid Search performance using
    standard Information Retrieval metrics.
    """

    def __init__(self, hybrid_search=None):

        self.hybrid_search = (
            hybrid_search
            if hybrid_search is not None
            else HybridSearch()
        )

    # ==================================================
    # CHUNK IDENTIFICATION
    # ==================================================

    @staticmethod
    def get_chunk_id(document: Dict[str, Any]) -> str:

        if not isinstance(document, dict):
            raise TypeError("Document must be a dictionary.")

        chunk_id = document.get("chunk_id")

        if chunk_id is not None:
            return str(chunk_id)

        return (
            f"{document.get('source', '')}|"
            f"{document.get('page_number', '')}|"
            f"{document.get('text', '')}"
        )

    # ==================================================
    # PRECISION@K
    # ==================================================

    @staticmethod
    def precision_at_k(
        retrieved_ids: List[str],
        relevant_ids: Set[str],
        k: int
    ) -> float:

        if k <= 0:
            raise ValueError("k must be greater than zero.")

        retrieved = retrieved_ids[:k]

        relevant_count = sum(
            1
            for chunk_id in retrieved
            if chunk_id in relevant_ids
        )

        return relevant_count / k

    # ==================================================
    # RECALL@K
    # ==================================================

    @staticmethod
    def recall_at_k(
        retrieved_ids: List[str],
        relevant_ids: Set[str],
        k: int
    ) -> float:

        if k <= 0:
            raise ValueError("k must be greater than zero.")

        if not relevant_ids:
            return 0.0

        retrieved = retrieved_ids[:k]

        relevant_count = sum(
            1
            for chunk_id in retrieved
            if chunk_id in relevant_ids
        )

        return relevant_count / len(relevant_ids)

    # ==================================================
    # MEAN RECIPROCAL RANK
    # ==================================================

    @staticmethod
    def reciprocal_rank(
        retrieved_ids: List[str],
        relevant_ids: Set[str]
    ) -> float:

        for rank, chunk_id in enumerate(
            retrieved_ids,
            start=1
        ):

            if chunk_id in relevant_ids:
                return 1.0 / rank

        return 0.0

    # ==================================================
    # NDCG@K
    # ==================================================

    @staticmethod
    def ndcg_at_k(
        retrieved_ids: List[str],
        relevant_ids: Set[str],
        k: int
    ) -> float:

        if k <= 0:
            raise ValueError("k must be greater than zero.")

        retrieved = retrieved_ids[:k]

        dcg = 0.0

        for rank, chunk_id in enumerate(
            retrieved,
            start=1
        ):

            relevance = (
                1 if chunk_id in relevant_ids else 0
            )

            dcg += relevance / math.log2(rank + 1)

        ideal_relevant_count = min(
            len(relevant_ids),
            k
        )

        idcg = sum(
            1.0 / math.log2(rank + 1)
            for rank in range(
                1,
                ideal_relevant_count + 1
            )
        )

        if idcg == 0:
            return 0.0

        return dcg / idcg

    # ==================================================
    # COMPLETE RETRIEVAL EVALUATION
    # ==================================================

    def evaluate(
        self,
        test_cases: List[Dict[str, Any]],
        k: int = 5
    ) -> Dict[str, Any]:

        """
        Evaluate Hybrid Search against labelled test cases.

        Expected format:

        [
            {
                "query": "What are data security obligations?",
                "relevant_chunk_ids": ["chunk_1", "chunk_5"]
            }
        ]
        """

        if not isinstance(test_cases, list) or not test_cases:
            raise ValueError("Test cases cannot be empty.")

        if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
            raise ValueError("k must be a positive integer.")

        precision_scores = []
        recall_scores = []
        reciprocal_rank_scores = []
        ndcg_scores = []

        for index, test_case in enumerate(test_cases):

            if not isinstance(test_case, dict):
                raise ValueError(
                    f"Test case {index + 1} must be a dictionary."
                )

            query = test_case.get("query")

            if not isinstance(query, str) or not query.strip():
                raise ValueError(
                    f"Test case {index + 1} must contain a valid query."
                )

            relevant_chunk_ids = test_case.get(
                "relevant_chunk_ids"
            )

            if not isinstance(
                relevant_chunk_ids,
                (list, set, tuple)
            ):
                raise ValueError(
                    "relevant_chunk_ids must be a list, set or tuple."
                )

            relevant_ids = {
                str(chunk_id)
                for chunk_id in relevant_chunk_ids
                if chunk_id is not None
            }

            if not relevant_ids:
                raise ValueError(
                    f"Test case {index + 1} must contain relevant chunk IDs."
                )

            # Retrieve documents using Hybrid Search.
            retrieved_documents = self.hybrid_search.search(
                query=query,
                final_top_k=k
            )

            if not isinstance(retrieved_documents, list):
                raise TypeError(
                    "HybridSearch.search() must return a list."
                )

            retrieved_ids = [
                self.get_chunk_id(document)
                for document in retrieved_documents
            ]

            # Remove duplicate retrieved chunk IDs.
            retrieved_ids = list(dict.fromkeys(retrieved_ids))

            # Calculate evaluation metrics.
            precision_scores.append(
                self.precision_at_k(
                    retrieved_ids,
                    relevant_ids,
                    k
                )
            )

            recall_scores.append(
                self.recall_at_k(
                    retrieved_ids,
                    relevant_ids,
                    k
                )
            )

            reciprocal_rank_scores.append(
                self.reciprocal_rank(
                    retrieved_ids,
                    relevant_ids
                )
            )

            ndcg_scores.append(
                self.ndcg_at_k(
                    retrieved_ids,
                    relevant_ids,
                    k
                )
            )

        total_queries = len(test_cases)

        return {
            "total_queries": total_queries,
            "k": k,

            "precision_at_k": round(
                sum(precision_scores) / total_queries,
                4
            ),

            "recall_at_k": round(
                sum(recall_scores) / total_queries,
                4
            ),

            "mean_reciprocal_rank": round(
                sum(reciprocal_rank_scores) / total_queries,
                4
            ),

            "ndcg_at_k": round(
                sum(ndcg_scores) / total_queries,
                4
            )
        }