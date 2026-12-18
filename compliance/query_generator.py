import logging

from typing import List

from llm.gemini_client import GeminiClient
from llm.prompts import build_query_generation_prompt


logger = logging.getLogger(__name__)


class QueryGenerator:
    """
    Generate multiple search queries using Gemini
    to improve legal document retrieval.
    """

    def __init__(self, gemini_client=None):

        self.gemini = gemini_client or GeminiClient()

    # --------------------------------------------------
    # GENERATE SEARCH QUERIES
    # --------------------------------------------------

    def generate_queries(
        self,
        user_query: str
    ) -> List[str]:
        """
        Generate up to five unique search queries.
        """

        if not isinstance(user_query, str):

            raise TypeError(
                "User query must be a string."
            )

        if not user_query.strip():

            raise ValueError(
                "User query cannot be empty."
            )

        prompt = build_query_generation_prompt(
            user_query
        )

        try:

            response = self.gemini.generate_response(
                prompt=prompt,
                temperature=0.2
            )

            if not isinstance(response, str) or not response.strip():

                logger.warning(
                    "Gemini returned an empty query response."
                )

                return []

            queries = []

            for line in response.splitlines():

                query = line.strip()

                # Remove common numbering and list markers.
                query = query.lstrip("0123456789.-) ")

                query = query.strip()

                if query:
                    queries.append(query)

            # Remove duplicates while preserving order.
            unique_queries = {}

            for query in queries:

                normalized = query.casefold()

                if normalized not in unique_queries:

                    unique_queries[normalized] = query

            final_queries = list(
                unique_queries.values()
            )

            return final_queries[:5]

        except Exception:

            logger.exception(
                "Search query generation failed. "
                "Returning empty query list for fallback retrieval."
            )

            return []