import logging

from typing import List, Dict, Any

from retrieval.hybrid_search import HybridSearch
from retrieval.reranker import Reranker

from compliance.query_generator import QueryGenerator

from llm.gemini_client import GeminiClient
from llm.prompts import (
    build_compliance_prompt,
    COMPLIANCE_SYSTEM_INSTRUCTION
)

from config import RERANKER_TOP_K


logger = logging.getLogger(__name__)


class ComplianceChecker:
    """
    Analyse agreements against retrieved legal provisions
    using an Advanced RAG pipeline.
    """

    def __init__(self):

        self._hybrid_search = None
        self._query_generator = None
        self._reranker = None
        self._gemini = None

    # --------------------------------------------------
    # LAZY INITIALIZATION
    # --------------------------------------------------

    @property
    def hybrid_search(self):

        if self._hybrid_search is None:
            self._hybrid_search = HybridSearch()

        return self._hybrid_search

    @property
    def query_generator(self):

        if self._query_generator is None:
            self._query_generator = QueryGenerator()

        return self._query_generator

    @property
    def reranker(self):

        if self._reranker is None:
            self._reranker = Reranker()

        return self._reranker

    @property
    def gemini(self):

        if self._gemini is None:
            self._gemini = GeminiClient()

        return self._gemini

    # --------------------------------------------------
    # FORMAT LEGAL CONTEXT
    # --------------------------------------------------

    @staticmethod
    def _format_legal_context(
        documents: List[Dict[str, Any]]
    ) -> str:

        if not isinstance(documents, list):
            raise TypeError(
                "Legal documents must be provided as a list."
            )

        formatted_context = []

        for index, document in enumerate(documents, start=1):

            if not isinstance(document, dict):
                continue

            source = document.get(
                "source",
                "Unknown source"
            )

            page_number = document.get(
                "page_number",
                "Page number not available"
            )

            section = document.get(
                "section",
                "Not identified"
            )

            section_references = document.get(
                "section_references",
                []
            )

            text = document.get(
                "text",
                ""
            )

            if not isinstance(text, str) or not text.strip():
                continue

            if isinstance(section_references, list):
                references = ", ".join(
                    str(reference)
                    for reference in section_references
                    if reference
                )
            else:
                references = ""

            context = f"""
LEGAL EVIDENCE {index}

Source: {source}

Page Number: {page_number}

Section or Rule: {section}

Extracted Legal References: {references or "Not identified"}

Legal Text:
{text}
"""

            formatted_context.append(
                context.strip()
            )

        if not formatted_context:
            raise ValueError(
                "No valid legal evidence is available."
            )

        return "\n\n".join(formatted_context)

    # --------------------------------------------------
    # RETRIEVE LEGAL CONTEXT
    # --------------------------------------------------

    def retrieve_legal_context(
        self,
        agreement_text: str
    ) -> List[Dict[str, Any]]:

        if not isinstance(agreement_text, str) or not agreement_text.strip():
            raise ValueError(
                "Agreement text cannot be empty."
            )

        logger.info(
            "Generating legal retrieval queries."
        )

        user_query = (
            "Identify the DPDP Act and DPDP Rules requirements "
            "relevant to analysing this agreement:\n"
            + agreement_text[:2000]
        )

        search_queries = self.query_generator.generate_queries(
            user_query
        )

        # Fallback if Gemini generates no queries.
        if not search_queries:

            logger.warning(
                "No search queries generated. Using fallback query."
            )

            search_queries = [
                "Digital Personal Data Protection Act 2023 "
                "and DPDP Rules 2025 compliance requirements"
            ]

        retrieved_documents = {}

        # ----------------------------------------------
        # HYBRID SEARCH
        # ----------------------------------------------

        for query in search_queries:

            if not isinstance(query, str) or not query.strip():
                continue

            results = self.hybrid_search.search(
                query=query
            )

            for document in results:

                if not isinstance(document, dict):
                    continue

                chunk_id = document.get(
                    "chunk_id"
                )

                if chunk_id is None:

                    chunk_id = (
                        f"{document.get('source', '')}|"
                        f"{document.get('page_number', '')}|"
                        f"{document.get('text', '')}"
                    )

                if chunk_id not in retrieved_documents:

                    retrieved_documents[chunk_id] = dict(
                        document
                    )

                else:

                    existing_score = retrieved_documents[
                        chunk_id
                    ].get("rrf_score", 0.0)

                    new_score = document.get(
                        "rrf_score",
                        0.0
                    )

                    retrieved_documents[
                        chunk_id
                    ]["rrf_score"] = (
                        existing_score + new_score
                    )

        ranked_documents = sorted(
            retrieved_documents.values(),
            key=lambda item: item.get(
                "rrf_score",
                0.0
            ),
            reverse=True
        )

        if not ranked_documents:

            raise RuntimeError(
                "No relevant legal documents were retrieved. "
                "Check whether the legal document indexes exist "
                "and contain indexed content."
            )

        logger.info(
            "Retrieved %d unique legal chunks.",
            len(ranked_documents)
        )

        # ----------------------------------------------
        # RERANKING
        # ----------------------------------------------

        reranked_documents = self.reranker.rerank(
            query=(
                "Identify the legal requirements applicable "
                "to this agreement: "
                + agreement_text[:2000]
            ),
            documents=ranked_documents,
            top_k=RERANKER_TOP_K
        )

        if not reranked_documents:

            raise RuntimeError(
                "The reranker returned no legal evidence."
            )

        logger.info(
            "Reranking completed. Selected %d chunks.",
            len(reranked_documents)
        )

        return reranked_documents

    # --------------------------------------------------
    # COMPLIANCE ANALYSIS
    # --------------------------------------------------

    def check_compliance(
        self,
        agreement_text: str
    ) -> Dict[str, Any]:

        if not isinstance(agreement_text, str) or not agreement_text.strip():
            raise ValueError(
                "Agreement text cannot be empty."
            )

        logger.info(
            "Starting compliance analysis."
        )

        # Step 1: Retrieve legal provisions.
        legal_documents = self.retrieve_legal_context(
            agreement_text
        )

        # Step 2: Format retrieved evidence.
        legal_context = self._format_legal_context(
            legal_documents
        )

        # Step 3: Build compliance prompt.
        prompt = build_compliance_prompt(
            agreement_text=agreement_text,
            legal_context=legal_context
        )

        # Step 4: Generate compliance analysis.
        analysis = self.gemini.generate_response(
            prompt=prompt,
            system_instruction=COMPLIANCE_SYSTEM_INSTRUCTION,
            temperature=0.1
        )

        if not isinstance(analysis, str) or not analysis.strip():

            raise RuntimeError(
                "Gemini returned an empty compliance analysis."
            )

        logger.info(
            "Compliance analysis completed successfully."
        )

        return {
            "analysis": analysis,
            "retrieved_documents": legal_documents,
            "total_retrieved_documents": len(legal_documents)
        }